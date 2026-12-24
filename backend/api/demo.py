"""Demo mode (backend/backendDocs/07 § 4): with OOTY_DEMO=1 the API prepares the stage path after the models are warm.

1. checks: gold data (not fixtures), models ready, hero observations exist with their media on disk,
   the Trust numbers measured by make eval on the code being served, trained heads, Ghost results,
   ffmpeg for audio decoding, Chromium for PDFs, snapshot built from this gold version,
   upload samples present, retrain off
2. pre-runs the rehearsed Discovery probe once (warms the ML caches)
3. pre-computes one-at-a-time robustness sweeps for each hero (cached in SQLite, so the live click is <= 50 ms)
4. prints a ready checklist and writes it to data/cache/demo_ready.json (+ the log)

`python -m api.demo` runs the same checks in-process and exits 1 if any check fails (make health / make demo-check).
"""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import yaml

from api import schemas as S

log = logging.getLogger("ooty.demo")
OK, WARN, FAIL = "ok", "warn", "fail"
MARK = {OK: "✔", WARN: "!", FAIL: "✘"}


def _print_safe(text: str) -> None:
    """Print the checklist even on a console that cannot encode it.

    Windows consoles default to a legacy code page (cp1252), which has no box-drawing or tick
    marks. Without this, demo prep dies inside its thread and `done` is never set.
    """
    enc = getattr(sys.stdout, "encoding", None) or "utf-8"
    try:
        text.encode(enc)
    except UnicodeEncodeError:
        text = text.encode(enc, errors="replace").decode(enc, errors="replace")
    print(text, flush=True)


def load_demo(path: Path) -> dict:
    return (yaml.safe_load(path.read_text()) or {}) if path.exists() else {}


def _media_urls(obj, out: list) -> None:
    if isinstance(obj, str) and obj.startswith("/media/"):
        out.append(obj)
    elif isinstance(obj, dict):
        for v in obj.values():
            _media_urls(v, out)
    elif isinstance(obj, list):
        for v in obj:
            _media_urls(v, out)


def sweep_requests(obs_id: str, grid: dict) -> list[dict]:
    """One axis at a time (the UI's sliders move one at a time): baseline, each SNR, each blur, each drop."""
    reqs = [{"obs_id": obs_id}]
    reqs += [{"obs_id": obs_id, "snr_db": v} for v in grid.get("snr_db", [])]
    reqs += [{"obs_id": obs_id, "blur_sigma": v} for v in grid.get("blur_sigma", []) if v]
    reqs += [{"obs_id": obs_id, "drop": list(d)} for d in grid.get("drop", []) if d]
    out, seen = [], set()
    for r in reqs:
        m = S.RobustnessRequest.model_validate(r).model_dump(mode="json", exclude_none=True)
        k = json.dumps(m, sort_keys=True)
        if k not in seen:
            seen.add(k)
            out.append(m)
    return out


# What each served model's numbers depend on (RULES § 7.3): a change here after `make eval` means re-measure.
MODEL_CODE = {
    "photo": ("backend/ooty_photo", "backend/config/photo.yaml"),
    "audio": ("backend/ooty_audio", "backend/config/audio.yaml"),
    "ghost": ("backend/ooty_ghost", "backend/config/ghost.yaml"),
    "export": ("backend/ooty_models", "backend/ooty_photo", "backend/ooty_audio", "backend/config"),
}


def changed_since(root: Path, commit: str, paths: tuple[str, ...]) -> list[str] | None:
    """Model files that differ from `commit` in the working tree (what is served). None: commit not in this clone."""
    try:
        r = subprocess.run(
            ["git", "-C", str(root), "diff", "--name-only", commit, "--", *paths],
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout.split() if r.returncode == 0 else None


def measured_check(gold_ml: Path, root: Path) -> tuple[str, str]:
    """Were the numbers on the Trust page measured, by `make eval`, on the code that is about to be shown?"""
    f = gold_ml / "metrics.json"
    if not f.exists():
        return WARN, "no data/gold/ml/metrics.json: run make eval"
    cards = json.loads(f.read_text()).get("models") or []
    reg = json.loads(r.read_text()) if (r := gold_ml / "registry.json").exists() else {}
    runs = [(c["id"], c.get("made_by")) for c in cards]
    runs.append(("export", {"git_commit": reg.get("git_commit"), "git_dirty": reg.get("git_dirty")} if reg else None))
    problems, seen = [], []
    if not cards:
        problems.append("no model cards (export older than make eval)")
    for name, run in runs:
        commit = (run or {}).get("git_commit")
        if not commit:
            problems.append(f"{name}: no run record")
            continue
        seen.append(f"{name} {commit[:7]}")
        if run.get("git_dirty"):
            problems.append(f"{name}: measured with uncommitted changes")
        changed = changed_since(root, commit, MODEL_CODE[name])
        if changed is None:
            problems.append(f"{name}: commit {commit[:7]} is not in this clone")
        elif changed:
            problems.append(f"{name}: {len(changed)} model file(s) changed since {commit[:7]}")
    if problems:
        return WARN, "; ".join(problems) + ": re-run make eval"
    return OK, "measured on the code being served: " + ", ".join(seen)


def heads_check(root: Path) -> tuple[str, str]:
    """The trained photo and sound heads that real models load (`make train` writes them)."""
    missing = []
    for name in ("photo", "audio"):
        cfg = root / "backend" / "config" / f"{name}.yaml"
        work = (yaml.safe_load(cfg.read_text()) or {}).get("work", f"data/{name}") if cfg.exists() else f"data/{name}"
        if not (root / work / "head.npz").is_file():
            missing.append(f"{work}/head.npz")
    return (WARN, "missing " + ", ".join(missing) + ": make train (GPU laptop)") if missing else (OK, "photo, audio")


def ghost_check(folder: Path) -> tuple[str, str]:
    from api.ghost import report

    g = report(folder)
    if g is None:
        return WARN, "not built: the Ghost Population page is empty (python -m ooty_ghost run, then evaluate)"
    return OK, f"made {g['made_at']}, {len(g['trends'])} trends"


class DemoPrep:
    def __init__(self, app, demo: dict, wait_models_s: float = 120.0, job_timeout_s: float = 90.0):
        self.app, self.demo = app, demo
        self.wait_models_s, self.job_timeout_s = wait_models_s, job_timeout_s
        self.checks: list[dict] = []
        self.done = threading.Event()
        self._thread = threading.Thread(target=self._run, name="demo-prep", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def add(self, name: str, status: str, detail: str = "") -> None:
        self.checks.append({"check": name, "status": status, "detail": detail})
        (log.error if status == FAIL else log.warning if status == WARN else log.info)(
            f"demo check: {name}: {status} {detail}"
        )

    @property
    def ready(self) -> bool:
        return self.done.is_set() and not any(c["status"] == FAIL for c in self.checks)

    # ---------------------------------------------------------------- jobs
    def _wait_job(self, job_id: str) -> str:
        st = self.app.state.app_state
        end = time.monotonic() + self.job_timeout_s
        while time.monotonic() < end:
            j = st.job(job_id)
            if j and j["status"] in ("done", "error", "cancelled", "timeout"):
                return j["status"]
            time.sleep(0.1)
        return "timeout"

    def _submit(self, kind: str, payload: dict) -> str:
        from api.jobs import Busy

        while True:
            try:
                return self.app.state.jobs.submit(kind, payload)[0]
            except Busy:
                time.sleep(0.5)  # a live user job is queued: wait, never crowd it out

    # ---------------------------------------------------------------- run
    def _run(self) -> None:
        try:
            self._checks()
        except Exception as e:  # noqa: BLE001
            self.add("demo preparation", FAIL, f"{type(e).__name__}: {e}")
        finally:
            self._write()
            self.done.set()

    def _checks(self) -> None:
        app, s = self.app, self.app.state.settings
        st = app.state.store
        runner = app.state.jobs

        self.add(
            "data",
            OK if st.kind == "gold" else WARN,
            f"gold {st.version()}" if st.kind == "gold" else "fixtures (mock data): run the gold build first",
        )
        man = s.path(s.paths.gold_app) / "manifest.json"
        if st.kind == "gold" and man.exists():
            m = json.loads(man.read_text())
            self.add(
                "gold manifest", OK, f"split {m.get('split_hash')}, rows {m.get('row_counts', {}).get('observations')}"
            )
        media = s.path(s.paths.media if st.kind == "gold" else s.paths.fixtures_media)
        size = sum(f.stat().st_size for f in media.rglob("*") if f.is_file()) if media.exists() else 0
        self.add("media folder", OK if size else WARN, f"{size / 2**20:.0f} MB in {media}")

        end = time.monotonic() + self.wait_models_s
        while not runner.models_ready and time.monotonic() < end and not runner.models_error:
            time.sleep(0.2)
        models_ok = runner.models_ready
        if models_ok:
            self.add(
                "models",
                OK if s.models == "real" else WARN,
                "real ooty_models warm" if s.models == "real" else "stub models: live analysis is simulated",
            )
        else:
            self.add("models", FAIL, runner.models_error or f"not ready after {self.wait_models_s:.0f} s")

        heroes = list(self.demo.get("hero_observations") or [])
        if not heroes:
            self.add("hero observations", WARN, "none in backend/config/demo.yaml (pick them at H17)")
        for oid in heroes:
            obs = st.get_observation(oid)
            if obs is None:
                self.add(f"hero {oid}", FAIL, "not in the gold data")
                continue
            urls: list[str] = []
            _media_urls(obs, urls)
            missing = [u for u in urls if not (media / u.removeprefix("/media/")).is_file()]
            self.add(
                f"hero {oid}",
                FAIL if missing else OK,
                f"{len(missing)} media file(s) missing" if missing else f"{obs['fusion']['bucket']}, {len(urls)} media",
            )

        rp = self.demo.get("rehearsed_probe") or {}
        pos = [p for p in rp.get("positive_ids") or [] if p]
        if not pos:
            self.add("rehearsed probe", WARN, "not configured")
        elif not models_ok:
            self.add("rehearsed probe", FAIL, "models not ready")
        elif len(pos) < 3 or any(not st.exists(p) for p in pos):
            self.add("rehearsed probe", FAIL, "needs >= 3 positive ids that exist in gold")
        else:
            import uuid

            pid = f"prb_demo_{uuid.uuid4().hex[:6]}"
            app.state.app_state.add_probe(
                {"probe_id": pid, "name": rp.get("name") or "rehearsed", "positives": pos, "negatives": []},
                status="queued",
            )
            t = time.perf_counter()
            status = self._wait_job(
                self._submit(
                    "discovery",
                    {"probe_id": pid, "name": rp.get("name") or "rehearsed", "positive_ids": pos, "negative_ids": []},
                )
            )
            n = len(app.state.app_state.detections(pid))
            self.add(
                "rehearsed probe",
                OK if status == "done" else FAIL,
                f"{status} in {time.perf_counter() - t:.1f} s, {n} detections ({pid})",
            )

        grid = self.demo.get("robustness_grid") or {}
        if heroes and grid and models_ok:
            from api.state import robustness_key

            total = cached = failed = 0
            t = time.perf_counter()
            for oid in heroes:
                if not st.exists(oid):
                    continue
                for req in sweep_requests(oid, grid):
                    total += 1
                    if app.state.app_state.robustness_by_key(robustness_key(st.version(), req)):
                        cached += 1
                        continue
                    import uuid

                    status = self._wait_job(
                        self._submit("robustness", {"request": req, "result_id": f"rob_demo_{uuid.uuid4().hex[:8]}"})
                    )
                    if status == "done":
                        cached += 1
                    else:
                        failed += 1
            self.add(
                "robustness sweeps",
                OK if not failed else FAIL,
                f"{cached}/{total} cached ({time.perf_counter() - t:.1f} s)",
            )

        if st.kind == "gold":
            self.add("measured numbers", *measured_check(s.path(s.paths.gold_ml), s.root))
        else:
            self.add("measured numbers", WARN, "fixtures: the Trust page shows mock numbers")
        self.add("trained heads", *heads_check(s.root))
        self.add("ghost results", *ghost_check(s.path(s.paths.ghost)))

        # WARN, not FAIL: the gold and fixture paths never decode audio, so a demo can still run.
        # Live analysis of a sound upload cannot.
        ffmpeg = shutil.which("ffmpeg")
        self.add(
            "ffmpeg",
            OK if ffmpeg else WARN,
            ffmpeg
            or "not on PATH: live analysis of uploaded audio will fail "
            "(apt-get install ffmpeg / brew install ffmpeg / winget install Gyan.FFmpeg)",
        )

        chromium = shutil.which(s.chromium) or (s.chromium if Path(s.chromium).is_file() else None)
        self.add(
            "dossier PDF",
            OK if chromium else WARN,
            chromium or "Chromium not found: dossiers open as HTML (print from the browser)",
        )
        snap = s.path(s.paths.snapshot) / "manifest.json"
        if not snap.exists():
            self.add("snapshot", WARN, "not built: run make snapshot (offline fallback)")
        else:
            sv = json.loads(snap.read_text()).get("gold_version")
            self.add(
                "snapshot",
                OK if sv == st.version() else WARN,
                "matches this gold" if sv == st.version() else f"built from {sv}, gold is now {st.version()}",
            )
        samples = [Path(p) for p in self.demo.get("upload_samples") or []]
        missing = [str(p) for p in samples if not (p if p.is_absolute() else s.root / p).is_file()]
        if samples:
            self.add(
                "upload samples", FAIL if missing else OK, f"missing: {missing}" if missing else f"{len(samples)} files"
            )
        self.add(
            "background retrain",
            OK if not s.retrain_enabled else WARN,
            "off" if not s.retrain_enabled else "ON: a feedback burst could queue a 60 s retrain during the demo",
        )

    def _write(self) -> None:
        s = self.app.state.settings
        out = s.path(s.paths.cache) / "demo_ready.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        body = {
            "ready": not any(c["status"] == FAIL for c in self.checks),
            "checks": self.checks,
            "at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
        out.write_text(json.dumps(body, indent=1, ensure_ascii=False), encoding="utf-8")
        _print_safe(self.report())

    def report(self) -> str:
        lines = ["", "── demo checklist " + "─" * 42]
        lines += [f" {MARK[c['status']]} {c['check']:<22} {c['detail']}" for c in self.checks]
        lines.append(" READY" if not any(c["status"] == FAIL for c in self.checks) else " NOT READY: fix the ✘ lines")
        return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(prog="python -m api.demo", description="Run the demo checklist and exit.")
    ap.add_argument("--demo", type=Path, default=Path("backend/config/demo.yaml"))
    ap.add_argument("--models", choices=["stub", "real"], default=None)
    a = ap.parse_args(argv)

    from fastapi.testclient import TestClient

    from api.main import create_app
    from api.settings import load_settings

    over = {"demo": True, "demo_config": a.demo}
    if a.models:
        over["models"] = a.models
    s = load_settings(**over)
    with TestClient(create_app(s)) as c:
        prep = c.app.state.demo_prep
        prep.done.wait(600)
        return 0 if prep.ready else 1


if __name__ == "__main__":
    raise SystemExit(main())
