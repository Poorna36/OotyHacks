"""Shared helpers for source downloaders (audio trimming, license normalisation, runner)."""

from __future__ import annotations

import shutil
import subprocess
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from tqdm import tqdm

from ooty_data.core.config import Config
from ooty_data.core.http import PoliteClient
from ooty_data.core.log import JsonlLogger, RetryQueue, utc_now_iso
from ooty_data.core.manifest import Manifest
from ooty_data.core.runrecord import extractor_version
from ooty_data.core.verify import guess_content_type, sha256_file, verify_audio, verify_image
from ooty_data.sources.base import Item, RunOptions, RunResult


def normalize_licence(raw: str | None) -> str:
    if not raw:
        return ""
    s = str(raw).strip()
    low = s.lower()
    if not s or low in ("nan", "none", "null"):
        return ""
    # Handle URL forms (creativecommons.org/licenses/by-nc/4.0/)
    if "creativecommons.org/publicdomain/zero" in low or low in ("cc0", "cc0_1_0", "cc0-1.0", "cc0 1.0"):
        return "CC0-1.0"
    if "by-nc-sa" in low:
        ver = "4.0" if "4.0" in low or "4_0" in low else ("3.0" if "3.0" in low or "3_0" in low else "2.0" if "2.0" in low else "")
        return f"CC-BY-NC-SA-{ver}" if ver else "CC-BY-NC-SA"
    if "by-nc-nd" in low:
        ver = "4.0" if "4.0" in low or "4_0" in low else ("3.0" if "3.0" in low or "3_0" in low else "2.0" if "2.0" in low else "")
        return f"CC-BY-NC-ND-{ver}" if ver else "CC-BY-NC-ND"
    if "by-nc" in low:
        ver = "4.0" if "4.0" in low or "4_0" in low else ("3.0" if "3.0" in low or "3_0" in low else "2.0" if "2.0" in low else "")
        return f"CC-BY-NC-{ver}" if ver else "CC-BY-NC"
    if "by-sa" in low:
        ver = "4.0" if "4.0" in low or "4_0" in low else ("3.0" if "3.0" in low or "3_0" in low else "2.0" if "2.0" in low else "")
        return f"CC-BY-SA-{ver}" if ver else "CC-BY-SA"
    if "by-nd" in low:
        ver = "4.0" if "4.0" in low or "4_0" in low else ("3.0" if "3.0" in low or "3_0" in low else "2.0" if "2.0" in low else "")
        return f"CC-BY-ND-{ver}" if ver else "CC-BY-ND"
    if "by" in low and ("cc" in low or "creativecommons" in low):
        ver = "4.0" if "4.0" in low or "4_0" in low else ("3.0" if "3.0" in low or "3_0" in low else "2.0" if "2.0" in low else "")
        return f"CC-BY-{ver}" if ver else "CC-BY"
    return s.replace(" ", "-")


def is_open_image_licence(lic: str) -> bool:
    norm = normalize_licence(lic).upper()
    if not norm or "ALL-RIGHTS-RESERVED" in norm or "ALL_RIGHTS_RESERVED" in norm or "COPYRIGHT" in norm:
        return False
    # Per D5: CC0, CC-BY, CC-BY-NC (avoid ND/SA ambiguity? D5 says CC0, CC-BY or CC-BY-NC)
    return norm.startswith(("CC0", "CC-BY-4", "CC-BY-3", "CC-BY-2", "CC-BY-NC-4", "CC-BY-NC-3", "CC-BY-NC-2", "CC-BY", "CC-BY-NC"))


def trim_to_flac(src: Path, dest: Path, max_seconds: int = 60) -> tuple[bool, bool, str]:
    """Convert audio file to FLAC trimmed to max_seconds at original sample rate.

    Returns (ok, was_trimmed, error).
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return False, False, "ffmpeg not found"
    tmp = dest.with_name(dest.stem + ".tmp.flac")
    orig_dur = 0.0
    try:
        import soundfile as sf

        orig_dur = float(sf.info(str(src)).duration or 0.0)
    except Exception:
        orig_dur = 0.0
    cmd = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(src),
        "-t",
        str(int(max_seconds)),
        "-c:a",
        "flac",
        str(tmp),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if proc.returncode != 0 or not tmp.exists() or tmp.stat().st_size == 0:
        tmp.unlink(missing_ok=True)
        return False, False, (proc.stderr or "ffmpeg failed").strip()[:300]
    info = verify_audio(tmp)
    if not info.ok:
        tmp.unlink(missing_ok=True)
        return False, False, info.error
    tmp.replace(dest)
    was_trimmed = orig_dur > max_seconds + 0.5
    return True, was_trimmed, ""


def make_client(cfg: Config, logger: JsonlLogger | None = None) -> PoliteClient:
    auth_headers: dict[str, dict[str, str]] = {}
    hf_tok = cfg.env("HF_TOKEN")
    if hf_tok:
        auth_headers["huggingface.co"] = {"Authorization": f"Bearer {hf_tok}"}
    return PoliteClient(user_agent=cfg.user_agent, logger=logger, auth_headers=auth_headers)


def run_item_pool(
    cfg: Config,
    step: str,
    manifest: Manifest,
    items: list[Item],
    opts: RunOptions,
    worker_fn: Callable[[Item, PoliteClient, str], dict],
    *,
    default_workers: int = 4,
    logger: JsonlLogger | None = None,
) -> RunResult:
    """Execute worker_fn over items with filtering, retry queue, progress bar, and manifest checkpointing."""
    res = RunResult()
    retry_q = RetryQueue(cfg.state_dir / f"{step}.retry.jsonl")
    selected = list(items)
    if opts.retry_failed:
        failed = retry_q.failed_ids()
        selected = [it for it in selected if it.item_id in failed]
    if opts.limit is not None:
        selected = selected[: opts.limit]

    if opts.dry_run:
        est_bytes = sum(int(it.expected_bytes or 0) for it in selected)
        print(f"[dry-run] {step}: {len(selected)} items (est. {est_bytes / (1024 * 1024):.1f} MB)")
        for it in selected[:10]:
            print(f"  - {it.role} {it.split} {it.item_id} -> {it.local_path}")
        if len(selected) > 10:
            print(f"  ... ({len(selected) - 10} more)")
        res.skipped = len(selected)
        return res

    log = logger or JsonlLogger(cfg.logs_dir / f"{step}.jsonl", cfg.secret_values())
    client = make_client(cfg, log)
    ver = extractor_version(cfg.repo_root)
    workers = max(1, int(opts.workers or default_workers))

    def _safe_call(it: Item) -> dict:
        try:
            return worker_fn(it, client, ver)
        except Exception as e:
            return base_manifest_row(
                cfg,
                it,
                ver,
                status="failed",
                sha256="",
                nbytes=0,
                content_type=guess_content_type(Path(it.local_path)),
                error=f"{type(e).__name__}: {e}",
            )

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_safe_call, it): it for it in selected}
        bar = tqdm(total=len(futs), desc=step, unit="file")
        since_save = 0
        for fut in as_completed(futs):
            it = futs[fut]
            row = fut.result()
            manifest.upsert(row)
            status = row["status"]
            res.record(it.role, status, int(row.get("bytes") or 0))
            if status == "failed":
                err = str(row.get("error") or "unknown")
                res.failures.append({"item_id": it.item_id, "error": err})
                retry_q.add(it.item_id, it.url, err)
                log.error(step, "item_failed", url=it.url, path=it.local_path, error=err)
            since_save += 1
            if since_save >= 50:
                manifest.save()
                since_save = 0
            bar.update(1)
        bar.close()

    manifest.save()
    return res


def base_manifest_row(
    cfg: Config,
    it: Item,
    ver: str,
    *,
    status: str,
    sha256: str,
    nbytes: int,
    content_type: str,
    error: str | None = None,
    duration_s: float | None = None,
    sample_rate: int | None = None,
    width: int | None = None,
    height: int | None = None,
    extra: dict | None = None,
) -> dict:
    merged_extra = dict(it.extra)
    if extra:
        merged_extra.update(extra)
    return {
        "source": it.source,
        "item_id": it.item_id,
        "role": it.role,
        "split": it.split,
        "species_raw": it.species_raw or None,
        "species_key": it.species_key or None,
        "scientific_name": it.scientific_name or None,
        "gbif_key": it.gbif_key,
        "url": it.url,
        "local_path": cfg.relative_to_data(Path(it.local_path)) if Path(it.local_path).is_absolute() else it.local_path,
        "bytes": int(nbytes),
        "sha256": sha256,
        "content_type": content_type,
        "licence": it.licence or "unknown",
        "attribution": it.attribution or it.source,
        "recorded_at": it.recorded_at,
        "lat": it.lat,
        "lon": it.lon,
        "elevation_m": it.elevation_m,
        "location_id": it.location_id,
        "group_id": it.group_id,
        "duration_s": duration_s,
        "sample_rate": sample_rate,
        "width": width,
        "height": height,
        "retrieved_at": utc_now_iso(),
        "status": status,
        "error": error,
        "extractor_version": ver,
        "extra": merged_extra,
    }


def fetch_image_item(cfg: Config, it: Item, client: PoliteClient, ver: str, *, force: bool = False) -> dict:
    dest = cfg.resolve_path(it.local_path)
    if not force and dest.exists() and dest.stat().st_size > 0:
        info = verify_image(dest)
        if info.ok:
            return base_manifest_row(
                cfg,
                it,
                ver,
                status="skipped",
                sha256=sha256_file(dest),
                nbytes=dest.stat().st_size,
                content_type=guess_content_type(dest),
                width=info.width,
                height=info.height,
            )
    dl = client.download_file(it.url, dest, state_dir=cfg.state_dir, step=it.source, force=force)
    if not dl.ok:
        return base_manifest_row(
            cfg,
            it,
            ver,
            status="failed",
            sha256="",
            nbytes=0,
            content_type=guess_content_type(dest),
            error=dl.error,
        )
    check_grey = bool(it.extra.get("is_night_empty"))
    info = verify_image(dest, check_greyscale=check_grey)
    if not info.ok:
        dest.unlink(missing_ok=True)
        return base_manifest_row(
            cfg,
            it,
            ver,
            status="failed",
            sha256="",
            nbytes=0,
            content_type=guess_content_type(dest),
            error=f"bad image: {info.error}",
        )
    extra = {}
    if check_grey:
        extra["is_greyscale"] = info.is_greyscale
        extra["mean_channel_diff"] = round(info.mean_channel_diff, 3)
    return base_manifest_row(
        cfg,
        it,
        ver,
        status="ok",
        sha256=dl.sha256,
        nbytes=dl.bytes_written,
        content_type=dl.content_type or guess_content_type(dest),
        width=info.width,
        height=info.height,
        extra=extra,
    )


def fetch_audio_item(
    cfg: Config,
    it: Item,
    client: PoliteClient,
    ver: str,
    *,
    force: bool = False,
    max_seconds: int = 60,
    convert_flac: bool = True,
) -> dict:
    dest = cfg.resolve_path(it.local_path)
    if not force and dest.exists() and dest.stat().st_size > 0:
        info = verify_audio(dest)
        if info.ok and (not convert_flac or info.duration_s <= max_seconds + 0.5):
            return base_manifest_row(
                cfg,
                it,
                ver,
                status="skipped",
                sha256=sha256_file(dest),
                nbytes=dest.stat().st_size,
                content_type=guess_content_type(dest),
                duration_s=info.duration_s,
                sample_rate=info.sample_rate,
            )

    if convert_flac:
        raw_ext = Path(it.url.split("?", 1)[0]).suffix or ".bin"
        if raw_ext.lower() not in (".wav", ".mp3", ".m4a", ".ogg", ".flac", ".aac", ".opus"):
            raw_ext = ".audio"
        raw_tmp = cfg.state_dir / "raw_audio" / f"{it.source}_{it.item_id}{raw_ext}"
        dl = client.download_file(it.url, raw_tmp, state_dir=cfg.state_dir, step=it.source, force=force)
        if not dl.ok:
            return base_manifest_row(
                cfg,
                it,
                ver,
                status="failed",
                sha256="",
                nbytes=0,
                content_type="audio/flac",
                error=dl.error,
            )
        ok, trimmed, err = trim_to_flac(raw_tmp, dest, max_seconds=max_seconds)
        raw_tmp.unlink(missing_ok=True)
        if not ok:
            return base_manifest_row(
                cfg,
                it,
                ver,
                status="failed",
                sha256="",
                nbytes=0,
                content_type="audio/flac",
                error=f"decode/trim failed: {err}",
            )
        info = verify_audio(dest)
        return base_manifest_row(
            cfg,
            it,
            ver,
            status="ok",
            sha256=sha256_file(dest),
            nbytes=dest.stat().st_size,
            content_type="audio/flac",
            duration_s=info.duration_s,
            sample_rate=info.sample_rate,
            extra={"trimmed": trimmed},
        )
    else:
        dl = client.download_file(it.url, dest, state_dir=cfg.state_dir, step=it.source, force=force)
        if not dl.ok:
            return base_manifest_row(
                cfg,
                it,
                ver,
                status="failed",
                sha256="",
                nbytes=0,
                content_type=guess_content_type(dest),
                error=dl.error,
            )
        info = verify_audio(dest)
        if not info.ok:
            dest.unlink(missing_ok=True)
            return base_manifest_row(
                cfg,
                it,
                ver,
                status="failed",
                sha256="",
                nbytes=0,
                content_type=guess_content_type(dest),
                error=f"bad audio: {info.error}",
            )
        return base_manifest_row(
            cfg,
            it,
            ver,
            status="ok",
            sha256=dl.sha256,
            nbytes=dl.bytes_written,
            content_type=dl.content_type or guess_content_type(dest),
            duration_s=info.duration_s,
            sample_rate=info.sample_rate,
        )
