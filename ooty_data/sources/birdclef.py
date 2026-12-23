"""D1 — BirdCLEF 2024 auxiliary birds and Western Ghats soundscapes (Kaggle)."""

from __future__ import annotations

import os
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from tqdm import tqdm

from ooty_data.core.config import Config, sanitize_ntfs_component
from ooty_data.core.log import JsonlLogger, RetryQueue
from ooty_data.core.manifest import Manifest, read_plan
from ooty_data.core.runrecord import extractor_version
from ooty_data.core.verify import sha256_file, verify_audio
from ooty_data.sources._common import base_manifest_row, normalize_licence
from ooty_data.sources.base import Item, RunOptions, RunResult


def _kaggle_api(cfg: Config):
    # Ensure env auth is exposed to kaggle package without printing
    if cfg.has_env("KAGGLE_USERNAME") and cfg.has_env("KAGGLE_KEY"):
        os.environ.setdefault("KAGGLE_USERNAME", cfg.env("KAGGLE_USERNAME"))
        os.environ.setdefault("KAGGLE_KEY", cfg.env("KAGGLE_KEY"))
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    return api


def _unzip_if_needed(dest_dir: Path, expected_name: str) -> Path | None:
    target = dest_dir / expected_name
    if target.exists():
        return target
    zcand = dest_dir / f"{expected_name}.zip"
    if zcand.exists():
        with zipfile.ZipFile(zcand, "r") as zf:
            zf.extractall(dest_dir)
        zcand.unlink(missing_ok=True)
    return target if target.exists() else None


def fetch_metadata(cfg: Config) -> list[Path]:
    api = _kaggle_api(cfg)
    comp = cfg.sources.get("birdclef", {}).get("competition", "birdclef-2024")
    meta_dir = cfg.bronze_dir / "birdclef" / "meta"
    meta_dir.mkdir(parents=True, exist_ok=True)
    out: list[Path] = []
    for fname in ("train_metadata.csv", "eBird_Taxonomy_v2021.csv"):
        api.competition_download_file(comp, fname, path=str(meta_dir), quiet=True)
        p = _unzip_if_needed(meta_dir, fname)
        if p:
            out.append(p)

    # List unlabeled_soundscapes/ using pagination (BirdCLEF has ~24.5k train_audio files before unlabeled_soundscapes/)
    sc_names: list[str] = []
    page_token = None
    for page_idx in range(500):
        resp = api.competition_list_files(comp, page_token=page_token, page_size=200)
        files = getattr(resp, "files", None) or []
        for f in files:
            name = getattr(f, "name", "")
            if name.startswith("unlabeled_soundscapes/") and name.endswith(".ogg"):
                sc_names.append(name)
        page_token = getattr(resp, "nextPageToken", None) or getattr(resp, "next_page_token", None)
        if not page_token or not files:
            break
    if sc_names:
        sc_list = meta_dir / "soundscapes_list.txt"
        sc_list.write_text("\n".join(sorted(set(sc_names))) + "\n", encoding="utf-8")
        out.append(sc_list)
    return out


def plan(cfg: Config, manifest: Manifest, *, what: str = "aux,soundscapes") -> list[Item]:
    want = {x.strip() for x in what.split(",") if x.strip()}
    items: list[Item] = []

    if "aux" in want:
        pa = read_plan(cfg.manifests_dir / "plan_audio.parquet")
        if not pa.empty:
            sub = pa[pa["source"] == "birdclef"]
            for _, r in sub.iterrows():
                rel = str(r["url"])  # train_audio/<label>/<file>.ogg
                sp_raw = sanitize_ntfs_component(str(r.get("species_raw") or r["species_key"]))
                fname = Path(rel).name
                items.append(
                    Item(
                        source="birdclef",
                        item_id=str(r["item_id"]),
                        url=rel,
                        local_path=f"bronze/birdclef/audio/{sp_raw}/{fname}",
                        role=str(r["role"]),
                        split=str(r["split"]),
                        species_raw=str(r.get("species_raw") or ""),
                        species_key=str(r["species_key"]),
                        scientific_name=str(r.get("scientific_name") or ""),
                        licence=normalize_licence(str(r.get("licence") or "")) or "competition",
                        attribution=f"{r.get('group_id') or 'Xeno-canto'} ({r.get('source_page_url') or 'BirdCLEF 2024'})",
                        group_id=str(r.get("group_id") or "") or None,
                    )
                )

    if "soundscapes" in want:
        ps = read_plan(cfg.manifests_dir / "plan_soundscapes.parquet")
        if not ps.empty:
            for _, r in ps.iterrows():
                rel = str(r["file_name"])
                fname = Path(rel).name
                items.append(
                    Item(
                        source="birdclef",
                        item_id=str(r["item_id"]),
                        url=rel,
                        local_path=f"bronze/birdclef/soundscapes/{fname}",
                        role=str(r["role"]),
                        split=str(r["split"]),
                        species_raw="",
                        species_key="",
                        scientific_name="",
                        licence=str(r.get("licence") or "competition"),
                        attribution=str(r.get("attribution") or "BirdCLEF 2024 soundscapes"),
                    )
                )
    return items


def fetch(cfg: Config, items: list[Item], opts: RunOptions) -> RunResult:
    res = RunResult()
    retry_q = RetryQueue(cfg.state_dir / "birdclef.retry.jsonl")
    selected = list(items)
    if opts.retry_failed:
        failed = retry_q.failed_ids()
        selected = [it for it in selected if it.item_id in failed]
    if opts.limit is not None:
        selected = selected[: opts.limit]

    if opts.dry_run:
        print(f"[dry-run] birdclef: {len(selected)} files -> bronze/birdclef/")
        res.skipped = len(selected)
        return res

    api = _kaggle_api(cfg)
    comp = cfg.sources.get("birdclef", {}).get("competition", "birdclef-2024")
    manifest = Manifest(cfg.manifests_dir / "birdclef.parquet")
    log = JsonlLogger(cfg.logs_dir / "birdclef.jsonl", cfg.secret_values())
    ver = extractor_version(cfg.repo_root)
    workers = max(1, int(opts.workers or cfg.sources.get("birdclef", {}).get("workers", 6)))

    def _one(it: Item) -> dict:
        dest = cfg.resolve_path(it.local_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not opts.force and dest.exists() and dest.stat().st_size > 0:
            info = verify_audio(dest)
            if info.ok:
                return base_manifest_row(
                    cfg,
                    it,
                    ver,
                    status="skipped",
                    sha256=sha256_file(dest),
                    nbytes=dest.stat().st_size,
                    content_type="audio/ogg",
                    duration_s=info.duration_s,
                    sample_rate=info.sample_rate,
                )
        try:
            import time

            dl_root = cfg.state_dir / "birdclef_dl"
            dl_root.mkdir(parents=True, exist_ok=True)
            last_exc: Exception | None = None
            for attempt in range(5):
                try:
                    api.competition_download_file(comp, it.url, path=str(dl_root), quiet=True, force=opts.force)
                    last_exc = None
                    break
                except Exception as exc:
                    last_exc = exc
                    if "429" in str(exc) or "50" in str(exc):
                        time.sleep(2.0 * (2**attempt))
                        continue
                    raise
            if last_exc is not None:
                raise last_exc
            nested = dl_root / it.url
            p = _unzip_if_needed(nested.parent, nested.name)
            if p is None or not p.exists():
                # Fallback if SDK placed file directly under dl_root
                p = _unzip_if_needed(dl_root, dest.name)
            if p is None or not p.exists():
                raise FileNotFoundError(f"Downloaded file missing for {it.url}")
            p.replace(dest)
            info = verify_audio(dest)
            if not info.ok:
                raise RuntimeError(info.error)
            return base_manifest_row(
                cfg,
                it,
                ver,
                status="ok",
                sha256=sha256_file(dest),
                nbytes=dest.stat().st_size,
                content_type="audio/ogg",
                duration_s=info.duration_s,
                sample_rate=info.sample_rate,
            )
        except Exception as e:
            return base_manifest_row(
                cfg,
                it,
                ver,
                status="failed",
                sha256="",
                nbytes=0,
                content_type="audio/ogg",
                error=f"{type(e).__name__}: {e}",
            )

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_one, it): it for it in selected}
        bar = tqdm(total=len(futs), desc="birdclef", unit="file")
        since_save = 0
        for fut in as_completed(futs):
            it = futs[fut]
            row = fut.result()
            manifest.upsert(row)
            status = row["status"]
            res.record(it.role, status, int(row.get("bytes") or 0))
            if status == "failed":
                err = str(row.get("error") or "")
                res.failures.append({"item_id": it.item_id, "error": err})
                retry_q.add(it.item_id, it.url, err)
                log.error("birdclef", "item_failed", url=it.url, error=err)
            since_save += 1
            if since_save >= 50:
                manifest.save()
                since_save = 0
            bar.update(1)
        bar.close()

    manifest.save()
    return res
