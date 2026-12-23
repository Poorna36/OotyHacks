"""D9 — SmartWilds synchronised camera + audio validation set."""

from __future__ import annotations

import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from ooty_data.core.config import Config
from ooty_data.core.log import JsonlLogger
from ooty_data.core.manifest import Manifest
from ooty_data.core.runrecord import extractor_version
from ooty_data.core.verify import guess_content_type, sha256_file
from ooty_data.sources._common import base_manifest_row
from ooty_data.sources.base import Item, RunOptions, RunResult

_AUDIO_TS = re.compile(r"([A-Za-z0-9]+)_(\d{8})_(\d{6})")
_CAM_TS = re.compile(r"([A-Za-z0-9]+)_(\d{6})(\d{6})")


def parse_smartwilds_ts(path: str) -> tuple[str, str, str]:
    """Parse (sensor_id, iso_timestamp, hour_key) from SmartWilds filename."""
    name = Path(path).name
    m = _AUDIO_TS.search(name)
    if m:
        sid, ymd, hms = m.groups()
        try:
            dt = datetime.strptime(f"{ymd}{hms}", "%Y%m%d%H%M%S")
            return sid, dt.isoformat(), dt.strftime("%Y-%m-%dT%H")
        except ValueError:
            pass
    m2 = _CAM_TS.search(name)
    if m2:
        sid, ymd, hms = m2.groups()
        try:
            dt = datetime.strptime(f"20{ymd}{hms}", "%Y%m%d%H%M%S")
            return sid, dt.isoformat(), dt.strftime("%Y-%m-%dT%H")
        except ValueError:
            pass
    return "", "", ""


def fetch_metadata(cfg: Config) -> Path:
    from huggingface_hub import HfApi

    api = HfApi(token=cfg.env("HF_TOKEN") or None)
    sw_cfg = cfg.sources.get("smartwilds", {})
    audio_repo = sw_cfg.get("audio_repo", "imageomics/thewilds_bioacousticmonitors")
    cam_repo = sw_cfg.get("camera_repo", "imageomics/thewilds_cameratraps")
    rows: list[dict[str, Any]] = []
    for kind, repo in (("audio", audio_repo), ("camera", cam_repo)):
        for entry in api.list_repo_tree(repo, repo_type="dataset", recursive=True):
            path = getattr(entry, "path", "")
            size = getattr(entry, "size", None)
            if size is None:
                continue
            low = path.lower()
            if kind == "camera" and not low.endswith((".jpg", ".jpeg", ".png")):
                continue
            if kind == "audio" and not low.endswith((".wav", ".flac", ".ogg", ".mp3")):
                continue
            sid, iso_ts, hour_key = parse_smartwilds_ts(path)
            rows.append(
                {
                    "modality": kind,
                    "repo": repo,
                    "path": path,
                    "size": int(size),
                    "sensor_id": sid,
                    "recorded_at": iso_ts,
                    "hour_key": hour_key,
                }
            )
    out = cfg.bronze_dir / "smartwilds" / "meta" / "index.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(out, index=False)
    return out


def choose_best_window(index_df: pd.DataFrame, *, window_hours: int = 24) -> tuple[pd.DataFrame, pd.DataFrame]:
    if index_df.empty:
        return index_df, index_df
    aud = index_df[(index_df["modality"] == "audio") & (index_df["hour_key"] != "")]
    cam = index_df[(index_df["modality"] == "camera") & (index_df["hour_key"] != "")]
    aud_hours = sorted(aud["hour_key"].unique())
    cam_by_hour: dict[str, int] = defaultdict(int)
    for hk, cnt in cam.groupby("hour_key").size().items():
        cam_by_hour[str(hk)] = int(cnt)
    if not aud_hours:
        return index_df.iloc[0:0], index_df.iloc[0:0]
    best_score = -1
    best_set: set[str] = set()
    for start_h in aud_hours:
        try:
            t0 = datetime.strptime(start_h, "%Y-%m-%dT%H")
        except ValueError:
            continue
        window = {h for h in aud_hours if 0 <= (datetime.strptime(h, "%Y-%m-%dT%H") - t0).total_seconds() < window_hours * 3600}
        score = sum(cam_by_hour.get(h, 0) for h in window)
        if score > best_score:
            best_score = score
            best_set = window
    return aud[aud["hour_key"].isin(best_set)].copy(), cam[cam["hour_key"].isin(best_set)].copy()


def plan(cfg: Config, manifest: Manifest) -> list[Item]:
    idx_path = cfg.bronze_dir / "smartwilds" / "meta" / "index.parquet"
    if not idx_path.exists():
        return []
    df = pd.read_parquet(idx_path)
    win_h = int(cfg.sources.get("smartwilds", {}).get("window_hours", 24))
    aud_sel, cam_sel = choose_best_window(df, window_hours=win_h)
    items: list[Item] = []
    for sub, kind in ((aud_sel, "audio"), (cam_sel, "camera")):
        for _, r in sub.iterrows():
            rel = str(r["path"])
            items.append(
                Item(
                    source="smartwilds",
                    item_id=rel,
                    url=f"{r['repo']}::{rel}",
                    local_path=f"bronze/smartwilds/{kind}/{rel}",
                    role="validation",
                    split="val",
                    licence="CC0-1.0",
                    attribution="SmartWilds, The Wilds / Imageomics (arXiv 2509.18894)",
                    recorded_at=str(r.get("recorded_at") or "") or None,
                    location_id=str(r.get("sensor_id") or "") or None,
                    group_id=str(r.get("sensor_id") or "") or None,
                    expected_bytes=int(r.get("size") or 0),
                    extra={"repo": str(r["repo"]), "repo_path": rel, "modality": kind},
                )
            )
    return items


def fetch(cfg: Config, items: list[Item], opts: RunOptions) -> RunResult:
    from huggingface_hub import hf_hub_download

    res = RunResult()
    selected = items[: opts.limit] if opts.limit is not None else items
    if opts.dry_run:
        mb = sum(int(i.expected_bytes or 0) for i in selected) / (1024 * 1024)
        print(f"[dry-run] smartwilds: {len(selected)} files (~{mb:.1f} MB)")
        res.skipped = len(selected)
        return res

    token = cfg.env("HF_TOKEN") or None
    manifest = Manifest(cfg.manifests_dir / "smartwilds.parquet")
    log = JsonlLogger(cfg.logs_dir / "smartwilds.jsonl", cfg.secret_values())
    ver = extractor_version(cfg.repo_root)

    for it in selected:
        dest = cfg.resolve_path(it.local_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not opts.force and dest.exists() and dest.stat().st_size > 0:
            manifest.upsert(
                base_manifest_row(
                    cfg,
                    it,
                    ver,
                    status="skipped",
                    sha256=sha256_file(dest),
                    nbytes=dest.stat().st_size,
                    content_type=guess_content_type(dest),
                )
            )
            res.record(it.role, "skipped")
            continue
        try:
            repo = str(it.extra["repo"])
            rpath = str(it.extra["repo_path"])
            kind = str(it.extra["modality"])
            local_dir = cfg.bronze_dir / "smartwilds" / kind
            out_file = hf_hub_download(repo_id=repo, repo_type="dataset", filename=rpath, local_dir=str(local_dir), token=token)
            p = Path(out_file)
            manifest.upsert(
                base_manifest_row(
                    cfg,
                    it,
                    ver,
                    status="ok",
                    sha256=sha256_file(p),
                    nbytes=p.stat().st_size,
                    content_type=guess_content_type(p),
                )
            )
            res.record(it.role, "ok", p.stat().st_size)
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
            manifest.upsert(base_manifest_row(cfg, it, ver, status="failed", sha256="", nbytes=0, content_type="application/octet-stream", error=err))
            res.record(it.role, "failed")
            log.error("smartwilds", "item_failed", path=it.local_path, error=err)
    manifest.save()
    return res
