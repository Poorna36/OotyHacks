"""D4 — WCS Camera Traps metadata and frame extractor."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from ooty_data.core.config import Config, sanitize_ntfs_component
from ooty_data.core.log import JsonlLogger
from ooty_data.core.manifest import Manifest, read_plan
from ooty_data.sources._common import fetch_image_item, make_client, run_item_pool
from ooty_data.sources.base import Item, RunOptions, RunResult


def fetch_metadata(cfg: Config) -> list[Path]:
    log = JsonlLogger(cfg.logs_dir / "metadata.jsonl", cfg.secret_values())
    client = make_client(cfg, log)
    wcs_cfg = cfg.sources.get("wcs", {})
    out: list[Path] = []
    targets = [
        (wcs_cfg.get("specieslist_url", "https://storage.googleapis.com/public-datasets-lila/wcs/wcs_specieslist.csv"), cfg.bronze_dir / "wcs" / "meta" / "wcs_specieslist.csv"),
        (wcs_cfg.get("metadata_url", "https://storage.googleapis.com/public-datasets-lila/wcs/wcs_camera_traps.json.zip"), cfg.bronze_dir / "wcs" / "meta" / "wcs_camera_traps.json.zip"),
        (wcs_cfg.get("lila_taxonomy_url", "https://lila.science/public/lila-taxonomy-mapping_release.csv"), cfg.bronze_dir / "lila_taxonomy.csv"),
        (wcs_cfg.get("lila_index_url", "https://lila.science/public/lila_camera_trap_datasets.csv"), cfg.bronze_dir / "lila_camera_trap_datasets.csv"),
    ]
    for url, dest in targets:
        res = client.download_file(url, dest, state_dir=cfg.state_dir, step="metadata", timeout=300)
        if not res.ok:
            log.warn("metadata", "download_failed", url=url, error=res.error)
        else:
            out.append(dest)
    return out


def plan(cfg: Config, manifest: Manifest) -> list[Item]:
    plan_df = read_plan(cfg.manifests_dir / "plan_images.parquet")
    if plan_df.empty:
        return []
    sub = plan_df[plan_df["source"] == "wcs"]
    base_url = cfg.sources.get("wcs", {}).get(
        "image_base_url",
        "https://storage.googleapis.com/public-datasets-lila/wcs-unzipped/",
    ).rstrip("/") + "/"
    items: list[Item] = []
    for _, r in sub.iterrows():
        fname = str(r["file_name"]).lstrip("/")
        safe_parts = [sanitize_ntfs_component(p) for p in fname.split("/")]
        local_rel = "bronze/wcs/images/" + "/".join(safe_parts)
        bbox_str = str(r.get("bbox_json") or "")
        extra = {
            "seq_id": str(r.get("seq_id") or ""),
            "frame_num": None if pd.isna(r.get("frame_num")) else r.get("frame_num"),
            "bbox": json.loads(bbox_str) if bbox_str else None,
            "is_night_empty": bool(r.get("is_night_empty", False)),
            "domain": "trap",
        }
        items.append(
            Item(
                source="wcs",
                item_id=str(r["item_id"]),
                url=base_url + fname,
                local_path=local_rel,
                role=str(r["role"]),
                split=str(r["split"]),
                species_raw=str(r.get("species_raw") or ""),
                species_key=str(r["species_key"]),
                scientific_name=str(r.get("scientific_name") or ""),
                licence="CDLA-Permissive-1.0",
                attribution="Wildlife Conservation Society; LILA BC",
                recorded_at=str(r.get("recorded_at") or "") or None,
                location_id=str(r.get("location_id") or "") or None,
                group_id=str(r.get("group_id") or "") or None,
                extra=extra,
            )
        )
    return items


def fetch(cfg: Config, items: list[Item], opts: RunOptions) -> RunResult:
    manifest = Manifest(cfg.manifests_dir / "wcs.parquet")
    workers = int(opts.workers or cfg.sources.get("wcs", {}).get("workers", 16))

    def _work(it: Item, client, ver: str) -> dict:
        return fetch_image_item(cfg, it, client, ver, force=opts.force)

    return run_item_pool(cfg, "wcs", manifest, items, opts, _work, default_workers=workers)
