"""D10 — AnimalCLAP audio metadata and clip extractor."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ooty_data.core.config import Config, sanitize_ntfs_component
from ooty_data.core.log import JsonlLogger
from ooty_data.core.manifest import Manifest, read_plan
from ooty_data.sources._common import fetch_audio_item, make_client, normalize_licence, run_item_pool
from ooty_data.sources.base import Item, RunOptions, RunResult


def fetch_metadata(cfg: Config) -> list[Path]:
    log = JsonlLogger(cfg.logs_dir / "metadata.jsonl", cfg.secret_values())
    client = make_client(cfg, log)
    ac_cfg = cfg.sources.get("animalclap", {})
    repo = ac_cfg.get("repo", "risashinoda/animalclap-dataset")
    files = [ac_cfg.get("metadata_file", "all_metadata.csv"), ac_cfg.get("traits_file", "species_traits.csv")]
    out_paths: list[Path] = []
    for fname in files:
        url = f"https://huggingface.co/datasets/{repo}/resolve/main/{fname}"
        dest = cfg.bronze_dir / "animalclap" / "meta" / fname
        res = client.download_file(url, dest, state_dir=cfg.state_dir, step="metadata", timeout=300)
        if not res.ok:
            raise RuntimeError(f"AnimalCLAP metadata {fname} failed: {res.error}")
        out_paths.append(dest)
    return out_paths


def plan(cfg: Config, manifest: Manifest) -> list[Item]:
    plan_df = read_plan(cfg.manifests_dir / "plan_audio.parquet")
    if plan_df.empty:
        return []
    sub = plan_df[plan_df["source"] == "animalclap"]
    items: list[Item] = []
    for _, r in sub.iterrows():
        sk = sanitize_ntfs_component(str(r["species_key"]))
        iid = sanitize_ntfs_component(str(r["item_id"]))
        lic = normalize_licence(str(r.get("licence") or "")) or "CC-BY-NC"
        src_page = str(r.get("source_page_url") or "")
        gid = str(r.get("group_id") or r["item_id"])
        items.append(
            Item(
                source="animalclap",
                item_id=str(r["item_id"]),
                url=str(r["url"]),
                local_path=f"bronze/animalclap/audio/{sk}/{iid}.flac",
                role=str(r["role"]),
                split=str(r["split"]),
                species_raw=str(r.get("species_raw") or ""),
                species_key=str(r["species_key"]),
                scientific_name=str(r.get("scientific_name") or ""),
                gbif_key=int(r["gbif_key"]) if pd.notna(r.get("gbif_key")) else None,
                licence=lic,
                attribution=f"{gid} ({src_page})" if src_page else gid,
                recorded_at=str(r.get("recorded_at") or "") or None,
                group_id=gid,
                extra={"obs_id": str(r.get("obs_id") or ""), "unknown_kind": str(r.get("unknown_kind") or "")},
            )
        )
    return items


def fetch(cfg: Config, items: list[Item], opts: RunOptions) -> RunResult:
    manifest = Manifest(cfg.manifests_dir / "animalclap.parquet")
    ac_cfg = cfg.sources.get("animalclap", {})
    max_s = int(opts.max_seconds or ac_cfg.get("max_seconds", 60))
    workers = int(opts.workers or ac_cfg.get("workers", 4))

    def _work(it: Item, client, ver: str) -> dict:
        return fetch_audio_item(cfg, it, client, ver, force=opts.force, max_seconds=max_s, convert_flac=True)

    return run_item_pool(cfg, "animalclap", manifest, items, opts, _work, default_workers=workers)
