"""D12 — LILA extra camera traps (SWG + California/Ohio/Indiana Small Animals)."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd

from ooty_data.build.splits import select_coco_frames
from ooty_data.core.config import Config, sanitize_ntfs_component, sanitize_slug
from ooty_data.core.log import JsonlLogger
from ooty_data.core.manifest import Manifest
from ooty_data.sources._common import fetch_image_item, make_client, run_item_pool
from ooty_data.sources.base import Item, RunOptions, RunResult

DATASET_SLUGS: dict[str, str] = {
    "swg camera traps": "swg",
    "california small animals": "small_animals_ca",
    "ohio small animals": "small_animals_oh",
    "indiana small animals": "small_animals_in",
}


def _find_dataset_rows(cfg: Config, wanted: list[str]) -> list[dict[str, str]]:
    idx_path = cfg.bronze_dir / "lila_camera_trap_datasets.csv"
    if not idx_path.exists():
        return []
    df = pd.read_csv(idx_path, dtype=str).fillna("")
    name_col = next((c for c in ("name", "dataset_name", "short_name") if c in df.columns), df.columns[0])
    out: list[dict[str, str]] = []
    want_l = [w.strip().lower() for w in wanted]
    for _, r in df.iterrows():
        nm = str(r.get(name_col, "")).strip().lower()
        if any(w in nm or nm in w for w in want_l):
            out.append(r.to_dict())
    return out


def fetch_metadata(cfg: Config, datasets: list[str] | None = None) -> list[Path]:
    log = JsonlLogger(cfg.logs_dir / "metadata.jsonl", cfg.secret_values())
    client = make_client(cfg, log)
    out: list[Path] = []

    direct_sources = cfg.sources.get("lila_extra", {}).get("sources", {})
    if isinstance(direct_sources, dict) and direct_sources:
        for slug, spec in direct_sources.items():
            meta_url = str(spec.get("meta_url") or "").strip()
            base_url = str(spec.get("image_base_url") or "").strip()
            if not meta_url:
                continue
            dest_dir = cfg.bronze_dir / ("swg" if slug == "swg" else f"small_animals/{slug.replace('small_animals_', '')}") / "meta"
            dest_dir.mkdir(parents=True, exist_ok=True)
            fname = sanitize_ntfs_component(Path(meta_url.split("?", 1)[0]).name or f"{slug}.json.zip")
            dest = dest_dir / fname
            res = client.download_file(meta_url, dest, state_dir=cfg.state_dir, step="metadata", timeout=300)
            if res.ok:
                out.append(dest)
                entry = {"name": slug, "metadata_url_gcp": meta_url, "image_base_url_gcp": base_url}
                (dest_dir / "index_entry.json").write_text(json.dumps(entry, indent=2) + "\n", encoding="utf-8")
            else:
                log.warn("metadata", "lila_meta_failed", dataset=slug, url=meta_url, error=res.error)
        return out

    want = datasets or cfg.sources.get("lila_extra", {}).get("datasets", [])
    rows = _find_dataset_rows(cfg, want)
    for r in rows:
        name = str(r.get("name") or r.get("dataset_name") or "").strip()
        slug = DATASET_SLUGS.get(name.lower(), sanitize_slug(name))
        meta_url = str(r.get("metadata_url_gcp") or r.get("metadata_url_aws") or r.get("metadata_url_azure") or "").strip()
        if not meta_url:
            continue
        dest_dir = cfg.bronze_dir / ("swg" if slug == "swg" else f"small_animals/{slug.replace('small_animals_', '')}") / "meta"
        dest_dir.mkdir(parents=True, exist_ok=True)
        fname = sanitize_ntfs_component(Path(meta_url.split("?", 1)[0]).name or f"{slug}.json.zip")
        dest = dest_dir / fname
        res = client.download_file(meta_url, dest, state_dir=cfg.state_dir, step="metadata", timeout=300)
        if res.ok:
            out.append(dest)
            # Save index entry alongside
            (dest_dir / "index_entry.json").write_text(json.dumps(r, indent=2) + "\n", encoding="utf-8")
        else:
            log.warn("metadata", "lila_meta_failed", dataset=name, url=meta_url, error=res.error)
    return out


def _plan_dataset(cfg: Config, slug: str, meta_dir: Path) -> list[Item]:
    idx_file = meta_dir / "index_entry.json"
    if not idx_file.exists():
        return []
    entry = json.loads(idx_file.read_text(encoding="utf-8"))
    base_url = str(entry.get("image_base_url_gcp") or entry.get("image_base_url_aws") or entry.get("image_base_url_azure") or "").rstrip("/") + "/"
    if not base_url.startswith("http"):
        return []

    zips = sorted(meta_dir.glob("*.zip"))
    jsons = sorted(meta_dir.glob("*.json"))
    jsons = [j for j in jsons if j.name != "index_entry.json"]
    data: dict[str, Any] | None = None
    if jsons:
        with jsons[0].open("r", encoding="utf-8") as f:
            data = json.load(f)
    elif zips:
        with zipfile.ZipFile(zips[0], "r") as zf:
            names = [n for n in zf.namelist() if n.endswith(".json")]
            if names:
                with zf.open(names[0]) as f:
                    data = json.loads(f.read().decode("utf-8"))
    if not isinstance(data, dict):
        return []

    images = data.get("images", [])
    annotations = data.get("annotations", [])
    categories = {int(c["id"]): str(c.get("name", "")) for c in data.get("categories", [])}

    species_map: dict[str, dict[str, Any]] = {}
    if slug == "swg":
        # Filter to public/ images only
        images = [img for img in images if not str(img.get("file_name") or "").startswith("private/")]
        for cid, cname in categories.items():
            cl = cname.lower().strip()
            if cl in ("bengal_monitor", "bengal monitor", "varanus bengalensis"):
                species_map[cl] = {"key": "bengal_monitor", "scientific": "Varanus bengalensis", "role": "known", "cap": 150, "kind": ""}
            elif cl in ("malayan_porcupine", "malayan porcupine", "hystrix brachyura"):
                species_map[cl] = {"key": "malayan_porcupine", "scientific": "Hystrix brachyura", "role": "val_unknown", "cap": 100, "kind": ""}
            elif cl in ("chinese_serow", "chinese serow", "capricornis sumatraensis"):
                species_map[cl] = {"key": "mainland_serow", "scientific": "Capricornis sumatraensis", "role": "val_unknown", "cap": 100, "kind": ""}
    else:
        # Small Animals: Thamnophis + Sceloporus val_unknowns, plus genus-disjoint herp_trap_test
        unk_tokens = ("thamnophis", "gartersnake", "garter snake", "ribbonsnake", "sceloporus", "fence lizard", "spiny lizard", "sagebrush lizard")
        herp_tokens = ("snake", "lizard", "skink", "frog", "toad", "turtle", "gecko", "anole", "whiptail", "racer")
        skip_generic = {"frogs", "lizards and snakes", "turtle order", "lizards", "snakes", "toads", "salamanders"}
        for cid, cname in categories.items():
            cl = cname.lower().strip()
            if cl in skip_generic:
                continue
            if "thamnophis" in cl or "gartersnake" in cl or "garter snake" in cl:
                species_map[cl] = {"key": "gartersnake", "scientific": "Thamnophis", "role": "val_unknown", "cap": 40, "kind": ""}
            elif "sceloporus" in cl or "fence lizard" in cl or "spiny lizard" in cl or "sagebrush lizard" in cl:
                species_map[cl] = {"key": "fence_lizard", "scientific": "Sceloporus", "role": "val_unknown", "cap": 100, "kind": ""}
            elif any(h in cl for h in herp_tokens) and not any(u in cl for u in unk_tokens) and "unidentified" not in cl:
                species_map[cl] = {"key": sanitize_slug(cl), "scientific": cl, "role": "herp_trap_test", "cap": 15, "kind": "trap_test"}

    if not species_map:
        return []
    planned = select_coco_frames(
        images,
        annotations,
        categories,
        species_map,
        max_per_seq=int(cfg.sources.get("lila_extra", {}).get("max_frames_per_sequence", 2)),
        seed=cfg.seed,
        source_name=slug,
        empty_day_cap=0,
        empty_night_cap=0,
    )
    rel_root = "bronze/swg/images/" if slug == "swg" else f"bronze/small_animals/{slug.replace('small_animals_', '')}/images/"
    lic = "CDLA-Permissive-1.0" if slug == "swg" else "per-dataset (verify LILA)"
    items: list[Item] = []
    for p in planned:
        fname = str(p["file_name"]).lstrip("/")
        safe = "/".join(sanitize_ntfs_component(part) for part in fname.split("/"))
        items.append(
            Item(
                source="swg" if slug == "swg" else "small_animals",
                item_id=f"{slug}_{p['item_id']}",
                url=base_url + fname,
                local_path=rel_root + safe,
                role=p["role"],
                split=p["split"],
                species_raw=p["species_raw"],
                species_key=p["species_key"],
                scientific_name=p["scientific_name"],
                licence=lic,
                attribution=f"LILA BC ({slug})",
                recorded_at=p["recorded_at"] or None,
                location_id=p["location_id"] or None,
                group_id=p["group_id"] or None,
                extra={"seq_id": p["seq_id"], "domain": "trap"},
            )
        )
    return items


def plan(cfg: Config, manifest: Manifest, *, datasets: str = "swg,small_animals") -> list[Item]:
    want = {x.strip() for x in datasets.split(",") if x.strip()}
    items: list[Item] = []
    if "swg" in want:
        items.extend(_plan_dataset(cfg, "swg", cfg.bronze_dir / "swg" / "meta"))
    if "small_animals" in want:
        for sub in ("ca", "oh", "in"):
            items.extend(_plan_dataset(cfg, f"small_animals_{sub}", cfg.bronze_dir / "small_animals" / sub / "meta"))
    return items


def fetch(cfg: Config, items: list[Item], opts: RunOptions) -> RunResult:
    manifest = Manifest(cfg.manifests_dir / "lila_extra.parquet")
    workers = int(opts.workers or cfg.sources.get("lila_extra", {}).get("workers", 16))

    def _work(it: Item, client, ver: str) -> dict:
        return fetch_image_item(cfg, it, client, ver, force=opts.force)

    return run_item_pool(cfg, "lila_extra", manifest, items, opts, _work, default_workers=workers)
