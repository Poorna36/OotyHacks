"""D5 — iNaturalist research-grade photos via GBIF."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd

from ooty_data.build.names import gbif_match_cached
from ooty_data.build.splits import assign_groups_to_splits
from ooty_data.core.config import Config, sanitize_ntfs_component
from ooty_data.core.log import JsonlLogger
from ooty_data.core.manifest import Manifest, read_plan
from ooty_data.sources._common import (
    fetch_image_item,
    is_open_image_licence,
    make_client,
    normalize_licence,
    run_item_pool,
)
from ooty_data.sources.base import Item, RunOptions, RunResult


def _photo_url_large(raw_url: str, size: str = "large") -> str:
    if "/original." in raw_url:
        return raw_url.replace("/original.", f"/{size}.")
    if "/medium." in raw_url:
        return raw_url.replace("/medium.", f"/{size}.")
    return raw_url


def plan(cfg: Config, manifest: Manifest) -> list[Item]:
    plan_df = read_plan(cfg.manifests_dir / "plan_images.parquet")
    if plan_df.empty:
        return []
    targets = plan_df[plan_df["source"] == "inat"]
    if targets.empty:
        return []

    log = JsonlLogger(cfg.logs_dir / "inat.jsonl", cfg.secret_values())
    client = make_client(cfg, log)
    inat_cfg = cfg.sources.get("inat", {})
    api = cfg.sources.get("gbif", {}).get("api", "https://api.gbif.org/v1").rstrip("/")
    ds_key = cfg.sources.get("gbif", {}).get("inat_dataset_key", "50c9509d-22c7-4a22-a47d-8c48425ef4a7")
    photo_size = str(inat_cfg.get("photo_size", "large"))
    never_widen = {s.strip().lower() for s in inat_cfg.get("never_widen", []) or []}
    ratio_raw = cfg.splits.get("images", {}).get("location_split", [0.6, 0.2, 0.2])
    split_ratios = (float(ratio_raw[0]), float(ratio_raw[1]), float(ratio_raw[2]))

    items: list[Item] = []
    for _, t in targets.iterrows():
        concrete_url = str(t.get("url") or "").strip()
        if concrete_url.startswith("http"):
            sk = str(t["species_key"]).strip()
            safe_sk = sanitize_ntfs_component(sk)
            iid = str(t["item_id"]).strip()
            ext = Path(concrete_url.split("?", 1)[0]).suffix.lower()
            if ext not in (".jpg", ".jpeg", ".png"):
                ext = ".jpg"
            local_p = str(t.get("file_name") or "").strip() or f"bronze/inat/{safe_sk}/{iid}{ext}"
            gk = t.get("gbif_accepted_key") if "gbif_accepted_key" in t else t.get("gbif_key")
            lat_v = t.get("lat")
            lon_v = t.get("lon")
            items.append(
                Item(
                    source="inat",
                    item_id=iid,
                    url=concrete_url,
                    local_path=local_p,
                    role=str(t["role"]),
                    split=str(t.get("split") or "none"),
                    species_raw=str(t.get("species_raw") or t.get("scientific_name") or sk),
                    species_key=sk,
                    scientific_name=str(t.get("scientific_name") or sk),
                    gbif_key=int(gk) if gk is not None and not pd.isna(gk) else None,
                    licence=str(t.get("licence") or "CC-BY-4.0"),
                    attribution=str(t.get("attribution") or f"iNaturalist ({iid})"),
                    recorded_at=str(t.get("recorded_at") or "") or None,
                    lat=float(lat_v) if lat_v is not None and not pd.isna(lat_v) else None,
                    lon=float(lon_v) if lon_v is not None and not pd.isna(lon_v) else None,
                    group_id=str(t.get("group_id") or "") or None,
                    extra={"domain": "photo"},
                )
            )
            continue

        sci = str(t["scientific_name"]).strip()
        sk = str(t["species_key"]).strip()
        role = str(t["role"])
        cap = int(t.get("cap") or inat_cfg.get("per_species", 120))
        verb_filter = str(t.get("verbatim_filter") or "").strip().lower()
        widen_ok = bool(t.get("widen_country", True)) and (sci.lower() not in never_widen)

        match = gbif_match_cached(cfg, client, sci)
        taxon_key = match.get("acceptedUsageKey") or match.get("usageKey")
        if not taxon_key:
            log.warn("inat", "no_taxon_key", species=sci)
            continue

        def _query(country: str | None, offset: int = 0) -> list[dict[str, Any]]:
            params: dict[str, Any] = {
                "taxonKey": int(taxon_key),
                "datasetKey": ds_key,
                "mediaType": "StillImage",
                "license": ["CC0_1_0", "CC_BY_4_0", "CC_BY_NC_4_0"],
                "limit": 300,
                "offset": offset,
            }
            if country:
                params["country"] = country
            code, data = client.get_json(f"{api}/occurrence/search", step="inat_plan", params=params)
            if code != 200 or not isinstance(data, dict):
                return []
            return list(data.get("results", []))

        results = _query("IN", 0)
        if len(results) < cap and widen_ok:
            results.extend(_query(None, 0))

        # Deduplicate by gbifID, apply verbatim_filter (e.g. Bos gaurus), cap 10 per photographer
        seen_ids: set[str] = set()
        by_photographer: dict[str, int] = defaultdict(int)
        chosen: list[dict[str, Any]] = []
        for occ in results:
            gid = str(occ.get("gbifID") or "")
            if not gid or gid in seen_ids:
                continue
            verb = str(occ.get("verbatimScientificName") or occ.get("scientificName") or "")
            if verb_filter and not verb.lower().startswith(verb_filter):
                continue
            media = occ.get("media", []) or []
            imgs = [m for m in media if str(m.get("type", "")).lower() == "stillimage" and m.get("identifier")]
            if not imgs:
                continue
            m = imgs[0]
            # Use the PHOTO's own licence; drop unlicensed / all rights reserved
            lic = normalize_licence(m.get("license") or "")
            if not is_open_image_licence(lic):
                continue
            photographer = str(occ.get("recordedBy") or m.get("creator") or m.get("rightsHolder") or gid).strip()
            if by_photographer[photographer] >= 10:
                continue
            seen_ids.add(gid)
            by_photographer[photographer] += 1
            chosen.append(
                {
                    "gbif_id": gid,
                    "url": _photo_url_large(str(m["identifier"]), photo_size),
                    "licence": lic,
                    "attribution": str(m.get("rightsHolder") or m.get("creator") or photographer) + f" (GBIF {gid})",
                    "recorded_at": str(occ.get("eventDate") or "") or None,
                    "lat": occ.get("decimalLatitude"),
                    "lon": occ.get("decimalLongitude"),
                    "species_raw": verb or sci,
                    "photographer": photographer,
                }
            )
            if len(chosen) >= cap:
                break

        if role == "known":
            pg_counts: dict[str, int] = defaultdict(int)
            for c in chosen:
                pg_counts[c["photographer"]] += 1
            pg_split = assign_groups_to_splits(pg_counts, split_ratios)
        elif role == "test_unknown":
            pg_split = {c["photographer"]: "test" for c in chosen}
        elif role == "val_unknown":
            pg_split = {c["photographer"]: "val" for c in chosen}
        else:
            pg_split = {c["photographer"]: "none" for c in chosen}

        safe_sk = sanitize_ntfs_component(sk)
        for c in chosen:
            ext = Path(c["url"].split("?", 1)[0]).suffix.lower()
            if ext not in (".jpg", ".jpeg", ".png"):
                ext = ".jpg"
            iid = f"{c['gbif_id']}_1"
            items.append(
                Item(
                    source="inat",
                    item_id=iid,
                    url=c["url"],
                    local_path=f"bronze/inat/{safe_sk}/{iid}{ext}",
                    role=role,
                    split=pg_split.get(c["photographer"], "none"),
                    species_raw=c["species_raw"],
                    species_key=sk,
                    scientific_name=sci,
                    gbif_key=int(taxon_key),
                    licence=c["licence"],
                    attribution=c["attribution"],
                    recorded_at=c["recorded_at"],
                    lat=float(c["lat"]) if c["lat"] is not None else None,
                    lon=float(c["lon"]) if c["lon"] is not None else None,
                    group_id=c["photographer"],
                    extra={"domain": "photo"},
                )
            )
        log.info("inat", "species_planned", species=sci, role=role, planned=len(chosen), cap=cap)
    return items


def fetch(cfg: Config, items: list[Item], opts: RunOptions) -> RunResult:
    manifest = Manifest(cfg.manifests_dir / "inat.parquet")
    workers = int(opts.workers or cfg.sources.get("inat", {}).get("workers", 4))

    def _work(it: Item, client, ver: str) -> dict:
        return fetch_image_item(cfg, it, client, ver, force=opts.force)

    return run_item_pool(cfg, "inat", manifest, items, opts, _work, default_workers=workers)
