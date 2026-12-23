"""D3 — GBIF Nilgiris occurrence registry + E2b Indian iNaturalist sound clips."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd

from ooty_data.core.config import Config, sanitize_ntfs_component, sanitize_slug
from ooty_data.core.log import JsonlLogger, utc_now_iso
from ooty_data.core.manifest import Manifest, read_plan
from ooty_data.core.runrecord import extractor_version
from ooty_data.core.verify import sha256_file
from ooty_data.sources._common import (
    fetch_audio_item,
    is_open_image_licence,
    make_client,
    normalize_licence,
    run_item_pool,
)
from ooty_data.sources.base import Item, RunOptions, RunResult

DEFAULT_BBOX = {"min_lon": 76.2, "min_lat": 11.1, "max_lon": 77.15, "max_lat": 11.75}


def bbox_to_wkt(bbox: dict[str, float]) -> str:
    min_lon = bbox["min_lon"]
    min_lat = bbox["min_lat"]
    max_lon = bbox["max_lon"]
    max_lat = bbox["max_lat"]
    return f"POLYGON(({min_lon} {min_lat}, {max_lon} {min_lat}, {max_lon} {max_lat}, {min_lon} {max_lat}, {min_lon} {min_lat}))"


def build_gbif_predicate(bbox: dict[str, float] | None = None) -> dict[str, Any]:
    """Exact predicate from dataExtraction/sources/D3-gbif-registry.md."""
    box = bbox or DEFAULT_BBOX
    return {
        "type": "and",
        "predicates": [
            {"type": "within", "geometry": bbox_to_wkt(box)},
            {"type": "equals", "key": "HAS_COORDINATE", "value": "true"},
            {"type": "equals", "key": "OCCURRENCE_STATUS", "value": "PRESENT"},
        ],
    }


def submit(cfg: Config) -> dict[str, Any]:
    missing = cfg.validate_for_step("gbif_submit")
    if missing:
        raise RuntimeError(f"Missing GBIF credentials: {missing}")
    log = JsonlLogger(cfg.logs_dir / "gbif.jsonl", cfg.secret_values())
    client = make_client(cfg, log)
    api = cfg.sources.get("gbif", {}).get("api", "https://api.gbif.org/v1").rstrip("/")
    bbox = cfg.sources.get("gbif", {}).get("bbox", DEFAULT_BBOX)
    body = {
        "creator": cfg.env("GBIF_USER"),
        "notificationAddresses": [cfg.env("GBIF_EMAIL")],
        "sendNotification": True,
        "format": cfg.sources.get("gbif", {}).get("format", "SIMPLE_CSV"),
        "predicate": build_gbif_predicate(bbox),
    }
    resp = client.request(
        "POST",
        f"{api}/occurrence/download/request",
        step="gbif_submit",
        json_body=body,
        auth=(cfg.env("GBIF_USER"), cfg.env("GBIF_PWD")),
    )
    try:
        if resp.status_code not in (200, 201):
            raise RuntimeError(f"GBIF submit failed HTTP {resp.status_code}: {resp.text[:300]}")
        key = resp.text.strip().strip('"')
    finally:
        resp.close()
    state = {"key": key, "status": "PREPARING", "submitted_at": utc_now_iso()}
    state_path = cfg.state_dir / "gbif_download.json"
    state_path.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    return state


def status(cfg: Config) -> dict[str, Any]:
    state_path = cfg.state_dir / "gbif_download.json"
    if not state_path.exists():
        raise RuntimeError("No gbif_download.json found; run `gbif submit` or `gbif fallback`")
    state = json.loads(state_path.read_text(encoding="utf-8"))
    key = state["key"]
    client = make_client(cfg)
    api = cfg.sources.get("gbif", {}).get("api", "https://api.gbif.org/v1").rstrip("/")
    code, data = client.get_json(f"{api}/occurrence/download/{key}", step="gbif_status")
    if code == 200 and isinstance(data, dict):
        state["status"] = data.get("status")
        state["totalRecords"] = data.get("totalRecords")
        state["doi"] = data.get("doi")
        state["downloadLink"] = data.get("downloadLink")
        state["checked_at"] = utc_now_iso()
        state_path.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    return state


def fetch_download(cfg: Config) -> Path:
    st = status(cfg)
    if st.get("status") != "SUCCEEDED":
        raise RuntimeError(f"GBIF job {st['key']} is {st.get('status')}, not SUCCEEDED")
    key = st["key"]
    url = st.get("downloadLink") or f"https://api.gbif.org/v1/occurrence/download/request/{key}.zip"
    out_dir = cfg.bronze_dir / "gbif" / key
    out_dir.mkdir(parents=True, exist_ok=True)
    zip_path = out_dir / f"{key}.zip"
    client = make_client(cfg)
    dl = client.download_file(url, zip_path, state_dir=cfg.state_dir, step="gbif_fetch", timeout=300)
    if not dl.ok:
        raise RuntimeError(f"GBIF download failed: {dl.error}")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(out_dir)
    (out_dir / "download.json").write_text(json.dumps(st, indent=2) + "\n", encoding="utf-8")
    doi = st.get("doi") or ""
    manifest = Manifest(cfg.manifests_dir / "gbif.parquet")
    manifest.upsert(
        {
            "source": "gbif",
            "item_id": key,
            "role": "registry",
            "split": "none",
            "url": url,
            "local_path": cfg.relative_to_data(zip_path),
            "bytes": dl.bytes_written,
            "sha256": dl.sha256,
            "content_type": "application/zip",
            "licence": "per-record (see license column)",
            "attribution": f"GBIF.org ({utc_now_iso()[:10]}) GBIF Occurrence Download https://doi.org/{doi}" if doi else "GBIF.org",
            "retrieved_at": utc_now_iso(),
            "status": "ok",
            "extractor_version": extractor_version(cfg.repo_root),
            "extra": {"doi": doi, "total_records": st.get("totalRecords")},
        }
    )
    manifest.save()
    return zip_path


def fallback(cfg: Config, *, max_per_class: int = 30000, limit: int | None = None) -> Path:
    """Documented fallback (paged occurrence/search) when GBIF login is rejected."""
    log = JsonlLogger(cfg.logs_dir / "gbif.jsonl", cfg.secret_values())
    client = make_client(cfg, log)
    api = cfg.sources.get("gbif", {}).get("api", "https://api.gbif.org/v1").rstrip("/")
    bbox = cfg.sources.get("gbif", {}).get("bbox", DEFAULT_BBOX)
    wkt = bbox_to_wkt(bbox)

    out_dir = cfg.bronze_dir / "gbif" / "fallback"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    query_urls: list[str] = []

    for cls_name in ("Mammalia", "Amphibia", "Reptilia", "Squamata", "Testudines"):
        # Resolve classKey dynamically
        code, match = client.get_json(f"{api}/species/match", step="gbif_fallback", params={"name": cls_name, "rank": "CLASS", "kingdom": "Animalia"})
        if code != 200 or not isinstance(match, dict) or not match.get("usageKey"):
            continue
        cls_key = int(match["usageKey"])
        offset = 0
        page_size = 300
        cap = min(max_per_class, limit if limit is not None else max_per_class)
        query_urls.append(f"{api}/occurrence/search?geometry={wkt}&classKey={cls_key}&hasCoordinate=true&occurrenceStatus=PRESENT")
        while offset < cap:
            params = {
                "geometry": wkt,
                "classKey": cls_key,
                "hasCoordinate": "true",
                "occurrenceStatus": "PRESENT",
                "limit": min(page_size, cap - offset),
                "offset": offset,
            }
            code, data = client.get_json(f"{api}/occurrence/search", step="gbif_fallback", params=params)
            if code != 200 or not isinstance(data, dict):
                break
            results = data.get("results", [])
            if not results:
                break
            for r in results:
                rows.append(
                    {
                        "gbifID": str(r.get("gbifID", "")),
                        "datasetKey": str(r.get("datasetKey", "")),
                        "kingdom": str(r.get("kingdom", "")),
                        "phylum": str(r.get("phylum", "")),
                        "class": str(r.get("class", "")),
                        "order": str(r.get("order", "")),
                        "family": str(r.get("family", "")),
                        "genus": str(r.get("genus", "")),
                        "species": str(r.get("species", "")),
                        "taxonRank": str(r.get("taxonRank", "")),
                        "scientificName": str(r.get("scientificName", "")),
                        "verbatimScientificName": str(r.get("verbatimScientificName", "")),
                        "decimalLatitude": r.get("decimalLatitude"),
                        "decimalLongitude": r.get("decimalLongitude"),
                        "coordinateUncertaintyInMeters": r.get("coordinateUncertaintyInMeters"),
                        "elevation": r.get("elevation"),
                        "eventDate": str(r.get("eventDate", "")),
                        "year": r.get("year"),
                        "month": r.get("month"),
                        "day": r.get("day"),
                        "taxonKey": r.get("taxonKey"),
                        "speciesKey": r.get("speciesKey"),
                        "basisOfRecord": str(r.get("basisOfRecord", "")),
                        "license": str(r.get("license", "")),
                        "rightsHolder": str(r.get("rightsHolder", "")),
                        "recordedBy": str(r.get("recordedBy", "")),
                        "issue": ";".join(r.get("issues", []) or []),
                    }
                )
            offset += len(results)
            if data.get("endOfRecords"):
                break
        log.info("gbif_fallback", "class_done", cls=cls_name, rows_so_far=len(rows))

    # Insecta species facets (count summary)
    code, ins_match = client.get_json(f"{api}/species/match", step="gbif_fallback", params={"name": "Insecta", "rank": "CLASS", "kingdom": "Animalia"})
    insect_facets: list[dict[str, Any]] = []
    if code == 200 and isinstance(ins_match, dict) and ins_match.get("usageKey"):
        ik = int(ins_match["usageKey"])
        fcode, fdata = client.get_json(
            f"{api}/occurrence/search",
            step="gbif_fallback",
            params={
                "geometry": wkt,
                "classKey": ik,
                "hasCoordinate": "true",
                "occurrenceStatus": "PRESENT",
                "facet": "speciesKey",
                "facetLimit": 2000,
                "limit": 0,
            },
        )
        if fcode == 200 and isinstance(fdata, dict):
            facets = fdata.get("facets", [])
            if facets:
                for c in facets[0].get("counts", []):
                    insect_facets.append({"speciesKey": c.get("name"), "count": int(c.get("count", 0))})
            query_urls.append(f"{api}/occurrence/search?geometry={wkt}&classKey={ik}&facet=speciesKey&limit=0")

    occ_path = out_dir / "occurrences.parquet"
    df = pd.DataFrame(rows)
    df.to_parquet(occ_path, index=False)
    facets_path = out_dir / "insecta_species_facets.parquet"
    pd.DataFrame(insect_facets).to_parquet(facets_path, index=False)

    meta = {
        "mode": "fallback_occurrence_search",
        "retrieved_at": utc_now_iso(),
        "total_records": len(df),
        "insecta_species_facets": len(insect_facets),
        "query_urls": query_urls,
        "doi": "",
    }
    (out_dir / "download.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    manifest = Manifest(cfg.manifests_dir / "gbif.parquet")
    manifest.upsert(
        {
            "source": "gbif",
            "item_id": "gbif_fallback_nilgiris",
            "role": "registry",
            "split": "none",
            "url": query_urls[0] if query_urls else f"{api}/occurrence/search",
            "local_path": cfg.relative_to_data(occ_path),
            "bytes": occ_path.stat().st_size,
            "sha256": sha256_file(occ_path),
            "content_type": "application/octet-stream",
            "licence": "per-record (see license column)",
            "attribution": f"GBIF.org paged occurrence/search ({utc_now_iso()[:10]})",
            "retrieved_at": utc_now_iso(),
            "status": "ok",
            "extractor_version": extractor_version(cfg.repo_root),
            "extra": {"fallback": True, "total_records": len(df), "doi": ""},
        }
    )
    manifest.save()
    return occ_path


def fetch_india_sound_metadata(cfg: Config, *, max_per_species: int = 100) -> Path:
    """E2b (AGENTS fix 3): list Indian iNaturalist sound clips for candidate species BEFORE E1b splits."""
    from ooty_data.build.names import gbif_match_cached

    log = JsonlLogger(cfg.logs_dir / "gbif_sound.jsonl", cfg.secret_values())
    client = make_client(cfg, log)
    api = cfg.sources.get("gbif", {}).get("api", "https://api.gbif.org/v1").rstrip("/")
    ds_key = cfg.sources.get("gbif", {}).get("inat_dataset_key", "50c9509d-22c7-4a22-a47d-8c48425ef4a7")

    aud_cfg = cfg.splits.get("audio", {})
    candidates: list[str] = []
    for s in (aud_cfg.get("shared_known") or []) + (aud_cfg.get("reserved_test_unknown") or []):
        if s not in candidates:
            candidates.append(str(s))
    # Also include known amphibian/mammal targets from images config that might have India sounds
    for e in (cfg.splits.get("images", {}).get("known_inat") or []):
        sci = str(e.get("scientific", ""))
        if sci and sci not in candidates:
            candidates.append(sci)

    rows: list[dict[str, Any]] = []
    for sci in candidates:
        match = gbif_match_cached(cfg, client, sci)
        key = match.get("acceptedUsageKey") or match.get("usageKey")
        if not key:
            continue
        code, data = client.get_json(
            f"{api}/occurrence/search",
            step="gbif_sound_meta",
            params={
                "taxonKey": int(key),
                "datasetKey": ds_key,
                "mediaType": "Sound",
                "country": "IN",
                "limit": min(300, max_per_species),
            },
        )
        if code != 200 or not isinstance(data, dict):
            continue
        for occ in data.get("results", []):
            gbif_id = str(occ.get("gbifID", ""))
            media = occ.get("media", []) or []
            sound_items = [m for m in media if str(m.get("type", "")).lower() == "sound" and m.get("identifier")]
            if not sound_items:
                continue
            m = sound_items[0]
            lic = normalize_licence(m.get("license") or occ.get("license") or "")
            if not is_open_image_licence(lic):
                continue
            # Extract iNat observation ID from references or occurrenceID
            obs_id = ""
            ref = str(occ.get("references") or occ.get("occurrenceID") or "")
            if "inaturalist.org/observations/" in ref:
                obs_id = ref.rstrip("/").split("/")[-1].split("?")[0]
            canon = str(match.get("canonicalName") or sci)
            rows.append(
                {
                    "item_id": f"gbif_snd_{gbif_id}",
                    "obs_id": obs_id,
                    "gbif_id": gbif_id,
                    "gbif_key": int(key),
                    "species_raw": str(occ.get("verbatimScientificName") or sci),
                    "species_key": sanitize_slug(canon),
                    "scientific_name": sci,
                    "class": str(match.get("class") or ""),
                    "order": str(match.get("order") or ""),
                    "family": str(match.get("family") or ""),
                    "genus": str(match.get("genus") or ""),
                    "url": str(m["identifier"]),
                    "source_page_url": ref,
                    "licence": lic,
                    "attribution": str(m.get("rightsHolder") or m.get("creator") or occ.get("recordedBy") or "iNaturalist") + f" ({ref})",
                    "recorded_at": str(occ.get("eventDate") or ""),
                    "lat": occ.get("decimalLatitude"),
                    "lon": occ.get("decimalLongitude"),
                    "group_id": str(occ.get("recordedBy") or obs_id or gbif_id),
                }
            )
        log.info("gbif_sound_meta", "species_checked", species=sci, total_so_far=len(rows))

    out_path = cfg.bronze_dir / "gbif_sound" / "meta" / "occurrences.parquet"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(out_path, index=False)
    return out_path


def plan_sounds(cfg: Config, manifest: Manifest) -> list[Item]:
    plan_df = read_plan(cfg.manifests_dir / "plan_audio.parquet")
    if plan_df.empty:
        return []
    sub = plan_df[plan_df["source"] == "gbif_sound"]
    items: list[Item] = []
    for _, r in sub.iterrows():
        sk = sanitize_ntfs_component(str(r["species_key"]))
        iid = sanitize_ntfs_component(str(r["item_id"]))
        items.append(
            Item(
                source="gbif_sound",
                item_id=str(r["item_id"]),
                url=str(r["url"]),
                local_path=f"bronze/gbif_sound/{sk}/{iid}.flac",
                role=str(r["role"]),
                split=str(r["split"]),
                species_raw=str(r.get("species_raw") or ""),
                species_key=str(r["species_key"]),
                scientific_name=str(r.get("scientific_name") or ""),
                gbif_key=int(r["gbif_key"]) if pd.notna(r.get("gbif_key")) else None,
                licence=normalize_licence(str(r.get("licence") or "")),
                attribution=str(r.get("source_page_url") or "iNaturalist via GBIF"),
                recorded_at=str(r.get("recorded_at") or "") or None,
                group_id=str(r.get("group_id") or "") or None,
                extra={"obs_id": str(r.get("obs_id") or "")},
            )
        )
    return items


def fetch_sounds(cfg: Config, items: list[Item], opts: RunOptions) -> RunResult:
    manifest = Manifest(cfg.manifests_dir / "gbif_sound.parquet")
    max_s = int(opts.max_seconds or cfg.sources.get("animalclap", {}).get("max_seconds", 60))

    def _work(it: Item, client, ver: str) -> dict:
        return fetch_audio_item(cfg, it, client, ver, force=opts.force, max_seconds=max_s, convert_flac=True)

    return run_item_pool(cfg, "gbif_sound", manifest, items, opts, _work, default_workers=4)
