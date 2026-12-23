"""D6 — IUCN Red List categories via GBIF species endpoint."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd

from ooty_data.core.config import Config
from ooty_data.core.log import JsonlLogger, utc_now_iso
from ooty_data.core.manifest import Manifest
from ooty_data.sources._common import make_client
from ooty_data.sources.base import Item, RunOptions, RunResult

PRIORITY_WEIGHTS: dict[str, float] = {
    "CR": 1.0,
    "EN": 0.8,
    "DD": 0.9,
    "NE": 0.7,
    "VU": 0.5,
    "NT": 0.3,
    "LC": 0.1,
}


def plan(cfg: Config, manifest: Manifest) -> list[Item]:
    nm_path = cfg.bronze_dir / "names" / "matched_names.parquet"
    if not nm_path.exists():
        return []
    df = pd.read_parquet(nm_path)
    keys: dict[int, str] = {}
    for _, r in df.iterrows():
        k = r.get("accepted_key")
        if pd.notna(k):
            keys[int(k)] = str(r.get("canonical_name") or r.get("source_name") or "")
    endpoint = cfg.sources.get("iucn", {}).get("endpoint", "https://api.gbif.org/v1/species/{key}/iucnRedListCategory")
    items: list[Item] = []
    for k, sci in sorted(keys.items()):
        items.append(
            Item(
                source="iucn",
                item_id=str(k),
                url=endpoint.format(key=k),
                local_path=f"bronze/iucn/{k}.json",
                role="reference",
                split="none",
                species_key=str(k),
                scientific_name=sci,
                gbif_key=k,
                licence="IUCN terms (internal use only, do not redistribute)",
                attribution="IUCN Red List via GBIF",
            )
        )
    return items


def fetch(cfg: Config, items: list[Item], opts: RunOptions) -> RunResult:
    res = RunResult()
    selected = items[: opts.limit] if opts.limit is not None else items
    if opts.dry_run:
        print(f"[dry-run] iucn: {len(selected)} species lookups -> bronze/iucn/")
        res.skipped = len(selected)
        return res

    log = JsonlLogger(cfg.logs_dir / "iucn.jsonl", cfg.secret_values())
    client = make_client(cfg, log)
    rows: list[dict[str, Any]] = []
    for it in selected:
        dest = cfg.resolve_path(it.local_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any]
        if not opts.force and dest.exists():
            payload = json.loads(dest.read_text(encoding="utf-8"))
            res.record("reference", "skipped")
        else:
            code, data = client.get_json(it.url, step="iucn")
            if code == 200 and isinstance(data, dict) and data.get("code"):
                payload = data
            else:
                payload = {"code": "NE", "category": "NOT_EVALUATED", "usageKey": it.gbif_key, "scientificName": it.scientific_name}
            dest.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            res.record("reference", "ok", dest.stat().st_size)
        cat_code = str(payload.get("code") or "NE").upper()
        rows.append(
            {
                "gbif_key": it.gbif_key,
                "scientific_name": str(payload.get("scientificName") or it.scientific_name),
                "code": cat_code,
                "category": str(payload.get("category") or "NOT_EVALUATED"),
                "iucn_taxon_id": payload.get("iucnTaxonID"),
                "priority_weight": PRIORITY_WEIGHTS.get(cat_code, 0.7),
                "retrieved_at": utc_now_iso(),
            }
        )

    out = cfg.bronze_dir / "iucn" / "categories.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(out, index=False)
    return res
