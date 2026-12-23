"""Shared taxonomy enrichment and sorting helpers (single source of truth)."""

from __future__ import annotations

from typing import Any

import pandas as pd

TAXONOMY_COLUMNS = [
    "kingdom",
    "phylum",
    "class",
    "order",
    "family",
    "genus",
    "species",
    "scientific_name",
    "common_name",
    "gbif_accepted_key",
    "resolution_status",
    "source_dataset",
    "source_id",
    "publisher",
    "basisOfRecord",
]

TAXONOMY_SORT_KEYS = ["class", "order", "family", "genus", "species"]

SOURCE_PUBLISHER: dict[str, str] = {
    "animalclap": "AnimalCLAP (iNaturalist / Xeno-canto)",
    "insectset": "InsectSet459 (Scientific Data 2026)",
    "birdclef": "BirdCLEF 2024 (Xeno-canto / Cornell Lab)",
    "gbif_sound": "iNaturalist via GBIF",
    "esc50": "ESC-50 (K. J. Piczak, Freesound)",
    "wcs": "Wildlife Conservation Society / LILA BC",
    "swg": "Saola Working Group / LILA BC",
    "small_animals": "LILA BC Small Animals",
    "inat": "iNaturalist via GBIF",
    "smartwilds": "The Wilds / Imageomics",
    "organiser": "Ooty Hacks 2026 organisers",
}

SOURCE_BASIS: dict[str, str] = {
    "animalclap": "HUMAN_OBSERVATION",
    "insectset": "HUMAN_OBSERVATION",
    "birdclef": "HUMAN_OBSERVATION",
    "gbif_sound": "HUMAN_OBSERVATION",
    "esc50": "MACHINE_OBSERVATION",
    "wcs": "MACHINE_OBSERVATION",
    "swg": "MACHINE_OBSERVATION",
    "small_animals": "MACHINE_OBSERVATION",
    "inat": "HUMAN_OBSERVATION",
    "smartwilds": "MACHINE_OBSERVATION",
    "organiser": "MACHINE_OBSERVATION",
}


def sort_taxonomic(df: pd.DataFrame) -> pd.DataFrame:
    """Sort DataFrame in taxonomic order: class -> order -> family -> genus -> species."""
    if df.empty:
        return df.copy()
    cols = [c for c in TAXONOMY_SORT_KEYS if c in df.columns]
    if not cols:
        return df.copy()
    tmp = df.copy()
    sort_cols = []
    for c in cols:
        sc = f"_tsort_{c}"
        tmp[sc] = tmp[c].fillna("").astype(str).str.lower()
        sort_cols.append(sc)
    # Deterministic tie-breaker if present
    for tie in ("species_key", "item_id"):
        if tie in tmp.columns:
            sc = f"_tsort_{tie}"
            tmp[sc] = tmp[tie].fillna("").astype(str).str.lower()
            sort_cols.append(sc)
    tmp = tmp.sort_values(sort_cols, kind="mergesort").drop(columns=sort_cols).reset_index(drop=True)
    return tmp


def format_resolution_status(match_type: str, status: str) -> str:
    mt = (match_type or "NONE").strip().upper()
    st = (status or "UNKNOWN").strip().upper()
    return f"{mt}:{st}" if st else mt


def enrich_dataframe_taxonomy(
    df: pd.DataFrame,
    name_lookup: dict[str, dict[str, Any]],
    *,
    sci_col: str = "scientific_name",
    src_col: str = "source",
    id_col: str = "item_id",
) -> pd.DataFrame:
    """Populate all 15 taxonomy/provenance columns from cached GBIF species/match lookup."""
    if df.empty:
        out = df.copy()
        for c in TAXONOMY_COLUMNS:
            if c not in out.columns:
                out[c] = pd.Series(dtype="object")
        return out

    out = df.copy()
    n = len(out)
    vals: dict[str, list[Any]] = {c: [None] * n for c in TAXONOMY_COLUMNS}
    by_key: dict[str, dict[str, Any]] = {}
    for rec in name_lookup.values():
        sk = str(rec.get("species_key") or "").strip().lower()
        if sk and sk not in by_key:
            by_key[sk] = rec

    for idx in range(n):
        row = out.iloc[idx]
        src = str(row.get(src_col) or "").strip() if src_col in out.columns else ""
        iid = str(row.get(id_col) or "").strip() if id_col in out.columns else ""
        sci_val = str(row.get(sci_col) or "").strip() if sci_col in out.columns else ""
        sk_val = str(row.get("species_key") or "").strip().lower() if "species_key" in out.columns else ""
        raw_val = str(row.get("species_raw") or "").strip() if "species_raw" in out.columns else ""

        nm = name_lookup.get(raw_val.lower()) or name_lookup.get(sci_val.lower()) or by_key.get(sk_val) or {}
        kingdom = nm.get("kingdom") or row.get("kingdom") or ("Animalia" if sci_val and sci_val.lower() != "empty" else "")
        phylum = nm.get("phylum") or row.get("phylum") or ""
        cls = nm.get("class") or row.get("class") or ""
        order = nm.get("order") or row.get("order") or ""
        family = nm.get("family") or row.get("family") or ""
        genus = nm.get("genus") or row.get("genus") or ""
        # Keep genus-level taxa empty at species rank (do not fabricate species!)
        rank = str(nm.get("rank") or "").upper()
        species = ""
        if rank == "SPECIES" and sk_val not in ("muntiacus", "raorchestes", "nyctibatrachus", "uperodon", "hemidactylus", "thamnophis", "sceloporus"):
            species = str(nm.get("species") or nm.get("canonical_name") or sci_val or "")
        elif not rank and " " in sci_val and sk_val not in ("muntiacus", "raorchestes", "nyctibatrachus", "uperodon", "hemidactylus", "thamnophis", "sceloporus"):
            species = sci_val

        sci_auth = str(nm.get("matched_name") or row.get("scientific_name") or sci_val or "")
        if sk_val in ("muntiacus", "raorchestes", "nyctibatrachus"):
            sci_auth = sci_val  # keep genus-level label honest
            species = ""

        common = str(nm.get("source_common") or row.get("common_name") or "")
        acc_key = nm.get("accepted_key")
        if acc_key is None or pd.isna(acc_key):
            acc_key = row.get("gbif_accepted_key") if "gbif_accepted_key" in out.columns else row.get("gbif_key")
        res_stat = str(nm.get("resolution_status") or "")
        if not res_stat and nm:
            res_stat = format_resolution_status(str(nm.get("match_type") or ""), str(nm.get("status") or ""))
        if not res_stat:
            res_stat = "UNMATCHED" if sci_val.lower() not in ("", "empty") else "NOISE"

        vals["kingdom"][idx] = str(kingdom) if kingdom else ""
        vals["phylum"][idx] = str(phylum) if phylum else ""
        vals["class"][idx] = str(cls) if cls else ""
        vals["order"][idx] = str(order) if order else ""
        vals["family"][idx] = str(family) if family else ""
        vals["genus"][idx] = str(genus) if genus else ""
        vals["species"][idx] = species
        vals["scientific_name"][idx] = sci_auth
        vals["common_name"][idx] = common
        vals["gbif_accepted_key"][idx] = int(acc_key) if acc_key is not None and not pd.isna(acc_key) else None
        vals["resolution_status"][idx] = res_stat
        vals["source_dataset"][idx] = str(row.get("source_dataset") or src) if "source_dataset" in out.columns else src
        vals["source_id"][idx] = str(row.get("source_id") or iid) if "source_id" in out.columns else iid
        vals["publisher"][idx] = str(row.get("publisher") or SOURCE_PUBLISHER.get(src, src)) if "publisher" in out.columns else SOURCE_PUBLISHER.get(src, src)
        vals["basisOfRecord"][idx] = str(row.get("basisOfRecord") or SOURCE_BASIS.get(src, "")) if "basisOfRecord" in out.columns else SOURCE_BASIS.get(src, "")

    for c in TAXONOMY_COLUMNS:
        out[c] = vals[c]
    return out
