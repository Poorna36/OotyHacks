"""Name matching via GBIF backbone, known traps, and review sheet generation (E1b)."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd

from ooty_data.core.config import Config, sanitize_slug
from ooty_data.core.http import PoliteClient
from ooty_data.core.log import JsonlLogger
from ooty_data.sources._common import make_client

KNOWN_TRAPS: dict[str, tuple[str, str]] = {
    "nilgiritragus hylocrius": ("trap_nilgiri_tahr", "GBIF maps Nilgiritragus to Hemitragus; join on accepted_key, display Nilgiritragus; never use LILA 'tahr' frames"),
    "bos gaurus": ("trap_bos_gaurus", "GBIF backbone resolves to Bos frontalis; keep display 'Bos gaurus' and filter iNat by verbatimScientificName"),
    "muntiacus vaginalis": ("trap_muntiacus", "Synonym of Muntiacus muntjak in GBIF; join on accepted_key so audio and image muntjac match"),
    "muntiacus muntjak": ("trap_muntiacus", "Synonym pair with Muntiacus vaginalis; join on accepted_key"),
    "raorchestes": ("trap_genus_herp", "Cryptic genus-level target; do not claim species level"),
    "nyctibatrachus": ("trap_genus_herp", "Cryptic genus-level target; do not claim species level"),
    "micrixalus": ("trap_genus_herp", "Cryptic genus-level target; do not claim species level"),
    "uperodon": ("trap_genus_herp", "Cryptic genus-level target; do not claim species level"),
    "ichthyophis": ("trap_ichthyophis", "species/match often returns HIGHERRANK; resolve manually or drop"),
    "tahr": ("trap_lila_tahr", "LILA 'tahr' is Himalayan tahr in NZ, NOT Nilgiri tahr — never map to Nilgiritragus hylocrius"),
}

VALID_TARGET_CLASSES = {"Mammalia", "Reptilia", "Amphibia", "Insecta"}


def evaluate_name_flags(
    source_name: str,
    expected_class: str | None,
    match_payload: dict[str, Any] | None,
    *,
    source: str = "",
) -> tuple[bool, list[str]]:
    """Pure flag evaluation per 04-names-and-splits.md §1."""
    reasons: list[str] = []
    low = source_name.strip().lower()
    if low in KNOWN_TRAPS:
        trap_code, _ = KNOWN_TRAPS[low]
        reasons.append(trap_code)
    if source.lower() in ("wcs", "swg", "small_animals") and "tahr" in low:
        if "trap_lila_tahr" not in reasons:
            reasons.append("trap_lila_tahr")

    if not match_payload:
        reasons.append("no_match_payload")
        return True, reasons

    match_type = str(match_payload.get("matchType") or "NONE").upper()
    if match_type != "EXACT":
        reasons.append(f"match_type:{match_type}")

    conf = int(match_payload.get("confidence") or 0)
    if conf < 90:
        reasons.append(f"low_confidence:{conf}")

    status = str(match_payload.get("status") or "").upper()
    if status in ("SYNONYM", "DOUBTFUL"):
        reasons.append(f"status:{status}")

    rank = str(match_payload.get("rank") or "").upper()
    if rank and rank != "SPECIES":
        reasons.append(f"rank:{rank}")

    matched_class = str(match_payload.get("class") or "").strip()
    if expected_class:
        exp_norm = expected_class.strip().capitalize()
        if matched_class and matched_class.capitalize() != exp_norm:
            reasons.append(f"class_mismatch:{matched_class}!={exp_norm}")

    return len(reasons) > 0, reasons


def match_row_from_payload(
    source: str,
    source_name: str,
    source_common: str,
    expected_class: str | None,
    payload: dict[str, Any] | None,
) -> dict[str, Any]:
    flagged, reasons = evaluate_name_flags(source_name, expected_class, payload, source=source)
    p = payload or {}
    usage_key = p.get("usageKey")
    accepted_key = p.get("acceptedUsageKey") or usage_key
    canon = str(p.get("canonicalName") or source_name).strip()
    species_key = sanitize_slug(canon) if canon else sanitize_slug(source_name)
    return {
        "source": source,
        "source_name": source_name,
        "source_common": source_common,
        "expected_class": expected_class or "",
        "matched_name": str(p.get("scientificName") or ""),
        "canonical_name": canon,
        "species_key": species_key,
        "usage_key": int(usage_key) if usage_key is not None else None,
        "accepted_key": int(accepted_key) if accepted_key is not None else None,
        "gbif_accepted_key": int(accepted_key) if accepted_key is not None else None,
        "rank": str(p.get("rank") or ""),
        "status": str(p.get("status") or ""),
        "match_type": str(p.get("matchType") or "NONE"),
        "resolution_status": f"{str(p.get('matchType') or 'NONE').upper()}:{str(p.get('status') or 'UNKNOWN').upper()}",
        "confidence": int(p.get("confidence") or 0),
        "kingdom": str(p.get("kingdom") or ""),
        "phylum": str(p.get("phylum") or ""),
        "class": str(p.get("class") or ""),
        "order": str(p.get("order") or ""),
        "family": str(p.get("family") or ""),
        "genus": str(p.get("genus") or ""),
        "species": str(p.get("species") or (canon if str(p.get("rank") or "").upper() == "SPECIES" else "")),
        "flagged": flagged,
        "flag_reasons": ";".join(reasons),
    }


def gbif_match_cached(
    cfg: Config,
    client: PoliteClient,
    name: str,
    *,
    kingdom: str = "Animalia",
) -> dict[str, Any]:
    cache_dir = cfg.bronze_dir / "names" / "match"
    cache_dir.mkdir(parents=True, exist_ok=True)
    slug = sanitize_slug(name)
    cache_path = cache_dir / f"{slug}.json"
    if cache_path.exists():
        try:
            return json.loads(cache_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            pass
    api = cfg.sources.get("gbif", {}).get("api", "https://api.gbif.org/v1").rstrip("/")
    code, data = client.get_json(
        f"{api}/species/match",
        step="names",
        params={"name": name, "kingdom": kingdom, "strict": "false", "verbose": "true"},
    )
    payload = data if (code == 200 and isinstance(data, dict)) else {"matchType": "NONE", "confidence": 0}
    cache_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


def collect_candidate_names(cfg: Config, sources: list[str] | None = None) -> list[tuple[str, str, str, str]]:
    """Collect (source, scientific_name, common_name, expected_class) tuples from config and bronze metadata."""
    want = set(sources) if sources else {"animalclap", "insectset", "birdclef", "wcs", "swg", "small_animals", "inat"}
    items: dict[tuple[str, str], tuple[str, str, str, str]] = {}

    def add(src: str, sci: str, common: str = "", exp_cls: str = "") -> None:
        s = str(sci or "").strip()
        if not s or s.lower() == "nan":
            return
        key = (src, s)
        if key not in items:
            items[key] = (src, s, str(common or "").strip(), str(exp_cls or "").strip())

    # Always include splits.yaml species lists
    img_cfg = cfg.splits.get("images", {})
    for group_name in ("known_wcs", "known_inat", "val_unknown", "test_unknown", "discovery_demo"):
        for entry in img_cfg.get(group_name, []) or []:
            sci = entry.get("scientific", "")
            src = entry.get("source") or ("wcs" if group_name == "known_wcs" else "inat")
            if src in want or "inat" in want:
                add(src, sci, entry.get("key", ""), "")

    aud_cfg = cfg.splits.get("audio", {})
    for sci in aud_cfg.get("shared_known", []) or []:
        if "animalclap" in want:
            add("animalclap", sci, "", "")
    for sci in aud_cfg.get("reserved_test_unknown", []) or []:
        if "animalclap" in want:
            add("animalclap", sci, "", "")

    # AnimalCLAP metadata (only target classes + reserved Reptilia)
    ac_meta = cfg.bronze_dir / "animalclap" / "meta" / "all_metadata.csv"
    if "animalclap" in want and ac_meta.exists():
        use_cols = ["scientific_name", "common_name", "class", "order"]
        df = pd.read_csv(ac_meta, usecols=lambda c: c in use_cols, dtype=str, low_memory=False)
        classes = set(aud_cfg.get("classes", ["Amphibia", "Mammalia", "Insecta"]))
        excl_orders = set(aud_cfg.get("exclude_orders", ["Chiroptera"]))
        reserved_names = [s.lower() for s in aud_cfg.get("reserved_test_unknown", []) or []]
        if "class" in df.columns:
            keep = df["class"].isin(classes)
            if "order" in df.columns:
                keep &= ~df["order"].isin(excl_orders)
            if "Reptilia" in set(aud_cfg.get("reserved_only_classes", [])):
                is_res_rep = (df["class"] == "Reptilia") & df["scientific_name"].fillna("").str.lower().apply(
                    lambda x: any(r in x for r in reserved_names)
                )
                keep |= is_res_rep
            df = df[keep]
        if "scientific_name" in df.columns:
            # Match top species by clip count (+ any shared/reserved already added)
            counts = df.groupby("scientific_name").size().sort_values(ascending=False)
            # Keep species with >= 5 clips (plus already added)
            elig = set(counts[counts >= 5].index)
            sub = df[df["scientific_name"].isin(elig)].drop_duplicates(subset=["scientific_name"])
            for _, row in sub.iterrows():
                add("animalclap", row.get("scientific_name", ""), row.get("common_name", ""), row.get("class", ""))

    # InsectSet459 metadata
    if "insectset" in want:
        ins_meta_dir = cfg.bronze_dir / "insectset" / "meta"
        for csv_path in sorted(ins_meta_dir.glob("*.csv")):
            try:
                df = pd.read_csv(csv_path, dtype=str, low_memory=False)
            except Exception:
                continue
            sp_col = next((c for c in ("scientific_name", "species_name", "species", "label") if c in df.columns), None)
            if sp_col:
                for sp in df[sp_col].dropna().unique()[:600]:
                    add("insectset", str(sp).replace("_", " "), "", "Insecta")

    # BirdCLEF metadata (auxiliary birds only, top 100)
    bc_meta = cfg.bronze_dir / "birdclef" / "meta" / "train_metadata.csv"
    if "birdclef" in want and bc_meta.exists():
        df = pd.read_csv(bc_meta, usecols=lambda c: c in ("scientific_name", "common_name", "primary_label"), dtype=str)
        if "scientific_name" in df.columns:
            top = df.groupby("scientific_name").size().sort_values(ascending=False).head(100).index
            sub = df[df["scientific_name"].isin(top)].drop_duplicates(subset=["scientific_name"])
            for _, row in sub.iterrows():
                add("birdclef", row.get("scientific_name", ""), row.get("common_name", ""), "Aves")

    return list(items.values())


def run_names(
    cfg: Config,
    *,
    sources: list[str] | None = None,
    limit: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run GBIF species matching and write names.parquet + review/name_flags.csv."""
    log = JsonlLogger(cfg.logs_dir / "names.jsonl", cfg.secret_values())
    client = make_client(cfg, log)
    candidates = collect_candidate_names(cfg, sources)
    if limit is not None:
        candidates = candidates[:limit]

    rows: list[dict[str, Any]] = []
    for src, sci, common, exp_cls in candidates:
        payload = gbif_match_cached(cfg, client, sci)
        rows.append(match_row_from_payload(src, sci, common, exp_cls, payload))

    df = pd.DataFrame(rows)
    out_parquet = cfg.bronze_dir / "names" / "matched_names.parquet"
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_parquet, index=False)

    # Build/merge review/name_flags.csv preserving any existing human decisions
    flags_path = cfg.review_dir / "name_flags.csv"
    flags_path.parent.mkdir(parents=True, exist_ok=True)
    existing_decisions: dict[tuple[str, str], dict[str, str]] = {}
    if flags_path.exists():
        try:
            old = pd.read_csv(flags_path, dtype=str).fillna("")
            for _, r in old.iterrows():
                if r.get("decision"):
                    existing_decisions[(r["source"], r["source_name"])] = {
                        "decision": r.get("decision", ""),
                        "override_key": r.get("override_key", ""),
                        "reviewer": r.get("reviewer", ""),
                        "note": r.get("note", ""),
                    }
        except Exception:
            pass

    flagged_df = df[df["flagged"]].copy() if not df.empty else df.copy()
    if not flagged_df.empty:
        decs, ovs, revs, notes = [], [], [], []
        for _, r in flagged_df.iterrows():
            prev = existing_decisions.get((str(r["source"]), str(r["source_name"])), {})
            decs.append(prev.get("decision", ""))
            ovs.append(prev.get("override_key", ""))
            revs.append(prev.get("reviewer", ""))
            notes.append(prev.get("note", ""))
        flagged_df["decision"] = decs
        flagged_df["override_key"] = ovs
        flagged_df["reviewer"] = revs
        flagged_df["note"] = notes
    else:
        for col in ("decision", "override_key", "reviewer", "note"):
            flagged_df[col] = pd.Series(dtype=str)
    flagged_df.to_csv(flags_path, index=False)
    log.info("names", "complete", total=len(df), flagged=len(flagged_df))
    return df, flagged_df


def load_name_lookup(cfg: Config) -> dict[str, dict[str, Any]]:
    """Return mapping from lower(source_name) -> resolved name dict."""
    p = cfg.bronze_dir / "names" / "matched_names.parquet"
    if not p.exists():
        return {}
    df = pd.read_parquet(p)
    overrides: dict[tuple[str, str], dict[str, str]] = {}
    flags_path = cfg.review_dir / "name_flags.csv"
    if flags_path.exists():
        fdf = pd.read_csv(flags_path, dtype=str).fillna("")
        for _, r in fdf.iterrows():
            overrides[(r.get("source", ""), r.get("source_name", ""))] = r.to_dict()

    out: dict[str, dict[str, Any]] = {}
    for _, r in df.iterrows():
        d = r.to_dict()
        ov = overrides.get((str(d.get("source", "")), str(d.get("source_name", ""))))
        if ov:
            dec = ov.get("decision", "").strip().lower()
            d["decision"] = dec
            if dec == "drop":
                continue
            if dec == "override" and ov.get("override_key", "").strip().isdigit():
                d["accepted_key"] = int(ov["override_key"].strip())
        out[str(d["source_name"]).strip().lower()] = d
    return out
