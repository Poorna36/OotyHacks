"""Phase 3 — Silver and gold layers: pandera validation, name matching, SHA-256 & pHash dedup, quarantine."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import imagehash
import numpy as np
import pandas as pd
import pandera.pandas as pa
from PIL import Image

from ooty_data.build.names import load_name_lookup
from ooty_data.build.taxonomy import enrich_dataframe_taxonomy, sort_taxonomic
from ooty_data.core.config import Config
from ooty_data.core.log import JsonlLogger
from ooty_data.core.manifest import VALID_ROLES, VALID_SPLITS, read_all_manifests

AUDIO_SOURCES = ("animalclap", "birdclef", "esc50", "gbif_sound", "insectset")
IMAGE_SOURCES = ("inat", "wcs", "small_animals", "swg")

SILVER_BRONZE_SCHEMA = pa.DataFrameSchema(
    {
        "source": pa.Column(str, nullable=False),
        "item_id": pa.Column(str, nullable=False),
        "role": pa.Column(str, checks=pa.Check.isin(sorted(VALID_ROLES)), nullable=False),
        "split": pa.Column(str, checks=pa.Check.isin(sorted(VALID_SPLITS)), nullable=False),
        "local_path": pa.Column(str, checks=pa.Check.str_length(min_value=1), nullable=False),
        "sha256": pa.Column(str, checks=pa.Check.str_length(min_value=8), nullable=False),
        "licence": pa.Column(str, checks=pa.Check.str_length(min_value=1), nullable=False),
        "attribution": pa.Column(str, checks=pa.Check.str_length(min_value=1), nullable=False),
    },
    coerce=True,
    strict=False,
)


def _compute_phash_int(path: Path) -> tuple[str, int] | None:
    try:
        with Image.open(path) as img:
            h = imagehash.phash(img.convert("RGB"))
            hex_str = str(h)
            return hex_str, int(hex_str, 16)
    except Exception:
        return None


def deduplicate_sha256(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Deduplicate by sha256.

    - Cross-split or cross-species sha256 duplicates: quarantine ALL copies so neither train nor test is tainted.
    - Same-split & same-species sha256 duplicates: keep first, quarantine extras.
    """
    if df.empty or "sha256" not in df.columns:
        return df.copy(), df.iloc[0:0].copy()

    keep_idx: list[int] = []
    quar_rows: list[dict[str, Any]] = []
    for sha, grp in df.groupby("sha256", sort=False):
        if not sha or len(grp) == 1:
            keep_idx.extend(grp.index.tolist())
            continue
        n_splits = grp["split"].nunique()
        n_species = grp["species_key"].fillna("").nunique()
        if n_splits > 1 or n_species > 1:
            for _, r in grp.iterrows():
                d = r.to_dict()
                d["quarantine_reason"] = "duplicate_sha256_cross_split_or_species"
                quar_rows.append(d)
        else:
            first_i = grp.index[0]
            keep_idx.append(first_i)
            for _, r in grp.iloc[1:].iterrows():
                d = r.to_dict()
                d["quarantine_reason"] = "duplicate_sha256_same_split"
                quar_rows.append(d)

    clean = df.loc[keep_idx].copy()
    quar = pd.DataFrame(quar_rows)
    return clean, quar


def resolve_group_leaks(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Quarantine rows where (species_key, group_id) spans >1 train/val/test split."""
    if df.empty or not {"species_key", "group_id", "split"}.issubset(df.columns):
        return df.copy(), df.iloc[0:0].copy()

    sub = df[df["split"].isin(["train", "val", "test"]) & (df["group_id"].fillna("").astype(str) != "")]
    if sub.empty:
        return df.copy(), df.iloc[0:0].copy()

    gc = sub.groupby(["species_key", "group_id"])["split"].nunique()
    bad_pairs = set(gc[gc > 1].index)
    if not bad_pairs:
        return df.copy(), df.iloc[0:0].copy()

    drop_idx: set[int] = set()
    quar_rows: list[dict[str, Any]] = []
    for sk, gid in sorted(bad_pairs):
        grp = sub[(sub["species_key"] == sk) & (sub["group_id"] == gid)]
        # Keep the split with the most rows (preferring train on tie), quarantine the rest
        counts = grp["split"].value_counts()
        keep_split = sorted(counts.index, key=lambda s: (-counts[s], 0 if s == "train" else 1, s))[0]
        for idx, r in grp.iterrows():
            if r["split"] != keep_split:
                drop_idx.add(int(idx))
                d = r.to_dict()
                d["quarantine_reason"] = "cross_split_group_leak"
                quar_rows.append(d)

    clean = df.drop(index=list(drop_idx)).copy()
    quar = pd.DataFrame(quar_rows)
    return clean, quar


def deduplicate_phash(
    df: pd.DataFrame,
    phash_ints: dict[int, int],
    *,
    max_dist: int = 4,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Deduplicate images with perceptual hash Hamming distance <= max_dist.

    Prioritizes keeping test/val rows untouched and quarantining train/other duplicates when
    a near-duplicate spans train and test; within same split, keeps first and quarantines extras.
    """
    if df.empty:
        return df.copy(), df.iloc[0:0].copy()

    # Order: test first, then val, then train, then none — so test/val are preserved and train dup is quarantined
    split_prio = {"test": 0, "val": 1, "train": 2, "none": 3}
    ordered_idx = sorted(df.index.tolist(), key=lambda i: (split_prio.get(str(df.at[i, "split"]), 9), i))

    kept_idx: list[int] = []
    kept_hashes: list[int] = []
    kept_splits: list[str] = []
    quar_rows: list[dict[str, Any]] = []

    kept_arr = np.empty(0, dtype=np.uint64)
    for idx in ordered_idx:
        h = phash_ints.get(idx)
        sp = str(df.at[idx, "split"])
        if h is None:
            kept_idx.append(idx)
            continue
        is_dup = False
        reason = ""
        if len(kept_hashes) > 0:
            # Vectorized XOR popcount over uint64
            xors = kept_arr ^ np.uint64(h)
            # Check bit_count via bytes lookup or Python loop only when coarse match
            for j, x in enumerate(xors.tolist()):
                if int(x).bit_count() <= max_dist:
                    is_dup = True
                    reason = (
                        "near_duplicate_phash_cross_split"
                        if kept_splits[j] != sp
                        else "near_duplicate_phash_same_split"
                    )
                    break
        if is_dup:
            d = df.loc[idx].to_dict()
            d["quarantine_reason"] = reason
            quar_rows.append(d)
        else:
            kept_idx.append(idx)
            kept_hashes.append(h)
            kept_splits.append(sp)
            kept_arr = np.array(kept_hashes, dtype=np.uint64)

    clean = df.loc[sorted(kept_idx)].copy()
    quar = pd.DataFrame(quar_rows)
    return clean, quar


def assign_esc50_fold_splits(cand: pd.DataFrame, esc_meta: Path) -> pd.DataFrame:
    """Assign ESC-50 fold-grouped splits (folds 1-3 -> train, 4 -> val, 5 -> test)."""
    if not esc_meta.exists() or cand.empty:
        return cand
    out = cand.copy()
    edf = pd.read_csv(esc_meta, dtype=str).fillna("")
    fold_split = {"1": "train", "2": "train", "3": "train", "4": "val", "5": "test"}
    esc_map = {
        str(er["filename"]).replace(".wav", ""): (
            fold_split.get(str(er["fold"]), "train"),
            str(er.get("src_file") or f"fold_{er['fold']}"),
        )
        for _, er in edf.iterrows()
    }
    is_esc = out["source"] == "esc50"
    if is_esc.any():
        for idx_e in out.index[is_esc]:
            iid = str(out.at[idx_e, "item_id"])
            if iid in esc_map:
                sp_v, grp_v = esc_map[iid]
                out.at[idx_e, "split"] = sp_v
                out.at[idx_e, "group_id"] = grp_v
    return out


def build_silver(cfg: Config, *, workers: int = 8) -> dict[str, Any]:
    """Validate bronze manifests with pandera, enrich names/taxonomy, deduplicate, and write silver parquets."""
    log = JsonlLogger(cfg.logs_dir / "silver.jsonl", cfg.secret_values())
    df = read_all_manifests(cfg.manifests_dir)
    media_df = df[df["source"].isin(AUDIO_SOURCES + IMAGE_SOURCES)].copy()
    media_df = media_df.reset_index(drop=True)

    quarantine_parts: list[pd.DataFrame] = []

    # 1. Status & file-existence gate + pandera validation
    ok_mask = media_df["status"].isin(["ok", "skipped"])
    bad_status = media_df[~ok_mask].copy()
    if not bad_status.empty:
        bad_status["quarantine_reason"] = "bronze_status_" + bad_status["status"].fillna("unknown").astype(str)
        quarantine_parts.append(bad_status)
    cand = media_df[ok_mask].copy().reset_index(drop=True)

    # Check disk existence and non-empty licence/sha256
    exists_mask = cand["local_path"].fillna("").astype(str).map(lambda p: bool(p) and cfg.resolve_path(p).exists())
    missing_disk = cand[~exists_mask].copy()
    if not missing_disk.empty:
        missing_disk["quarantine_reason"] = "missing_on_disk"
        quarantine_parts.append(missing_disk)
    cand = cand[exists_mask].copy().reset_index(drop=True)

    # Pandera lazy validation to quarantine any row-level schema violations
    valid_mask = pd.Series(True, index=cand.index)
    try:
        SILVER_BRONZE_SCHEMA.validate(cand, lazy=True)
    except pa.errors.SchemaErrors as exc:
        bad_indices = set()
        if exc.failure_cases is not None and "index" in exc.failure_cases.columns:
            for i_val in exc.failure_cases["index"].dropna().tolist():
                if isinstance(i_val, (int, np.integer)):
                    bad_indices.add(int(i_val))
        if bad_indices:
            bad_rows = cand.loc[sorted(bad_indices)].copy()
            bad_rows["quarantine_reason"] = "pandera_schema_error"
            quarantine_parts.append(bad_rows)
            valid_mask.loc[sorted(bad_indices)] = False
    cand = cand[valid_mask].copy().reset_index(drop=True)

    # 2. Enrich taxonomy & names
    name_lookup = load_name_lookup(cfg)
    cand = enrich_dataframe_taxonomy(cand, name_lookup, sci_col="scientific_name", src_col="source", id_col="item_id")

    # Assign ESC-50 fold-grouped splits (folds 1-3 -> train, 4 -> val, 5 -> test)
    cand = assign_esc50_fold_splits(cand, cfg.bronze_dir / "esc50" / "meta" / "esc50.csv")

    # Separate soundscapes from clip/image media
    sc_mask = cand["role"].isin(["soundscape_train", "soundscape_demo"])
    soundscapes = cand[sc_mask].copy().reset_index(drop=True)
    media = cand[~sc_mask].copy().reset_index(drop=True)

    # 3. Exact SHA-256 deduplication across all media
    media, q_sha = deduplicate_sha256(media)
    if not q_sha.empty:
        quarantine_parts.append(q_sha)

    # 4. Resolve any cross-source (species_key, group_id) leaks
    media, q_grp = resolve_group_leaks(media)
    if not q_grp.empty:
        quarantine_parts.append(q_grp)

    # Split audio vs images
    audio_df = media[media["source"].isin(AUDIO_SOURCES)].copy().reset_index(drop=True)
    image_df = media[media["source"].isin(IMAGE_SOURCES)].copy().reset_index(drop=True)

    # 5. Image perceptual hash (pHash <= 4) near-deduplication
    if not image_df.empty:
        paths = [cfg.resolve_path(str(p)) for p in image_df["local_path"]]
        with ThreadPoolExecutor(max_workers=workers) as ex:
            ph_results = list(ex.map(_compute_phash_int, paths))
        ph_hex = [r[0] if r is not None else "" for r in ph_results]
        ph_ints = {idx: r[1] for idx, r in zip(image_df.index, ph_results) if r is not None}
        image_df["phash"] = ph_hex
        image_df, q_ph = deduplicate_phash(image_df, ph_ints, max_dist=4)
        if not q_ph.empty:
            quarantine_parts.append(q_ph)

    # 6. Sort taxonomically & assert Phase 3 invariants
    if not audio_df.empty:
        audio_df = sort_taxonomic(audio_df).reset_index(drop=True)
    if not image_df.empty:
        image_df = sort_taxonomic(image_df).reset_index(drop=True)

    combined = pd.concat([audio_df, image_df], ignore_index=True)
    non_noise = combined[~combined["role"].isin(["noise", "soundscape_train", "soundscape_demo"])]
    sp_roles = non_noise.groupby("species_key")["role"].nunique()
    bad_roles = sp_roles[sp_roles > 1]
    if not bad_roles.empty:
        raise AssertionError(f"Species with multiple roles in silver: {list(bad_roles.index)}")

    sha_splits = combined[combined["split"].isin(["train", "val", "test"])].groupby("sha256")["split"].nunique()
    if (sha_splits > 1).any():
        raise AssertionError("Cross-split SHA-256 duplicates remain in silver")

    cfg.silver_dir.mkdir(parents=True, exist_ok=True)
    audio_df.to_parquet(cfg.silver_dir / "media_audio.parquet", index=False)
    image_df.to_parquet(cfg.silver_dir / "media_images.parquet", index=False)
    soundscapes.to_parquet(cfg.silver_dir / "soundscapes.parquet", index=False)

    quarantine_df = pd.concat(quarantine_parts, ignore_index=True) if quarantine_parts else pd.DataFrame(columns=["item_id", "quarantine_reason"])
    quarantine_df.to_parquet(cfg.silver_dir / "quarantine.parquet", index=False)

    summary = {
        "audio_rows": int(len(audio_df)),
        "image_rows": int(len(image_df)),
        "soundscape_rows": int(len(soundscapes)),
        "quarantined_rows": int(len(quarantine_df)),
        "quarantine_by_reason": quarantine_df["quarantine_reason"].value_counts().to_dict() if not quarantine_df.empty else {},
        "audio_by_role_split": audio_df.groupby(["role", "split"]).size().to_dict() if not audio_df.empty else {},
        "image_by_role_split": image_df.groupby(["role", "split"]).size().to_dict() if not image_df.empty else {},
    }
    # Convert tuple keys for JSON serialization
    summary["audio_by_role_split"] = {f"{k[0]}:{k[1]}": int(v) for k, v in summary["audio_by_role_split"].items()}
    summary["image_by_role_split"] = {f"{k[0]}:{k[1]}": int(v) for k, v in summary["image_by_role_split"].items()}
    (cfg.silver_dir / "silver_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    log.info("silver", "built", **{k: v for k, v in summary.items() if isinstance(v, int)})
    return summary
