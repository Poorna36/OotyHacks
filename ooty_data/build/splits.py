"""Deterministic species and grouped clip/frame split builder (E1b).

Pure functions implement the algorithm in dataExtraction/04-names-and-splits.md.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ooty_data.build.taxonomy import sort_taxonomic
from ooty_data.core.config import Config, sanitize_slug
from ooty_data.core.log import JsonlLogger, utc_now_iso
from ooty_data.core.manifest import write_plan


def _matches_any_token(name: str, tokens: list[str]) -> bool:
    low = (name or "").strip().lower()
    for t in tokens:
        tl = t.strip().lower()
        if not tl:
            continue
        if low == tl or low.startswith(tl + " ") or tl in low.split():
            return True
    return False


def assign_groups_to_splits(
    group_counts: dict[str, int],
    ratios: tuple[float, float, float] = (0.6, 0.2, 0.2),
) -> dict[str, str]:
    """Greedily assign whole groups (largest first) to train/val/test to match ratios."""
    total = sum(group_counts.values())
    if total == 0:
        return {}
    targets = {
        "train": total * ratios[0],
        "val": total * ratios[1],
        "test": total * ratios[2],
    }
    current = {"train": 0, "val": 0, "test": 0}
    assignment: dict[str, str] = {}
    # Sort largest group first, break ties deterministically by group id
    for gid, cnt in sorted(group_counts.items(), key=lambda kv: (-kv[1], kv[0])):
        # Pick split with largest remaining deficit; ensure train gets first group if total >= 1
        best_split = max(
            ("train", "val", "test"),
            key=lambda s: (targets[s] - current[s], s == "train", s == "val"),
        )
        assignment[gid] = best_split
        current[best_split] += cnt
    return assignment


def build_image_roles(splits_cfg: dict[str, Any]) -> dict[str, str]:
    """Return mapping of lowercase scientific_name/genus -> role from images config."""
    img = splits_cfg.get("images", {})
    roles: dict[str, str] = {}
    for entry in img.get("known_wcs", []) or []:
        roles[str(entry["scientific"]).strip().lower()] = "known"
    for entry in img.get("known_inat", []) or []:
        roles[str(entry["scientific"]).strip().lower()] = "known"
    for entry in img.get("val_unknown", []) or []:
        roles[str(entry["scientific"]).strip().lower()] = "val_unknown"
    for entry in img.get("test_unknown", []) or []:
        roles[str(entry["scientific"]).strip().lower()] = "test_unknown"
    for entry in img.get("discovery_demo", []) or []:
        roles[str(entry["scientific"]).strip().lower()] = "discovery_demo"
    return roles


def build_audio_species_splits(
    species_df: pd.DataFrame,
    splits_cfg: dict[str, Any],
    *,
    seed: int = 2026,
    image_roles: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Assign each audio species exactly one role: known, val_unknown, test_unknown, aux, discovery_demo, or none.

    Enforces:
    - Target classes Amphibia, Mammalia, Insecta; Chiroptera excluded.
    - reserved_only_classes (Reptilia) kept ONLY if matching reserved_test_unknown (e.g. Hemidactylus).
    - Birds (Aves) are aux ONLY.
    - Image roles come first and are never overridden.
    - Shared known species prioritized.
    - Reserved Indian test-unknowns kept.
    - val_unknown genus-disjoint from test_unknown.
    - aux genus-disjoint from val_unknown U test_unknown.
    """
    rng = np.random.default_rng(seed)
    aud = splits_cfg.get("audio", {})
    target_classes = set(aud.get("classes", ["Amphibia", "Mammalia", "Insecta"]))
    exclude_orders = set(aud.get("exclude_orders", ["Chiroptera"]))
    reserved_only_classes = set(aud.get("reserved_only_classes", ["Reptilia"]))
    shared_known = [s.strip() for s in aud.get("shared_known", []) or []]
    reserved_tu = [s.strip() for s in aud.get("reserved_test_unknown", []) or []]
    wg_families = set(aud.get("wg_families", []) or [])

    known_cfg = aud.get("known", {})
    quotas: dict[str, int] = dict(known_cfg.get("quotas", {"Amphibia": 12, "Mammalia": 10, "Insecta": 8}))
    min_clips = int(known_cfg.get("min_clips", 25))
    min_groups = int(known_cfg.get("min_groups", 3))
    unk_min_clips = int(aud.get("unknown_candidate", {}).get("min_clips", 5))
    tu_near_target = int(aud.get("test_unknown", {}).get("near", 6))
    tu_far_target = int(aud.get("test_unknown", {}).get("far", 6))
    vu_near_target = int(aud.get("val_unknown", {}).get("near", 2))
    vu_far_target = int(aud.get("val_unknown", {}).get("far", 2))
    aux_birds_max = int(aud.get("aux", {}).get("birds_max_species", 60))
    aux_other_max = int(aud.get("aux", {}).get("other_max_species", 20))

    img_roles = image_roles if image_roles is not None else build_image_roles(splits_cfg)

    df = species_df.copy()
    if df.empty:
        return pd.DataFrame(columns=["species_key", "scientific_name", "class", "order", "family", "genus", "n_clips", "n_groups", "n_india", "role", "unknown_kind"])

    for col in ("species_key", "scientific_name", "class", "order", "family", "genus"):
        if col not in df.columns:
            df[col] = ""
        df[col] = df[col].fillna("").astype(str)
    for col in ("n_clips", "n_groups", "n_india"):
        if col not in df.columns:
            df[col] = 0
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)

    # Hard exclusion: bats (Chiroptera)
    df = df[~df["order"].str.lower().isin({o.lower() for o in exclude_orders})].copy()

    # Keep only target classes, Aves (for aux), or reserved_only_classes matching reserved_test_unknown
    def _class_allowed(row: pd.Series) -> bool:
        cls = row["class"]
        if cls in target_classes or cls == "Aves":
            return True
        if cls in reserved_only_classes:
            return _matches_any_token(row["scientific_name"], reserved_tu) or _matches_any_token(row["genus"], reserved_tu)
        return False

    df = df[df.apply(_class_allowed, axis=1)].copy()
    df = df.sort_values("species_key").reset_index(drop=True)

    roles: dict[str, str] = {sk: "none" for sk in df["species_key"]}
    unk_kind: dict[str, str] = {sk: "" for sk in df["species_key"]}

    def _is_img_role(row: pd.Series) -> str | None:
        sci_l = row["scientific_name"].strip().lower()
        gen_l = row["genus"].strip().lower()
        if sci_l in img_roles:
            return img_roles[sci_l]
        if gen_l in img_roles:
            return img_roles[gen_l]
        # Handle synonym aliases in shared_known/image_roles (e.g. Muntiacus vaginalis <-> Muntiacus muntjak)
        for k, v in img_roles.items():
            if k and (k == row["species_key"].replace("_", " ")):
                return v
        return None

    # Step 0: Pinned audio roles (if configured in splits.yaml)
    pinned_known = [str(s).strip() for s in (aud.get("known", {}).get("pinned") or []) if str(s).strip()]
    pinned_vu = [str(s).strip() for s in (aud.get("val_unknown", {}).get("pinned") or []) if str(s).strip()]
    pinned_tu = [str(s).strip() for s in (aud.get("test_unknown", {}).get("pinned") or []) if str(s).strip()]
    by_sk = {str(r["species_key"]): r for _, r in df.iterrows()}

    for sk in pinned_known:
        r = by_sk.get(sk)
        if r is None:
            raise ValueError(f"Pinned known audio species '{sk}' not found in metadata")
        if int(r["n_clips"]) < min_clips or int(r["n_groups"]) < min_groups:
            raise ValueError(
                f"Pinned known audio species '{sk}' failed minimum (clips={r['n_clips']}<{min_clips} or groups={r['n_groups']}<{min_groups})"
            )
        roles[sk] = "known"

    for sk in pinned_tu:
        r = by_sk.get(sk)
        if r is None or int(r["n_clips"]) < 1:
            raise ValueError(f"Pinned test_unknown audio species '{sk}' missing or has 0 clips")
        roles[sk] = "test_unknown"

    vu_min_clips_cfg = int(aud.get("val_unknown", {}).get("min_clips", unk_min_clips))
    for sk in pinned_vu:
        r = by_sk.get(sk)
        if r is None or int(r["n_clips"]) < vu_min_clips_cfg:
            n_c = 0 if r is None else int(r["n_clips"])
            raise ValueError(f"Pinned val_unknown audio species '{sk}' failed minimum (clips={n_c}<{vu_min_clips_cfg})")
        roles[sk] = "val_unknown"

    # Pre-assign image-defined roles (Image roles come first; never propagate image val_unknown to audio!)
    for _, row in df.iterrows():
        sk = row["species_key"]
        if roles[sk] != "none" or row["class"] == "Aves":
            continue
        ir = _is_img_role(row)
        if ir == "known":
            if row["n_clips"] >= min_clips and row["n_groups"] >= min_groups:
                roles[sk] = "known"
            elif row["n_clips"] > 0:
                roles[sk] = "discovery_demo"  # few clips, never unknown/aux
        elif ir == "test_unknown":
            if row["n_clips"] >= 1:
                roles[sk] = "test_unknown"
        elif ir == "discovery_demo":
            roles[sk] = "discovery_demo"

    # Step 2: Shared known species first (if audio-eligible and not already locked differently)
    for _, row in df.iterrows():
        sk = row["species_key"]
        if roles[sk] != "none" or row["class"] not in target_classes:
            continue
        if _matches_any_token(row["scientific_name"], shared_known):
            if row["n_clips"] >= min_clips and row["n_groups"] >= min_groups:
                roles[sk] = "known"

    # Step 3: Reserve Indian / WG test-unknowns (unless already locked as image-known/val_unknown)
    for _, row in df.iterrows():
        sk = row["species_key"]
        if roles[sk] != "none":
            continue
        if row["class"] in target_classes or row["class"] in reserved_only_classes:
            if _matches_any_token(row["scientific_name"], reserved_tu) or _matches_any_token(row["genus"], reserved_tu):
                if row["n_clips"] >= 1:
                    roles[sk] = "test_unknown"
                    if row["class"] in reserved_only_classes:
                        unk_kind[sk] = "far"

    # Step 4: Fill known class quotas (prefer WG families, then n_clips desc, species_key asc)
    for cls, quota in quotas.items():
        already = sum(1 for _, r in df.iterrows() if r["class"] == cls and roles[r["species_key"]] == "known")
        need = max(0, int(quota) - already)
        if need <= 0:
            continue
        cands = []
        for _, r in df.iterrows():
            sk = r["species_key"]
            if roles[sk] != "none" or r["class"] != cls:
                continue
            if _is_img_role(r) is not None:
                continue
            if r["n_clips"] >= min_clips and r["n_groups"] >= min_groups:
                is_wg = 1 if r["family"] in wg_families else 0
                cands.append((-is_wg, -int(r["n_clips"]), sk))
        cands.sort()
        for _, _, sk in cands[:need]:
            roles[sk] = "known"

    known_df = df[df["species_key"].map(roles) == "known"]
    known_genera = {g for g in known_df["genus"] if g}
    known_families = {f for f in known_df["family"] if f}

    # Classify already-assigned test_unknowns as near/far
    for _, r in df.iterrows():
        sk = r["species_key"]
        if roles[sk] == "test_unknown" and not unk_kind[sk]:
            if r["class"] in reserved_only_classes:
                unk_kind[sk] = "far"
            elif (r["genus"] and r["genus"] in known_genera) or (r["family"] and r["family"] in known_families):
                unk_kind[sk] = "near"
            else:
                unk_kind[sk] = "far"

    # Step 5: Fill remaining test_unknowns (near and far)
    def _pick_unknowns(kind: str, target: int, role_name: str, *, exclude_genera: set[str], non_indian: bool) -> None:
        current_cnt = sum(1 for sk, rname in roles.items() if rname == role_name and unk_kind[sk] == kind)
        need = max(0, target - current_cnt)
        if need <= 0:
            return
        pool = []
        for _, r in df.iterrows():
            sk = r["species_key"]
            if roles[sk] != "none" or r["class"] not in target_classes:
                continue
            if _is_img_role(r) is not None:
                continue
            if r["n_clips"] < unk_min_clips:
                continue
            if non_indian and int(r["n_india"]) > 0:
                continue
            gen = r["genus"]
            if gen and gen in exclude_genera:
                continue
            is_near = (gen and gen in known_genera) or (r["family"] and r["family"] in known_families)
            if (kind == "near" and is_near) or (kind == "far" and not is_near):
                pool.append((sk, r["family"]))
        if not pool:
            return
        order = rng.permutation(len(pool))
        used_fams = {df.loc[df["species_key"] == sk, "family"].iloc[0] for sk, rn in roles.items() if rn == role_name}
        chosen: list[str] = []
        # Pass 1: distinct families
        for idx in order:
            sk, fam = pool[int(idx)]
            if len(chosen) >= need:
                break
            if fam and fam not in used_fams:
                chosen.append(sk)
                used_fams.add(fam)
        # Pass 2: fill remainder if needed
        if len(chosen) < need:
            chosen_set = set(chosen)
            for idx in order:
                sk, _ = pool[int(idx)]
                if len(chosen) >= need:
                    break
                if sk not in chosen_set:
                    chosen.append(sk)
                    chosen_set.add(sk)
        for sk in chosen:
            roles[sk] = role_name
            unk_kind[sk] = kind

    if not pinned_tu:
        _pick_unknowns("near", tu_near_target, "test_unknown", exclude_genera=set(), non_indian=False)
        _pick_unknowns("far", tu_far_target, "test_unknown", exclude_genera=set(), non_indian=False)

    # Step 6: Fill val_unknowns (genus-disjoint from test_unknown, non-Indian, 2 near + 2 far covering required classes)
    vu_cfg = aud.get("val_unknown", {})
    vu_quotas: dict[str, int] = dict(vu_cfg.get("quotas") or {})
    vu_req_classes: list[str] = list(vu_cfg.get("require_classes") or [])
    vu_min_clips = int(vu_cfg.get("min_clips", unk_min_clips))
    vu_select_max = str(vu_cfg.get("select_by", "")).lower() == "max_clips"
    tu_genera = {r["genus"] for _, r in df.iterrows() if roles[r["species_key"]] == "test_unknown" and r["genus"]}
    for _, r in df.iterrows():
        sk = r["species_key"]
        if roles[sk] == "val_unknown" and not unk_kind[sk]:
            is_near = (r["genus"] and r["genus"] in known_genera) or (r["family"] and r["family"] in known_families)
            unk_kind[sk] = "near" if is_near else "far"
    if pinned_vu:
        pass
    elif vu_req_classes:
        from itertools import combinations

        cands_vu: list[dict[str, Any]] = []
        for _, r in df.iterrows():
            sk = r["species_key"]
            if roles[sk] != "none" or r["class"] not in target_classes:
                continue
            if _is_img_role(r) is not None:
                continue
            if int(r["n_clips"]) < vu_min_clips:
                continue
            if int(r["n_india"]) > 0:
                continue
            gen = r["genus"]
            if gen and gen in tu_genera:
                continue
            is_near = (gen and gen in known_genera) or (r["family"] and r["family"] in known_families)
            cands_vu.append(
                {
                    "sk": sk,
                    "cls": r["class"],
                    "fam": r["family"],
                    "gen": gen,
                    "n": int(r["n_clips"]),
                    "kind": "near" if is_near else "far",
                }
            )
        # Keep top candidates per (cls, kind) for exact combinatorial search
        shortlist: list[dict[str, Any]] = []
        for cls in sorted(target_classes):
            for kind in ("near", "far"):
                grp = [c for c in cands_vu if c["cls"] == cls and c["kind"] == kind]
                grp.sort(key=lambda c: (-c["n"], c["sk"]))
                shortlist.extend(grp[:8])
        need_total = vu_near_target + vu_far_target
        req_set = set(vu_req_classes)
        best_combo = None
        best_score = None
        for combo in combinations(shortlist, need_total):
            n_near = sum(1 for c in combo if c["kind"] == "near")
            n_far = sum(1 for c in combo if c["kind"] == "far")
            if n_near != vu_near_target or n_far != vu_far_target:
                continue
            if not req_set.issubset({c["cls"] for c in combo}):
                continue
            # Prefer distinct genera (required) and distinct families, then max total clips (and min clips balanced)
            gens = [c["gen"] for c in combo if c["gen"]]
            if len(gens) != len(set(gens)):
                continue
            n_fams = len({c["fam"] for c in combo if c["fam"]})
            min_n = min(c["n"] for c in combo)
            sum_n = sum(c["n"] for c in combo)
            score = (n_fams, sum_n, min_n, tuple(sorted(c["sk"] for c in combo)))
            if best_score is None or score > best_score:
                best_score = score
                best_combo = combo
        if best_combo:
            for c in best_combo:
                roles[c["sk"]] = "val_unknown"
                unk_kind[c["sk"]] = c["kind"]
        else:
            _pick_unknowns("near", vu_near_target, "val_unknown", exclude_genera=tu_genera, non_indian=True)
            _pick_unknowns("far", vu_far_target, "val_unknown", exclude_genera=tu_genera, non_indian=True)
    elif vu_quotas:
        for cls, quota in vu_quotas.items():
            already = sum(1 for _, r in df.iterrows() if r["class"] == cls and roles[r["species_key"]] == "val_unknown")
            need = max(0, int(quota) - already)
            if need <= 0:
                continue
            pool = []
            for _, r in df.iterrows():
                sk = r["species_key"]
                if roles[sk] != "none" or r["class"] != cls:
                    continue
                if _is_img_role(r) is not None:
                    continue
                if int(r["n_clips"]) < vu_min_clips:
                    continue
                if int(r["n_india"]) > 0:
                    continue
                gen = r["genus"]
                if gen and gen in tu_genera:
                    continue
                is_near = (gen and gen in known_genera) or (r["family"] and r["family"] in known_families)
                pool.append((sk, r["family"], int(r["n_clips"]), "near" if is_near else "far"))
            if not pool:
                continue
            if vu_select_max:
                pool.sort(key=lambda t: (-t[2], t[0]))
            else:
                order = rng.permutation(len(pool))
                pool = [pool[int(i)] for i in order]
            used_fams = {df.loc[df["species_key"] == sk, "family"].iloc[0] for sk, rn in roles.items() if rn == "val_unknown"}
            chosen_vu: list[tuple[str, str]] = []
            for sk, fam, _, kind in pool:
                if len(chosen_vu) >= need:
                    break
                if fam and fam in used_fams:
                    continue
                chosen_vu.append((sk, kind))
                if fam:
                    used_fams.add(fam)
            if len(chosen_vu) < need:
                seen_sk = {sk for sk, _ in chosen_vu}
                for sk, _, _, kind in pool:
                    if len(chosen_vu) >= need:
                        break
                    if sk not in seen_sk:
                        chosen_vu.append((sk, kind))
                        seen_sk.add(sk)
            for sk, kind in chosen_vu:
                roles[sk] = "val_unknown"
                unk_kind[sk] = kind
    else:
        _pick_unknowns("near", vu_near_target, "val_unknown", exclude_genera=tu_genera, non_indian=True)
        _pick_unknowns("far", vu_far_target, "val_unknown", exclude_genera=tu_genera, non_indian=True)

    # Step 7: Auxiliary outliers (genus-disjoint from val_unknown U test_unknown)
    aux_exclude_sp = {s.strip().lower() for s in aud.get("aux", {}).get("exclude_species", []) or []}
    unk_genera = {
        r["genus"].strip().lower()
        for _, r in df.iterrows()
        if roles[r["species_key"]] in ("val_unknown", "test_unknown") and r["genus"]
    }
    bird_cands = []
    other_cands = []
    for _, r in df.iterrows():
        sk = r["species_key"]
        if roles[sk] != "none":
            continue
        if sk.strip().lower() in aux_exclude_sp or r["scientific_name"].strip().lower() in aux_exclude_sp:
            continue
        if _is_img_role(r) is not None:
            continue
        if r["genus"] and r["genus"].strip().lower() in unk_genera:
            continue
        if r["n_clips"] < 5:
            continue
        if r["class"] == "Aves":
            bird_cands.append((-int(r["n_clips"]), sk))
        elif r["class"] in ("Insecta", "Amphibia"):
            other_cands.append((-int(r["n_clips"]), sk))
    bird_cands.sort()
    other_cands.sort()
    for _, sk in bird_cands[:aux_birds_max]:
        roles[sk] = "aux"
    for _, sk in other_cands[:aux_other_max]:
        roles[sk] = "aux"

    df["role"] = df["species_key"].map(roles)
    df["unknown_kind"] = df["species_key"].map(unk_kind)
    return df


def select_clips_round_robin(
    clips_df: pd.DataFrame,
    cap: int,
    *,
    group_col: str = "group_id",
    quality_col: str = "quality_grade",
    duration_col: str = "duration_s",
    max_duration_s: float = 60.0,
    max_per_group: int | None = None,
) -> pd.DataFrame:
    """Order by research-grade first, duration <= max_duration_s, round-robin across groups, up to cap."""
    if clips_df.empty or cap <= 0:
        return clips_df.iloc[0:0].copy()
    df = clips_df.copy()
    df["_q_rank"] = (df[quality_col].fillna("").str.lower() != "research").astype(int) if quality_col in df.columns else 0
    if duration_col in df.columns:
        d = pd.to_numeric(df[duration_col], errors="coerce").fillna(30.0)
        df["_d_rank"] = (d > max_duration_s).astype(int)
    else:
        df["_d_rank"] = 0
    df["_gid"] = df[group_col].fillna("unknown").astype(str) if group_col in df.columns else "unknown"
    df["_id"] = df["item_id"].astype(str)
    df = df.sort_values(["_q_rank", "_d_rank", "_gid", "_id"]).reset_index(drop=True)

    buckets: dict[str, list[int]] = defaultdict(list)
    for idx, gid in zip(df.index, df["_gid"]):
        if max_per_group is None or len(buckets[gid]) < max_per_group:
            buckets[gid].append(int(idx))

    chosen: list[int] = []
    # Preserve deterministic group order (largest bucket first, then gid)
    group_order = sorted(buckets.keys(), key=lambda g: (-len(buckets[g]), g))
    ptr = {g: 0 for g in group_order}
    while len(chosen) < cap:
        progressed = False
        for g in group_order:
            p = ptr[g]
            if p < len(buckets[g]):
                chosen.append(buckets[g][p])
                ptr[g] = p + 1
                progressed = True
                if len(chosen) >= cap:
                    break
        if not progressed:
            break
    out = df.loc[chosen].drop(columns=["_q_rank", "_d_rank", "_gid", "_id"]).copy()
    return out


def compute_split_hash(rows: list[tuple[str, str, str, str, str]]) -> str:
    """SHA-256 of sorted (species_key, role, modality, item_id, split) tuples."""
    norm = sorted((str(a), str(b), str(c), str(d), str(e)) for a, b, c, d, e in rows)
    h = hashlib.sha256()
    for tup in norm:
        h.update("\t".join(tup).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def select_coco_frames(
    images: list[dict[str, Any]],
    annotations: list[dict[str, Any]],
    categories: dict[int, str],
    species_map: dict[str, dict[str, Any]],
    *,
    max_per_seq: int = 2,
    cap_default: int = 150,
    seed: int = 2026,
    source_name: str = "wcs",
    night_hours: tuple[int, int] = (19, 5),
    empty_day_cap: int = 300,
    empty_night_cap: int = 300,
    location_split: tuple[float, float, float] = (0.6, 0.2, 0.2),
) -> list[dict[str, Any]]:
    """Select camera-trap frames per species with human exclusion, seq cap, and location-grouped splits."""
    rng = np.random.default_rng(seed)
    ann_by_img: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ann in annotations:
        ann_by_img[str(ann["image_id"])].append(ann)

    # Identify human category IDs
    human_cat_ids = {cid for cid, cname in categories.items() if "human" in cname.lower() or "person" in cname.lower() or "people" in cname.lower()}

    by_species: dict[str, list[dict[str, Any]]] = defaultdict(list)
    empty_day: list[dict[str, Any]] = []
    empty_night: list[dict[str, Any]] = []

    for img in images:
        iid = str(img["id"])
        anns = ann_by_img.get(iid, [])
        if any(int(a.get("category_id", -1)) in human_cat_ids for a in anns):
            continue  # privacy: exclude human frames
        if not anns:
            continue
        cat_names = [categories.get(int(a.get("category_id", -1)), "") for a in anns]
        cat_names_low = [c.lower().strip() for c in cat_names]
        # Skip if any human label slipped through
        if any(c in ("human", "person", "people") for c in cat_names_low):
            continue

        if all(c == "empty" or c == "" for c in cat_names_low):
            dt = str(img.get("datetime") or img.get("date_captured") or "")
            hour = None
            if len(dt) >= 13:
                try:
                    hour = int(dt[11:13])
                except ValueError:
                    hour = None
            if hour is not None and (hour >= night_hours[0] or hour < night_hours[1]):
                empty_night.append(img)
            elif hour is not None:
                empty_day.append(img)
            continue

        for cname in sorted(set(cat_names_low)):
            if cname in species_map:
                by_species[cname].append({**img, "_cat": cname, "_anns": anns})

    planned: list[dict[str, Any]] = []

    def _round_robin_seq_capped(rows: list[dict[str, Any]], cap: int) -> list[dict[str, Any]]:
        if not rows or cap <= 0:
            return []
        seq_counts: dict[str, int] = defaultdict(int)
        by_loc: dict[str, list[dict[str, Any]]] = defaultdict(list)
        # Deterministic shuffle within groups
        order = rng.permutation(len(rows))
        for idx in order:
            r = rows[int(idx)]
            loc = str(r.get("location") or r.get("site") or "unknown")
            by_loc[loc].append(r)
        locs = sorted(by_loc.keys())
        ptrs = {loc: 0 for loc in locs}
        chosen: list[dict[str, Any]] = []
        while len(chosen) < cap:
            progressed = False
            for loc in locs:
                while ptrs[loc] < len(by_loc[loc]):
                    cand = by_loc[loc][ptrs[loc]]
                    ptrs[loc] += 1
                    seq = str(cand.get("seq_id") or cand["id"])
                    if seq_counts[seq] >= max_per_seq:
                        continue
                    seq_counts[seq] += 1
                    chosen.append(cand)
                    progressed = True
                    break
                if len(chosen) >= cap:
                    break
            if not progressed:
                break
        return chosen

    # Group matched frames by target species_key so multiple category strings share ONE cap
    by_sp_key: dict[str, list[dict[str, Any]]] = defaultdict(list)
    spec_by_key: dict[str, dict[str, Any]] = {}
    for cname, spec in species_map.items():
        skey = str(spec["key"])
        spec_by_key.setdefault(skey, spec)
        by_sp_key[skey].extend(by_species.get(cname, []))

    for skey, spec in sorted(spec_by_key.items()):
        cap = int(spec.get("cap", cap_default))
        role = str(spec["role"])
        # Deduplicate frames if an image carried two synonym category tags
        seen_ids: set[str] = set()
        deduped: list[dict[str, Any]] = []
        for row in by_sp_key.get(skey, []):
            rid = str(row["id"])
            if rid not in seen_ids:
                seen_ids.add(rid)
                deduped.append(row)
        picked = _round_robin_seq_capped(deduped, cap)
        loc_counts: dict[str, int] = defaultdict(int)
        for p in picked:
            loc_counts[str(p.get("location") or "unknown")] += 1
        if role in ("test_unknown", "herp_trap_test"):
            loc_split = {loc: "test" for loc in loc_counts}
        elif role == "val_unknown":
            loc_split = {loc: "val" for loc in loc_counts}
        elif role == "known":
            loc_split = assign_groups_to_splits(loc_counts, location_split)
        else:
            loc_split = {loc: "none" for loc in loc_counts}

        for p in picked:
            loc = str(p.get("location") or "unknown")
            bbox = None
            for a in p.get("_anns", []):
                if "bbox" in a and a["bbox"]:
                    bbox = a["bbox"]
                    break
            planned.append(
                {
                    "source": source_name,
                    "item_id": str(p["id"]),
                    "file_name": str(p.get("file_name") or ""),
                    "species_raw": str(p.get("_cat") or skey),
                    "species_key": skey,
                    "scientific_name": str(spec["scientific"]),
                    "role": role,
                    "split": loc_split.get(loc, "none"),
                    "unknown_kind": str(spec.get("kind", "")),
                    "location_id": loc,
                    "group_id": loc,
                    "recorded_at": str(p.get("datetime") or p.get("date_captured") or ""),
                    "seq_id": str(p.get("seq_id") or ""),
                    "frame_num": p.get("frame_num"),
                    "bbox_json": json.dumps(bbox) if bbox is not None else "",
                    "is_night_empty": False,
                }
            )

    # Empty frames (noise)
    if empty_day_cap > 0 and empty_day:
        picked_day = _round_robin_seq_capped(empty_day, empty_day_cap)
        loc_counts = defaultdict(int)
        for p in picked_day:
            loc_counts[str(p.get("location") or "unknown")] += 1
        loc_split = assign_groups_to_splits(loc_counts, location_split)
        for p in picked_day:
            loc = str(p.get("location") or "unknown")
            planned.append(
                {
                    "source": source_name,
                    "item_id": str(p["id"]),
                    "file_name": str(p.get("file_name") or ""),
                    "species_raw": "empty",
                    "species_key": "empty_day",
                    "scientific_name": "empty",
                    "role": "noise",
                    "split": loc_split.get(loc, "none"),
                    "unknown_kind": "empty_day",
                    "location_id": loc,
                    "group_id": loc,
                    "recorded_at": str(p.get("datetime") or p.get("date_captured") or ""),
                    "seq_id": str(p.get("seq_id") or ""),
                    "frame_num": p.get("frame_num"),
                    "bbox_json": "",
                    "is_night_empty": False,
                }
            )
    if empty_night_cap > 0 and empty_night:
        picked_night = _round_robin_seq_capped(empty_night, empty_night_cap)
        loc_counts = defaultdict(int)
        for p in picked_night:
            loc_counts[str(p.get("location") or "unknown")] += 1
        loc_split = assign_groups_to_splits(loc_counts, location_split)
        for p in picked_night:
            loc = str(p.get("location") or "unknown")
            planned.append(
                {
                    "source": source_name,
                    "item_id": str(p["id"]),
                    "file_name": str(p.get("file_name") or ""),
                    "species_raw": "empty",
                    "species_key": "empty_night",
                    "scientific_name": "empty",
                    "role": "noise",
                    "split": loc_split.get(loc, "none"),
                    "unknown_kind": "empty_night",
                    "location_id": loc,
                    "group_id": loc,
                    "recorded_at": str(p.get("datetime") or p.get("date_captured") or ""),
                    "seq_id": str(p.get("seq_id") or ""),
                    "frame_num": p.get("frame_num"),
                    "bbox_json": "",
                    "is_night_empty": True,
                }
            )
    return planned


def _build_audio_plan(
    cfg: Config,
    name_lookup: dict[str, dict[str, Any]],
    *,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build audio species table, plan_audio.parquet, and plan_soundscapes.parquet."""
    rng = np.random.default_rng(seed)
    aud_cfg = cfg.splits.get("audio", {})
    target_classes = set(aud_cfg.get("classes", ["Amphibia", "Mammalia", "Insecta"]))
    exclude_orders = set(aud_cfg.get("exclude_orders", ["Chiroptera"]))
    reserved_only_classes = set(aud_cfg.get("reserved_only_classes", ["Reptilia"]))
    reserved_tu = [s.strip() for s in aud_cfg.get("reserved_test_unknown", []) or []]
    prefer_source = str(aud_cfg.get("prefer_source", "inat")).lower()
    max_dur = float(aud_cfg.get("max_duration_s", 60))
    known_cap = int(aud_cfg.get("known", {}).get("cap", 40))
    known_max_per_group = int(aud_cfg.get("known", {}).get("max_per_group", 10))
    unk_cap = int(aud_cfg.get("unknown_candidate", {}).get("cap", 25))
    aux_cap = int(aud_cfg.get("aux", {}).get("cap", 10))
    ratios_raw = aud_cfg.get("known", {}).get("split", [0.6, 0.2, 0.2])
    split_ratios = (float(ratios_raw[0]), float(ratios_raw[1]), float(ratios_raw[2]))

    clip_rows: list[dict[str, Any]] = []
    seen_inat_obs: set[str] = set()
    obs_login_map: dict[str, str] = {}
    obs_cache = cfg.bronze_dir / "animalclap" / "meta" / "inat_observers.json"
    if obs_cache.exists():
        try:
            obs_login_map = json.loads(obs_cache.read_text(encoding="utf-8"))
        except Exception:
            obs_login_map = {}

    # 1. AnimalCLAP metadata
    ac_meta = cfg.bronze_dir / "animalclap" / "meta" / "all_metadata.csv"
    if ac_meta.exists():
        use_cols = [
            "scientific_name",
            "common_name",
            "class",
            "order",
            "family",
            "genus",
            "recording_id",
            "source",
            "license",
            "download_url",
            "source_page_url",
            "date",
            "quality_grade",
            "file_name",
        ]
        df = pd.read_csv(ac_meta, usecols=lambda c: c in use_cols, dtype=str, low_memory=False)
        for col in ("class", "order", "family", "genus", "source", "scientific_name", "download_url"):
            if col not in df.columns:
                df[col] = ""
            df[col] = df[col].fillna("").astype(str)

        # Exclude Chiroptera
        df = df[~df["order"].str.lower().isin({o.lower() for o in exclude_orders})]
        # Keep target classes + reserved Reptilia
        keep = df["class"].isin(target_classes)
        if "Reptilia" in reserved_only_classes and reserved_tu:
            is_res = (df["class"] == "Reptilia") & df["scientific_name"].apply(
                lambda x: _matches_any_token(x, reserved_tu)
            )
            keep |= is_res
        df = df[keep & (df["download_url"].str.startswith("http"))].copy()
        # Prefer iNat rows where available
        if prefer_source == "inat":
            df["_src_pref"] = (df["source"].str.lower() != "inat").astype(int)
            # Only keep inat if available for that species, else keep xc
            has_inat = set(df[df["source"].str.lower() == "inat"]["scientific_name"])
            df = df[(df["source"].str.lower() == "inat") | (~df["scientific_name"].isin(has_inat))].copy()

        for _, r in df.iterrows():
            sci = str(r.get("scientific_name", "")).strip()
            if sci.lower() == "petaurista grandis":
                continue  # dropped per name-flag review (GBIF matched Animalia)
            nm = name_lookup.get(sci.lower(), {})
            canon = str(nm.get("canonical_name") or sci)
            sp_key = str(nm.get("species_key") or sanitize_slug(canon))
            disp_sci = sci
            sci_l = sci.lower()
            if sci_l in ("muntiacus vaginalis", "muntiacus muntjak", "muntiacus reevesi", "muntiacus"):
                sp_key, disp_sci = "muntiacus", "Muntiacus"
            elif sci_l == "raorchestes" or sci_l.startswith("raorchestes "):
                sp_key, disp_sci = "raorchestes", "Raorchestes"
            elif sci_l == "nyctibatrachus" or sci_l.startswith("nyctibatrachus "):
                sp_key, disp_sci = "nyctibatrachus", "Nyctibatrachus"
            gbif_key = nm.get("accepted_key")
            src_page = str(r.get("source_page_url") or "")
            obs_id = ""
            if "inaturalist.org/observations/" in src_page:
                obs_id = src_page.rstrip("/").split("/")[-1].split("?")[0]
                if obs_id.isdigit():
                    seen_inat_obs.add(obs_id)
            rec_id = str(r.get("recording_id") or "")
            login = obs_login_map.get(obs_id, "").strip() if obs_id else ""
            if login:
                gid = login
            elif obs_id:
                dt = str(r.get("date") or "").strip()[:10]
                gid = f"{sp_key}__{dt}" if dt else obs_id
            else:
                gid = rec_id
            country_in = 0
            clip_rows.append(
                {
                    "source": "animalclap",
                    "item_id": rec_id or f"ac_{len(clip_rows)}",
                    "species_raw": sci,
                    "species_key": sp_key,
                    "scientific_name": disp_sci,
                    "gbif_key": int(gbif_key) if gbif_key is not None and not pd.isna(gbif_key) else None,
                    "class": str(nm.get("class") or r.get("class") or ""),
                    "order": str(nm.get("order") or r.get("order") or ""),
                    "family": str(nm.get("family") or r.get("family") or ""),
                    "genus": str(nm.get("genus") or r.get("genus") or ""),
                    "url": str(r.get("download_url") or ""),
                    "source_page_url": src_page,
                    "licence": str(r.get("license") or ""),
                    "recorded_at": str(r.get("date") or ""),
                    "quality_grade": str(r.get("quality_grade") or ""),
                    "group_id": str(gid),
                    "obs_id": obs_id,
                    "is_india": country_in,
                    "duration_s": None,
                }
            )

    # 2. GBIF India sound occurrences (E2b — AGENTS fix 3!)
    gbif_sound_meta = cfg.bronze_dir / "gbif_sound" / "meta" / "occurrences.parquet"
    if gbif_sound_meta.exists():
        gdf = pd.read_parquet(gbif_sound_meta)
        for _, r in gdf.iterrows():
            obs_id = str(r.get("obs_id") or "")
            if obs_id and obs_id in seen_inat_obs:
                continue  # de-duplicate against AnimalCLAP iNat sounds
            sci = str(r.get("scientific_name") or "").strip()
            nm = name_lookup.get(sci.lower(), {})
            sp_key = str(nm.get("species_key") or r.get("species_key") or sanitize_slug(sci))
            disp_sci = sci
            sci_l = sci.lower()
            if sci_l in ("muntiacus vaginalis", "muntiacus muntjak", "muntiacus reevesi", "muntiacus"):
                sp_key, disp_sci = "muntiacus", "Muntiacus"
            elif sci_l == "raorchestes" or sci_l.startswith("raorchestes "):
                sp_key, disp_sci = "raorchestes", "Raorchestes"
            elif sci_l == "nyctibatrachus" or sci_l.startswith("nyctibatrachus "):
                sp_key, disp_sci = "nyctibatrachus", "Nyctibatrachus"
            clip_rows.append(
                {
                    "source": "gbif_sound",
                    "item_id": str(r.get("item_id") or ""),
                    "species_raw": str(r.get("species_raw") or sci),
                    "species_key": sp_key,
                    "scientific_name": disp_sci,
                    "gbif_key": int(r["gbif_key"]) if pd.notna(r.get("gbif_key")) else None,
                    "class": str(nm.get("class") or r.get("class") or ""),
                    "order": str(nm.get("order") or r.get("order") or ""),
                    "family": str(nm.get("family") or r.get("family") or ""),
                    "genus": str(nm.get("genus") or r.get("genus") or ""),
                    "url": str(r.get("url") or ""),
                    "source_page_url": str(r.get("source_page_url") or ""),
                    "licence": str(r.get("licence") or ""),
                    "recorded_at": str(r.get("recorded_at") or ""),
                    "quality_grade": "research",
                    "group_id": str(r.get("group_id") or r.get("obs_id") or r.get("item_id")),
                    "obs_id": obs_id,
                    "is_india": 1,
                    "duration_s": None,
                }
            )

    # 3. InsectSet459 metadata
    ins_meta_dir = cfg.bronze_dir / "insectset" / "meta"
    for csv_path in sorted(ins_meta_dir.glob("*.csv")):
        try:
            idf = pd.read_csv(csv_path, dtype=str, low_memory=False)
        except Exception:
            continue
        sp_col = next((c for c in ("scientific_name", "species_name", "species", "label") if c in idf.columns), None)
        fn_col = next((c for c in ("file_name", "filename", "path", "file") if c in idf.columns), None)
        if not sp_col or not fn_col:
            continue
        lic_col = next((c for c in ("license", "licence") if c in idf.columns), None)
        rec_col = next((c for c in ("recordist", "author", "contributor", "observer") if c in idf.columns), None)
        ord_col = next((c for c in ("order",) if c in idf.columns), None)
        fam_col = next((c for c in ("family",) if c in idf.columns), None)
        for idx, r in idf.iterrows():
            sci = str(r.get(sp_col) or "").replace("_", " ").strip()
            if not sci:
                continue
            fn = str(r.get(fn_col) or "").strip()
            if not fn:
                continue
            nm = name_lookup.get(sci.lower(), {})
            sp_key = str(nm.get("species_key") or sanitize_slug(sci))
            stem = Path(fn).stem
            clip_rows.append(
                {
                    "source": "insectset",
                    "item_id": stem or f"ins_{idx}",
                    "species_raw": sci,
                    "species_key": sp_key,
                    "scientific_name": sci,
                    "gbif_key": int(nm["accepted_key"]) if nm.get("accepted_key") is not None else None,
                    "class": "Insecta",
                    "order": str(nm.get("order") or (r.get(ord_col) if ord_col else "") or "Orthoptera"),
                    "family": str(nm.get("family") or (r.get(fam_col) if fam_col else "") or ""),
                    "genus": str(nm.get("genus") or sci.split()[0]),
                    "url": fn,
                    "source_page_url": "",
                    "licence": str(r.get(lic_col) if lic_col else "CC-BY-4.0") or "CC-BY-4.0",
                    "recorded_at": "",
                    "quality_grade": "research",
                    "group_id": str((r.get(rec_col) if rec_col else None) or stem or idx),
                    "obs_id": "",
                    "is_india": 0,
                    "duration_s": None,
                }
            )

    # 4. BirdCLEF 2024 metadata (auxiliary birds only!)
    bc_meta = cfg.bronze_dir / "birdclef" / "meta" / "train_metadata.csv"
    if bc_meta.exists():
        bdf = pd.read_csv(bc_meta, dtype=str, low_memory=False)
        for _, r in bdf.iterrows():
            fn = str(r.get("filename") or "").strip()
            if not fn:
                continue
            pl = str(r.get("primary_label") or "").strip()
            sci = str(r.get("scientific_name") or pl).strip()
            stem = Path(fn).stem
            clip_rows.append(
                {
                    "source": "birdclef",
                    "item_id": stem,
                    "species_raw": pl,
                    "species_key": sanitize_slug(pl),
                    "scientific_name": sci,
                    "gbif_key": None,
                    "class": "Aves",
                    "order": "",
                    "family": "",
                    "genus": sci.split()[0] if sci else "",
                    "url": f"train_audio/{fn}" if not fn.startswith("train_audio/") else fn,
                    "source_page_url": str(r.get("url") or ""),
                    "licence": str(r.get("license") or "competition"),
                    "recorded_at": "",
                    "quality_grade": "research",
                    "group_id": str(r.get("author") or stem),
                    "obs_id": "",
                    "is_india": 0,
                    "duration_s": None,
                }
            )

    all_clips = pd.concat([pd.DataFrame(clip_rows)], ignore_index=True) if clip_rows else pd.DataFrame()
    if all_clips.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    # Drop multi-species URLs (e.g. AnimalCLAP/iNat uploads tagged to >1 species) and intra-species URL duplicates
    non_empty_url = all_clips["url"].fillna("").astype(str) != ""
    multi_sp_urls = set(
        all_clips[non_empty_url].groupby("url")["species_key"].nunique().loc[lambda s: s > 1].index
    )
    if multi_sp_urls:
        all_clips = all_clips[~all_clips["url"].isin(multi_sp_urls)].copy()
    if not all_clips.empty:
        has_u = all_clips["url"].fillna("").astype(str) != ""
        all_clips = pd.concat(
            [all_clips[has_u].drop_duplicates(subset=["url"], keep="first"), all_clips[~has_u]],
            ignore_index=True,
        )

    # Build species table
    sp_grp = all_clips.groupby("species_key", as_index=False).agg(
        scientific_name=("scientific_name", "first"),
        **{"class": ("class", "first")},
        order=("order", "first"),
        family=("family", "first"),
        genus=("genus", "first"),
        n_clips=("item_id", "nunique"),
        n_groups=("group_id", "nunique"),
        n_india=("is_india", "sum"),
    )
    sp_splits = build_audio_species_splits(sp_grp, cfg.splits, seed=seed)

    # Select clips per assigned role
    selected_parts: list[pd.DataFrame] = []
    for _, sp_row in sp_splits.iterrows():
        role = sp_row["role"]
        if role == "none":
            continue
        sk = sp_row["species_key"]
        sub = all_clips[all_clips["species_key"] == sk].copy()
        if role == "known":
            picked = select_clips_round_robin(sub, known_cap, max_duration_s=max_dur, max_per_group=known_max_per_group)
            gcounts = picked.groupby("group_id")["item_id"].count().to_dict()
            gsplit = assign_groups_to_splits(gcounts, split_ratios)
            picked["split"] = picked["group_id"].map(gsplit).fillna("train")
        elif role == "val_unknown":
            picked = select_clips_round_robin(sub, unk_cap, max_duration_s=max_dur)
            picked["split"] = "val"
        elif role == "test_unknown":
            picked = select_clips_round_robin(sub, unk_cap, max_duration_s=max_dur)
            picked["split"] = "test"
        elif role == "aux":
            picked = select_clips_round_robin(sub, aux_cap, max_duration_s=max_dur)
            picked["split"] = "train"
        elif role == "discovery_demo":
            picked = select_clips_round_robin(sub, unk_cap, max_duration_s=max_dur)
            picked["split"] = "none"
        else:
            continue
        picked["role"] = role
        picked["unknown_kind"] = sp_row["unknown_kind"]
        selected_parts.append(picked)

    plan_audio = pd.concat(selected_parts, ignore_index=True) if selected_parts else pd.DataFrame()

    # Soundscapes plan (120 train + 30 demo)
    sc_list_path = cfg.bronze_dir / "birdclef" / "meta" / "soundscapes_list.txt"
    sc_rows: list[dict[str, Any]] = []
    if sc_list_path.exists():
        files = [ln.strip() for ln in sc_list_path.read_text(encoding="utf-8").splitlines() if ln.strip().endswith(".ogg")]
        sc_cfg = cfg.sources.get("birdclef", {}).get("soundscapes", {"train": 120, "demo": 30})
        n_train = int(sc_cfg.get("train", 120))
        n_demo = int(sc_cfg.get("demo", 30))
        if files:
            order = rng.permutation(len(files))
            picked_files = [files[int(i)] for i in order[: n_train + n_demo]]
            for i, f in enumerate(picked_files):
                role = "soundscape_train" if i < n_train else "soundscape_demo"
                sc_rows.append(
                    {
                        "source": "birdclef",
                        "item_id": Path(f).stem,
                        "file_name": f,
                        "role": role,
                        "split": "train" if role == "soundscape_train" else "none",
                        "licence": "competition",
                        "attribution": "BirdCLEF 2024 Western Ghats unlabeled soundscapes",
                    }
                )
    plan_sc = pd.DataFrame(sc_rows)
    return sp_splits, plan_audio, plan_sc


def _load_coco_bundle(meta_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[int, str]] | None:
    import zipfile

    json_files = sorted(meta_dir.glob("*.json"))
    data = None
    if json_files:
        with json_files[0].open("r", encoding="utf-8") as f:
            data = json.load(f)
    else:
        zips = sorted(meta_dir.glob("*.json.zip")) or sorted(meta_dir.glob("*.zip"))
        if zips:
            with zipfile.ZipFile(zips[0], "r") as zf:
                names = [n for n in zf.namelist() if n.endswith(".json")]
                if names:
                    with zf.open(names[0]) as f:
                        data = json.loads(f.read().decode("utf-8"))
    if not isinstance(data, dict):
        return None
    images = data.get("images", [])
    annotations = data.get("annotations", [])
    categories = {int(c["id"]): str(c.get("name", "")) for c in data.get("categories", [])}
    return images, annotations, categories


def _build_image_plan(cfg: Config, *, seed: int) -> pd.DataFrame:
    img_cfg = cfg.splits.get("images", {})
    ratio_raw = img_cfg.get("location_split", [0.6, 0.2, 0.2])
    loc_split = (float(ratio_raw[0]), float(ratio_raw[1]), float(ratio_raw[2]))
    max_per_seq = int(cfg.sources.get("wcs", {}).get("max_frames_per_sequence", 2))
    nh_raw = cfg.sources.get("wcs", {}).get("night_hours", [19, 5])
    night_hours = (int(nh_raw[0]), int(nh_raw[1]))
    noise_cfg = img_cfg.get("noise", {})
    empty_day_cap = int(noise_cfg.get("empty_day", 300))
    empty_night_cap = int(noise_cfg.get("empty_night", 300))

    # Build taxonomy mapping from LILA taxonomy CSV if present
    lila_tax: dict[tuple[str, str], str] = {}
    tax_path = cfg.bronze_dir / "lila_taxonomy.csv"
    if tax_path.exists():
        tdf = pd.read_csv(tax_path, dtype=str, low_memory=False).fillna("")
        for _, r in tdf.iterrows():
            ds = str(r.get("dataset_name", "")).strip().lower()
            q = str(r.get("query", "")).strip().lower()
            sci = str(r.get("scientific_name", "")).strip().lower()
            if ds and q and sci:
                lila_tax[(ds, q)] = sci

    # Build WCS species map
    wcs_map: dict[str, dict[str, Any]] = {}
    known_wcs_by_sci: dict[str, dict[str, Any]] = {}
    for e in (img_cfg.get("known_wcs") or []):
        known_wcs_by_sci[e["scientific"].lower()] = e
        if e.get("match_scientific"):
            known_wcs_by_sci[str(e["match_scientific"]).lower()] = e
    vu_wcs_by_sci = {e["scientific"].lower(): e for e in (img_cfg.get("val_unknown") or []) if e.get("source") == "wcs"}
    tu_wcs_by_sci = {e["scientific"].lower(): e for e in (img_cfg.get("test_unknown") or []) if e.get("source") == "wcs"}

    all_rows: list[dict[str, Any]] = []
    wcs_bundle = _load_coco_bundle(cfg.bronze_dir / "wcs" / "meta")
    if wcs_bundle is not None:
        images, annotations, categories = wcs_bundle
        for cid, cname in categories.items():
            cl = cname.lower().strip()
            # Never map LILA "tahr" to Nilgiri tahr (known trap!)
            if "tahr" in cl:
                continue
            sci = cl if (cl in known_wcs_by_sci or cl in vu_wcs_by_sci or cl in tu_wcs_by_sci) else lila_tax.get(("wcs camera traps", cl), "")
            if not sci:
                # Try substring match with known/val/test scientific names
                if "muntjac" in cl:
                    sci = "muntiacus muntjak"
                elif "wild boar" in cl or cl == "boar":
                    sci = "sus scrofa"
                elif "sambar" in cl:
                    sci = "rusa unicolor"
                elif "elephant" in cl:
                    sci = "elephas maximus"
                elif cl == "tiger" or "panthera tigris" in cl:
                    sci = "panthera tigris"
                elif "palm civet" in cl or "paradoxurus" in cl:
                    sci = "paradoxurus hermaphroditus"
                elif "leopard cat" in cl:
                    sci = "prionailurus bengalensis"
                elif cl == "leopard" or "panthera pardus" in cl:
                    sci = "panthera pardus"
                elif "small indian civet" in cl or "viverricula" in cl:
                    sci = "viverricula indica"
                elif "dhole" in cl or "cuon" in cl:
                    sci = "cuon alpinus"
                elif "porcupine" in cl and "hystrix" in cl:
                    sci = "hystrix brachyura"
                elif "serow" in cl:
                    sci = "capricornis sumatraensis"
            if sci in known_wcs_by_sci:
                e = known_wcs_by_sci[sci]
                wcs_map[cl] = {**e, "role": "known", "kind": ""}
            elif sci in vu_wcs_by_sci:
                e = vu_wcs_by_sci[sci]
                wcs_map[cl] = {**e, "role": "val_unknown", "kind": ""}
            elif sci in tu_wcs_by_sci:
                e = tu_wcs_by_sci[sci]
                wcs_map[cl] = {**e, "role": "test_unknown", "kind": e.get("kind", "")}

        # AGENTS fix 5: up to 300 non-Western-Ghats WCS frames for image outlier_exposure
        # Strictly genus-disjoint from ALL known, val_unknown, and test_unknown genera
        oe_wcs_exclude_genera = set()
        for grp_k in ("known_wcs", "known_inat", "val_unknown", "test_unknown", "discovery_demo"):
            for entry in img_cfg.get(grp_k, []) or []:
                sci_tok = str(entry.get("scientific", "")).strip().split()
                if sci_tok:
                    oe_wcs_exclude_genera.add(sci_tok[0].lower())
        oe_skip_cats = {"empty", "human", "person", "people", "unknown", "unidentified", "blank", "vehicle", "car", "bicycle", "motorcycle", "dog", "cat", "cattle", "domestic"}
        oe_wcs_candidates = []
        # Count per category so we pick diverse well-represented non-WG mammals
        cat_counts: dict[str, int] = defaultdict(int)
        for ann in annotations:
            cn = categories.get(int(ann.get("category_id", -1)), "").lower().strip()
            if cn:
                cat_counts[cn] += 1
        for cname, cnt in sorted(cat_counts.items(), key=lambda kv: (-kv[1], kv[0])):
            if cname in wcs_map or cname in oe_skip_cats or " " not in cname:
                continue
            if "tahr" in cname or "bos " in cname or "human" in cname or "unknown" in cname or "sp" == cname.split()[-1]:
                continue
            gen = cname.split()[0].lower()
            if gen in oe_wcs_exclude_genera:
                continue
            if cnt >= 50:
                oe_wcs_candidates.append(cname)
            if len(oe_wcs_candidates) >= 10:
                break
        for cname in oe_wcs_candidates:
            wcs_map[cname] = {"key": sanitize_slug(cname), "scientific": cname.capitalize(), "role": "outlier_exposure", "kind": "non_wg_wcs", "cap": 30}

        wcs_planned = select_coco_frames(
            images,
            annotations,
            categories,
            wcs_map,
            max_per_seq=max_per_seq,
            seed=seed,
            source_name="wcs",
            night_hours=night_hours,
            empty_day_cap=empty_day_cap,
            empty_night_cap=empty_night_cap,
            location_split=loc_split,
        )
        # Ensure WCS outlier_exposure rows are strictly train-only and <= 300
        oe_seen = 0
        for row in wcs_planned:
            if row["role"] == "outlier_exposure":
                if oe_seen >= 300:
                    continue
                row["split"] = "train"
                oe_seen += 1
            all_rows.append(row)

    # Fold LILA Small Animals (herp val_unknowns, <=300 herp_trap_test, <=300 separate outlier_exposure)
    from ooty_data.core.manifest import Manifest
    from ooty_data.sources import lila as lila_src

    lila_items = lila_src.plan(cfg, Manifest(cfg.manifests_dir / "lila_extra.parquet"), datasets="small_animals")
    # Partition herp items into herp_trap_test (<=300, split=test) and separate outlier_exposure (<=300, split=train)
    # Never touch val_unknowns (Thamnophis / Sceloporus)
    lila_rng = np.random.default_rng(seed)
    herp_pool = [it for it in lila_items if it.role == "herp_trap_test"]
    lila_vu = [it for it in lila_items if it.role == "val_unknown"]
    # Partition by (species_key, group_id) so no camera location + species spans train OE and test
    by_grp: dict[tuple[str, str], list[Any]] = defaultdict(list)
    for it in herp_pool:
        by_grp[(it.species_key, it.group_id or it.item_id)].append(it)
    grp_keys = sorted(by_grp.keys())
    perm = lila_rng.permutation(len(grp_keys)) if grp_keys else []
    trap_test_sel: list[Any] = []
    oe_herp_sel: list[Any] = []
    for idx in perm:
        grp_items = by_grp[grp_keys[int(idx)]]
        if len(trap_test_sel) + len(grp_items) <= 300:
            trap_test_sel.extend(grp_items)
        elif len(oe_herp_sel) + len(grp_items) <= 300:
            oe_herp_sel.extend(grp_items)
    for it, role_override, split_override, kind_override in (
        [(x, "val_unknown", "val", "herp_trap_vu") for x in lila_vu]
        + [(x, "herp_trap_test", "test", "trap_test") for x in trap_test_sel]
        + [(x, "outlier_exposure", "train", "us_herp_oe") for x in oe_herp_sel]
    ):
        all_rows.append(
            {
                "source": it.source,
                "item_id": it.item_id,
                "file_name": it.local_path,
                "url": it.url,
                "species_raw": it.species_raw,
                "species_key": it.species_key,
                "scientific_name": it.scientific_name,
                "role": role_override,
                "split": split_override,
                "unknown_kind": kind_override,
                "location_id": it.location_id or "",
                "group_id": it.group_id or "",
                "recorded_at": it.recorded_at or "",
                "seq_id": str(it.extra.get("seq_id") or ""),
                "frame_num": None,
                "bbox_json": "",
                "is_night_empty": False,
            }
        )

    # Concrete iNat photo rows with photographer-grouped splits (NO "auto"!)
    inat_plan_pq = cfg.bronze_dir / "inat" / "meta" / "plan_photos.parquet"
    if inat_plan_pq.exists():
        idf = pd.read_parquet(inat_plan_pq)
        tu_kind = {e["key"]: e.get("kind", "") for e in (img_cfg.get("test_unknown") or []) if e.get("source") == "inat"}
        for _, r in idf.iterrows():
            row_d = r.to_dict()
            if row_d.get("role") == "test_unknown":
                row_d["unknown_kind"] = tu_kind.get(str(row_d.get("species_key")), "")
            all_rows.append(row_d)
    else:
        for role, group_key in (
            ("known", "known_inat"),
            ("test_unknown", "test_unknown"),
            ("discovery_demo", "discovery_demo"),
        ):
            for e in img_cfg.get(group_key, []) or []:
                if group_key in ("test_unknown", "discovery_demo") and e.get("source") != "inat":
                    continue
                cap = int(e.get("cap", cfg.sources.get("inat", {}).get("per_species", 120)))
                all_rows.append(
                    {
                        "source": "inat",
                        "item_id": f"inat_target_{e['key']}",
                        "file_name": "",
                        "species_raw": str(e["scientific"]),
                        "species_key": str(e["key"]),
                        "scientific_name": str(e["scientific"]),
                        "role": role,
                        "split": "test" if role == "test_unknown" else ("none" if role == "discovery_demo" else "auto"),
                        "unknown_kind": str(e.get("kind", "")),
                        "location_id": "",
                        "group_id": "",
                        "recorded_at": "",
                        "seq_id": "",
                        "frame_num": None,
                        "bbox_json": "",
                        "is_night_empty": False,
                        "cap": cap,
                        "verbatim_filter": str(e.get("verbatim_filter", "")),
                        "widen_country": bool(e.get("widen_country", True)),
                    }
                )

    out_df = pd.DataFrame(all_rows)
    if not out_df.empty and "url" in out_df.columns:
        has_u = out_df["url"].fillna("").astype(str) != ""
        if has_u.any():
            # Drop any URL that appears under >1 species, then deduplicate identical URLs
            multi_img_urls = set(
                out_df[has_u].groupby("url")["species_key"].nunique().loc[lambda s: s > 1].index
            )
            if multi_img_urls:
                out_df = out_df[~out_df["url"].isin(multi_img_urls)].copy()
                has_u = out_df["url"].fillna("").astype(str) != ""
            out_df = pd.concat(
                [out_df[has_u].drop_duplicates(subset=["url"], keep="first"), out_df[~has_u]],
                ignore_index=True,
            )
    return out_df


def write_splits_review(
    cfg: Config,
    sp_splits: pd.DataFrame,
    plan_audio: pd.DataFrame,
    plan_images: pd.DataFrame,
    plan_sc: pd.DataFrame,
    split_hash: str | None,
) -> Path:
    out = cfg.review_dir / "splits.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Split Plan Review (`data/review/splits.md`)",
        "",
        f"- Generated: `{utc_now_iso()}`",
        f"- Seed: `{cfg.seed}`",
        f"- Frozen split hash: `{split_hash or 'NOT FROZEN'}`",
        "",
        "## Audio species roles",
        "",
    ]
    def _disp_cls(c: Any) -> str:
        s = str(c or "").strip()
        if s == "Squamata":
            return "Reptilia (Squamata)"
        if s == "Testudines":
            return "Reptilia (Testudines)"
        return s

    if not sp_splits.empty:
        active = sort_taxonomic(sp_splits[sp_splits["role"] != "none"].copy())
        summary = active.groupby(["role", "class"]).size().reset_index(name="species_count")
        lines.append("| role | class | species |")
        lines.append("|---|---|---:|")
        for _, r in summary.iterrows():
            lines.append(f"| {r['role']} | {_disp_cls(r['class'])} | {int(r['species_count'])} |")
        lines.append("")
        lines.append("### Selected audio species (taxonomic order: class → order → family → genus → species)")
        lines.append("| class | order | family | genus | species | scientific_name | gbif_accepted_key | resolution_status | role | kind | n_clips | n_groups | n_india |")
        lines.append("|---|---|---|---|---|---|---:|---|---|---|---:|---:|---:|")
        for _, r in active.iterrows():
            ak = "" if pd.isna(r.get("gbif_accepted_key")) else str(int(r["gbif_accepted_key"]))
            lines.append(
                f"| {_disp_cls(r.get('class', ''))} | {r.get('order', '')} | {r.get('family', '')} | {r.get('genus', '')} | {r.get('species', '')} | {r.get('scientific_name', '')} | {ak} | {r.get('resolution_status', '')} | {r['role']} | {r['unknown_kind']} | {int(r['n_clips'])} | {int(r['n_groups'])} | {int(r['n_india'])} |"
            )
    else:
        lines.append("_No audio species table built yet (run E1 metadata first)._")

    lines.append("")
    lines.append("## Planned audio clips")
    if not plan_audio.empty:
        pa_sum = plan_audio.groupby(["source", "role", "split"]).size().reset_index(name="clips")
        lines.append("| source | role | split | clips |")
        lines.append("|---|---|---|---:|")
        for _, r in pa_sum.iterrows():
            lines.append(f"| {r['source']} | {r['role']} | {r['split']} | {int(r['clips'])} |")
    else:
        lines.append("_None planned yet._")

    lines.append("")
    lines.append("## Soundscapes")
    if not plan_sc.empty:
        sc_sum = plan_sc.groupby(["role", "split"]).size().reset_index(name="files")
        lines.append("| role | split | files |")
        lines.append("|---|---|---:|")
        for _, r in sc_sum.iterrows():
            lines.append(f"| {r['role']} | {r['split']} | {int(r['files'])} |")
    else:
        lines.append("_None planned yet._")

    lines.append("")
    lines.append("## Planned images")
    if not plan_images.empty:
        pi_sum = plan_images.groupby(["source", "role", "split"]).size().reset_index(name="items")
        lines.append("| source | role | split | items |")
        lines.append("|---|---|---|---:|")
        for _, r in pi_sum.iterrows():
            lines.append(f"| {r['source']} | {r['role']} | {r['split']} | {int(r['items'])} |")
        lines.append("")
        lines.append("### Image per-species counts (taxonomic order: class → order → family → genus → species)")
        lines.append("| source | class | order | family | genus | species | scientific_name | gbif_accepted_key | role | kind | split | count |")
        lines.append("|---|---|---|---|---|---|---|---:|---|---|---|---:|")
        img_rows_md: list[dict[str, Any]] = []
        grp_src = plan_images.copy()
        if not grp_src.empty:
            for (src, sk, role, kind, sp), grp in grp_src.groupby(["source", "species_key", "role", "unknown_kind", "split"]):
                r0 = grp.iloc[0]
                img_rows_md.append(
                    {
                        "source": src,
                        "class": _disp_cls(r0.get("class", "")),
                        "order": r0.get("order", ""),
                        "family": r0.get("family", ""),
                        "genus": r0.get("genus", ""),
                        "species": r0.get("species", ""),
                        "scientific_name": r0.get("scientific_name", ""),
                        "gbif_accepted_key": "" if pd.isna(r0.get("gbif_accepted_key")) else str(int(r0["gbif_accepted_key"])),
                        "role": role,
                        "kind": kind,
                        "split": sp,
                        "count": str(len(grp)),
                    }
                )
        if img_rows_md:
            mdf = sort_taxonomic(pd.DataFrame(img_rows_md))
            for _, r in mdf.iterrows():
                lines.append(
                    f"| {r['source']} | {r['class']} | {r['order']} | {r['family']} | {r['genus']} | {r['species']} | {r['scientific_name']} | {r['gbif_accepted_key']} | {r['role']} | {r['kind']} | {r['split']} | {r['count']} |"
                )
    else:
        lines.append("_None planned yet._")

    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def find_duplicate_media(df: pd.DataFrame) -> pd.DataFrame:
    """Return rows whose non-empty url or sha256 appears in more than one row."""
    if df.empty:
        return df.iloc[0:0].copy()
    dup_mask = pd.Series(False, index=df.index)
    for col in ("url", "sha256"):
        if col in df.columns:
            vals = df[col].fillna("").astype(str).str.strip()
            non_empty = vals != ""
            if non_empty.any():
                dup_mask |= non_empty & vals.duplicated(keep=False)
    return df[dup_mask].copy()


def find_group_leaks(df: pd.DataFrame) -> pd.Series:
    """Return (species_key, group_id) pairs that span more than one train/val/test split."""
    if df.empty or not {"species_key", "group_id", "split"}.issubset(df.columns):
        return pd.Series(dtype="int64")
    sub = df[df["split"].isin(["train", "val", "test"]) & (df["group_id"].astype(str) != "")]
    if sub.empty:
        return pd.Series(dtype="int64")
    grp_splits = sub.groupby(["species_key", "group_id"])["split"].nunique()
    return grp_splits[grp_splits > 1]


def run_splits(
    cfg: Config,
    *,
    freeze: bool = False,
    accept_all_flags: bool = False,
    seed: int | None = None,
) -> tuple[bool, str, str | None]:
    """Build splits, check name flags gate, optionally freeze and write split hash."""
    from ooty_data.build.names import load_name_lookup
    from ooty_data.build.taxonomy import enrich_dataframe_taxonomy

    log = JsonlLogger(cfg.logs_dir / "splits.jsonl", cfg.secret_values())
    flags_path = cfg.review_dir / "name_flags.csv"
    if flags_path.exists() and not accept_all_flags:
        fdf = pd.read_csv(flags_path, dtype=str).fillna("")
        pending = int((fdf["decision"].str.strip() == "").sum()) if "decision" in fdf.columns else len(fdf)
        if pending > 0:
            msg = f"Refusing to run splits: {pending} flagged names in {flags_path} have an empty decision. Review them or pass --accept-all-flags for smoke tests."
            log.error("splits", "flags_pending", count=pending)
            return False, msg, None

    use_seed = int(seed if seed is not None else cfg.seed)
    name_lookup = load_name_lookup(cfg)
    sp_splits, plan_audio, plan_sc = _build_audio_plan(cfg, name_lookup, seed=use_seed)
    plan_images = _build_image_plan(cfg, seed=use_seed)

    # Enrich all tables with full 15 taxonomy/provenance columns and sort taxonomically
    if not sp_splits.empty:
        sp_splits = sort_taxonomic(enrich_dataframe_taxonomy(sp_splits, name_lookup, sci_col="scientific_name", src_col="source", id_col="species_key"))
    if not plan_audio.empty:
        plan_audio = sort_taxonomic(enrich_dataframe_taxonomy(plan_audio, name_lookup, sci_col="scientific_name", src_col="source", id_col="item_id"))
    if not plan_images.empty:
        plan_images = sort_taxonomic(enrich_dataframe_taxonomy(plan_images, name_lookup, sci_col="scientific_name", src_col="source", id_col="item_id"))

    # Fail the build if any (species, group_id) appears in more than one split, or any URL/SHA-256 is duplicated
    for tbl_name, df_chk in (("plan_audio", plan_audio), ("plan_images", plan_images)):
        leaks = find_group_leaks(df_chk)
        if not leaks.empty:
            msg = f"Refusing to build splits: {len(leaks)} (species, group_id) pairs span multiple splits in {tbl_name}"
            log.error("splits", "group_leak", table=tbl_name, leaks=int(len(leaks)))
            return False, msg, None
        dups = find_duplicate_media(df_chk)
        if not dups.empty:
            msg = f"Refusing to build splits: {len(dups)} duplicate url/sha256 rows in {tbl_name}"
            log.error("splits", "duplicate_media", table=tbl_name, rows=int(len(dups)))
            return False, msg, None

    # Save species table & draft plans
    if not sp_splits.empty:
        write_plan(cfg.manifests_dir / "audio_species_table.parquet", sp_splits)
    if not plan_audio.empty:
        write_plan(cfg.manifests_dir / "plan_audio.parquet", plan_audio)
    if not plan_images.empty:
        write_plan(cfg.manifests_dir / "plan_images.parquet", plan_images)
    if not plan_sc.empty:
        write_plan(cfg.manifests_dir / "plan_soundscapes.parquet", plan_sc)

    split_hash: str | None = None
    if freeze:
        hash_rows: list[tuple[str, str, str, str, str]] = []
        if not plan_audio.empty:
            for _, r in plan_audio.iterrows():
                hash_rows.append((r["species_key"], r["role"], "audio", r["item_id"], r["split"]))
        if not plan_images.empty:
            for _, r in plan_images.iterrows():
                hash_rows.append((r["species_key"], r["role"], "image", r["item_id"], r["split"]))
        if not plan_sc.empty:
            for _, r in plan_sc.iterrows():
                hash_rows.append(("soundscape", r["role"], "audio", r["item_id"], r["split"]))
        split_hash = compute_split_hash(hash_rows)
        state = {
            "split_hash": split_hash,
            "seed": use_seed,
            "frozen_at": utc_now_iso(),
            "audio_clips": len(plan_audio),
            "image_items": len(plan_images),
            "soundscapes": len(plan_sc),
        }
        (cfg.state_dir / "split_hash.json").write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
        log.info("splits", "frozen", split_hash=split_hash, audio=len(plan_audio), images=len(plan_images))

    review_path = write_splits_review(cfg, sp_splits, plan_audio, plan_images, plan_sc, split_hash)
    return True, f"Wrote {review_path}" + (f" (frozen split_hash={split_hash})" if split_hash else ""), split_hash
