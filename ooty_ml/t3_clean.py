"""T3 — Clean labels: weak-label chunk filter, cleanlab 5-fold OOF, and WCS empty-frame check."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
from cleanlab.filter import find_label_issues
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from ooty_ml.config import MLConfig


def run_t3(cfg: MLConfig) -> dict[str, Any]:
    """Run T3 label cleaning and write gold/labels/labels_clean.parquet + t3_clean.json."""
    aud_idx = pd.read_parquet(cfg.emb_dir / "audio_index.parquet")
    aud_emb = np.load(cfg.emb_dir / "audio_perch.f16.npy").astype(np.float32)

    img_idx = pd.read_parquet(cfg.emb_dir / "img_index.parquet")
    img_emb = np.load(cfg.emb_dir / "img_bioclip.f16.npy").astype(np.float32)

    # 1. Audio weak-label chunk filter (energy above clip noise floor)
    aud_idx = aud_idx.copy()
    aud_idx["keep_chunk"] = True
    is_known_aud = aud_idx["role"] == "known"
    # Per-clip median RMS floor: drop silent/near-silent chunks (< 0.25 * clip max rms) if clip has >= 2 windows
    clip_max_rms = aud_idx.groupby("item_id")["win_rms"].transform("max")
    clip_n_win = aud_idx.groupby("item_id")["win_rms"].transform("count")
    low_energy = is_known_aud & (clip_n_win >= 2) & (aud_idx["win_rms"] < 0.20 * clip_max_rms)
    aud_idx.loc[low_energy, "keep_chunk"] = False
    n_dropped_chunks = int(low_energy.sum())

    # 2. Cleanlab 5-fold OOF on audio known train clips
    tr_aud = aud_idx[(aud_idx["role"] == "known") & (aud_idx["split"] == "train") & aud_idx["keep_chunk"] & (~aud_idx.get("dedup_dropped", False))]
    aud_issues_ids: set[str] = set()
    if not tr_aud.empty:
        # Aggregate to clip level for cleanlab
        clip_grp = tr_aud.groupby("item_id").first().reset_index()
        classes = sorted(clip_grp["species_key"].unique().tolist())
        c2i = {c: i for i, c in enumerate(classes)}
        y_a = np.array([c2i[s] for s in clip_grp["species_key"]])
        X_a = np.stack([aud_emb[tr_aud[tr_aud["item_id"] == iid].index].mean(axis=0) for iid in clip_grp["item_id"]])
        n_splits = min(5, int(pd.Series(y_a).value_counts().min()))
        if n_splits >= 2:
            skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=cfg.seed)
            oof = np.zeros((len(y_a), len(classes)), dtype=np.float32)
            for tr_i, va_i in skf.split(X_a, y_a):
                clf = LogisticRegression(max_iter=500, class_weight="balanced", random_state=cfg.seed)
                clf.fit(X_a[tr_i], y_a[tr_i])
                oof[va_i] = clf.predict_proba(X_a[va_i])
            issue_mask = find_label_issues(labels=y_a, pred_probs=oof, return_indices_ranked_by="self_confidence")
            # Flag top cleanlab issues (cap at <= 5% of train clips so we don't over-prune small classes)
            max_flag = max(1, int(0.03 * len(y_a)))
            for idx in issue_mask[:max_flag]:
                aud_issues_ids.add(str(clip_grp.iloc[int(idx)]["item_id"]))

    aud_idx["cleanlab_issue"] = aud_idx["item_id"].astype(str).isin(aud_issues_ids)

    # 3. Images: MegaDetector empty-frame re-check for WCS known TRAIN frames ONLY (never filter val/test!)
    img_idx = img_idx.copy()
    wcs_empty_reclass = (
        (img_idx["source"] == "wcs")
        & (img_idx["role"] == "known")
        & (img_idx["split"] == "train")
        & (img_idx["no_detection"].astype(bool))
    )
    img_idx["reclassified_noise"] = wcs_empty_reclass
    n_wcs_reclass = int(wcs_empty_reclass.sum())

    tr_img = img_idx[(img_idx["role"] == "known") & (img_idx["split"] == "train") & (~img_idx["reclassified_noise"]) & (~img_idx.get("dedup_dropped", False))]
    img_issues_ids: set[str] = set()
    if not tr_img.empty:
        classes_i = sorted(tr_img["species_key"].unique().tolist())
        c2i_i = {c: i for i, c in enumerate(classes_i)}
        y_i = np.array([c2i_i[s] for s in tr_img["species_key"]])
        X_i = img_emb[tr_img.index.values]
        n_splits_i = min(5, int(pd.Series(y_i).value_counts().min()))
        if n_splits_i >= 2:
            skf_i = StratifiedKFold(n_splits=n_splits_i, shuffle=True, random_state=cfg.seed)
            oof_i = np.zeros((len(y_i), len(classes_i)), dtype=np.float32)
            for tr_idx, va_idx in skf_i.split(X_i, y_i):
                clf_i = LogisticRegression(max_iter=500, class_weight="balanced", random_state=cfg.seed)
                clf_i.fit(X_i[tr_idx], y_i[tr_idx])
                oof_i[va_idx] = clf_i.predict_proba(X_i[va_idx])
            issue_mask_i = find_label_issues(labels=y_i, pred_probs=oof_i, return_indices_ranked_by="self_confidence")
            max_flag_i = max(1, int(0.03 * len(y_i)))
            for idx in issue_mask_i[:max_flag_i]:
                img_issues_ids.add(str(tr_img.iloc[int(idx)]["item_id"]))

    img_idx["cleanlab_issue"] = img_idx["item_id"].astype(str).isin(img_issues_ids)

    aud_idx.to_parquet(cfg.gold_labels_dir / "audio_labels_clean.parquet", index=False)
    img_idx.to_parquet(cfg.gold_labels_dir / "image_labels_clean.parquet", index=False)

    res = {
        "audio_low_energy_chunks_filtered": n_dropped_chunks,
        "audio_cleanlab_issues_flagged": len(aud_issues_ids),
        "image_wcs_nodet_reclassified_noise": n_wcs_reclass,
        "image_cleanlab_issues_flagged": len(img_issues_ids),
    }
    (cfg.val_reports_dir / "t3_clean.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return res
