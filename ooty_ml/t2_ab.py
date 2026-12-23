"""T2 Encoder A/B (AGENTS fix 7) — Perch 2.0 vs AnimalCLAP vs BioLingual + best-2 concat.

Respects AGENTS fix 6 (AnimalCLAP leakage): reports both overall val metrics and
clean-val metrics restricted to recordings NOT in AnimalCLAP's training split
(i.e. AnimalCLAP metadata split in {'validation', 'test'} or non-AnimalCLAP sources).
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score

from ooty_ml.config import MLConfig
from ooty_ml.encoders import l2_normalize


def _load_animalclap_leakage_ids(cfg: MLConfig) -> set[str]:
    """Return recording_id values that are in AnimalCLAP's 'train' split (leaky for AnimalCLAP eval)."""
    ac_meta = cfg.data_cfg.bronze_dir / "animalclap" / "meta" / "all_metadata.csv"
    if not ac_meta.exists():
        return set()
    df = pd.read_csv(ac_meta, usecols=["recording_id", "split"], dtype=str, low_memory=False)
    train_rows = df[df["split"].fillna("").str.lower() == "train"]
    return set(train_rows["recording_id"].dropna().astype(str).tolist())


def _eval_space(
    X: np.ndarray,
    idx_df: pd.DataFrame,
    leaky_ids: set[str],
    *,
    seed: int,
) -> dict[str, Any]:
    """Evaluate a clip-level embedding matrix on known val macro-F1 and val_unknown cosine-kNN AUROC."""
    tr_k = (idx_df["role"] == "known") & (idx_df["split"] == "train")
    va_k = (idx_df["role"] == "known") & (idx_df["split"] == "val")
    va_u = (idx_df["role"] == "val_unknown") & (idx_df["split"] == "val")

    classes = sorted(idx_df.loc[tr_k, "species_key"].unique().tolist())
    cls_to_i = {c: i for i, c in enumerate(classes)}
    y_tr = np.array([cls_to_i[s] for s in idx_df.loc[tr_k, "species_key"]])
    y_va = np.array([cls_to_i[s] for s in idx_df.loc[va_k, "species_key"]])

    clf = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed)
    clf.fit(X[tr_k], y_tr)

    pred_va = clf.predict(X[va_k])
    macro_f1 = float(f1_score(y_va, pred_va, average="macro"))

    # Open-set AUROC via max cosine similarity to train known embeddings (k=10 mean)
    X_tr_n = l2_normalize(X[tr_k])
    X_vk_n = l2_normalize(X[va_k])
    X_vu_n = l2_normalize(X[va_u])

    def _knn_score(Q: np.ndarray, k: int = 10) -> np.ndarray:
        sim = Q @ X_tr_n.T
        topk = np.sort(sim, axis=1)[:, -min(k, sim.shape[1]) :]
        return topk.mean(axis=1)

    s_k = _knn_score(X_vk_n)
    s_u = _knn_score(X_vu_n)
    y_os = np.concatenate([np.ones(len(s_k)), np.zeros(len(s_u))])
    auroc = float(roc_auc_score(y_os, np.concatenate([s_k, s_u])))

    # Clean (non-AnimalCLAP-train) subset per AGENTS fix 6
    is_clean = ~((idx_df["source"] == "animalclap") & (idx_df["item_id"].astype(str).isin(leaky_ids)))
    va_k_clean = va_k & is_clean
    va_u_clean = va_u & is_clean
    clean_f1 = None
    clean_auroc = None
    if va_k_clean.sum() >= 10:
        y_va_c = np.array([cls_to_i[s] for s in idx_df.loc[va_k_clean, "species_key"]])
        pred_c = clf.predict(X[va_k_clean])
        clean_f1 = float(f1_score(y_va_c, pred_c, average="macro", zero_division=0))
    if va_k_clean.sum() >= 5 and va_u_clean.sum() >= 5:
        sk_c = _knn_score(l2_normalize(X[va_k_clean]))
        su_c = _knn_score(l2_normalize(X[va_u_clean]))
        clean_auroc = float(roc_auc_score(np.concatenate([np.ones(len(sk_c)), np.zeros(len(su_c))]), np.concatenate([sk_c, su_c])))

    return {
        "dim": int(X.shape[1]),
        "val_known_macro_f1": round(macro_f1, 4),
        "val_unknown_auroc": round(auroc, 4),
        "clean_val_known_macro_f1": round(clean_f1, 4) if clean_f1 is not None else None,
        "clean_val_unknown_auroc": round(clean_auroc, 4) if clean_auroc is not None else None,
        "n_clean_val_known": int(va_k_clean.sum()),
        "n_clean_val_unknown": int(va_u_clean.sum()),
    }


def run_t2_ab(cfg: MLConfig) -> dict[str, Any]:
    """Compare Perch 2.0 vs AnimalCLAP vs BioLingual (+ best-2 concat) on val split."""
    clap_idx = pd.read_parquet(cfg.emb_dir / "audio_clap_index.parquet")
    perch_idx = pd.read_parquet(cfg.emb_dir / "audio_index.parquet")
    perch_emb = np.load(cfg.emb_dir / "audio_perch.f16.npy").astype(np.float32)

    # Pool Perch 5s windows to clip level aligned with clap_idx
    win_map: dict[str, list[int]] = {}
    for row_i, iid in enumerate(perch_idx["item_id"].astype(str)):
        win_map.setdefault(iid, []).append(row_i)

    p_clip = np.zeros((len(clap_idx), perch_emb.shape[1]), dtype=np.float32)
    for j, iid in enumerate(clap_idx["item_id"].astype(str)):
        w_idxs = win_map.get(iid, [])
        if w_idxs:
            p_clip[j] = perch_emb[w_idxs].mean(axis=0)
    p_clip = l2_normalize(p_clip)

    ac_emb = np.load(cfg.emb_dir / "audio_animalclap.f16.npy").astype(np.float32)
    bl_emb = np.load(cfg.emb_dir / "audio_biolingual.f16.npy").astype(np.float32)

    leaky_ids = _load_animalclap_leakage_ids(cfg)

    spaces = {
        "perch2": p_clip,
        "animalclap": ac_emb,
        "biolingual": bl_emb,
        "perch2+biolingual": l2_normalize(np.concatenate([p_clip, bl_emb], axis=1)),
        "perch2+animalclap": l2_normalize(np.concatenate([p_clip, ac_emb], axis=1)),
    }

    table: dict[str, Any] = {}
    for name, X in spaces.items():
        table[name] = _eval_space(X, clap_idx, leaky_ids, seed=cfg.seed)

    # Winner on clean_val_known_macro_f1 (fallback val_known_macro_f1)
    winner = max(
        table.keys(),
        key=lambda k: (
            table[k]["clean_val_known_macro_f1"] if table[k]["clean_val_known_macro_f1"] is not None else table[k]["val_known_macro_f1"],
            table[k]["val_unknown_auroc"],
        ),
    )
    res = {
        "ab_table": table,
        "winner": winner,
        "note": "AnimalCLAP evaluated with AGENTS fix 6 clean-val filter (excluding AnimalCLAP train split).",
    }
    (cfg.val_reports_dir / "t2_encoder_ab.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return res
