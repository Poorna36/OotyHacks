"""T4 (Audio heads) & T5 (Image heads) — logistic + prototype heads with outlier exposure."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, f1_score, recall_score

from ooty_ml.config import MLConfig
from ooty_ml.encoders import l2_normalize


def _compute_prototypes(X: np.ndarray, y: np.ndarray, n_classes: int) -> np.ndarray:
    protos = np.zeros((n_classes, X.shape[1]), dtype=np.float32)
    for c in range(n_classes):
        m = y == c
        if m.any():
            protos[c] = X[m].mean(axis=0)
    return l2_normalize(protos)


def train_audio_heads(
    cfg: MLConfig,
    *,
    pseudo_X: np.ndarray | None = None,
    pseudo_Y: np.ndarray | None = None,
    epochs: int = 35,
    lr: float = 1e-3,
) -> dict[str, Any]:
    """T4: Multi-label linear head (BCE + pos_weight + aux OE) + cosine prototype head."""
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    aud_idx = pd.read_parquet(cfg.gold_labels_dir / "audio_labels_clean.parquet")
    X_all = np.load(cfg.emb_dir / "audio_perch.f16.npy").astype(np.float32)
    dim = X_all.shape[1]

    # Known classes
    tr_k_mask = (
        (aud_idx["role"] == "known")
        & (aud_idx["split"] == "train")
        & aud_idx["keep_chunk"]
        & (~aud_idx["cleanlab_issue"])
        & (~aud_idx.get("dedup_dropped", False))
    )
    tr_aux_mask = (aud_idx["role"] == "aux") & (aud_idx["split"] == "train") & (~aud_idx.get("dedup_dropped", False))
    va_k_mask = (aud_idx["role"] == "known") & (aud_idx["split"] == "val")

    classes = sorted(aud_idx.loc[tr_k_mask, "species_key"].unique().tolist())
    c2i = {c: i for i, c in enumerate(classes)}
    K = len(classes)

    X_k = X_all[tr_k_mask.values]
    y_k_idx = np.array([c2i[s] for s in aud_idx.loc[tr_k_mask, "species_key"]])
    Y_k = np.zeros((len(X_k), K), dtype=np.float32)
    Y_k[np.arange(len(X_k)), y_k_idx] = 1.0

    X_aux = X_all[tr_aux_mask.values]
    Y_aux = np.zeros((len(X_aux), K), dtype=np.float32)

    X_tr = np.concatenate([X_k, X_aux], axis=0)
    Y_tr = np.concatenate([Y_k, Y_aux], axis=0)
    if pseudo_X is not None and pseudo_Y is not None and len(pseudo_X) > 0:
        X_tr = np.concatenate([X_tr, pseudo_X.astype(np.float32)], axis=0)
        Y_tr = np.concatenate([Y_tr, pseudo_Y.astype(np.float32)], axis=0)

    # pos_weight per class
    pos_counts = np.maximum(Y_tr.sum(axis=0), 1.0)
    neg_counts = np.maximum(len(Y_tr) - pos_counts, 1.0)
    pos_w = torch.tensor(np.clip(neg_counts / pos_counts, 1.0, 50.0), dtype=torch.float32)

    # Val clip-level ground truth
    va_df = aud_idx[va_k_mask].copy()
    va_clip_ids = va_df["item_id"].unique().tolist()
    va_clip_y = np.array([c2i[va_df[va_df["item_id"] == iid]["species_key"].iloc[0]] for iid in va_clip_ids])
    va_win_groups = [va_df.index[va_df["item_id"] == iid].values for iid in va_clip_ids]

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    head = nn.Linear(dim, K).to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_w.to(dev))

    X_tr_t = torch.tensor(X_tr, dtype=torch.float32)
    Y_tr_t = torch.tensor(Y_tr, dtype=torch.float32)

    protos = _compute_prototypes(l2_normalize(X_k), y_k_idx, K)

    best_f1 = -1.0
    best_state = {k: v.cpu().clone() for k, v in head.state_dict().items()}
    rng = np.random.default_rng(cfg.seed)

    for _ep in range(epochs):
        head.train()
        perm = rng.permutation(len(X_tr_t))
        for st in range(0, len(perm), 256):
            idx = perm[st : st + 256]
            xb = X_tr_t[idx].to(dev)
            yb = Y_tr_t[idx].to(dev)
            opt.zero_grad()
            loss = loss_fn(head(xb), yb)
            loss.backward()
            opt.step()

        head.eval()
        with torch.no_grad():
            win_logits = head(torch.tensor(X_all, dtype=torch.float32).to(dev)).cpu().numpy()
        # Max-pool logits across windows of each val clip
        clip_logits = np.stack([win_logits[g].max(axis=0) for g in va_win_groups])
        pred = clip_logits.argmax(axis=1)
        f1 = float(f1_score(va_clip_y, pred, average="macro", zero_division=0))
        if f1 > best_f1:
            best_f1 = f1
            best_state = {k: v.cpu().clone() for k, v in head.state_dict().items()}

    head.load_state_dict(best_state)
    head.eval()
    with torch.no_grad():
        win_logits = head(torch.tensor(X_all, dtype=torch.float32).to(dev)).cpu().numpy()
    clip_logits = np.stack([win_logits[g].max(axis=0) for g in va_win_groups])
    # Prototype logits (scaled cosine)
    X_all_n = l2_normalize(X_all)
    win_proto = (X_all_n @ protos.T) * 10.0
    clip_proto = np.stack([win_proto[g].max(axis=0) for g in va_win_groups])
    clip_ens = 0.5 * clip_logits + 0.5 * clip_proto

    pred_ens = clip_ens.argmax(axis=1)
    macro_f1 = float(f1_score(va_clip_y, pred_ens, average="macro", zero_division=0))
    top1 = float((pred_ens == va_clip_y).mean())

    # cmAP
    Y_va_oh = np.zeros((len(va_clip_y), K), dtype=np.float32)
    Y_va_oh[np.arange(len(va_clip_y)), va_clip_y] = 1.0
    probs_ens = 1.0 / (1.0 + np.exp(-clip_ens))
    aps = [average_precision_score(Y_va_oh[:, c], probs_ens[:, c]) for c in range(K) if Y_va_oh[:, c].sum() > 0]
    cmap = float(np.mean(aps)) if aps else 0.0
    recalls = recall_score(va_clip_y, pred_ens, average=None, labels=list(range(K)), zero_division=0)
    per_class_recall = {classes[i]: round(float(recalls[i]), 4) for i in range(K)}

    # Nearest-centroid baseline on val (T3-T5 gate)
    ncm_clip = np.stack([((l2_normalize(X_all[g]) @ protos.T).max(axis=0)) for g in va_win_groups])
    ncm_top1 = float((ncm_clip.argmax(axis=1) == va_clip_y).mean())
    if top1 < ncm_top1:
        raise AssertionError(f"T4 gate failed: audio ensemble top1 ({top1:.4f}) < nearest-centroid ({ncm_top1:.4f})")

    heads_dir = cfg.ml_models_dir / "heads"
    heads_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": best_state, "classes": classes, "dim": dim}, heads_dir / "audio_logreg.pt")
    torch.save({"prototypes": torch.tensor(protos), "classes": classes, "dim": dim}, heads_dir / "audio_proto.pt")

    metrics = {
        "n_classes": K,
        "dim": dim,
        "val_ncm_top1": round(ncm_top1, 4),
        "val_logreg_macro_f1": round(best_f1, 4),
        "val_ensemble_macro_f1": round(macro_f1, 4),
        "val_ensemble_top1": round(top1, 4),
        "val_ensemble_cmap": round(cmap, 4),
        "per_class_recall": per_class_recall,
    }
    (cfg.val_reports_dir / "t4_audio_heads.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return metrics


def train_image_heads(cfg: MLConfig, *, epochs: int = 35, lr: float = 2e-3) -> dict[str, Any]:
    """T5: Image linear head (CE + class weights + train augs + OE 'other' class) + prototype head."""
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    img_idx = pd.read_parquet(cfg.gold_labels_dir / "image_labels_clean.parquet")
    X_all = np.load(cfg.emb_dir / "img_bioclip.f16.npy").astype(np.float32)
    dim = X_all.shape[1]

    tr_k_mask = (
        (img_idx["role"] == "known")
        & (img_idx["split"] == "train")
        & (~img_idx["reclassified_noise"])
        & (~img_idx["cleanlab_issue"])
        & (~img_idx.get("dedup_dropped", False))
    )
    tr_oe_mask = (img_idx["role"] == "outlier_exposure") & (img_idx["split"] == "train") & (~img_idx.get("dedup_dropped", False))
    va_k_mask = (img_idx["role"] == "known") & (img_idx["split"] == "val")

    classes = sorted(img_idx.loc[tr_k_mask, "species_key"].unique().tolist())
    c2i = {c: i for i, c in enumerate(classes)}
    K = len(classes)  # classes 0..K-1 are known; class K is "other" (outlier exposure)

    X_k = X_all[tr_k_mask.values]
    y_k = np.array([c2i[s] for s in img_idx.loc[tr_k_mask, "species_key"]], dtype=np.int64)

    # Add train augmentations (IR, blur, lowres) for known train
    aug_path = cfg.emb_dir / "img_bioclip_train_aug.f16.npy"
    aug_idx_path = cfg.emb_dir / "img_train_aug_index.parquet"
    if aug_path.exists() and aug_idx_path.exists():
        aug_df = pd.read_parquet(aug_idx_path)
        aug_X = np.load(aug_path).astype(np.float32)
        keep_ids = set(img_idx.loc[tr_k_mask, "item_id"].astype(str))
        am = aug_df["item_id"].astype(str).isin(keep_ids).values
        if am.any():
            X_aug = aug_X[am]
            y_aug = np.array([c2i[s] for s in aug_df.loc[am, "species_key"]], dtype=np.int64)
            X_k_train = np.concatenate([X_k, X_aug], axis=0)
            y_k_train = np.concatenate([y_k, y_aug], axis=0)
        else:
            X_k_train, y_k_train = X_k, y_k
    else:
        X_k_train, y_k_train = X_k, y_k

    X_oe = X_all[tr_oe_mask.values]
    y_oe = np.full(len(X_oe), K, dtype=np.int64)

    X_tr = np.concatenate([X_k_train, X_oe], axis=0)
    y_tr = np.concatenate([y_k_train, y_oe], axis=0)

    # Balanced class weights
    counts = np.bincount(y_tr, minlength=K + 1).astype(np.float32)
    weights = len(y_tr) / ((K + 1) * np.maximum(counts, 1.0))

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    head = nn.Linear(dim, K + 1).to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=dev))

    X_tr_t = torch.tensor(X_tr, dtype=torch.float32)
    y_tr_t = torch.tensor(y_tr, dtype=torch.long)

    # Val sequence aggregation (group WCS by (species, group_id, seq_id) or item_id)
    va_df = img_idx[va_k_mask].copy()
    va_df["_seq"] = va_df["item_id"].astype(str)
    X_va = X_all[va_k_mask.values]
    y_va = np.array([c2i[s] for s in va_df["species_key"]], dtype=np.int64)

    protos = _compute_prototypes(l2_normalize(X_k), y_k, K)

    best_f1 = -1.0
    best_state = {k: v.cpu().clone() for k, v in head.state_dict().items()}
    rng = np.random.default_rng(cfg.seed)

    for _ep in range(epochs):
        head.train()
        perm = rng.permutation(len(X_tr_t))
        for st in range(0, len(perm), 256):
            idx = perm[st : st + 256]
            opt.zero_grad()
            loss = loss_fn(head(X_tr_t[idx].to(dev)), y_tr_t[idx].to(dev))
            loss.backward()
            opt.step()

        head.eval()
        with torch.no_grad():
            va_logits = head(torch.tensor(X_va, dtype=torch.float32, device=dev)).cpu().numpy()[:, :K]
        pred = va_logits.argmax(axis=1)
        f1 = float(f1_score(y_va, pred, average="macro", zero_division=0))
        if f1 > best_f1:
            best_f1 = f1
            best_state = {k: v.cpu().clone() for k, v in head.state_dict().items()}

    head.load_state_dict(best_state)
    head.eval()
    with torch.no_grad():
        va_logits = head(torch.tensor(X_va, dtype=torch.float32, device=dev)).cpu().numpy()[:, :K]
    va_proto = (l2_normalize(X_va) @ protos.T) * 15.0
    va_ens = 0.5 * va_logits + 0.5 * va_proto
    pred_ens = va_ens.argmax(axis=1)
    macro_f1 = float(f1_score(y_va, pred_ens, average="macro", zero_division=0))
    top1 = float((pred_ens == y_va).mean())

    # Domain breakdown (trap vs photo)
    is_photo = (va_df["source"] == "inat").values
    photo_acc = float((pred_ens[is_photo] == y_va[is_photo]).mean()) if is_photo.any() else 0.0
    trap_acc = float((pred_ens[~is_photo] == y_va[~is_photo]).mean()) if (~is_photo).any() else 0.0

    recalls = recall_score(y_va, pred_ens, average=None, labels=list(range(K)), zero_division=0)
    per_class_recall = {classes[i]: round(float(recalls[i]), 4) for i in range(K)}

    # Nearest-centroid baseline on val (T3-T5 gate)
    ncm_top1_i = float((va_proto.argmax(axis=1) == y_va).mean())
    if top1 < ncm_top1_i:
        raise AssertionError(f"T5 gate failed: image ensemble top1 ({top1:.4f}) < nearest-centroid ({ncm_top1_i:.4f})")

    heads_dir = cfg.ml_models_dir / "heads"
    heads_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": best_state, "classes": classes, "dim": dim}, heads_dir / "image_logreg.pt")
    torch.save({"prototypes": torch.tensor(protos), "classes": classes, "dim": dim}, heads_dir / "image_proto.pt")

    # Also report val metrics excluding WCS no_detection frames (diagnostic only; primary uses all val)
    det_mask = ~((va_df["source"] == "wcs") & (va_df["no_detection"].astype(bool))).values
    det_only_f1 = float(f1_score(y_va[det_mask], pred_ens[det_mask], average="macro", zero_division=0)) if det_mask.any() else macro_f1
    det_only_top1 = float((pred_ens[det_mask] == y_va[det_mask]).mean()) if det_mask.any() else top1

    metrics = {
        "n_classes": K,
        "dim": dim,
        "val_ncm_top1": round(ncm_top1_i, 4),
        "val_logreg_macro_f1": round(best_f1, 4),
        "val_ensemble_macro_f1": round(macro_f1, 4),
        "val_ensemble_top1": round(top1, 4),
        "val_det_only_macro_f1": round(det_only_f1, 4),
        "val_det_only_top1": round(det_only_top1, 4),
        "val_photo_acc": round(photo_acc, 4),
        "val_trap_acc": round(trap_acc, 4),
        "per_class_recall": per_class_recall,
    }
    (cfg.val_reports_dir / "t5_image_heads.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return metrics
