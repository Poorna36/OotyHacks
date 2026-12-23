"""T6 (Noise Gate: insect choruses = biological) & T7 (Calibration: Temperature + Platt, ECE)."""

from __future__ import annotations

import json
import pickle
from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support

from ooty_ml.config import MLConfig
from ooty_ml.encoders import l2_normalize


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error for top-1 confidence."""
    conf = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    acc = (preds == labels).astype(np.float32)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        if m.any():
            ece += float(m.mean()) * abs(float(acc[m].mean()) - float(conf[m].mean()))
    return float(ece)


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(np.clip(z, -30.0, 30.0))
    return e / np.maximum(e.sum(axis=1, keepdims=True), 1e-12)


def run_t6_noise_gate(cfg: MLConfig) -> dict[str, Any]:
    """T6: Audio & Image noise gates. Insect choruses (Insecta) must count as biological."""
    aud_idx = pd.read_parquet(cfg.gold_labels_dir / "audio_labels_clean.parquet")
    X_aud = np.load(cfg.emb_dir / "audio_perch.f16.npy").astype(np.float32)
    aq = pd.read_parquet(cfg.quality_dir / "audio_quality.parquet").drop_duplicates("item_id")
    aud_m = aud_idx.merge(
        aq[["item_id", "snr_db", "spectral_flatness", "pulse_rate", "zcr", "rain_energy_ratio"]],
        on="item_id",
        how="left",
    ).fillna(0.0)

    qual_cols = ["snr_db", "spectral_flatness", "pulse_rate", "zcr", "rain_energy_ratio"]
    X_q = aud_m[qual_cols].values.astype(np.float32)
    # Standardize quality features
    q_mean = X_q.mean(axis=0, keepdims=True)
    q_std = np.maximum(X_q.std(axis=0, keepdims=True), 1e-6)
    X_feat = np.concatenate([l2_normalize(X_aud), (X_q - q_mean) / q_std], axis=1)

    # Bio = known + aux + insecta + esc50 train animals; Noise = esc50 train abiotic/human; tune threshold on val
    y_bio = np.full(len(aud_m), -1, dtype=np.int64)
    is_esc = aud_m["source"] == "esc50"
    is_probe = aud_m["role"] == "probe"
    is_noise = aud_m["role"] == "noise"
    y_bio[is_esc & is_probe] = 1
    y_bio[is_esc & is_noise] = 0
    y_bio[(~is_esc) & aud_m["role"].isin(["known", "aux"]) & (aud_m["split"] == "train")] = 1

    tr_mask = (y_bio >= 0) & (aud_m["split"] == "train")
    va_mask = is_esc & (y_bio >= 0) & (aud_m["split"] == "val")

    clf = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=cfg.seed)
    clf.fit(X_feat[tr_mask], y_bio[tr_mask])

    # Tune tau_noise on val (ESC-50 fold 4)
    p_noise_va = clf.predict_proba(X_feat[va_mask])[:, 0]
    y_noise_va = 1 - y_bio[va_mask]
    best_tau, best_f1 = 0.5, -1.0
    for tau in np.linspace(0.30, 0.70, 9):
        p_hat = (p_noise_va >= tau).astype(int)
        _, _, f1_t, _ = precision_recall_fscore_support(y_noise_va, p_hat, average="binary", zero_division=0)
        if f1_t > best_f1:
            best_f1 = float(f1_t)
            best_tau = float(tau)
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_noise_va, (p_noise_va >= best_tau).astype(int), average="binary", zero_division=0
    )

    # Check insect choruses (Insecta) % routed to biological (1)
    ins_mask = (aud_m["source"] == "insectset").values
    ins_bio_rate = float((clf.predict(X_feat[ins_mask]) == 1).mean()) if ins_mask.any() else 1.0

    # Image noise gate: MegaDetector no_detection + quality -> animal vs empty
    img_idx = pd.read_parquet(cfg.gold_labels_dir / "image_labels_clean.parquet")
    iq = pd.read_parquet(cfg.quality_dir / "image_quality.parquet").drop_duplicates("item_id")
    iq_cols = ["box_conf", "box_area_frac", "laplacian_var", "brightness", "is_ir"]
    img_m = img_idx.drop(columns=[c for c in iq_cols if c in img_idx.columns]).merge(
        iq[["item_id", *iq_cols]], on="item_id", how="left"
    ).fillna(0.0)
    X_iq = img_m[iq_cols].values.astype(np.float32)
    iq_mean = X_iq.mean(axis=0, keepdims=True)
    iq_std = np.maximum(X_iq.std(axis=0, keepdims=True), 1e-6)
    X_iq_n = (X_iq - iq_mean) / iq_std
    # Content + quality, like the audio gate: quality alone calls frames from unseen camera sites "empty".
    X_img_emb = np.load(cfg.emb_dir / "img_bioclip.f16.npy").astype(np.float32)
    X_ifeat = np.concatenate([l2_normalize(X_img_emb), X_iq_n], axis=1)

    # Train: animals = known (minus MegaDetector-empty frames) + outlier-exposure frames (other sites/species);
    # noise = empty frames + train frames MegaDetector found empty (T3).
    y_img_bio = np.full(len(img_m), -1, dtype=np.int64)
    is_tr = img_m["split"] == "train"
    y_img_bio[is_tr & (img_m["role"] == "known") & (~img_m["reclassified_noise"])] = 1
    y_img_bio[is_tr & (img_m["role"] == "outlier_exposure")] = 1
    y_img_bio[is_tr & ((img_m["role"] == "noise") | img_m["reclassified_noise"])] = 0
    if "dedup_dropped" in img_m.columns:
        y_img_bio[img_m["dedup_dropped"].astype(bool).values & is_tr.values] = -1

    img_clf = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=cfg.seed)
    img_clf.fit(X_ifeat[y_img_bio >= 0], y_img_bio[y_img_bio >= 0])

    # Tune on val. Ground-truth roles only: animals = known + val_unknown, noise = empty frames.
    # Maximise noise F1 subject to animal recall >= 0.95 (known and unknown animals alike).
    va = (img_m["split"] == "val") & img_m["role"].isin(["known", "val_unknown", "noise"])
    if "dedup_dropped" in img_m.columns:
        va &= ~img_m["dedup_dropped"].astype(bool)
    p_inoise_va = img_clf.predict_proba(X_ifeat[va.values])[:, 0]
    y_inoise_va = (img_m.loc[va, "role"] == "noise").astype(int).values
    roles_va = img_m.loc[va, "role"].values
    best_itau, best_if1 = 0.95, -1.0
    for tau in np.linspace(0.05, 0.99, 95):
        pred_n = (p_inoise_va >= tau).astype(int)
        animal_rec = float((pred_n[y_inoise_va == 0] == 0).mean())
        _, _, f1_t, _ = precision_recall_fscore_support(y_inoise_va, pred_n, average="binary", zero_division=0)
        if animal_rec >= 0.95 and f1_t > best_if1:
            best_if1 = float(f1_t)
            best_itau = float(tau)
    ipred_n = (p_inoise_va >= best_itau).astype(int)
    iprec, irec, if1, _ = precision_recall_fscore_support(y_inoise_va, ipred_n, average="binary", zero_division=0)
    ianimal_rec = float((ipred_n[roles_va == "known"] == 0).mean())
    iunk_rec = float((ipred_n[roles_va == "val_unknown"] == 0).mean())

    ng_dir = cfg.ml_models_dir / "noise_gate"
    ng_dir.mkdir(parents=True, exist_ok=True)
    with (ng_dir / "audio_noise_gate.pkl").open("wb") as f:
        pickle.dump({"clf": clf, "q_mean": q_mean, "q_std": q_std, "qual_cols": qual_cols, "tau_noise": best_tau}, f)
    with (ng_dir / "image_noise_gate.pkl").open("wb") as f:
        pickle.dump(
            {"clf": img_clf, "q_mean": iq_mean, "q_std": iq_std, "qual_cols": iq_cols, "tau_noise": best_itau, "uses_embedding": True},
            f,
        )

    res = {
        "audio_tau_noise": round(best_tau, 4),
        "audio_val_noise_precision": round(float(prec), 4),
        "audio_val_noise_recall": round(float(rec), 4),
        "audio_val_noise_f1": round(float(f1), 4),
        "insect_chorus_biological_rate": round(ins_bio_rate, 4),
        "image_tau_noise": round(best_itau, 4),
        "image_noise_precision": round(float(iprec), 4),
        "image_noise_recall": round(float(irec), 4),
        "image_noise_f1": round(float(if1), 4),
        "image_known_animal_recall": round(ianimal_rec, 4),
        "image_val_unknown_animal_recall": round(iunk_rec, 4),
        "image_gate_features": "bioclip2 embedding + quality",
    }
    (cfg.val_reports_dir / "t6_noise_gate.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return res


def run_t7_calibration(cfg: MLConfig) -> dict[str, Any]:
    """T7: Fit global temperature T on val for audio & image heads; report ECE before/after."""
    heads_dir = cfg.ml_models_dir / "heads"
    calib_dir = cfg.ml_models_dir / "calib"
    calib_dir.mkdir(parents=True, exist_ok=True)

    # 1. Audio calibration
    aud_idx = pd.read_parquet(cfg.gold_labels_dir / "audio_labels_clean.parquet")
    X_aud = np.load(cfg.emb_dir / "audio_perch.f16.npy").astype(np.float32)
    a_lr = torch.load(heads_dir / "audio_logreg.pt", map_location="cpu", weights_only=False)
    a_pr = torch.load(heads_dir / "audio_proto.pt", map_location="cpu", weights_only=False)
    classes_a = a_lr["classes"]
    c2i_a = {c: i for i, c in enumerate(classes_a)}
    K_a = len(classes_a)

    lin_a = torch.nn.Linear(a_lr["dim"], K_a)
    lin_a.load_state_dict(a_lr["state_dict"])
    lin_a.eval()
    protos_a = a_pr["prototypes"].numpy()

    va_a = aud_idx[(aud_idx["role"] == "known") & (aud_idx["split"] == "val")]
    va_ids_a = va_a["item_id"].unique().tolist()
    y_va_a = np.array([c2i_a[va_a[va_a["item_id"] == iid]["species_key"].iloc[0]] for iid in va_ids_a])

    with torch.no_grad():
        win_lg = lin_a(torch.tensor(X_aud, dtype=torch.float32)).numpy()
    win_pr = (l2_normalize(X_aud) @ protos_a.T) * 10.0
    win_ens = 0.5 * win_lg + 0.5 * win_pr
    va_logits_a = np.stack([win_ens[va_a.index[va_a["item_id"] == iid].values].max(axis=0) for iid in va_ids_a])

    probs_before_a = _softmax(va_logits_a)
    ece_before_a = compute_ece(probs_before_a, y_va_a)

    def _nll_a(T: float) -> float:
        p = _softmax(va_logits_a / max(T, 0.05))
        return float(-np.log(np.maximum(p[np.arange(len(y_va_a)), y_va_a], 1e-12)).mean())

    opt_a = minimize_scalar(_nll_a, bounds=(0.1, 10.0), method="bounded")
    T_a = float(opt_a.x)
    probs_after_a = _softmax(va_logits_a / T_a)
    ece_after_a = compute_ece(probs_after_a, y_va_a)
    (calib_dir / "audio.json").write_text(json.dumps({"temperature": round(T_a, 4), "ece_before": round(ece_before_a, 4), "ece_after": round(ece_after_a, 4)}, indent=2) + "\n")

    # 2. Image calibration
    img_idx = pd.read_parquet(cfg.gold_labels_dir / "image_labels_clean.parquet")
    X_img = np.load(cfg.emb_dir / "img_bioclip.f16.npy").astype(np.float32)
    i_lr = torch.load(heads_dir / "image_logreg.pt", map_location="cpu", weights_only=False)
    i_pr = torch.load(heads_dir / "image_proto.pt", map_location="cpu", weights_only=False)
    classes_i = i_lr["classes"]
    c2i_i = {c: i for i, c in enumerate(classes_i)}
    K_i = len(classes_i)

    lin_i = torch.nn.Linear(i_lr["dim"], K_i + 1)
    lin_i.load_state_dict(i_lr["state_dict"])
    lin_i.eval()
    protos_i = i_pr["prototypes"].numpy()

    va_i = img_idx[(img_idx["role"] == "known") & (img_idx["split"] == "val")]
    X_va_i = X_img[va_i.index.values]
    y_va_i = np.array([c2i_i[s] for s in va_i["species_key"]])
    with torch.no_grad():
        lg_i = lin_i(torch.tensor(X_va_i, dtype=torch.float32)).numpy()[:, :K_i]
    pr_i = (l2_normalize(X_va_i) @ protos_i.T) * 15.0
    va_logits_i = 0.5 * lg_i + 0.5 * pr_i

    probs_before_i = _softmax(va_logits_i)
    ece_before_i = compute_ece(probs_before_i, y_va_i)

    def _nll_i(T: float) -> float:
        p = _softmax(va_logits_i / max(T, 0.05))
        return float(-np.log(np.maximum(p[np.arange(len(y_va_i)), y_va_i], 1e-12)).mean())

    opt_i = minimize_scalar(_nll_i, bounds=(0.1, 10.0), method="bounded")
    T_i = float(opt_i.x)
    probs_after_i = _softmax(va_logits_i / T_i)
    ece_after_i = compute_ece(probs_after_i, y_va_i)
    (calib_dir / "image.json").write_text(json.dumps({"temperature": round(T_i, 4), "ece_before": round(ece_before_i, 4), "ece_after": round(ece_after_i, 4)}, indent=2) + "\n")

    res = {
        "audio": {"temperature": round(T_a, 4), "ece_before": round(ece_before_a, 4), "ece_after": round(ece_after_a, 4)},
        "image": {"temperature": round(T_i, 4), "ece_before": round(ece_before_i, 4), "ece_after": round(ece_after_i, 4)},
    }
    (cfg.val_reports_dir / "t7_calibration.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return res
