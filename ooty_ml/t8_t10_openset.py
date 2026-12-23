"""T8 (Self-training on 120 soundscapes), T9 (Open-set score & thresholds on val-unknowns), T10 (Conformal sets)."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import roc_auc_score

from ooty_ml.config import MLConfig
from ooty_ml.encoders import l2_normalize
from ooty_ml.scoring import open_set_score, pick_bucket_thresholds
from ooty_ml.t4_t5_heads import train_audio_heads
from ooty_ml.t6_t7_noise_calib import _softmax, run_t7_calibration


def _score_audio_ensemble(cfg: MLConfig, X: np.ndarray) -> np.ndarray:
    heads_dir = cfg.ml_models_dir / "heads"
    a_lr = torch.load(heads_dir / "audio_logreg.pt", map_location="cpu", weights_only=False)
    a_pr = torch.load(heads_dir / "audio_proto.pt", map_location="cpu", weights_only=False)
    lin = torch.nn.Linear(a_lr["dim"], len(a_lr["classes"]))
    lin.load_state_dict(a_lr["state_dict"])
    lin.eval()
    with torch.no_grad():
        lg = lin(torch.tensor(X, dtype=torch.float32)).numpy()
    pr = (l2_normalize(X) @ a_pr["prototypes"].numpy().T) * 10.0
    return 0.5 * lg + 0.5 * pr


def _score_image_ensemble(cfg: MLConfig, X: np.ndarray) -> np.ndarray:
    heads_dir = cfg.ml_models_dir / "heads"
    i_lr = torch.load(heads_dir / "image_logreg.pt", map_location="cpu", weights_only=False)
    i_pr = torch.load(heads_dir / "image_proto.pt", map_location="cpu", weights_only=False)
    K = len(i_lr["classes"])
    lin = torch.nn.Linear(i_lr["dim"], K + 1)
    lin.load_state_dict(i_lr["state_dict"])
    lin.eval()
    with torch.no_grad():
        lg = lin(torch.tensor(X, dtype=torch.float32)).numpy()[:, :K]
    pr = (l2_normalize(X) @ i_pr["prototypes"].numpy().T) * 15.0
    return 0.5 * lg + 0.5 * pr


def run_t8_self_training(cfg: MLConfig, *, conf_thresh: float = 0.55) -> dict[str, Any]:
    """T8: Self-training on the 120 training soundscapes (<= 2 rounds), keep if val macro-F1 improves."""
    aud_idx = pd.read_parquet(cfg.gold_labels_dir / "audio_labels_clean.parquet")
    X_all = np.load(cfg.emb_dir / "audio_perch.f16.npy").astype(np.float32)

    sc_mask = (aud_idx["role"] == "soundscape_train").values
    sc_X = X_all[sc_mask]

    r0_metrics = json.loads((cfg.val_reports_dir / "t4_audio_heads.json").read_text())
    r0_f1 = float(r0_metrics["val_ensemble_macro_f1"])
    rounds = [{"round": 0, "val_macro_f1": r0_f1, "pseudo_windows": 0, "kept": True}]
    best_f1 = r0_f1

    for rnd in (1, 2):
        if len(sc_X) == 0:
            break
        cal = json.loads((cfg.ml_models_dir / "calib" / "audio.json").read_text())
        T = float(cal["temperature"])
        logits = _score_audio_ensemble(cfg, sc_X)
        probs = _softmax(logits / max(T, 0.05))
        max_p = probs.max(axis=1)
        keep = max_p >= conf_thresh
        n_pseudo = int(keep.sum())
        if n_pseudo == 0:
            rounds.append({"round": rnd, "val_macro_f1": best_f1, "pseudo_windows": 0, "kept": False})
            break

        # Cap pseudo-labels at 45% of known train windows
        n_known_tr = int(((aud_idx["role"] == "known") & (aud_idx["split"] == "train")).sum())
        cap = max(1, int(0.45 * n_known_tr))
        if n_pseudo > cap:
            top_idx = np.argsort(-max_p)[:cap]
            pX = sc_X[top_idx]
            pY = probs[top_idx]
        else:
            pX = sc_X[keep]
            pY = probs[keep]

        # Backup current heads in case round degrades val macro-F1
        heads_dir = cfg.ml_models_dir / "heads"
        bak_lr = (heads_dir / "audio_logreg.pt").read_bytes()
        bak_pr = (heads_dir / "audio_proto.pt").read_bytes()

        m = train_audio_heads(cfg, pseudo_X=pX, pseudo_Y=pY)
        f1 = float(m["val_ensemble_macro_f1"])
        kept = f1 > best_f1
        rounds.append({"round": rnd, "val_macro_f1": f1, "pseudo_windows": int(len(pX)), "kept": kept})
        if kept:
            best_f1 = f1
            run_t7_calibration(cfg)
        else:
            (heads_dir / "audio_logreg.pt").write_bytes(bak_lr)
            (heads_dir / "audio_proto.pt").write_bytes(bak_pr)
            (cfg.val_reports_dir / "t4_audio_heads.json").write_text(json.dumps(r0_metrics, indent=2) + "\n")
            break

    res = {"rounds": rounds, "best_val_macro_f1": best_f1}
    (cfg.val_reports_dir / "t8_self_training.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return res


def _knn_sim(Q: np.ndarray, Bank: np.ndarray, k: int = 10) -> np.ndarray:
    Qn = l2_normalize(Q)
    Bn = l2_normalize(Bank)
    sim = Qn @ Bn.T
    kk = min(k, sim.shape[1])
    return np.sort(sim, axis=1)[:, -kk:].mean(axis=1)


def _fpr_at_95_tpr(y_true: np.ndarray, scores: np.ndarray) -> float:
    """y_true: 1=known, 0=unknown. Higher score = more known."""
    pos_scores = np.sort(scores[y_true == 1])
    if len(pos_scores) == 0:
        return 1.0
    thr = pos_scores[int(0.05 * len(pos_scores))]
    neg_scores = scores[y_true == 0]
    return float((neg_scores >= thr).mean()) if len(neg_scores) > 0 else 0.0


def _pick_thresholds(s_known: np.ndarray, s_unk: np.ndarray) -> tuple[float, float]:
    """Pick tau_known (<= 5% false-known rate on val-unknowns) and tau_unknown (<= 5% false-unknown on val-known)."""
    tau_known = float(np.quantile(s_unk, 0.95)) if len(s_unk) > 0 else 0.5
    tau_unknown = float(np.quantile(s_known, 0.05)) if len(s_known) > 0 else 0.2
    if tau_unknown > tau_known:
        tau_unknown = tau_known * 0.85
    return round(tau_known, 4), round(tau_unknown, 4)


def run_t9_openset(cfg: MLConfig) -> dict[str, Any]:
    """T9: Compare open-set scores on val-known vs val-unknown ONLY (never touch test-unknowns)."""
    os_dir = cfg.ml_models_dir / "openset"
    os_dir.mkdir(parents=True, exist_ok=True)

    # --- Audio ---
    aud_idx = pd.read_parquet(cfg.gold_labels_dir / "audio_labels_clean.parquet")
    X_aud = np.load(cfg.emb_dir / "audio_perch.f16.npy").astype(np.float32)
    T_a = float(json.loads((cfg.ml_models_dir / "calib" / "audio.json").read_text())["temperature"])

    tr_k_a = (aud_idx["role"] == "known") & (aud_idx["split"] == "train") & aud_idx["keep_chunk"]
    va_k_a = aud_idx[(aud_idx["role"] == "known") & (aud_idx["split"] == "val")]
    va_u_a = aud_idx[(aud_idx["role"] == "val_unknown") & (aud_idx["split"] == "val")]

    def _pool_clips(df_sub: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        c_embs, c_logits = [], []
        win_logits = _score_audio_ensemble(cfg, X_aud)
        for iid in df_sub["item_id"].unique():
            idx = df_sub.index[df_sub["item_id"] == iid].values
            c_embs.append(l2_normalize(X_aud[idx].mean(axis=0, keepdims=True))[0])
            c_logits.append(win_logits[idx].max(axis=0))
        return np.stack(c_embs), np.stack(c_logits)

    Ek_a, Lk_a = _pool_clips(va_k_a)
    Eu_a, Lu_a = _pool_clips(va_u_a)
    y_os_a = np.concatenate([np.ones(len(Ek_a)), np.zeros(len(Eu_a))])

    # Candidates: MSP, Energy, Cosine-kNN
    bank_a = l2_normalize(X_aud[tr_k_a.values])
    msp_k_a, msp_u_a = open_set_score("msp", Lk_a, T_a), open_set_score("msp", Lu_a, T_a)
    eng_k_a, eng_u_a = open_set_score("energy", Lk_a, T_a), open_set_score("energy", Lu_a, T_a)
    knn_k_a = open_set_score("cosine_knn", Lk_a, T_a, emb=Ek_a, bank=bank_a)
    knn_u_a = open_set_score("cosine_knn", Lu_a, T_a, emb=Eu_a, bank=bank_a)

    aud_cands = {
        "msp": (msp_k_a, msp_u_a),
        "energy": (eng_k_a, eng_u_a),
        "cosine_knn": (knn_k_a, knn_u_a),
    }
    aud_scores = {}
    for name, (sk, su) in aud_cands.items():
        all_s = np.concatenate([sk, su])
        aud_scores[name] = {
            "auroc": round(float(roc_auc_score(y_os_a, all_s)), 4),
            "fpr95": round(_fpr_at_95_tpr(y_os_a, all_s), 4),
        }
    best_a = max(aud_scores.keys(), key=lambda k: aud_scores[k]["auroc"])
    thr_a = pick_bucket_thresholds(*aud_cands[best_a])
    tau_ka, tau_ua = thr_a["tau_known"], thr_a["tau_unknown"]

    # Near vs far breakdown for audio val_unknown
    va_u_kinds_a = np.array([str(va_u_a[va_u_a["item_id"] == iid].get("unknown_kind", pd.Series([""])).iloc[0]) for iid in va_u_a["item_id"].unique()])
    aud_near_far: dict[str, Any] = {}
    sk_a_best, su_a_best = aud_cands[best_a]
    for kind_val in ("near", "far"):
        km = va_u_kinds_a == kind_val
        if km.any():
            yk_nf = np.concatenate([np.ones(len(sk_a_best)), np.zeros(int(km.sum()))])
            sk_nf = np.concatenate([sk_a_best, su_a_best[km]])
            aud_near_far[kind_val] = {
                "n": int(km.sum()),
                "auroc": round(float(roc_auc_score(yk_nf, sk_nf)), 4),
                "fpr95": round(_fpr_at_95_tpr(yk_nf, sk_nf), 4),
            }

    # --- Images ---
    img_idx = pd.read_parquet(cfg.gold_labels_dir / "image_labels_clean.parquet")
    X_img = np.load(cfg.emb_dir / "img_bioclip.f16.npy").astype(np.float32)
    T_i = float(json.loads((cfg.ml_models_dir / "calib" / "image.json").read_text())["temperature"])

    tr_k_i = (img_idx["role"] == "known") & (img_idx["split"] == "train") & (~img_idx["reclassified_noise"])
    va_k_i = img_idx[(img_idx["role"] == "known") & (img_idx["split"] == "val")]
    va_u_i = img_idx[(img_idx["role"] == "val_unknown") & (img_idx["split"] == "val")]

    Ek_i = X_img[va_k_i.index.values]
    Eu_i = X_img[va_u_i.index.values]
    Lk_i = _score_image_ensemble(cfg, Ek_i)
    Lu_i = _score_image_ensemble(cfg, Eu_i)
    y_os_i = np.concatenate([np.ones(len(Ek_i)), np.zeros(len(Eu_i))])

    bank_i = l2_normalize(X_img[tr_k_i.values])
    msp_k_i, msp_u_i = open_set_score("msp", Lk_i, T_i), open_set_score("msp", Lu_i, T_i)
    eng_k_i, eng_u_i = open_set_score("energy", Lk_i, T_i), open_set_score("energy", Lu_i, T_i)
    knn_k_i = open_set_score("cosine_knn", Lk_i, T_i, emb=Ek_i, bank=bank_i)
    knn_u_i = open_set_score("cosine_knn", Lu_i, T_i, emb=Eu_i, bank=bank_i)

    img_cands = {
        "msp": (msp_k_i, msp_u_i),
        "energy": (eng_k_i, eng_u_i),
        "cosine_knn": (knn_k_i, knn_u_i),
    }
    img_scores = {}
    for name, (sk, su) in img_cands.items():
        all_s = np.concatenate([sk, su])
        img_scores[name] = {
            "auroc": round(float(roc_auc_score(y_os_i, all_s)), 4),
            "fpr95": round(_fpr_at_95_tpr(y_os_i, all_s), 4),
        }
    best_i = max(img_scores.keys(), key=lambda k: img_scores[k]["auroc"])
    thr_i = pick_bucket_thresholds(*img_cands[best_i])
    tau_ki, tau_ui = thr_i["tau_known"], thr_i["tau_unknown"]

    # Near vs far breakdown for image val_unknown
    va_u_kinds_i = va_u_i["unknown_kind"].astype(str).values if "unknown_kind" in va_u_i.columns else np.array(["far"] * len(va_u_i))
    img_near_far: dict[str, Any] = {}
    sk_i_best, su_i_best = img_cands[best_i]
    for kind_val in ("near", "far"):
        km = va_u_kinds_i == kind_val
        if km.any():
            yk_nf = np.concatenate([np.ones(len(sk_i_best)), np.zeros(int(km.sum()))])
            sk_nf = np.concatenate([sk_i_best, su_i_best[km]])
            img_near_far[kind_val] = {
                "n": int(km.sum()),
                "auroc": round(float(roc_auc_score(yk_nf, sk_nf)), 4),
                "fpr95": round(_fpr_at_95_tpr(yk_nf, sk_nf), 4),
            }

    # Save train known banks for cosine_knn at inference
    np.save(os_dir / "audio_train_known_bank.f16.npy", l2_normalize(X_aud[tr_k_a.values]).astype(np.float16))
    np.save(os_dir / "image_train_known_bank.f16.npy", l2_normalize(X_img[tr_k_i.values]).astype(np.float16))

    thresh_cfg = {
        "audio": {
            "score_type": best_a, "threshold_score_type": best_a, "tau_known": tau_ka, "tau_unknown": tau_ua,
            "threshold_rule": "val grid search, balanced accuracy with ambiguous = half credit",
            "val_bucket_objective": thr_a["val_objective"], "candidates": aud_scores, "near_vs_far": aud_near_far,
        },
        "image": {
            "score_type": best_i, "threshold_score_type": best_i, "tau_known": tau_ki, "tau_unknown": tau_ui,
            "threshold_rule": "val grid search, balanced accuracy with ambiguous = half credit",
            "val_bucket_objective": thr_i["val_objective"], "candidates": img_scores, "near_vs_far": img_near_far,
        },
    }
    (os_dir / "thresholds.yaml").write_text(yaml.safe_dump(thresh_cfg, sort_keys=False), encoding="utf-8")
    (cfg.val_reports_dir / "t9_openset.json").write_text(json.dumps(thresh_cfg, indent=2) + "\n", encoding="utf-8")
    return thresh_cfg


def run_t10_conformal(cfg: MLConfig, *, alpha: float = 0.10) -> dict[str, Any]:
    """T10: Split conformal prediction sets (alpha = 0.10) calibrated on known-val."""
    conf_dir = cfg.ml_models_dir / "conformal"
    conf_dir.mkdir(parents=True, exist_ok=True)

    # Audio
    aud_idx = pd.read_parquet(cfg.gold_labels_dir / "audio_labels_clean.parquet")
    X_aud = np.load(cfg.emb_dir / "audio_perch.f16.npy").astype(np.float32)
    T_a = float(json.loads((cfg.ml_models_dir / "calib" / "audio.json").read_text())["temperature"])
    classes_a = torch.load(cfg.ml_models_dir / "heads" / "audio_logreg.pt", map_location="cpu", weights_only=False)["classes"]
    c2i_a = {c: i for i, c in enumerate(classes_a)}

    va_a = aud_idx[(aud_idx["role"] == "known") & (aud_idx["split"] == "val")]
    va_ids_a = va_a["item_id"].unique().tolist()
    win_l_a = _score_audio_ensemble(cfg, X_aud)
    logits_a = np.stack([win_l_a[va_a.index[va_a["item_id"] == iid].values].max(axis=0) for iid in va_ids_a])
    probs_a = _softmax(logits_a / T_a)
    y_a = np.array([c2i_a[va_a[va_a["item_id"] == iid]["species_key"].iloc[0]] for iid in va_ids_a])
    scores_a = 1.0 - probs_a[np.arange(len(y_a)), y_a]
    n_a = len(scores_a)
    q_level_a = min(1.0, np.ceil((n_a + 1) * (1.0 - alpha)) / max(n_a, 1))
    qhat_a = float(np.quantile(scores_a, q_level_a))
    sets_a = probs_a >= (1.0 - qhat_a)
    cov_a = float(sets_a[np.arange(n_a), y_a].mean())
    sizes_a = sets_a.sum(axis=1)

    # Image
    img_idx = pd.read_parquet(cfg.gold_labels_dir / "image_labels_clean.parquet")
    X_img = np.load(cfg.emb_dir / "img_bioclip.f16.npy").astype(np.float32)
    T_i = float(json.loads((cfg.ml_models_dir / "calib" / "image.json").read_text())["temperature"])
    classes_i = torch.load(cfg.ml_models_dir / "heads" / "image_logreg.pt", map_location="cpu", weights_only=False)["classes"]
    c2i_i = {c: i for i, c in enumerate(classes_i)}

    va_i = img_idx[(img_idx["role"] == "known") & (img_idx["split"] == "val")]
    logits_i = _score_image_ensemble(cfg, X_img[va_i.index.values])
    probs_i = _softmax(logits_i / T_i)
    y_i = np.array([c2i_i[s] for s in va_i["species_key"]])
    scores_i = 1.0 - probs_i[np.arange(len(y_i)), y_i]
    n_i = len(scores_i)
    q_level_i = min(1.0, np.ceil((n_i + 1) * (1.0 - alpha)) / max(n_i, 1))
    qhat_i = float(np.quantile(scores_i, q_level_i))
    sets_i = probs_i >= (1.0 - qhat_i)
    cov_i = float(sets_i[np.arange(n_i), y_i].mean())
    sizes_i = sets_i.sum(axis=1)

    res = {
        "alpha": alpha,
        "audio": {
            "qhat": round(qhat_a, 4),
            "val_coverage": round(cov_a, 4),
            "mean_set_size": round(float(sizes_a.mean()), 3),
            "size_0": int((sizes_a == 0).sum()),
            "size_1": int((sizes_a == 1).sum()),
            "size_ge2": int((sizes_a >= 2).sum()),
        },
        "image": {
            "qhat": round(qhat_i, 4),
            "val_coverage": round(cov_i, 4),
            "mean_set_size": round(float(sizes_i.mean()), 3),
            "size_0": int((sizes_i == 0).sum()),
            "size_1": int((sizes_i == 1).sum()),
            "size_ge2": int((sizes_i >= 2).sum()),
        },
    }
    (conf_dir / "qhat.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    (cfg.val_reports_dir / "t10_conformal.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return res
