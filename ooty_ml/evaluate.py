"""T15 evaluation entrypoint: python -m ooty_ml evaluate --split <val|test> --out <dir>.

NEVER run on the real test split during development; unit-tested on a tiny synthetic fixture.
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import average_precision_score, f1_score, precision_recall_fscore_support, roc_auc_score

from ooty_ml.config import MLConfig
from ooty_ml.encoders import l2_normalize
from ooty_ml.scoring import open_set_score, thresholds_for
from ooty_ml.t6_t7_noise_calib import _softmax, compute_ece
from ooty_ml.t8_t10_openset import _fpr_at_95_tpr


def evaluate_split(cfg: MLConfig, *, split: str, out_dir: Path) -> dict[str, Any]:
    """Evaluate trained heads, calibration, noise gate, open-set (near/far), and conformal sets on `split`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    heads_dir = cfg.ml_models_dir / "heads"
    thresh_cfg = yaml.safe_load((cfg.ml_models_dir / "openset" / "thresholds.yaml").read_text())
    qhat_cfg = json.loads((cfg.ml_models_dir / "conformal" / "qhat.json").read_text())

    report: dict[str, Any] = {"split": split, "audio": {}, "image": {}}

    # --- Audio ---
    aud_idx = pd.read_parquet(cfg.gold_labels_dir / "audio_labels_clean.parquet")
    X_aud = np.load(cfg.emb_dir / "audio_perch.f16.npy").astype(np.float32)
    a_lr = torch.load(heads_dir / "audio_logreg.pt", map_location="cpu", weights_only=False)
    a_pr = torch.load(heads_dir / "audio_proto.pt", map_location="cpu", weights_only=False)
    T_a = float(json.loads((cfg.ml_models_dir / "calib" / "audio.json").read_text())["temperature"])
    a_bank = np.load(cfg.ml_models_dir / "openset" / "audio_train_known_bank.f16.npy").astype(np.float32)

    lin_a = torch.nn.Linear(a_lr["dim"], len(a_lr["classes"]))
    lin_a.load_state_dict(a_lr["state_dict"])
    lin_a.eval()
    c2i_a = {c: i for i, c in enumerate(a_lr["classes"])}

    with torch.no_grad():
        win_lg = lin_a(torch.tensor(X_aud, dtype=torch.float32)).numpy()
    win_pr = (l2_normalize(X_aud) @ a_pr["prototypes"].numpy().T) * 10.0
    win_ens = 0.5 * win_lg + 0.5 * win_pr

    k_sub = aud_idx[(aud_idx["role"] == "known") & (aud_idx["split"] == split)]
    if not k_sub.empty:
        k_ids = k_sub["item_id"].unique().tolist()
        k_logits = np.stack([win_ens[k_sub.index[k_sub["item_id"] == iid].values].max(axis=0) for iid in k_ids])
        k_embs = np.stack([l2_normalize(X_aud[k_sub.index[k_sub["item_id"] == iid].values].mean(axis=0, keepdims=True))[0] for iid in k_ids])
        y_k = np.array([c2i_a[k_sub[k_sub["item_id"] == iid]["species_key"].iloc[0]] for iid in k_ids])
        probs_k = _softmax(k_logits / T_a)
        preds_k = probs_k.argmax(axis=1)
        qhat_a = float(qhat_cfg["audio"]["qhat"])
        cov_a = float((probs_k[np.arange(len(y_k)), y_k] >= (1.0 - qhat_a)).mean())

        Y_oh = np.zeros_like(probs_k)
        Y_oh[np.arange(len(y_k)), y_k] = 1.0
        aps = [average_precision_score(Y_oh[:, c], probs_k[:, c]) for c in range(len(a_lr["classes"])) if Y_oh[:, c].sum() > 0]
        report["audio"]["known"] = {
            "n": len(y_k),
            "macro_f1": round(float(f1_score(y_k, preds_k, average="macro", zero_division=0)), 4),
            "top1": round(float((preds_k == y_k).mean()), 4),
            "cmap": round(float(np.mean(aps)) if aps else 0.0, 4),
            "ece": round(compute_ece(probs_k, y_k), 4),
            "conformal_coverage": round(cov_a, 4),
        }

        # Unknowns (near vs far)
        unk_role = "val_unknown" if split == "val" else "test_unknown"
        u_sub = aud_idx[(aud_idx["role"] == unk_role) & (aud_idx["split"] == split)]
        if not u_sub.empty:
            os_type, _, _ = thresholds_for(thresh_cfg, "audio")
            sk = open_set_score(os_type, k_logits, T_a, emb=k_embs, bank=a_bank)
            u_ids = u_sub["item_id"].unique().tolist()
            u_logits = np.stack([win_ens[u_sub.index[u_sub["item_id"] == iid].values].max(axis=0) for iid in u_ids])
            u_embs = np.stack([l2_normalize(X_aud[u_sub.index[u_sub["item_id"] == iid].values].mean(axis=0, keepdims=True))[0] for iid in u_ids])
            su = open_set_score(os_type, u_logits, T_a, emb=u_embs, bank=a_bank)
            y_os = np.concatenate([np.ones(len(sk)), np.zeros(len(su))])
            all_s = np.concatenate([sk, su])
            report["audio"]["unknown"] = {
                "n": len(su),
                "auroc": round(float(roc_auc_score(y_os, all_s)), 4),
                "fpr95": round(_fpr_at_95_tpr(y_os, all_s), 4),
            }

    # Audio noise gate on split
    n_sub = aud_idx[(aud_idx["role"].isin(["noise", "known"])) & (aud_idx["split"] == split)]
    if not n_sub.empty and (n_sub["role"] == "noise").any():
        with (cfg.ml_models_dir / "noise_gate" / "audio_noise_gate.pkl").open("rb") as f:
            ng_a = pickle.load(f)
        aq = pd.read_parquet(cfg.quality_dir / "audio_quality.parquet").drop_duplicates("item_id")
        nm = n_sub.merge(aq[["item_id"] + ng_a["qual_cols"]], on="item_id", how="left").fillna(0.0)
        X_q = nm[ng_a["qual_cols"]].values.astype(np.float32)
        X_f = np.concatenate([l2_normalize(X_aud[n_sub.index.values]), (X_q - ng_a["q_mean"]) / ng_a["q_std"]], axis=1)
        p_noise = ng_a["clf"].predict_proba(X_f)[:, 0]
        y_n = (n_sub["role"] == "noise").astype(int).values
        pr, rc, _, _ = precision_recall_fscore_support(y_n, (p_noise >= ng_a.get("tau_noise", 0.5)).astype(int), average="binary", zero_division=0)
        report["audio"]["noise"] = {"precision": round(float(pr), 4), "recall": round(float(rc), 4)}

    # --- Images ---
    img_idx = pd.read_parquet(cfg.gold_labels_dir / "image_labels_clean.parquet")
    X_img = np.load(cfg.emb_dir / "img_bioclip.f16.npy").astype(np.float32)
    i_lr = torch.load(heads_dir / "image_logreg.pt", map_location="cpu", weights_only=False)
    i_pr = torch.load(heads_dir / "image_proto.pt", map_location="cpu", weights_only=False)
    T_i = float(json.loads((cfg.ml_models_dir / "calib" / "image.json").read_text())["temperature"])
    i_bank = np.load(cfg.ml_models_dir / "openset" / "image_train_known_bank.f16.npy").astype(np.float32)
    K_i = len(i_lr["classes"])

    lin_i = torch.nn.Linear(i_lr["dim"], K_i + 1)
    lin_i.load_state_dict(i_lr["state_dict"])
    lin_i.eval()
    c2i_i = {c: i for i, c in enumerate(i_lr["classes"])}

    ki_sub = img_idx[(img_idx["role"] == "known") & (img_idx["split"] == split)]
    if not ki_sub.empty:
        X_ki = X_img[ki_sub.index.values]
        with torch.no_grad():
            lg_ki = lin_i(torch.tensor(X_ki, dtype=torch.float32)).numpy()[:, :K_i]
        ens_ki = 0.5 * lg_ki + 0.5 * (l2_normalize(X_ki) @ i_pr["prototypes"].numpy().T) * 15.0
        probs_ki = _softmax(ens_ki / T_i)
        y_ki = np.array([c2i_i[s] for s in ki_sub["species_key"]])
        preds_ki = probs_ki.argmax(axis=1)
        qhat_i = float(qhat_cfg["image"]["qhat"])
        cov_i = float((probs_ki[np.arange(len(y_ki)), y_ki] >= (1.0 - qhat_i)).mean())
        report["image"]["known"] = {
            "n": len(y_ki),
            "macro_f1": round(float(f1_score(y_ki, preds_ki, average="macro", zero_division=0)), 4),
            "top1": round(float((preds_ki == y_ki).mean()), 4),
            "ece": round(compute_ece(probs_ki, y_ki), 4),
            "conformal_coverage": round(cov_i, 4),
        }

        unk_role_i = "val_unknown" if split == "val" else "test_unknown"
        ui_sub = img_idx[(img_idx["role"] == unk_role_i) & (img_idx["split"] == split)]
        if not ui_sub.empty:
            X_ui = X_img[ui_sub.index.values]
            with torch.no_grad():
                lg_ui = lin_i(torch.tensor(X_ui, dtype=torch.float32)).numpy()[:, :K_i]
            ens_ui = 0.5 * lg_ui + 0.5 * (l2_normalize(X_ui) @ i_pr["prototypes"].numpy().T) * 15.0
            os_type_i, _, _ = thresholds_for(thresh_cfg, "image")
            sk_i = open_set_score(os_type_i, ens_ki, T_i, emb=X_ki, bank=i_bank)
            su_i = open_set_score(os_type_i, ens_ui, T_i, emb=X_ui, bank=i_bank)
            y_os_i = np.concatenate([np.ones(len(sk_i)), np.zeros(len(su_i))])
            all_si = np.concatenate([sk_i, su_i])
            report["image"]["unknown"] = {
                "n": len(su_i),
                "auroc": round(float(roc_auc_score(y_os_i, all_si)), 4),
                "fpr95": round(_fpr_at_95_tpr(y_os_i, all_si), 4),
            }

    (out_dir / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
