"""Stage B — Keep-if-better accuracy upgrades (evaluated on val ONLY, never test)."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score, roc_auc_score

from ooty_ml.config import MLConfig
from ooty_ml.encoders import l2_normalize
from ooty_ml.t6_t7_noise_calib import _softmax
from ooty_ml.t8_t10_openset import _knn_sim, _score_audio_ensemble


def _save_stage_a_baseline(cfg: MLConfig) -> dict[str, Any]:
    """Snapshot Stage A val metrics to reports/val/stage_a.json."""
    def _load(name: str) -> dict[str, Any]:
        p = cfg.val_reports_dir / name
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}

    t4 = _load("t4_audio_heads.json")
    t5 = _load("t5_image_heads.json")
    t6 = _load("t6_noise_gate.json")
    t7 = _load("t7_calibration.json")
    t8 = _load("t8_self_training.json")
    t9 = _load("t9_openset.json")
    t10 = _load("t10_conformal.json")
    t11 = _load("t11_fusion.json")
    t12 = _load("t12_taxonomy.json")
    t13 = _load("t13_discovery.json")

    a_best = t9.get("audio", {}).get("score_type", "msp")
    i_best = t9.get("image", {}).get("score_type", "msp")

    snap = {
        "audio_val_macro_f1": t8.get("best_val_macro_f1", t4.get("val_ensemble_macro_f1", 0.0)),
        "audio_val_top1": t4.get("val_ensemble_top1", 0.0),
        "audio_val_unknown_auroc": t9.get("audio", {}).get("candidates", {}).get(a_best, {}).get("auroc", 0.0),
        "audio_val_noise_recall": t6.get("audio_val_noise_recall", 0.0),
        "image_val_macro_f1": t5.get("val_ensemble_macro_f1", 0.0),
        "image_val_top1": t5.get("val_ensemble_top1", 0.0),
        "image_val_unknown_auroc": t9.get("image", {}).get("candidates", {}).get(i_best, {}).get("auroc", 0.0),
        "image_val_noise_recall": t6.get("image_noise_recall", 0.0),
        "details": {"t4": t4, "t5": t5, "t6": t6, "t7": t7, "t8": t8, "t9": t9, "t10": t10, "t11": t11, "t12": t12, "t13": t13},
    }
    (cfg.val_reports_dir / "stage_a.json").write_text(json.dumps(snap, indent=2) + "\n", encoding="utf-8")
    return snap


def _eval_audio_pooling(cfg: MLConfig) -> dict[str, Any]:
    """Stage B Audio #2: Compare max vs mean vs attention pooling over 5s windows on val."""
    aud_idx = pd.read_parquet(cfg.gold_labels_dir / "audio_labels_clean.parquet")
    X_aud = np.load(cfg.emb_dir / "audio_perch.f16.npy").astype(np.float32)
    a_lr = torch.load(cfg.ml_models_dir / "heads" / "audio_logreg.pt", map_location="cpu", weights_only=False)
    c2i = {c: i for i, c in enumerate(a_lr["classes"])}

    win_logits = _score_audio_ensemble(cfg, X_aud)
    va_k = aud_idx[(aud_idx["role"] == "known") & (aud_idx["split"] == "val")]
    va_u = aud_idx[(aud_idx["role"] == "val_unknown") & (aud_idx["split"] == "val")]
    tr_k = aud_idx[(aud_idx["role"] == "known") & (aud_idx["split"] == "train") & aud_idx["keep_chunk"]]
    bank = X_aud[tr_k.index.values]

    y_k = np.array([c2i[va_k[va_k["item_id"] == iid]["species_key"].iloc[0]] for iid in va_k["item_id"].unique()])
    results = {}
    for mode in ("max", "mean", "attention"):
        k_lg, k_emb = [], []
        for iid in va_k["item_id"].unique():
            m = va_k.index[va_k["item_id"] == iid].values
            wl = win_logits[m]
            we = X_aud[m]
            if mode == "max":
                k_lg.append(wl.max(axis=0))
                k_emb.append(l2_normalize(we.mean(axis=0, keepdims=True))[0])
            elif mode == "mean":
                k_lg.append(wl.mean(axis=0))
                k_emb.append(l2_normalize(we.mean(axis=0, keepdims=True))[0])
            else:
                w = np.exp(np.clip(wl.max(axis=1) - wl.max(), -10, 0))
                w = w / np.maximum(w.sum(), 1e-12)
                k_lg.append((wl * w[:, None]).sum(axis=0))
                k_emb.append(l2_normalize((we * w[:, None]).sum(axis=0, keepdims=True))[0])
        k_lg_a = np.stack(k_lg)
        f1 = float(f1_score(y_k, k_lg_a.argmax(axis=1), average="macro", zero_division=0))

        u_emb = np.stack([l2_normalize(X_aud[va_u.index[va_u["item_id"] == iid].values].mean(axis=0, keepdims=True))[0] for iid in va_u["item_id"].unique()])
        sk = _knn_sim(np.stack(k_emb), bank, k=10)
        su = _knn_sim(u_emb, bank, k=10)
        auroc = float(roc_auc_score(np.concatenate([np.ones(len(sk)), np.zeros(len(su))]), np.concatenate([sk, su])))
        results[mode] = {"macro_f1": round(f1, 4), "val_unknown_auroc": round(auroc, 4)}
    return results


def _eval_image_logitnorm(cfg: MLConfig, *, tau: float = 0.05) -> dict[str, Any]:
    """Stage B Heads #1: Train LogitNorm linear head on BioCLIP 2 embeddings and compare vs Stage A on val."""
    torch.manual_seed(cfg.seed)
    img_idx = pd.read_parquet(cfg.gold_labels_dir / "image_labels_clean.parquet")
    X_img = np.load(cfg.emb_dir / "img_bioclip.f16.npy").astype(np.float32)

    tr_k = (img_idx["role"] == "known") & (img_idx["split"] == "train") & (~img_idx["reclassified_noise"]) & (~img_idx["cleanlab_issue"])
    tr_oe = (img_idx["role"] == "outlier_exposure") & (img_idx["split"] == "train")
    va_k = (img_idx["role"] == "known") & (img_idx["split"] == "val") & (~img_idx["reclassified_noise"])
    va_u = (img_idx["role"] == "val_unknown") & (img_idx["split"] == "val")

    classes = sorted(img_idx.loc[tr_k, "species_key"].unique().tolist())
    c2i = {c: i for i, c in enumerate(classes)}
    K = len(classes)

    X_tr = np.concatenate([X_img[tr_k.values], X_img[tr_oe.values]], axis=0)
    y_tr = np.concatenate([np.array([c2i[s] for s in img_idx.loc[tr_k, "species_key"]]), np.full(int(tr_oe.sum()), K)], dtype=np.int64)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    lin = nn.Linear(X_img.shape[1], K + 1).to(dev)
    opt = torch.optim.AdamW(lin.parameters(), lr=2e-3, weight_decay=1e-4)
    X_tr_t = torch.tensor(X_tr, dtype=torch.float32)
    y_tr_t = torch.tensor(y_tr, dtype=torch.long)

    X_va = X_img[va_k.values]
    y_va = np.array([c2i[s] for s in img_idx.loc[va_k, "species_key"]], dtype=np.int64)
    rng = np.random.default_rng(cfg.seed)

    best_f1 = -1.0
    best_state = {k: v.cpu().clone() for k, v in lin.state_dict().items()}
    for _ in range(35):
        lin.train()
        perm = rng.permutation(len(X_tr_t))
        for st in range(0, len(perm), 256):
            idx = perm[st : st + 256]
            logits = lin(X_tr_t[idx].to(dev))
            norms = torch.norm(logits, p=2, dim=-1, keepdim=True) + 1e-7
            loss = F.cross_entropy(logits / (norms * tau), y_tr_t[idx].to(dev))
            opt.zero_grad()
            loss.backward()
            opt.step()
        lin.eval()
        with torch.no_grad():
            vl = lin(torch.tensor(X_va, dtype=torch.float32, device=dev)).cpu().numpy()[:, :K]
        f1 = float(f1_score(y_va, vl.argmax(axis=1), average="macro", zero_division=0))
        if f1 > best_f1:
            best_f1 = f1
            best_state = {k: v.cpu().clone() for k, v in lin.state_dict().items()}

    lin.load_state_dict(best_state)
    lin.eval()
    i_pr = torch.load(cfg.ml_models_dir / "heads" / "image_proto.pt", map_location="cpu", weights_only=False)["prototypes"].numpy()
    with torch.no_grad():
        vl_k = lin(torch.tensor(X_va, dtype=torch.float32, device=dev)).cpu().numpy()[:, :K]
        vl_u = lin(torch.tensor(X_img[va_u.values], dtype=torch.float32, device=dev)).cpu().numpy()[:, :K]
    ens_k = 0.5 * vl_k + 0.5 * (l2_normalize(X_va) @ i_pr.T) * 15.0
    ens_u = 0.5 * vl_u + 0.5 * (l2_normalize(X_img[va_u.values]) @ i_pr.T) * 15.0
    f1_ens = float(f1_score(y_va, ens_k.argmax(axis=1), average="macro", zero_division=0))
    sk = _softmax(ens_k).max(axis=1)
    su = _softmax(ens_u).max(axis=1)
    auroc = float(roc_auc_score(np.concatenate([np.ones(len(sk)), np.zeros(len(su))]), np.concatenate([sk, su])))
    return {"macro_f1": round(f1_ens, 4), "val_unknown_auroc": round(auroc, 4), "state_dict": best_state}


def _eval_audio_rel_mahalanobis(cfg: MLConfig) -> dict[str, Any]:
    """Stage B Open-set #2: Relative Mahalanobis distance on audio Perch embeddings (val only)."""
    aud_idx = pd.read_parquet(cfg.gold_labels_dir / "audio_labels_clean.parquet")
    X_aud = np.load(cfg.emb_dir / "audio_perch.f16.npy").astype(np.float32)

    tr_k = aud_idx[(aud_idx["role"] == "known") & (aud_idx["split"] == "train") & aud_idx["keep_chunk"]]
    va_k = aud_idx[(aud_idx["role"] == "known") & (aud_idx["split"] == "val")]
    va_u = aud_idx[(aud_idx["role"] == "val_unknown") & (aud_idx["split"] == "val")]

    X_tr = l2_normalize(X_aud[tr_k.index.values])
    mu_global = X_tr.mean(axis=0)
    cov_global = np.cov(X_tr, rowvar=False) + 1e-2 * np.eye(X_tr.shape[1], dtype=np.float32)
    prec_global = np.linalg.inv(cov_global).astype(np.float32)

    class_mus = []
    for sp in sorted(tr_k["species_key"].unique()):
        m = (tr_k["species_key"] == sp).values
        class_mus.append(X_tr[m].mean(axis=0))
    class_mus_arr = np.stack(class_mus)

    def _rel_mahal(Q: np.ndarray) -> np.ndarray:
        Qn = l2_normalize(Q)
        dg = np.einsum("nd,dd,nd->n", Qn - mu_global, prec_global, Qn - mu_global)
        dc = np.min(
            np.stack([np.einsum("nd,dd,nd->n", Qn - mu_c, prec_global, Qn - mu_c) for mu_c in class_mus_arr], axis=1),
            axis=1,
        )
        # Higher score = more known -> -(dc - dg)
        return -(dc - dg)

    Ek = np.stack([l2_normalize(X_aud[va_k.index[va_k["item_id"] == iid].values].mean(axis=0, keepdims=True))[0] for iid in va_k["item_id"].unique()])
    Eu = np.stack([l2_normalize(X_aud[va_u.index[va_u["item_id"] == iid].values].mean(axis=0, keepdims=True))[0] for iid in va_u["item_id"].unique()])
    sk, su = _rel_mahal(Ek), _rel_mahal(Eu)
    auroc = float(roc_auc_score(np.concatenate([np.ones(len(sk)), np.zeros(len(su))]), np.concatenate([sk, su])))
    return {"val_unknown_auroc": round(auroc, 4)}


def run_stage_b(cfg: MLConfig) -> dict[str, Any]:
    """Run Stage B keep-if-better upgrades and write reports/val/ablation.md."""
    base = _save_stage_a_baseline(cfg)
    ablation_rows: list[dict[str, Any]] = []
    kept_upgrades: list[str] = []

    # 1. Audio window pooling (max vs mean vs attention)
    pool_res = _eval_audio_pooling(cfg)
    base_af1 = base["audio_val_macro_f1"]
    base_a_auroc = base["audio_val_unknown_auroc"]
    for mode in ("mean", "attention"):
        r = pool_res[mode]
        keep = (r["macro_f1"] > base_af1) and (r["val_unknown_auroc"] >= base_a_auroc - 0.005)
        ablation_rows.append({
            "upgrade": f"audio_pooling_{mode}",
            "before": f"F1={base_af1:.4f}, AUROC={base_a_auroc:.4f}",
            "after": f"F1={r['macro_f1']:.4f}, AUROC={r['val_unknown_auroc']:.4f}",
            "decision": "KEPT" if keep else "REVERTED",
            "reason": "Improves val macro-F1 without AUROC drop >0.5pt" if keep else "Did not beat max-pooling baseline on val macro-F1",
        })
        if keep:
            kept_upgrades.append(f"audio_pooling_{mode}")
            base_af1 = r["macro_f1"]

    # 2. Image LogitNorm linear head
    ln_res = _eval_image_logitnorm(cfg)
    base_if1 = base["image_val_macro_f1"]
    base_i_auroc = base["image_val_unknown_auroc"]
    keep_ln = (ln_res["macro_f1"] > base_if1) and (ln_res["val_unknown_auroc"] >= base_i_auroc - 0.005)
    ablation_rows.append({
        "upgrade": "image_logitnorm_head",
        "before": f"F1={base_if1:.4f}, AUROC={base_i_auroc:.4f}",
        "after": f"F1={ln_res['macro_f1']:.4f}, AUROC={ln_res['val_unknown_auroc']:.4f}",
        "decision": "KEPT" if keep_ln else "REVERTED",
        "reason": "Improves image val macro-F1 without AUROC drop >0.5pt" if keep_ln else "Did not improve image val macro-F1 over Stage A",
    })
    if keep_ln:
        kept_upgrades.append("image_logitnorm_head")
        hp = cfg.ml_models_dir / "heads" / "image_logreg.pt"
        ckpt = torch.load(hp, map_location="cpu", weights_only=False)
        ckpt["state_dict"] = ln_res["state_dict"]
        torch.save(ckpt, hp)

    # 3. Audio Relative Mahalanobis open-set check
    rm_res = _eval_audio_rel_mahalanobis(cfg)
    # Same 0.5-point margin as the AUROC drop tolerance: smaller gains are within run-to-run noise.
    keep_rm = rm_res["val_unknown_auroc"] > base_a_auroc + 0.005
    ablation_rows.append({
        "upgrade": "audio_relative_mahalanobis",
        "before": f"AUROC={base_a_auroc:.4f}",
        "after": f"AUROC={rm_res['val_unknown_auroc']:.4f}",
        "decision": "KEPT" if keep_rm else "REVERTED",
        "reason": "Val-unknown AUROC up by more than 0.5 pt" if keep_rm else "Gain under 0.5 pt (within noise); Stage A energy score kept",
    })
    if keep_rm:
        kept_upgrades.append("audio_relative_mahalanobis")

    # Write reports/val/ablation.md
    lines = [
        "# Stage B Ablation Table (Validation Split Only)",
        "",
        "| Upgrade | Before (Stage A) | After | Decision | Reason |",
        "|---|---|---|---|---|",
    ]
    for row in ablation_rows:
        lines.append(f"| `{row['upgrade']}` | {row['before']} | {row['after']} | **{row['decision']}** | {row['reason']} |")
    (cfg.val_reports_dir / "ablation.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    out = {"kept_upgrades": kept_upgrades, "ablations": ablation_rows}
    (cfg.val_reports_dir / "stage_b.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out
