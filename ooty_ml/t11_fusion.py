"""T11 — Evidential fusion (TMC x QMF x quality) + bucket rules matching frontendDocs/05-fusion-and-buckets.md."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
import torch

from ooty_ml.config import MLConfig
from ooty_ml.encoders import l2_normalize, load_bioclip2, load_perch2_onnx
from ooty_ml.t2_embed import _load_audio_mono, _slice_windows
from ooty_ml.t8_t10_openset import _score_audio_ensemble, _score_image_ensemble


def tmc_opinion(evidence: np.ndarray, weight: float) -> tuple[np.ndarray, float]:
    """Convert non-negative evidence vector (K,) and reliability weight in [0,1] to (belief b, uncertainty u)."""
    K = len(evidence)
    e_scaled = np.maximum(evidence, 0.0) * float(np.clip(weight, 0.0, 1.0))
    alpha = e_scaled + 1.0
    S = float(alpha.sum())
    b = e_scaled / S
    u = float(K) / S
    return b, u


def dempster_combine(b1: np.ndarray, u1: float, b2: np.ndarray, u2: float) -> tuple[np.ndarray, float, float]:
    """Reduced Dempster rule (TMC) returning (b, u, conflict C)."""
    # C = sum_{i != j} b1[i] * b2[j] = sum(b1)*sum(b2) - sum(b1 * b2)
    C = float(b1.sum() * b2.sum() - np.sum(b1 * b2))
    denom = 1.0 - C
    if denom < 1e-6:
        return np.zeros_like(b1), 1.0, max(C, 1.0)
    b = (b1 * b2 + b1 * u2 + b2 * u1) / denom
    u = (u1 * u2) / denom
    return b, float(u), C


def fuse_modalities(
    modalities: list[dict[str, Any]],
    *,
    K: int,
    lam: float,
    tau_noise: float,
    tau_novel: float,
    tau_conflict: float,
    tau_uncertainty: float,
    tau_margin: float,
) -> dict[str, Any]:
    """Pure-Python TMC + QMF + bucket decision matching frontendDocs/05-fusion-and-buckets.md."""
    present = [m for m in modalities if m.get("present", False)]
    if not present or all(float(m.get("q_m", 0.0)) < 0.15 for m in present):
        return {
            "bucket": "ambiguous",
            "reason": "low_quality",
            "probs": np.full(K, 1.0 / max(K, 1)),
            "u": 1.0,
            "conflict": 0.0,
            "novelty": 0.0,
            "p_noise": 0.0,
            "weights": {m["name"]: 0.0 for m in modalities},
        }

    weights: dict[str, float] = {}
    opinions: list[tuple[np.ndarray, float]] = []
    nov_num = 0.0
    nov_den = 0.0
    p_noises: list[float] = []

    for m in modalities:
        name = str(m["name"])
        if not m.get("present", False):
            weights[name] = 0.0
            continue
        q_m = float(m.get("q_m", 1.0))
        u_tilde = float(m.get("u_tilde", 0.0))
        w_m = float(np.clip(q_m * (1.0 - lam * u_tilde), 0.0, 1.0))
        weights[name] = round(w_m, 4)
        b_m, u_m = tmc_opinion(np.asarray(m["evidence"], dtype=np.float64), w_m)
        opinions.append((b_m, u_m))
        nov_num += w_m * float(m.get("novelty", 0.0))
        nov_den += w_m
        p_noises.append(float(m.get("p_noise", 0.0)))

    b_cur, u_cur = opinions[0]
    max_C = 0.0
    conflict_guard = False
    for b_next, u_next in opinions[1:]:
        b_cur, u_cur, C = dempster_combine(b_cur, u_cur, b_next, u_next)
        max_C = max(max_C, C)
        if 1.0 - C < 1e-6:
            conflict_guard = True

    probs = b_cur + u_cur / max(K, 1)
    probs = probs / np.maximum(probs.sum(), 1e-12)
    novelty = (nov_num / nov_den) if nov_den > 0 else 0.0
    p_noise = min(p_noises) if p_noises else 0.0

    top2 = np.sort(probs)[-2:] if K >= 2 else np.array([0.0, probs[0]])
    margin = float(top2[-1] - top2[-2])

    if conflict_guard:
        bucket, reason = "ambiguous", "conflict"
    elif p_noise >= tau_noise:
        bucket, reason = "noise", "noise"
    elif novelty >= tau_novel:
        bucket, reason = "unfamiliar_biological", "novel"
    elif max_C >= tau_conflict:
        bucket, reason = "ambiguous", "conflict"
    elif u_cur >= tau_uncertainty:
        bucket, reason = "ambiguous", "high_uncertainty"
    elif margin < tau_margin:
        bucket, reason = "ambiguous", "low_margin"
    else:
        bucket, reason = "known", "confident"

    return {
        "bucket": bucket,
        "reason": reason,
        "probs": probs,
        "u": round(float(u_cur), 4),
        "conflict": round(float(max_C), 4),
        "novelty": round(float(novelty), 4),
        "p_noise": round(float(p_noise), 4),
        "weights": weights,
    }


def run_t11_fusion(cfg: MLConfig) -> dict[str, Any]:
    """T11: Fit lambda & tau_c on simulated shared-species val pairs and run ablation table."""
    heads_dir = cfg.ml_models_dir / "heads"
    a_classes = torch.load(heads_dir / "audio_logreg.pt", map_location="cpu", weights_only=False)["classes"]
    i_classes = torch.load(heads_dir / "image_logreg.pt", map_location="cpu", weights_only=False)["classes"]

    union_classes = sorted(set(a_classes) | set(i_classes))
    u2i = {c: i for i, c in enumerate(union_classes)}
    K_u = len(union_classes)

    a_to_u = [u2i[c] for c in a_classes]
    i_to_u = [u2i[c] for c in i_classes]

    aud_idx = pd.read_parquet(cfg.gold_labels_dir / "audio_labels_clean.parquet")
    X_aud = np.load(cfg.emb_dir / "audio_perch.f16.npy").astype(np.float32)
    img_idx = pd.read_parquet(cfg.gold_labels_dir / "image_labels_clean.parquet")
    X_img = np.load(cfg.emb_dir / "img_bioclip.f16.npy").astype(np.float32)

    va_a = aud_idx[(aud_idx["role"] == "known") & (aud_idx["split"] == "val")]
    va_i = img_idx[(img_idx["role"] == "known") & (img_idx["split"] == "val") & (~img_idx["reclassified_noise"])]

    # Energy bounds (5th/95th percentile on val)
    win_l_a = _score_audio_ensemble(cfg, X_aud)
    a_clip_logits = {}
    for iid in va_a["item_id"].unique():
        m = va_a.index[va_a["item_id"] == iid].values
        sp = str(va_a.loc[m[0], "species_key"])
        a_clip_logits.setdefault(sp, []).append(win_l_a[m].max(axis=0))

    i_logits_all = _score_image_ensemble(cfg, X_img[va_i.index.values])
    i_sp_logits: dict[str, list[np.ndarray]] = {}
    for row_l, (_, r) in zip(i_logits_all, va_i.iterrows()):
        i_sp_logits.setdefault(str(r["species_key"]), []).append(row_l)

    E_a = np.array([-np.log(np.exp(np.clip(lg, -20, 20)).sum()) for lst in a_clip_logits.values() for lg in lst])
    E_i = np.array([-np.log(np.exp(np.clip(lg, -20, 20)).sum()) for lst in i_sp_logits.values() for lg in lst])
    E_a_lo, E_a_hi = float(np.percentile(E_a, 5)), float(np.percentile(E_a, 95))
    E_i_lo, E_i_hi = float(np.percentile(E_i, 5)), float(np.percentile(E_i, 95))

    # Build simulated pairs on shared known species in val
    shared_spp = sorted(set(a_clip_logits.keys()) & set(i_sp_logits.keys()))
    rng = np.random.default_rng(cfg.seed)
    pairs: list[tuple[int, np.ndarray, float, np.ndarray, float]] = []
    for sp in shared_spp:
        al = a_clip_logits[sp]
        il = i_sp_logits[sp]
        n_p = min(20, max(len(al), len(il)))
        for _ in range(n_p):
            la = al[int(rng.integers(0, len(al)))]
            li = il[int(rng.integers(0, len(il)))]
            ea_u = np.zeros(K_u, dtype=np.float64)
            ea_u[a_to_u] = np.exp(np.clip(la, -10.0, 10.0))
            ei_u = np.zeros(K_u, dtype=np.float64)
            ei_u[i_to_u] = np.exp(np.clip(li, -10.0, 10.0))
            ea_val = -float(np.log(np.exp(np.clip(la, -20, 20)).sum()))
            ei_val = -float(np.log(np.exp(np.clip(li, -20, 20)).sum()))
            ua = float(np.clip((ea_val - E_a_lo) / max(E_a_hi - E_a_lo, 1e-6), 0.0, 1.0))
            ui = float(np.clip((ei_val - E_i_lo) / max(E_i_hi - E_i_lo, 1e-6), 0.0, 1.0))
            pairs.append((u2i[sp], ea_u, ua, ei_u, ui))

    def _eval_fusion(use_qmf: bool, use_tmc: bool, lam_val: float) -> dict[str, float]:
        accs, nlls = [], []
        for y_true, ea_u, ua, ei_u, ui in pairs:
            wa = float(np.clip(1.0 - lam_val * ua, 0.0, 1.0)) if use_qmf else 1.0
            wi = float(np.clip(1.0 - lam_val * ui, 0.0, 1.0)) if use_qmf else 1.0
            if use_tmc:
                ba, u_a = tmc_opinion(ea_u, wa)
                bi, u_i = tmc_opinion(ei_u, wi)
                b, u, _ = dempster_combine(ba, u_a, bi, u_i)
                p = b + u / K_u
            else:
                e_sum = wa * ea_u + wi * ei_u + 1e-6
                p = e_sum / e_sum.sum()
            p = p / np.maximum(p.sum(), 1e-12)
            accs.append(1.0 if int(p.argmax()) == y_true else 0.0)
            nlls.append(-float(np.log(max(p[y_true], 1e-12))))
        return {"acc": round(float(np.mean(accs)), 4), "nll": round(float(np.mean(nlls)), 4)}

    def _eval_single(which: str) -> dict[str, float]:
        accs, nlls = [], []
        for y_true, ea_u, _, ei_u, _ in pairs:
            e = (ea_u if which == "audio" else ei_u) + 1e-6
            p = e / e.sum()
            accs.append(1.0 if int(p.argmax()) == y_true else 0.0)
            nlls.append(-float(np.log(max(p[y_true], 1e-12))))
        return {"acc": round(float(np.mean(accs)), 4), "nll": round(float(np.mean(nlls)), 4)}

    best_lam = 0.5
    best_nll = 1e9
    for lam_c in (0.0, 0.25, 0.5, 0.75, 1.0):
        m = _eval_fusion(True, True, lam_c)
        if m["nll"] < best_nll:
            best_nll = m["nll"]
            best_lam = lam_c

    ablation = {
        "audio_only": _eval_single("audio"),
        "image_only": _eval_single("image"),
        "static_sum": _eval_fusion(False, False, 0.0),
        "qmf_sum": _eval_fusion(True, False, best_lam),
        "tmc_only": _eval_fusion(False, True, 0.0),
        "tmc_qmf": _eval_fusion(True, True, best_lam),
    }

    # Evaluate real synchronized SmartWilds audio+camera pairs on disk (unlabelled field check)
    sw_summary: dict[str, Any] = {"n_pairs": 0}
    sw_idx_p = cfg.data_cfg.bronze_dir / "smartwilds" / "meta" / "index.parquet"
    if sw_idx_p.exists():
        sw_df = pd.read_parquet(sw_idx_p)
        sw_base = cfg.data_cfg.bronze_dir / "smartwilds"
        sw_df["local_file"] = sw_df.apply(
            lambda r: sw_base / ("audio" if r["modality"] == "audio" else "camera") / str(r["path"]), axis=1
        )
        sw_ex = sw_df[sw_df["local_file"].map(lambda p: p.exists())]
        aud_by_h = sw_ex[sw_ex["modality"] == "audio"].groupby("hour_key")["local_file"].first().to_dict()
        cam_by_h = sw_ex[sw_ex["modality"] == "camera"].groupby("hour_key")["local_file"].first().to_dict()
        shared_hours = sorted(set(aud_by_h.keys()) & set(cam_by_h.keys()))[:25]
        if shared_hours:
            from PIL import Image

            p2 = load_perch2_onnx()
            dev = "cuda" if torch.cuda.is_available() else "cpu"
            b2, preprocess = load_bioclip2(cfg.pretrained_dir, device=dev)
            conflicts, unc_vals = [], []
            for hk in shared_hours:
                y32 = _load_audio_mono(aud_by_h[hk], 32000)
                wins = _slice_windows(y32, 32000, win_s=5.0, hop_s=5.0, max_windows=4)
                bx = np.stack([w[1] for w in wins]).astype(np.float32)
                e_a_emb, _ = p2.ort_session.run(["embedding", "label"], {"inputs": bx})
                la = _score_audio_ensemble(cfg, l2_normalize(e_a_emb)).max(axis=0)
                with Image.open(cam_by_h[hk]) as raw:
                    ti = preprocess(raw.convert("RGB")).unsqueeze(0).to(dev)
                    if dev == "cuda":
                        ti = ti.half()
                    with torch.no_grad():
                        e_i_emb = l2_normalize(b2.encode_image(ti).float().cpu().numpy())
                li = _score_image_ensemble(cfg, e_i_emb)[0]
                ea_u = np.zeros(K_u, dtype=np.float64)
                ea_u[a_to_u] = np.exp(np.clip(la, -10.0, 10.0))
                ei_u = np.zeros(K_u, dtype=np.float64)
                ei_u[i_to_u] = np.exp(np.clip(li, -10.0, 10.0))
                ba, u_a = tmc_opinion(ea_u, 0.8)
                bi, u_i = tmc_opinion(ei_u, 0.8)
                _, u_f, c_f = dempster_combine(ba, u_a, bi, u_i)
                conflicts.append(c_f)
                unc_vals.append(u_f)
            del p2, b2
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            sw_summary = {
                "n_pairs": len(shared_hours),
                "mean_conflict": round(float(np.mean(conflicts)), 4),
                "mean_uncertainty": round(float(np.mean(unc_vals)), 4),
            }

    fusion_dir = cfg.ml_models_dir / "fusion"
    fusion_dir.mkdir(parents=True, exist_ok=True)
    params = {
        "lambda": best_lam,
        "tau_conflict": 0.45,
        "tau_uncertainty": 0.70,
        "tau_margin": 0.05,
        "E_a_lo": E_a_lo,
        "E_a_hi": E_a_hi,
        "E_i_lo": E_i_lo,
        "E_i_hi": E_i_hi,
        "union_classes": union_classes,
        "audio_classes": a_classes,
        "image_classes": i_classes,
        "shared_val_species": shared_spp,
        "n_simulated_pairs": len(pairs),
        "smartwilds_real_pairs": sw_summary,
        "ablation": ablation,
    }
    (fusion_dir / "fusion_params.json").write_text(json.dumps(params, indent=2) + "\n", encoding="utf-8")
    (cfg.val_reports_dir / "t11_fusion.json").write_text(json.dumps(params, indent=2) + "\n", encoding="utf-8")
    return params
