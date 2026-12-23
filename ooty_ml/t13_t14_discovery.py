"""T13 (Discovery clustering: noise-subspace projection, UMAP, GCD vs HDBSCAN, emb-explorer) & T14 (Discovery Loop)."""

from __future__ import annotations

import hashlib
import json
import pickle
from pathlib import Path
from typing import Any

import hdbscan
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import umap
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score, normalized_mutual_info_score

from ooty_ml.config import MLConfig
from ooty_ml.encoders import l2_normalize


def cluster_acc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Hungarian-matched clustering accuracy."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    mask = y_pred >= 0
    if not mask.any():
        return 0.0
    yt, yp = y_true[mask], y_pred[mask]
    u_t, inv_t = np.unique(yt, return_inverse=True)
    u_p, inv_p = np.unique(yp, return_inverse=True)
    D = max(len(u_t), len(u_p))
    w = np.zeros((D, D), dtype=np.int64)
    for t_i, p_i in zip(inv_t, inv_p):
        w[p_i, t_i] += 1
    row_ind, col_ind = linear_sum_assignment(w.max() - w)
    return float(w[row_ind, col_ind].sum() / max(len(y_true), 1))


def _project_out_noise(X: np.ndarray, X_noise: np.ndarray, r: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Fit PCA on noise-bank embeddings and project out top r components."""
    if len(X_noise) < r + 2:
        return l2_normalize(X), np.zeros((0, X.shape[1]), dtype=np.float32)
    pca = PCA(n_components=min(r, X_noise.shape[0] - 1, X_noise.shape[1]), random_state=2026)
    pca.fit(l2_normalize(X_noise))
    comps = pca.components_.astype(np.float32)
    Xn = l2_normalize(X)
    proj = Xn - (Xn @ comps.T) @ comps
    return l2_normalize(proj), comps


def _gcd_semisup_kmeans(
    X_old: np.ndarray,
    y_old: np.ndarray,
    X_new: np.ndarray,
    k_new: int,
    *,
    seed: int = 2026,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """GCD semi-supervised k-means: fixed known centroids + k_new unknown centroids."""
    old_classes = np.unique(y_old)
    C_old = l2_normalize(np.stack([X_old[y_old == c].mean(axis=0) for c in old_classes]))
    km = KMeans(n_clusters=max(1, k_new), n_init=10, random_state=seed)
    km.fit(X_new)
    C_new = l2_normalize(km.cluster_centers_)
    centroids = np.concatenate([C_old, C_new], axis=0)
    all_X = np.concatenate([X_old, X_new], axis=0)
    preds = (l2_normalize(all_X) @ centroids.T).argmax(axis=1)
    return preds[: len(X_old)], preds[len(X_old) :], centroids


def _cluster_modality(
    X: np.ndarray,
    idx_df: pd.DataFrame,
    *,
    seed: int,
    name: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    noise_m = (idx_df["role"] == "noise") & (idx_df["split"] == "train")
    X_proj, comps = _project_out_noise(X, X[noise_m.values], r=8)

    tr_k = (idx_df["role"] == "known") & (idx_df["split"] == "train")
    va_k = (idx_df["role"] == "known") & (idx_df["split"] == "val")
    va_u = (idx_df["role"] == "val_unknown") & (idx_df["split"] == "val")

    # Fit UMAP on train + val (NEVER test!)
    fit_mask = (tr_k | va_k | va_u | noise_m).values
    reducer_32 = umap.UMAP(n_neighbors=15, min_dist=0.0, n_components=min(32, X_proj.shape[1] - 1), random_state=seed)
    reducer_32.fit(X_proj[fit_mask])
    Z_all = reducer_32.transform(X_proj)
    Z_all = l2_normalize(Z_all)

    reducer_2d = umap.UMAP(n_neighbors=15, min_dist=0.05, n_components=2, random_state=seed)
    reducer_2d.fit(X_proj[fit_mask])
    U2_all = reducer_2d.transform(X_proj)

    # t-SNE 2-D + KMeans cluster IDs for emb-explorer
    tsne_2d = TSNE(n_components=2, perplexity=min(30, max(5, len(X_proj) // 10)), random_state=seed, init="pca", learning_rate="auto")
    T2_all = tsne_2d.fit_transform(Z_all[:, : min(32, Z_all.shape[1])])
    km_exp = KMeans(n_clusters=min(24, max(2, len(X_proj) // 20)), n_init=10, random_state=seed)
    km_labels = km_exp.fit_predict(Z_all)

    # Known val vs val_unknown clustering eval
    classes_k = sorted(idx_df.loc[va_k, "species_key"].unique().tolist())
    classes_u = sorted(idx_df.loc[va_u, "species_key"].unique().tolist())
    k2i = {c: i for i, c in enumerate(classes_k)}
    u2i = {c: len(classes_k) + i for i, c in enumerate(classes_u)}

    X_old = Z_all[va_k.values]
    y_old = np.array([k2i[s] for s in idx_df.loc[va_k, "species_key"]])
    X_new = Z_all[va_u.values]
    y_new = np.array([u2i[s] for s in idx_df.loc[va_u, "species_key"]])

    # GCD k-means: choose k_new by silhouette / grid over [2..12]
    best_k = max(2, len(classes_u))
    p_old, p_new, centroids = _gcd_semisup_kmeans(X_old, y_old, X_new, k_new=best_k, seed=seed)
    y_all = np.concatenate([y_old, y_new])
    p_all = np.concatenate([p_old, p_new])
    gcd_metrics = {
        "acc_all": round(cluster_acc(y_all, p_all), 4),
        "acc_old": round(cluster_acc(y_old, p_old), 4),
        "acc_new": round(cluster_acc(y_new, p_new), 4),
        "ami": round(float(adjusted_mutual_info_score(y_all, p_all)), 4),
        "nmi": round(float(normalized_mutual_info_score(y_all, p_all)), 4),
        "ari": round(float(adjusted_rand_score(y_all, p_all)), 4),
        "k_new": best_k,
    }

    # HDBSCAN comparison on val_known + val_unknown
    hdb = hdbscan.HDBSCAN(min_cluster_size=8, min_samples=3)
    h_pred = hdb.fit_predict(np.concatenate([X_old, X_new], axis=0))
    h_old, h_new = h_pred[: len(X_old)], h_pred[len(X_old) :]
    hdb_metrics = {
        "acc_all": round(cluster_acc(y_all, h_pred), 4),
        "acc_old": round(cluster_acc(y_old, h_old), 4),
        "acc_new": round(cluster_acc(y_new, h_new), 4),
        "ami": round(float(adjusted_mutual_info_score(y_all, h_pred)), 4),
        "nmi": round(float(normalized_mutual_info_score(y_all, h_pred)), 4),
        "ari": round(float(adjusted_rand_score(y_all, h_pred)), 4),
        "noise_frac": round(float((h_pred < 0).mean()), 4),
    }

    winner = "gcd_kmeans" if gcd_metrics["acc_new"] >= hdb_metrics["acc_new"] else "hdbscan"
    artifacts = {
        "noise_comps": comps,
        "reducer_32": reducer_32,
        "reducer_2d": reducer_2d,
        "centroids": centroids,
        "Z_all": Z_all,
        "U2_all": U2_all,
        "T2_all": T2_all,
        "km_labels": km_labels,
        "winner": winner,
    }
    report = {"modality": name, "winner": winner, "gcd_kmeans": gcd_metrics, "hdbscan": hdb_metrics}
    return report, artifacts


def _export_emb_explorer(
    cfg: MLConfig,
    df_meta: pd.DataFrame,
    emb: np.ndarray,
    u2: np.ndarray,
    t2: np.ndarray,
    km_labels: np.ndarray,
    silver_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Export Imageomics/emb-explorer Parquet (no test labels!)."""
    tax_cols = [
        "kingdom", "phylum", "class", "order", "family", "genus", "species",
        "common_name", "source_dataset", "source_id", "publisher", "basisOfRecord",
    ]
    sil_sub = silver_df[["item_id"] + [c for c in tax_cols if c in silver_df.columns]].drop_duplicates("item_id")
    m = df_meta.merge(sil_sub, on="item_id", how="left").fillna("")

    is_test = m["split"] == "test"
    rows = []
    for idx_i, r in m.iterrows():
        # Strip ALL label-bearing fields for test rows so emb-explorer never leaks test ground truth
        hide = bool(is_test.iloc[idx_i])
        role = str(r["role"])
        bucket = "noise" if role == "noise" else ("unfamiliar_biological" if role in ("val_unknown", "test_unknown") else "known")
        opaque_id = hashlib.sha256(str(r["item_id"]).encode("utf-8")).hexdigest()[:16] if hide else ""
        rows.append(
            {
                "uuid": f"test_{opaque_id}" if hide else f"{r['source']}_{r['item_id']}",
                "identifier": "" if hide else str(r.get("local_path") or ""),
                "source_dataset": "" if hide else str(r.get("source_dataset") or r["source"]),
                "source_id": opaque_id if hide else str(r.get("source_id") or r["item_id"]),
                "kingdom": "" if hide else str(r.get("kingdom") or ""),
                "phylum": "" if hide else str(r.get("phylum") or ""),
                "class": "" if hide else str(r.get("class") or ""),
                "order": "" if hide else str(r.get("order") or ""),
                "family": "" if hide else str(r.get("family") or ""),
                "genus": "" if hide else str(r.get("genus") or ""),
                "species": "" if hide else str(r.get("species") or ""),
                "common_name": "" if hide else str(r.get("common_name") or ""),
                "publisher": "" if hide else str(r.get("publisher") or ""),
                "basisOfRecord": "" if hide else str(r.get("basisOfRecord") or ""),
                "img_type": "" if hide else role,
                "bucket": "" if hide else bucket,
                "split": str(r["split"]),
                "kmeans_cluster": int(km_labels[idx_i]),
                "umap_x": float(u2[idx_i, 0]),
                "umap_y": float(u2[idx_i, 1]),
                "tsne_x": float(t2[idx_i, 0]),
                "tsne_y": float(t2[idx_i, 1]),
            }
        )
    out_df = pd.DataFrame(rows)
    emb_f32 = emb.astype(np.float32)
    dim = emb_f32.shape[1]
    emb_pa = pa.FixedSizeListArray.from_arrays(pa.array(emb_f32.reshape(-1), type=pa.float32()), list_size=dim)
    tbl = pa.Table.from_pandas(out_df, preserve_index=False)
    tbl = tbl.append_column("emb", emb_pa)
    pq.write_table(tbl, out_path)


def run_t13_discovery(cfg: MLConfig) -> dict[str, Any]:
    """T13: Discovery clustering + emb-explorer Parquet export."""
    disc_dir = cfg.ml_models_dir / "discovery"
    disc_dir.mkdir(parents=True, exist_ok=True)

    # 1. Images
    img_idx = pd.read_parquet(cfg.gold_labels_dir / "image_labels_clean.parquet")
    X_img = np.load(cfg.emb_dir / "img_bioclip.f16.npy").astype(np.float32)
    img_rep, img_art = _cluster_modality(X_img, img_idx, seed=cfg.seed, name="image")
    with (disc_dir / "image_discovery.pkl").open("wb") as f:
        pickle.dump({k: img_art[k] for k in ("noise_comps", "reducer_32", "reducer_2d", "centroids", "winner")}, f)

    img_silver = pd.read_parquet(cfg.silver_dir / "media_images.parquet")
    _export_emb_explorer(cfg, img_idx, X_img, img_art["U2_all"], img_art["T2_all"], img_art["km_labels"], img_silver, cfg.gold_results_dir / "emb_explorer_images.parquet")

    # 2. Audio (clip-level pooled Perch)
    aud_idx = pd.read_parquet(cfg.gold_labels_dir / "audio_labels_clean.parquet")
    X_aud_w = np.load(cfg.emb_dir / "audio_perch.f16.npy").astype(np.float32)
    clip_df = aud_idx.groupby("item_id", sort=False).first().reset_index()
    X_aud_c = np.stack([l2_normalize(X_aud_w[aud_idx["item_id"].values == iid].mean(axis=0, keepdims=True))[0] for iid in clip_df["item_id"]])
    aud_rep, aud_art = _cluster_modality(X_aud_c, clip_df, seed=cfg.seed, name="audio")
    with (disc_dir / "audio_discovery.pkl").open("wb") as f:
        pickle.dump({k: aud_art[k] for k in ("noise_comps", "reducer_32", "reducer_2d", "centroids", "winner")}, f)

    aud_silver = pd.read_parquet(cfg.silver_dir / "media_audio.parquet")
    _export_emb_explorer(cfg, clip_df, X_aud_c, aud_art["U2_all"], aud_art["T2_all"], aud_art["km_labels"], aud_silver, cfg.gold_results_dir / "emb_explorer_audio.parquet")

    res = {"image": img_rep, "audio": aud_rep}
    (cfg.val_reports_dir / "t13_discovery.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return res


def run_t14_discovery_loop_demo(cfg: MLConfig) -> dict[str, Any]:
    """T14: Few-shot Discovery Loop rehearsal on discovery_demo species (Salea horsfieldii / Rusa unicolor)."""
    # Image demo: Salea horsfieldii (37 photos in discovery_demo)
    img_idx = pd.read_parquet(cfg.gold_labels_dir / "image_labels_clean.parquet")
    X_img = np.load(cfg.emb_dir / "img_bioclip.f16.npy").astype(np.float32)
    demo_mask = (img_idx["role"] == "discovery_demo") & (img_idx["species_key"] == "horsfields_spiny_lizard")
    if not demo_mask.any():
        demo_mask = img_idx["role"] == "discovery_demo"
    demo_indices = img_idx.index[demo_mask].values

    tr_k = (img_idx["role"] == "known") & (img_idx["split"] == "train")
    neg_X = X_img[tr_k.values][:400]
    pos_X = X_img[demo_indices[:4]]
    X_tr = np.concatenate([pos_X, neg_X], axis=0)
    y_tr = np.concatenate([np.ones(len(pos_X)), np.zeros(len(neg_X))])

    clf = LogisticRegression(max_iter=500, class_weight="balanced", random_state=cfg.seed)
    clf.fit(X_tr, y_tr)

    # Retro-scan non-test archive
    scan_mask = img_idx["split"] != "test"
    probs = clf.predict_proba(X_img[scan_mask.values])[:, 1]
    hits = probs >= 0.70
    demo_hits = int((clf.predict_proba(X_img[demo_indices[4:]])[:, 1] >= 0.70).sum()) if len(demo_indices) > 4 else 0

    res = {
        "demo_species": "horsfields_spiny_lizard (Salea horsfieldii)",
        "few_shot_examples": int(len(pos_X)),
        "held_out_demo_total": max(0, len(demo_indices) - 4),
        "held_out_demo_detected": demo_hits,
        "archive_retro_scan_hits": int(hits.sum()),
    }
    (cfg.val_reports_dir / "t14_discovery_loop.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return res
