"""End-to-end evaluation through the shipped predict path.

Copies every file of a split to a temporary folder under random names (so no label can come
from a path), runs predict_path on it, then scores the predictions against the split labels.
`evaluate --split test --via-predict` is the T15 command; run it once, at the end.
"""

from __future__ import annotations

import json
import random
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score

from ooty_ml.config import MLConfig
from ooty_ml.predict import AUDIO_EXTS, IMAGE_EXTS, predict_path
from ooty_ml.t8_t10_openset import _fpr_at_95_tpr

BUCKETS = ["known", "unfamiliar_biological", "noise", "ambiguous"]
NOT_NOISE = "biological"


def _ece(conf: np.ndarray, correct: np.ndarray, n_bins: int = 15) -> float:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(conf[m].mean() - correct[m].mean())
    return float(e)


def _split_files(cfg: MLConfig, split: str) -> pd.DataFrame:
    """One row per file of the split that survived quarantine and embedding dedup."""
    unk_role = "val_unknown" if split == "val" else "test_unknown"
    roles = {"known", unk_role, "noise", "probe", "herp_trap_test"}
    out = []
    for mod, gold, silver in (
        ("audio", "audio_labels_clean.parquet", "media_audio.parquet"),
        ("image", "image_labels_clean.parquet", "media_images.parquet"),
    ):
        g = pd.read_parquet(cfg.gold_labels_dir / gold)
        g = g[(g["split"] == split) & g["role"].isin(roles) & (~g["dedup_dropped"].astype(bool))]
        g = g.drop_duplicates("item_id")[["item_id", "species_key", "role", "unknown_kind", "local_path"]]
        s = pd.read_parquet(cfg.silver_dir / silver, columns=["item_id", "family", "genus"]).drop_duplicates("item_id")
        g = g.merge(s, on="item_id", how="left")
        g["modality"] = mod
        out.append(g)
    return pd.concat(out, ignore_index=True)


def _truth_bucket(row: pd.Series, known_classes: dict[str, set[str]], unk_role: str) -> str:
    role = row["role"]
    if role == "known":
        return "known"
    if role == "noise":
        return "noise"
    if role == unk_role:
        return "unfamiliar_biological"
    if role == "herp_trap_test":
        return "known" if row["species_key"] in known_classes[row["modality"]] else "unfamiliar_biological"
    return NOT_NOISE  # probe: real animal sounds outside our classes; only "not noise" is checked


def evaluate_via_predict(cfg: MLConfig, *, split: str, out_dir: Path, keep_inputs: bool = False) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    unk_role = "val_unknown" if split == "val" else "test_unknown"
    files = _split_files(cfg, split)

    heads = cfg.ml_models_dir / "heads"
    known_classes = {
        "audio": set(torch.load(heads / "audio_logreg.pt", map_location="cpu", weights_only=False)["classes"]),
        "image": set(torch.load(heads / "image_logreg.pt", map_location="cpu", weights_only=False)["classes"]),
    }

    # Copy under random names; the key stays in memory and in out_dir only.
    in_dir = out_dir / "_inputs"
    if in_dir.exists():
        shutil.rmtree(in_dir)
    in_dir.mkdir(parents=True)
    order = list(range(len(files)))
    random.Random(cfg.seed).shuffle(order)
    names = [""] * len(files)
    for n, i in enumerate(order):
        src = cfg.data_cfg.bronze_dir.parent / files.loc[i, "local_path"]
        ext = Path(files.loc[i, "local_path"]).suffix.lower()
        if ext not in AUDIO_EXTS | IMAGE_EXTS:
            continue
        names[i] = f"x{n:06d}{ext}"
        shutil.copyfile(src, in_dir / names[i])
    files["file"] = names
    files = files[files["file"] != ""].reset_index(drop=True)

    preds = predict_path(cfg, in_dir, out_dir / "preds.parquet")
    preds["file"] = preds["file_path"].map(lambda p: Path(p).name)
    m = files.merge(preds, on="file", how="left", suffixes=("_true", ""))
    m["truth"] = m.apply(_truth_bucket, axis=1, known_classes=known_classes, unk_role=unk_role)

    report: dict[str, Any] = {"split": split, "path": "via_predict", "n_files": int(len(m)),
                              "n_predicted": int(m["bucket"].notna().sum())}
    for mod in ("audio", "image"):
        s = m[m["modality_true"] == mod]
        r: dict[str, Any] = {}
        c = s[s["truth"].isin(BUCKETS[:3])]
        cm = confusion_matrix(c["truth"], c["bucket"], labels=BUCKETS)
        r["bucket_confusion"] = {"labels": BUCKETS, "rows_true": cm[:3].tolist()}
        r["bucket_macro_f1"] = round(float(f1_score(c["truth"], c["bucket"], labels=BUCKETS[:3], average="macro", zero_division=0)), 4)

        k = s[s["role"] == "known"]
        if len(k):
            correct = (k["closest_known"] == k["species_key"]).values
            r["known"] = {
                "n": int(len(k)),
                "top1": round(float(correct.mean()), 4),
                "macro_f1": round(float(f1_score(k["species_key"], k["closest_known"], average="macro", zero_division=0)), 4),
                "bucket_known_rate": round(float((k["bucket"] == "known").mean()), 4),
                "end_to_end_correct": round(float((correct & (k["bucket"] == "known").values).mean()), 4),
                "ece": round(_ece(k["calibrated_prob"].values.astype(float), correct.astype(float)), 4),
                "conformal_coverage": round(float(np.mean([sp in json.loads(cs) for sp, cs in zip(k["species_key"], k["conformal_set"])])), 4),
            }
        u = s[s["role"] == unk_role]
        if len(k) and len(u):
            y = np.concatenate([np.ones(len(k)), np.zeros(len(u))])
            sc = np.concatenate([k["openset_score"].values, u["openset_score"].values]).astype(float)
            r["unknown"] = {
                "n": int(len(u)),
                "auroc": round(float(roc_auc_score(y, sc)), 4),
                "fpr95": round(_fpr_at_95_tpr(y, sc), 4),
                "flagged_unfamiliar_rate": round(float((u["bucket"] == "unfamiliar_biological").mean()), 4),
            }
            for kind in ("near", "far"):
                uk = u[u["unknown_kind"] == kind]
                if len(uk):
                    yk = np.concatenate([np.ones(len(k)), np.zeros(len(uk))])
                    sk = np.concatenate([k["openset_score"].values, uk["openset_score"].values]).astype(float)
                    r["unknown"][kind] = {"n": int(len(uk)), "auroc": round(float(roc_auc_score(yk, sk)), 4),
                                          "fpr95": round(_fpr_at_95_tpr(yk, sk), 4)}
            flagged = u[u["bucket"] == "unfamiliar_biological"]
            if len(flagged):
                r["unknown"]["placement_on_flagged"] = {
                    "family_acc": round(float((flagged["family"] == flagged["family_true"]).mean()), 4),
                    "n": int(len(flagged)),
                }
        y_noise = (s["truth"] == "noise").values
        if y_noise.any():
            p_noise = (s["bucket"] == "noise").values
            tp = float((p_noise & y_noise).sum())
            r["noise"] = {
                "n": int(y_noise.sum()),
                "precision": round(tp / max(p_noise.sum(), 1), 4),
                "recall": round(tp / max(y_noise.sum(), 1), 4),
            }
        pr = s[s["role"] == "probe"]
        if len(pr):
            r["probe_animal_not_noise_rate"] = round(float((pr["bucket"] != "noise").mean()), 4)
        ht = s[s["role"] == "herp_trap_test"]
        if len(ht):
            r["herp_trap_test"] = {"n": int(len(ht)), "bucket_acc": round(float((ht["bucket"] == ht["truth"]).mean()), 4)}
        report[mod] = r

    (out_dir / "metrics_via_predict.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if not keep_inputs:
        shutil.rmtree(in_dir, ignore_errors=True)
    return report
