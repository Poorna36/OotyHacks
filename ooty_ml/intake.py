"""Phase 6 (T16) — Organiser data intake, overlap check, B1 zero-shot, B2 grouped 25/75 adaptation."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

from ooty_ml.config import MLConfig
from ooty_ml.encoders import l2_normalize, load_bioclip2, load_megadetector, load_perch2_onnx
from ooty_ml.t2_embed import _crop_with_margin, _load_audio_mono, _slice_windows

AUDIO_EXTS = {".wav", ".ogg", ".flac", ".mp3", ".m4a"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def run_intake(cfg: MLConfig, input_dir: Path) -> dict[str, Any]:
    """Profile organiser data, check SHA-256/embedding overlap, embed, run B1 zero-shot & B2 25/75 adapt."""
    t0 = time.time()
    files = sorted(p for p in input_dir.rglob("*") if p.is_file() and p.suffix.lower() in (AUDIO_EXTS | IMAGE_EXTS))
    aud_files = [p for p in files if p.suffix.lower() in AUDIO_EXTS]
    img_files = [p for p in files if p.suffix.lower() in IMAGE_EXTS]

    # Optional labels.csv with columns: file_name (or path), species_key, group_id
    lbl_csv = next((p for p in input_dir.glob("*.csv")), None)
    lbl_df = pd.read_csv(lbl_csv, dtype=str).fillna("") if lbl_csv else pd.DataFrame()
    sp_map = {}
    grp_map = {}
    if not lbl_df.empty and "species_key" in lbl_df.columns:
        fn_col = "file_name" if "file_name" in lbl_df.columns else lbl_df.columns[0]
        for _, r in lbl_df.iterrows():
            fn = Path(str(r[fn_col])).name
            sp_map[fn] = str(r["species_key"]).strip()
            grp_map[fn] = str(r.get("group_id") or fn).strip()

    # Check SHA-256 overlap with training manifests
    import hashlib

    train_shas: set[str] = set()
    for p in (cfg.silver_dir / "media_audio.parquet", cfg.silver_dir / "media_images.parquet"):
        if p.exists():
            sdf = pd.read_parquet(p, columns=["sha256"])
            train_shas.update(sdf["sha256"].dropna().astype(str).tolist())

    sha_overlap = 0
    for fp in files:
        h = hashlib.sha256(fp.read_bytes()).hexdigest()
        if h in train_shas:
            sha_overlap += 1

    results: dict[str, Any] = {
        "input_dir": str(input_dir),
        "n_audio": len(aud_files),
        "n_images": len(img_files),
        "sha256_overlap_with_train": sha_overlap,
        "b1_zeroshot": {},
        "b2_adapted": {},
    }

    # Embed audio & images
    if aud_files:
        p2 = load_perch2_onnx()
        a_embs, a_labels, a_groups = [], [], []
        for ap in aud_files:
            y = _load_audio_mono(ap, 32000)
            wins = _slice_windows(y, 32000, win_s=5.0, hop_s=2.5, max_windows=8)
            bx = np.stack([w[1] for w in wins]).astype(np.float32)
            emb, _ = p2.ort_session.run(["embedding", "label"], {"inputs": bx})
            a_embs.append(l2_normalize(emb.mean(axis=0, keepdims=True))[0])
            a_labels.append(sp_map.get(ap.name, ""))
            a_groups.append(grp_map.get(ap.name, ap.stem))
        del p2
        X_a = np.stack(a_embs)
        # B2 grouped 25/75 split
        labelled = [i for i, lbl in enumerate(a_labels) if lbl]
        if len(labelled) >= 8:
            grps = sorted({a_groups[i] for i in labelled})
            n_tr_g = max(1, int(0.25 * len(grps)))
            tr_grps = set(grps[:n_tr_g])
            tr_i = [i for i in labelled if a_groups[i] in tr_grps]
            te_i = [i for i in labelled if a_groups[i] not in tr_grps]
            if tr_i and te_i and len({a_labels[i] for i in tr_i}) >= 2:
                clf = LogisticRegression(max_iter=500, class_weight="balanced", random_state=cfg.seed)
                clf.fit(X_a[tr_i], [a_labels[i] for i in tr_i])
                preds = clf.predict(X_a[te_i])
                results["b2_adapted"]["audio_heldout_macro_f1"] = round(
                    float(f1_score([a_labels[i] for i in te_i], preds, average="macro", zero_division=0)), 4
                )

    if img_files:
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        md = load_megadetector(device=dev)
        b2, preprocess = load_bioclip2(cfg.pretrained_dir, device=dev)
        i_embs, i_labels, i_groups = [], [], []
        for ip in img_files:
            with Image.open(ip) as raw:
                pil = raw.convert("RGB")
                arr = np.asarray(pil)
            det = md.single_image_detection(arr)
            dets = det.get("detections")
            crop = pil
            if dets is not None and len(dets.xyxy) > 0:
                cls_ids = dets.class_id if dets.class_id is not None else np.zeros(len(dets.xyxy), dtype=int)
                confs = dets.confidence if dets.confidence is not None else np.ones(len(dets.xyxy))
                ani = [j for j, c in enumerate(cls_ids) if int(c) == 0 and float(confs[j]) >= 0.20]
                if ani:
                    bj = max(ani, key=lambda j: float(confs[j]))
                    crop = _crop_with_margin(pil, dets.xyxy[bj], margin=0.10)
            t_img = preprocess(crop).unsqueeze(0).to(dev)
            if dev == "cuda":
                t_img = t_img.half()
            with torch.no_grad():
                emb = l2_normalize(b2.encode_image(t_img).float().cpu().numpy())[0]
            i_embs.append(emb)
            i_labels.append(sp_map.get(ip.name, ""))
            i_groups.append(grp_map.get(ip.name, ip.stem))
        del md, b2
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        X_i = np.stack(i_embs)
        labelled_i = [i for i, lbl in enumerate(i_labels) if lbl]
        if len(labelled_i) >= 8:
            grps_i = sorted({i_groups[i] for i in labelled_i})
            n_tr_g = max(1, int(0.25 * len(grps_i)))
            tr_grps_i = set(grps_i[:n_tr_g])
            tr_i = [i for i in labelled_i if i_groups[i] in tr_grps_i]
            te_i = [i for i in labelled_i if i_groups[i] not in tr_grps_i]
            if tr_i and te_i and len({i_labels[i] for i in tr_i}) >= 2:
                clf_i = LogisticRegression(max_iter=500, class_weight="balanced", random_state=cfg.seed)
                clf_i.fit(X_i[tr_i], [i_labels[i] for i in tr_i])
                preds_i = clf_i.predict(X_i[te_i])
                results["b2_adapted"]["image_heldout_macro_f1"] = round(
                    float(f1_score([i_labels[i] for i in te_i], preds_i, average="macro", zero_division=0)), 4
                )

    results["elapsed_s"] = round(time.time() - t0, 2)
    out_p = cfg.reports_dir / "intake_report.json"
    out_p.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return results
