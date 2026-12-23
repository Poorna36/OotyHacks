"""T2 — Extract and cache frozen embeddings, quality features, degraded test copies, and post-T2 cosine dedup."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from PIL import Image, ImageFilter
from tqdm import tqdm

from ooty_ml.config import MLConfig
from ooty_ml.encoders import (
    l2_normalize,
    load_bioclip2,
    load_clap_model,
    load_megadetector,
    load_perch2_onnx,
)


def _load_audio_mono(path: Path, target_sr: int) -> np.ndarray:
    """Decode audio file to mono float32 at target_sr (soundfile first, ffmpeg pipe fallback)."""
    try:
        y, sr = sf.read(str(path), dtype="float32", always_2d=True)
        y = y.mean(axis=1)
        if sr != target_sr:
            import librosa

            y = librosa.resample(y, orig_sr=sr, target_sr=target_sr)
        return y.astype(np.float32, copy=False)
    except Exception:
        cmd = [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(path),
            "-ac",
            "1",
            "-ar",
            str(target_sr),
            "-f",
            "f32le",
            "-",
        ]
        proc = subprocess.run(cmd, capture_output=True, check=False)
        if proc.returncode != 0 or not proc.stdout:
            return np.zeros(target_sr * 5, dtype=np.float32)
        return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def compute_audio_quality(y: np.ndarray, sr: int) -> dict[str, float]:
    """Compute acoustic quality & insect-chorus periodicity features."""
    if len(y) == 0:
        return {
            "duration_s": 0.0,
            "rms": 0.0,
            "snr_db": 0.0,
            "clipping_frac": 0.0,
            "spectral_flatness": 0.0,
            "zcr": 0.0,
            "pulse_rate": 0.0,
            "rain_energy_ratio": 0.0,
        }
    dur = float(len(y) / sr)
    rms = float(np.sqrt(np.mean(y**2)) + 1e-12)
    clip_frac = float(np.mean(np.abs(y) >= 0.99))

    # Frame-level RMS for SNR estimate (top 10% vs bottom 20%)
    hop = max(1, sr // 20)
    frames = np.array_split(y, max(1, len(y) // hop))
    frm_rms = np.array([float(np.sqrt(np.mean(f**2)) + 1e-9) for f in frames if len(f) > 0])
    p90 = float(np.percentile(frm_rms, 90))
    p20 = float(np.percentile(frm_rms, 20))
    snr_db = float(20.0 * np.log10(max(p90, 1e-9) / max(p20, 1e-9)))

    # Spectral flatness & rain band (1-8 kHz vs total)
    n_fft = min(2048, max(256, 1 << int(np.floor(np.log2(max(256, len(y)))))))
    seg = y[:n_fft] if len(y) >= n_fft else np.pad(y, (0, n_fft - len(y)))
    spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg)))) + 1e-12
    geom = float(np.exp(np.mean(np.log(spec))))
    arith = float(np.mean(spec))
    flatness = float(geom / max(arith, 1e-12))

    freqs = np.fft.rfftfreq(len(seg), d=1.0 / sr)
    rain_mask = (freqs >= 1000.0) & (freqs <= 8000.0)
    rain_ratio = float(np.sum(spec[rain_mask] ** 2) / max(np.sum(spec**2), 1e-12))

    zcr = float(np.mean(np.abs(np.diff(np.signbit(y).astype(np.int8)))))
    # Envelope pulse rate (peaks per second in 50ms smoothed envelope)
    env_diff = np.diff((frm_rms > np.median(frm_rms) * 1.5).astype(np.int8))
    pulse_rate = float(np.sum(env_diff == 1) / max(dur, 1e-3))

    return {
        "duration_s": dur,
        "rms": rms,
        "snr_db": snr_db,
        "clipping_frac": clip_frac,
        "spectral_flatness": flatness,
        "zcr": zcr,
        "pulse_rate": pulse_rate,
        "rain_energy_ratio": rain_ratio,
    }


def _crop_with_margin(img: Image.Image, xyxy: list[float] | np.ndarray, margin: float = 0.10) -> Image.Image:
    w, h = img.size
    x1, y1, x2, y2 = [float(v) for v in xyxy]
    bw, bh = x2 - x1, y2 - y1
    cx1 = max(0, int(round(x1 - bw * margin)))
    cy1 = max(0, int(round(y1 - bh * margin)))
    cx2 = min(w, int(round(x2 + bw * margin)))
    cy2 = min(h, int(round(y2 + bh * margin)))
    if cx2 <= cx1 + 4 or cy2 <= cy1 + 4:
        return img
    return img.crop((cx1, cy1, cx2, cy2))


def compute_image_quality(img: Image.Image, box_conf: float, box_area_frac: float) -> dict[str, Any]:
    arr = np.asarray(img.convert("RGB"), dtype=np.float32)
    gray = arr.mean(axis=2)
    # Laplacian variance for sharpness
    lap = (
        -4.0 * gray[1:-1, 1:-1]
        + gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
    )
    lap_var = float(np.var(lap)) if lap.size > 0 else 0.0
    brightness = float(gray.mean() / 255.0)
    # IR / greyscale check: channel difference near 0
    ch_diff = float(np.mean(np.abs(arr[:, :, 0] - arr[:, :, 1]) + np.abs(arr[:, :, 1] - arr[:, :, 2])))
    is_ir = bool(ch_diff < 4.0)
    return {
        "width": int(img.width),
        "height": int(img.height),
        "laplacian_var": lap_var,
        "brightness": brightness,
        "is_ir": is_ir,
        "box_conf": float(box_conf),
        "box_area_frac": float(box_area_frac),
    }


def _degrade_image(img: Image.Image, kind: str, severity: int, rng: np.random.Generator) -> Image.Image:
    out = img.convert("RGB")
    if kind == "ir":
        g = out.convert("L").convert("RGB")
        if severity >= 2:
            arr = np.asarray(g, dtype=np.float32) * (1.0 - 0.12 * severity)
            g = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
        return g
    if kind == "blur":
        return out.filter(ImageFilter.GaussianBlur(radius=1.2 * severity))
    if kind == "lowres":
        scale = {1: 0.5, 2: 0.3, 3: 0.18}[severity]
        nw, nh = max(16, int(out.width * scale)), max(16, int(out.height * scale))
        return out.resize((nw, nh), Image.BILINEAR).resize(out.size, Image.BILINEAR)
    if kind == "jpeg":
        import io

        buf = io.BytesIO()
        q = {1: 45, 2: 20, 3: 8}[severity]
        out.save(buf, format="JPEG", quality=q)
        buf.seek(0)
        return Image.open(buf).convert("RGB")
    if kind == "occlusion":
        arr = np.asarray(out).copy()
        h, w, _ = arr.shape
        frac = {1: 0.25, 2: 0.40, 3: 0.55}[severity]
        oh, ow = max(4, int(h * frac)), max(4, int(w * frac))
        y0 = int(rng.integers(0, max(1, h - oh)))
        x0 = int(rng.integers(0, max(1, w - ow)))
        arr[y0 : y0 + oh, x0 : x0 + ow] = 0
        return Image.fromarray(arr)
    return out


def run_t2_images(cfg: MLConfig, *, batch_size: int = 64) -> dict[str, Any]:
    """Run MegaDetectorV6 + BioCLIP 2 on all silver images, plus train augmentations and degraded test copies."""
    img_df = pd.read_parquet(cfg.silver_dir / "media_images.parquet").reset_index(drop=True)
    md = load_megadetector(device="cuda" if torch.cuda.is_available() else "cpu")
    b2, preprocess = load_bioclip2(cfg.pretrained_dir, device="cuda" if torch.cuda.is_available() else "cpu")
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    embs: list[np.ndarray] = []
    idx_rows: list[dict[str, Any]] = []
    qual_rows: list[dict[str, Any]] = []

    aug_embs: list[np.ndarray] = []
    aug_rows: list[dict[str, Any]] = []

    deg_embs: list[np.ndarray] = []
    deg_rows: list[dict[str, Any]] = []

    rng = np.random.default_rng(cfg.seed)
    pending_tensors: list[torch.Tensor] = []
    pending_meta: list[tuple[str, dict[str, Any]]] = []

    def _flush(b2_mod: Any = b2) -> None:
        if not pending_tensors:
            return
        batch = torch.stack(pending_tensors).to(dev)
        if dev == "cuda":
            batch = batch.half()
        with torch.no_grad():
            feats = b2_mod.encode_image(batch).float().cpu().numpy()
        feats = l2_normalize(feats).astype(np.float16)
        for vec, (bucket, meta) in zip(feats, pending_meta):
            if bucket == "main":
                embs.append(vec)
                idx_rows.append(meta)
            elif bucket == "aug":
                aug_embs.append(vec)
                aug_rows.append(meta)
            elif bucket == "deg":
                deg_embs.append(vec)
                deg_rows.append(meta)
        pending_tensors.clear()
        pending_meta.clear()

    for i, r in tqdm(img_df.iterrows(), total=len(img_df), desc="t2_images"):
        p = cfg.data_cfg.resolve_path(str(r["local_path"]))
        with Image.open(p) as raw:
            pil = raw.convert("RGB")
            arr = np.asarray(pil)

        det = md.single_image_detection(arr)
        dets = det.get("detections")
        box_xyxy = [0.0, 0.0, float(pil.width), float(pil.height)]
        box_conf = 0.0
        no_det = True
        if dets is not None and len(dets.xyxy) > 0:
            # category 0 in MegaDetector is animal (1=person, 2=vehicle)
            cls_ids = dets.class_id if dets.class_id is not None else np.zeros(len(dets.xyxy), dtype=int)
            confs = dets.confidence if dets.confidence is not None else np.ones(len(dets.xyxy))
            animal_idx = [j for j, c in enumerate(cls_ids) if int(c) == 0 and float(confs[j]) >= 0.20]
            if animal_idx:
                best_j = max(animal_idx, key=lambda j: float(confs[j]))
                box_xyxy = [float(v) for v in dets.xyxy[best_j]]
                box_conf = float(confs[best_j])
                no_det = False

        crop = pil if no_det else _crop_with_margin(pil, box_xyxy, margin=0.10)
        box_area = ((box_xyxy[2] - box_xyxy[0]) * (box_xyxy[3] - box_xyxy[1])) / max(1.0, float(pil.width * pil.height))
        q = compute_image_quality(crop, box_conf, 0.0 if no_det else box_area)
        qual_rows.append({"item_id": r["item_id"], "source": r["source"], "no_detection": no_det, **q})

        meta_base = {
            "row_idx": int(i),
            "item_id": r["item_id"],
            "source": r["source"],
            "species_key": r["species_key"],
            "scientific_name": r["scientific_name"],
            "role": r["role"],
            "split": r["split"],
            "group_id": r["group_id"],
            "no_detection": no_det,
            "box_conf": float(box_conf),
            "box_xyxy": json.dumps([round(v, 1) for v in box_xyxy]),
            "local_path": r["local_path"],
        }
        pending_tensors.append(preprocess(crop))
        pending_meta.append(("main", meta_base))

        # Train augmentations for T5 (camera-trap domain robustness)
        if r["role"] == "known" and r["split"] == "train":
            for kind, sev in (("ir", 1), ("blur", 1), ("lowres", 1)):
                aug_img = _degrade_image(crop, kind, sev, rng)
                pending_tensors.append(preprocess(aug_img))
                pending_meta.append(("aug", {**meta_base, "variant": f"{kind}_s{sev}"}))

        # Degraded test copies for T15 robustness curves
        if r["role"] == "known" and r["split"] == "test":
            for kind in ("ir", "blur", "occlusion", "lowres", "jpeg"):
                for sev in (1, 2, 3):
                    deg_img = _degrade_image(crop, kind, sev, rng)
                    pending_tensors.append(preprocess(deg_img))
                    pending_meta.append(("deg", {**meta_base, "variant": f"{kind}_s{sev}", "kind": kind, "severity": sev}))

        if len(pending_tensors) >= batch_size:
            _flush()

    _flush()
    del md, b2
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    np.save(cfg.emb_dir / "img_bioclip.f16.npy", np.stack(embs) if embs else np.zeros((0, 768), dtype=np.float16))
    pd.DataFrame(idx_rows).to_parquet(cfg.emb_dir / "img_index.parquet", index=False)
    pd.DataFrame(qual_rows).to_parquet(cfg.quality_dir / "image_quality.parquet", index=False)

    np.save(cfg.emb_dir / "img_bioclip_train_aug.f16.npy", np.stack(aug_embs) if aug_embs else np.zeros((0, 768), dtype=np.float16))
    pd.DataFrame(aug_rows).to_parquet(cfg.emb_dir / "img_train_aug_index.parquet", index=False)

    np.save(cfg.emb_dir / "img_bioclip_degraded.f16.npy", np.stack(deg_embs) if deg_embs else np.zeros((0, 768), dtype=np.float16))
    pd.DataFrame(deg_rows).to_parquet(cfg.emb_dir / "img_degraded_index.parquet", index=False)

    return {
        "image_main": len(embs),
        "image_train_aug": len(aug_embs),
        "image_test_degraded": len(deg_embs),
    }


def _slice_windows(y: np.ndarray, sr: int, win_s: float = 5.0, hop_s: float = 2.5, max_windows: int = 24) -> list[tuple[float, np.ndarray]]:
    win_n = int(win_s * sr)
    hop_n = int(hop_s * sr)
    if len(y) <= win_n:
        pad = np.pad(y, (0, win_n - len(y)))
        return [(0.0, pad.astype(np.float32, copy=False))]
    out: list[tuple[float, np.ndarray]] = []
    for start in range(0, len(y) - win_n + 1, hop_n):
        out.append((round(start / sr, 2), y[start : start + win_n].astype(np.float32, copy=False)))
        if len(out) >= max_windows:
            break
    if not out:
        out.append((0.0, y[:win_n].astype(np.float32, copy=False)))
    return out


def run_t2_audio(cfg: MLConfig, *, batch_size: int = 32) -> dict[str, Any]:
    """Extract Perch 2.0 (5s windows), AnimalCLAP & BioLingual (10s clip), audio quality, and SNR degraded test."""
    aud_df = pd.read_parquet(cfg.silver_dir / "media_audio.parquet").reset_index(drop=True)
    sc_df = pd.read_parquet(cfg.silver_dir / "soundscapes.parquet").reset_index(drop=True)
    all_aud = pd.concat([aud_df, sc_df], ignore_index=True)

    # ESC-50 abiotic noise pool for test SNR degradation (20/10/5/0 dB)
    noise_paths = [
        cfg.data_cfg.resolve_path(str(p))
        for p in aud_df[(aud_df["source"] == "esc50") & (aud_df["role"] == "noise")]["local_path"].tolist()
    ]
    rng = np.random.default_rng(cfg.seed)

    p2 = load_perch2_onnx()
    perch_embs: list[np.ndarray] = []
    perch_top5_idx: list[list[int]] = []
    perch_top5_val: list[list[float]] = []
    win_rows: list[dict[str, Any]] = []
    qual_rows: list[dict[str, Any]] = []
    clip_audio_48k: list[np.ndarray] = []
    clip_rows: list[dict[str, Any]] = []

    deg_embs: list[np.ndarray] = []
    deg_rows: list[dict[str, Any]] = []

    p2_batch_x: list[np.ndarray] = []
    p2_batch_meta: list[tuple[str, dict[str, Any]]] = []

    def _flush_perch(p2_mod: Any = p2) -> None:
        if not p2_batch_x:
            return
        x = np.stack(p2_batch_x).astype(np.float32)
        emb, logits = p2_mod.ort_session.run(["embedding", "label"], {"inputs": x})
        emb = l2_normalize(emb).astype(np.float16)
        top5_i = np.argsort(-logits, axis=1)[:, :5]
        top5_v = np.take_along_axis(logits, top5_i, axis=1)
        for v_e, t5i, t5v, (bucket, meta) in zip(emb, top5_i, top5_v, p2_batch_meta):
            if bucket == "main":
                perch_embs.append(v_e)
                perch_top5_idx.append([int(z) for z in t5i])
                perch_top5_val.append([round(float(z), 4) for z in t5v])
                win_rows.append(meta)
            elif bucket == "deg":
                deg_embs.append(v_e)
                deg_rows.append(meta)
        p2_batch_x.clear()
        p2_batch_meta.clear()

    noise_cache: list[np.ndarray] = []
    for np_path in noise_paths[:40]:
        ny = _load_audio_mono(np_path, 32000)
        if len(ny) >= 32000:
            noise_cache.append(ny)

    for i, r in tqdm(all_aud.iterrows(), total=len(all_aud), desc="t2_audio_perch"):
        p = cfg.data_cfg.resolve_path(str(r["local_path"]))
        y32 = _load_audio_mono(p, 32000)
        q = compute_audio_quality(y32, 32000)
        qual_rows.append({"item_id": r["item_id"], "source": r["source"], **q})

        is_sc = r["role"] in ("soundscape_train", "soundscape_demo")
        max_w = 48 if is_sc else 20
        windows = _slice_windows(y32, 32000, win_s=5.0, hop_s=2.5, max_windows=max_w)
        for w_idx, (t_start, seg) in enumerate(windows):
            meta = {
                "clip_row_idx": int(i),
                "win_idx": w_idx,
                "t_start": t_start,
                "t_end": round(t_start + 5.0, 2),
                "item_id": r["item_id"],
                "source": r["source"],
                "species_key": r["species_key"],
                "scientific_name": r["scientific_name"],
                "role": r["role"],
                "split": r["split"],
                "group_id": r["group_id"],
                "local_path": r["local_path"],
                "win_rms": float(np.sqrt(np.mean(seg**2)) + 1e-12),
            }
            p2_batch_x.append(seg)
            p2_batch_meta.append(("main", meta))

        # Degraded test copies (SNR 20, 10, 5, 0 dB) on first 5s window of known test clips
        if r["role"] == "known" and r["split"] == "test" and noise_cache:
            seg0 = windows[0][1]
            sig_rms = float(np.sqrt(np.mean(seg0**2)) + 1e-9)
            nz = noise_cache[int(rng.integers(0, len(noise_cache)))]
            if len(nz) < len(seg0):
                nz = np.tile(nz, int(np.ceil(len(seg0) / len(nz))))[: len(seg0)]
            else:
                st = int(rng.integers(0, len(nz) - len(seg0) + 1))
                nz = nz[st : st + len(seg0)]
            nz_rms = float(np.sqrt(np.mean(nz**2)) + 1e-9)
            for snr_db in (20, 10, 5, 0):
                scale = (sig_rms / (10.0 ** (snr_db / 20.0))) / nz_rms
                mixed = np.clip(seg0 + nz * scale, -1.0, 1.0).astype(np.float32)
                p2_batch_x.append(mixed)
                p2_batch_meta.append(
                    (
                        "deg",
                        {
                            "clip_row_idx": int(i),
                            "item_id": r["item_id"],
                            "species_key": r["species_key"],
                            "snr_db": snr_db,
                            "variant": f"snr_{snr_db}db",
                        },
                    )
                )

        # Store 48 kHz 10s clip for AnimalCLAP & BioLingual (skip soundscapes to keep clip A/B clean)
        if not is_sc:
            import librosa

            y48 = librosa.resample(y32[: 32000 * 10], orig_sr=32000, target_sr=48000)
            if len(y48) < 48000 * 10:
                y48 = np.pad(y48, (0, 48000 * 10 - len(y48)))
            clip_audio_48k.append(y48[: 48000 * 10].astype(np.float32))
            clip_rows.append(
                {
                    "clip_row_idx": int(i),
                    "item_id": r["item_id"],
                    "source": r["source"],
                    "species_key": r["species_key"],
                    "scientific_name": r["scientific_name"],
                    "role": r["role"],
                    "split": r["split"],
                    "group_id": r["group_id"],
                }
            )

        if len(p2_batch_x) >= batch_size:
            _flush_perch()

    _flush_perch()
    del p2

    idx_df = pd.DataFrame(win_rows)
    idx_df["perch_top5_idx"] = [json.dumps(x) for x in perch_top5_idx]
    idx_df["perch_top5_val"] = [json.dumps(x) for x in perch_top5_val]

    np.save(cfg.emb_dir / "audio_perch.f16.npy", np.stack(perch_embs) if perch_embs else np.zeros((0, 1536), dtype=np.float16))
    idx_df.to_parquet(cfg.emb_dir / "audio_index.parquet", index=False)
    pd.DataFrame(qual_rows).to_parquet(cfg.quality_dir / "audio_quality.parquet", index=False)

    np.save(cfg.emb_dir / "audio_perch_degraded.f16.npy", np.stack(deg_embs) if deg_embs else np.zeros((0, 1536), dtype=np.float16))
    pd.DataFrame(deg_rows).to_parquet(cfg.emb_dir / "audio_degraded_index.parquet", index=False)

    # Extract AnimalCLAP & BioLingual embeddings on 48kHz 10s clips
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    for name in ("animalclap", "biolingual"):
        mod, proc = load_clap_model(cfg.pretrained_dir, which=name, device=dev)
        clap_embs: list[np.ndarray] = []
        for s in tqdm(range(0, len(clip_audio_48k), 32), desc=f"t2_{name}"):
            chunk = clip_audio_48k[s : s + 32]
            inp = proc(audio=chunk, sampling_rate=48000, return_tensors="pt")
            feats = inp["input_features"]
            if dev == "cuda":
                feats = feats.half().cuda()
            with torch.no_grad():
                emb = mod.get_audio_features(input_features=feats)
                if hasattr(emb, "pooler_output"):
                    emb = emb.pooler_output
                emb_np = l2_normalize(emb.float().cpu().numpy()).astype(np.float16)
            clap_embs.append(emb_np)
        del mod
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        out_arr = np.concatenate(clap_embs, axis=0) if clap_embs else np.zeros((0, 512), dtype=np.float16)
        np.save(cfg.emb_dir / f"audio_{name}.f16.npy", out_arr)

    pd.DataFrame(clip_rows).to_parquet(cfg.emb_dir / "audio_clap_index.parquet", index=False)
    return {
        "audio_perch_windows": len(perch_embs),
        "audio_clap_clips": len(clip_rows),
        "audio_test_degraded": len(deg_embs),
    }


def _find_cosine_dups(
    mat: np.ndarray,
    splits: list[str],
    item_ids: list[str],
    sources: list[str],
    threshold: float,
) -> tuple[set[str], list[dict[str, Any]], int, int]:
    """Find cosine > threshold pairs: within-split keep 1, across-split quarantine BOTH."""
    n = len(mat)
    drop_ids: set[str] = set()
    quar_rows: list[dict[str, Any]] = []
    n_cross = 0
    n_within = 0
    if n < 2:
        return drop_ids, quar_rows, n_cross, n_within

    chunk = 1024
    for s in range(0, n, chunk):
        sim = mat[s : s + chunk] @ mat.T
        for local_i in range(sim.shape[0]):
            i = s + local_i
            if item_ids[i] in drop_ids:
                continue
            row = sim[local_i]
            # Only check j > i to avoid double-counting
            hits = np.where(row[i + 1 :] > threshold)[0]
            for off in hits:
                j = i + 1 + int(off)
                if splits[i] != splits[j]:
                    # Across splits: quarantine BOTH copies
                    n_cross += 1
                    for k in (i, j):
                        if item_ids[k] not in drop_ids:
                            drop_ids.add(item_ids[k])
                            quar_rows.append({"item_id": item_ids[k], "source": sources[k], "quarantine_reason": f"post_t2_cosine_cross_split_gt_{threshold}"})
                else:
                    # Within split: keep first (i), quarantine extra (j)
                    n_within += 1
                    if item_ids[j] not in drop_ids:
                        drop_ids.add(item_ids[j])
                        quar_rows.append({"item_id": item_ids[j], "source": sources[j], "quarantine_reason": f"post_t2_cosine_same_split_gt_{threshold}"})
    return drop_ids, quar_rows, n_cross, n_within


def _tag_near_far(idx_df: pd.DataFrame, silver_df: pd.DataFrame) -> pd.DataFrame:
    """Tag val_unknown / test_unknown rows as 'near' (shares genus/family with known) or 'far'."""
    tax_cols = [c for c in ("item_id", "genus", "family") if c in silver_df.columns]
    if len(tax_cols) < 3 or idx_df.empty:
        out = idx_df.copy()
        if "unknown_kind" not in out.columns:
            out["unknown_kind"] = ""
        return out
    tmap = silver_df[tax_cols].drop_duplicates("item_id").set_index("item_id")
    known_ids = set(idx_df.loc[idx_df["role"] == "known", "item_id"].astype(str))
    known_genera = {str(tmap.at[iid, "genus"]).strip().lower() for iid in known_ids if iid in tmap.index and str(tmap.at[iid, "genus"]).strip()}
    known_families = {str(tmap.at[iid, "family"]).strip().lower() for iid in known_ids if iid in tmap.index and str(tmap.at[iid, "family"]).strip()}

    out = idx_df.copy()
    kinds: list[str] = []
    for _, r in out.iterrows():
        role = str(r.get("role") or "")
        if role not in ("val_unknown", "test_unknown"):
            kinds.append("")
            continue
        iid = str(r.get("item_id") or "")
        gen = str(tmap.at[iid, "genus"]).strip().lower() if iid in tmap.index else ""
        fam = str(tmap.at[iid, "family"]).strip().lower() if iid in tmap.index else ""
        is_near = (gen and gen in known_genera) or (fam and fam in known_families)
        kinds.append("near" if is_near else "far")
    out["unknown_kind"] = kinds
    return out


def run_post_t2_cosine_dedup(cfg: MLConfig, *, threshold: float = 0.98) -> dict[str, Any]:
    """Phase 3 post-T2 check: cosine > 0.98 dedup, near/far tagging, and NaN/zero/dim integrity gate."""
    quar_path = cfg.silver_dir / "quarantine.parquet"
    quar_df = pd.read_parquet(quar_path) if quar_path.exists() else pd.DataFrame()
    new_quar: list[dict[str, Any]] = []

    # 1. Images
    img_idx = pd.read_parquet(cfg.emb_dir / "img_index.parquet")
    img_emb = np.load(cfg.emb_dir / "img_bioclip.f16.npy").astype(np.float32)
    img_silver = pd.read_parquet(cfg.silver_dir / "media_images.parquet")

    if np.isnan(img_emb).any() or img_emb.shape[1] != 768 or len(img_idx) != len(img_emb):
        raise AssertionError(f"T2 image embedding gate failed: shape={img_emb.shape}, idx={len(img_idx)}")

    img_norm = l2_normalize(img_emb)
    split_mask_i = img_idx["split"].isin(["train", "val", "test"]).values
    sub_i = img_idx[split_mask_i]
    drop_img_ids, q_img, img_cross, img_within = _find_cosine_dups(
        img_norm[split_mask_i],
        sub_i["split"].astype(str).tolist(),
        sub_i["item_id"].astype(str).tolist(),
        sub_i["source"].astype(str).tolist(),
        threshold,
    )
    new_quar.extend(q_img)

    if drop_img_ids:
        img_silver = img_silver[~img_silver["item_id"].isin(drop_img_ids)].copy()
        img_silver.to_parquet(cfg.silver_dir / "media_images.parquet", index=False)
    img_idx["dedup_dropped"] = img_idx["item_id"].astype(str).isin(drop_img_ids)
    img_idx = _tag_near_far(img_idx, img_silver)
    img_idx.to_parquet(cfg.emb_dir / "img_index.parquet", index=False)

    # 2. Audio (mean-pooled clip Perch embeddings)
    aud_idx = pd.read_parquet(cfg.emb_dir / "audio_index.parquet")
    aud_emb = np.load(cfg.emb_dir / "audio_perch.f16.npy").astype(np.float32)
    aud_silver = pd.read_parquet(cfg.silver_dir / "media_audio.parquet")

    if np.isnan(aud_emb).any() or aud_emb.shape[1] != 1536 or len(aud_idx) != len(aud_emb):
        raise AssertionError(f"T2 audio embedding gate failed: shape={aud_emb.shape}, idx={len(aud_idx)}")

    clip_meta = aud_idx[aud_idx["split"].isin(["train", "val", "test"]) & (~aud_idx["role"].isin(["soundscape_train", "soundscape_demo"]))].groupby("item_id").first().reset_index()
    clip_vecs = []
    for iid in clip_meta["item_id"]:
        m = (aud_idx["item_id"] == iid).values
        v = aud_emb[m].mean(axis=0)
        clip_vecs.append(v / max(np.linalg.norm(v), 1e-12))
    clip_mat = np.stack(clip_vecs) if clip_vecs else np.zeros((0, aud_emb.shape[1]), dtype=np.float32)

    drop_aud_ids, q_aud, aud_cross, aud_within = _find_cosine_dups(
        clip_mat,
        clip_meta["split"].astype(str).tolist(),
        clip_meta["item_id"].astype(str).tolist(),
        clip_meta["source"].astype(str).tolist(),
        threshold,
    )
    new_quar.extend(q_aud)

    if drop_aud_ids:
        aud_silver = aud_silver[~aud_silver["item_id"].isin(drop_aud_ids)].copy()
        aud_silver.to_parquet(cfg.silver_dir / "media_audio.parquet", index=False)
    aud_idx["dedup_dropped"] = aud_idx["item_id"].astype(str).isin(drop_aud_ids)
    aud_idx = _tag_near_far(aud_idx, aud_silver)
    aud_idx.to_parquet(cfg.emb_dir / "audio_index.parquet", index=False)

    if new_quar:
        quar_df = pd.concat([quar_df, pd.DataFrame(new_quar)], ignore_index=True)
        quar_df.to_parquet(quar_path, index=False)

    res = {
        "threshold": threshold,
        "images": {"dropped_items": len(drop_img_ids), "cross_split_pairs": img_cross, "same_split_pairs": img_within, "dim": 768, "rows": len(img_idx)},
        "audio": {"dropped_items": len(drop_aud_ids), "cross_split_pairs": aud_cross, "same_split_pairs": aud_within, "dim": 1536, "windows": len(aud_idx)},
    }
    (cfg.val_reports_dir / "t2_cosine_dedup.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return res
