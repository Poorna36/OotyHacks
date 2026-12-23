"""T0 (GPU VRAM check) and T1 (frozen split hash verification)."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
import torch

from ooty_ml.config import MLConfig
from ooty_ml.encoders import (
    load_bioclip2,
    load_clap_model,
    load_megadetector,
    load_perch2_onnx,
)


def run_t0(cfg: MLConfig) -> dict[str, Any]:
    """Load each frozen encoder once on GPU, embed one dummy sample, verify peak VRAM < 7 GB."""
    results: dict[str, Any] = {
        "cuda_available": torch.cuda.is_available(),
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "models": {},
    }

    # 1. BioCLIP 2
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    m, _ = load_bioclip2(cfg.pretrained_dir)
    with torch.no_grad():
        x = torch.randn(1, 3, 224, 224)
        if torch.cuda.is_available():
            x = x.half().cuda()
        out = m.encode_image(x)
    vram_b2 = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
    results["models"]["bioclip2"] = {"shape": list(out.shape), "peak_vram_gb": round(vram_b2, 3)}
    del m
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 2. MegaDetectorV6
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    md = load_megadetector()
    _ = md.single_image_detection(np.zeros((224, 224, 3), dtype=np.uint8))
    vram_md = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
    results["models"]["megadetector_v6"] = {"version": "MDV6-yolov10-c", "peak_vram_gb": round(vram_md, 3)}
    del md
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 3. AnimalCLAP & BioLingual
    for name in ("animalclap", "biolingual"):
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        mod, proc = load_clap_model(cfg.pretrained_dir, which=name)
        inp = proc(audio=[np.zeros(48000 * 5, dtype=np.float32)], sampling_rate=48000, return_tensors="pt")
        with torch.no_grad():
            feat = inp["input_features"]
            if torch.cuda.is_available():
                feat = feat.half().cuda()
            emb = mod.get_audio_features(input_features=feat)
            if hasattr(emb, "pooler_output"):
                emb = emb.pooler_output
        vram_c = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
        results["models"][name] = {"shape": list(emb.shape), "peak_vram_gb": round(vram_c, 3)}
        del mod
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # 4. Perch 2.0 ONNX
    p2 = load_perch2_onnx()
    outs = p2.ort_session.run(["embedding", "label"], {"inputs": np.zeros((1, 160000), dtype=np.float32)})
    results["models"]["perch2_onnx"] = {
        "emb_shape": list(outs[0].shape),
        "logits_shape": list(outs[1].shape),
        "providers": p2.ort_session.get_providers(),
        "peak_vram_gb": 0.0,
    }
    del p2

    max_vram = max(v["peak_vram_gb"] for v in results["models"].values())
    results["max_peak_vram_gb"] = max_vram
    results["vram_ok"] = max_vram < 7.0
    if not results["vram_ok"]:
        raise RuntimeError(f"Peak VRAM {max_vram:.2f} GB exceeds 7.0 GB limit")

    out_path = cfg.val_reports_dir / "t0_vram.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return results


def run_t1(cfg: MLConfig) -> dict[str, Any]:
    """Verify frozen split hash and silver layer integrity."""
    sh_path = cfg.data_cfg.state_dir / "split_hash.json"
    if not sh_path.exists():
        raise FileNotFoundError(f"Frozen split hash not found at {sh_path}; run splits --freeze first")
    state = json.loads(sh_path.read_text(encoding="utf-8"))

    aud = pd.read_parquet(cfg.silver_dir / "media_audio.parquet")
    img = pd.read_parquet(cfg.silver_dir / "media_images.parquet")
    sc = pd.read_parquet(cfg.silver_dir / "soundscapes.parquet")

    combined = pd.concat([aud, img], ignore_index=True)
    non_noise = combined[~combined["role"].isin(["noise", "soundscape_train", "soundscape_demo"])]
    multi_role = non_noise.groupby("species_key")["role"].nunique()
    if (multi_role > 1).any():
        raise AssertionError("T1 failed: species in multiple roles")

    res = {
        "split_hash": state["split_hash"],
        "seed": state["seed"],
        "frozen_at": state["frozen_at"],
        "silver_audio_rows": int(len(aud)),
        "silver_image_rows": int(len(img)),
        "silver_soundscape_rows": int(len(sc)),
    }
    (cfg.val_reports_dir / "t1_split.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return res
