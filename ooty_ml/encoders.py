"""Frozen encoder loaders for T0, T2, T12, and inference."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch


def load_bioclip2(models_dir: Path, device: str = "cuda") -> tuple[Any, Any]:
    """Load frozen BioCLIP 2 from local snapshot directory."""
    import open_clip

    b2_dir = models_dir / "bioclip2"
    model_ref = f"local-dir:{b2_dir}" if (b2_dir / "open_clip_model.safetensors").exists() else "hf-hub:imageomics/bioclip-2"
    model, _, preprocess = open_clip.create_model_and_transforms(model_ref)
    if device == "cuda" and torch.cuda.is_available():
        model = model.half().cuda()
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, preprocess


def load_bioclip2_tokenizer() -> Any:
    import open_clip

    return open_clip.get_tokenizer("ViT-L-14")


def load_megadetector(device: str = "cuda", version: str = "MDV6-yolov10-c") -> Any:
    """Load frozen MegaDetector v6 via PytorchWildlife."""
    from PytorchWildlife.models import detection as pw_det

    dev = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
    return pw_det.MegaDetectorV6(device=dev, pretrained=True, version=version)


def load_clap_model(models_dir: Path, which: str = "animalclap", device: str = "cuda") -> tuple[Any, Any]:
    """Load frozen AnimalCLAP or BioLingual ClapModel + ClapProcessor."""
    from transformers import ClapModel, ClapProcessor

    bl_dir = models_dir / "biolingual"
    proc = ClapProcessor.from_pretrained(str(bl_dir), local_files_only=True)
    mod = ClapModel.from_pretrained(str(bl_dir), local_files_only=True)
    if which == "animalclap":
        ckpt = models_dir / "animalclap" / "animalclap_epoch020.pth"
        sd = torch.load(str(ckpt), map_location="cpu", weights_only=False)
        mapped = {k[len("backbone."):]: v for k, v in sd.items() if k.startswith("backbone.")}
        mod.load_state_dict(mapped, strict=False)
    if device == "cuda" and torch.cuda.is_available():
        mod = mod.half().cuda()
    mod.eval()
    for p in mod.parameters():
        p.requires_grad_(False)
    return mod, proc


def load_perch2_onnx() -> Any:
    """Load frozen Perch 2.0 ONNX via bioacoustics-model-zoo."""
    import bioacoustics_model_zoo as bmz

    return bmz.Perch2ONNX()


def l2_normalize(x: np.ndarray, axis: int = -1, eps: float = 1e-12) -> np.ndarray:
    norm = np.linalg.norm(x, axis=axis, keepdims=True)
    return x / np.maximum(norm, eps)
