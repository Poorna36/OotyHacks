"""CLI entrypoint for Beyond the Canopy ML pipeline (ooty_ml)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from ooty_ml.config import load_ml_config
from ooty_ml.evaluate import evaluate_split
from ooty_ml.evaluate_predict import evaluate_via_predict
from ooty_ml.intake import run_intake
from ooty_ml.predict import predict_path
from ooty_ml.stage_b import run_stage_b
from ooty_ml.t0_t1 import run_t0, run_t1
from ooty_ml.t2_ab import run_t2_ab
from ooty_ml.t2_embed import run_post_t2_cosine_dedup, run_t2_audio, run_t2_images
from ooty_ml.t3_clean import run_t3
from ooty_ml.t4_t5_heads import train_audio_heads, train_image_heads
from ooty_ml.t6_t7_noise_calib import run_t6_noise_gate, run_t7_calibration
from ooty_ml.t8_t10_openset import run_t8_self_training, run_t9_openset, run_t10_conformal
from ooty_ml.t11_fusion import run_t11_fusion
from ooty_ml.t12_taxonomy import run_t12_taxonomy
from ooty_ml.t13_t14_discovery import run_t13_discovery, run_t14_discovery_loop_demo
from ooty_ml.t17_export import run_t17_export


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ooty_ml", description="Beyond the Canopy ML pipeline")
    sub = parser.add_subparsers(dest="cmd", required=True)

    for name, hlp in (
        ("t0", "Load each frozen encoder once and verify peak VRAM < 7 GB"),
        ("t1", "Verify frozen split hash and silver invariants"),
        ("t2-images", "Extract MegaDetectorV6 + BioCLIP 2 embeddings & image quality"),
        ("t2-audio", "Extract Perch 2.0 + AnimalCLAP + BioLingual embeddings & audio quality"),
        ("t2-dedup", "Post-T2 cross-split embedding cosine > 0.98 dedup"),
        ("t2", "Run full T2 (images + audio + cosine dedup)"),
        ("t2-ab", "Run Perch 2.0 vs AnimalCLAP vs BioLingual A/B on val"),
        ("t3", "Clean labels (chunk filter, cleanlab, WCS empty-frame check)"),
        ("t4", "Train audio heads (logistic + prototype + aux OE)"),
        ("t5", "Train image heads (logistic + prototype + augs + OE)"),
        ("t6", "Train audio & image noise gates"),
        ("t7", "Calibrate audio & image heads"),
        ("t8", "Self-training on 120 soundscapes (<= 2 rounds)"),
        ("t9", "Choose open-set score & thresholds on val-unknowns"),
        ("t10", "Calibrate conformal prediction sets (alpha = 0.1)"),
        ("t11", "Fit TMC + QMF fusion and run ablation table"),
        ("t12", "Taxonomy placement + traits probe"),
        ("t13", "Discovery clustering (GCD vs HDBSCAN) + emb-explorer export"),
        ("t14", "Discovery Loop few-shot demo"),
        ("t17", "Export models/registry.json"),
        ("stage-b", "Run Stage B keep-if-better upgrades and write ablation.md"),
        ("run-stage-a", "Run T2-ab through T14 and T17 (never T15)"),
    ):
        sub.add_parser(name, help=hlp)

    p_pred = sub.add_parser("predict", help="Run inference on audio/image file or folder")
    p_pred.add_argument("--input", required=True)
    p_pred.add_argument("--out", required=True)
    p_pred.add_argument("--meta", default=None)

    p_eval = sub.add_parser("evaluate", help="Evaluate on val or test split")
    p_eval.add_argument("--split", required=True, choices=["val", "test"])
    p_eval.add_argument("--out", required=True)
    p_eval.add_argument(
        "--via-predict",
        action="store_true",
        help="Copy the split's files under random names, run predict, and score that output (the T15 path)",
    )

    p_in = sub.add_parser("intake", help="Organiser data intake, overlap check, B1/B2 adapt")
    p_in.add_argument("--input", required=True)

    args = parser.parse_args(list(argv) if argv is not None else None)
    cfg = load_ml_config()

    simple_map = {
        "t0": run_t0,
        "t1": run_t1,
        "t2-images": run_t2_images,
        "t2-audio": run_t2_audio,
        "t2-dedup": run_post_t2_cosine_dedup,
        "t2-ab": run_t2_ab,
        "t3": run_t3,
        "t4": train_audio_heads,
        "t5": train_image_heads,
        "t6": run_t6_noise_gate,
        "t7": run_t7_calibration,
        "t8": run_t8_self_training,
        "t9": run_t9_openset,
        "t10": run_t10_conformal,
        "t11": run_t11_fusion,
        "t12": run_t12_taxonomy,
        "t13": run_t13_discovery,
        "t14": run_t14_discovery_loop_demo,
        "t17": run_t17_export,
        "stage-b": run_stage_b,
    }
    if args.cmd in simple_map:
        res = simple_map[args.cmd](cfg)
        print(json.dumps(res, indent=2))
        return 0
    if args.cmd == "t2":
        r_img = run_t2_images(cfg)
        r_aud = run_t2_audio(cfg)
        r_ded = run_post_t2_cosine_dedup(cfg)
        print(json.dumps({"images": r_img, "audio": r_aud, "dedup": r_ded}, indent=2))
        return 0
    if args.cmd == "run-stage-a":
        summary = {}
        for step_name in ("t2-dedup", "t2-ab", "t3", "t4", "t5", "t6", "t7", "t8", "t9", "t10", "t11", "t12", "t13", "t14", "t17"):
            summary[step_name] = simple_map[step_name](cfg)
        print(json.dumps(summary, indent=2))
        return 0
    if args.cmd == "predict":
        df = predict_path(cfg, Path(args.input), Path(args.out), meta_csv=Path(args.meta) if args.meta else None)
        print(f"Wrote {len(df)} predictions to {args.out}")
        return 0
    if args.cmd == "evaluate":
        if args.via_predict:
            rep = evaluate_via_predict(cfg, split=args.split, out_dir=Path(args.out))
        else:
            rep = evaluate_split(cfg, split=args.split, out_dir=Path(args.out))
        print(json.dumps(rep, indent=2))
        return 0
    if args.cmd == "intake":
        rep = run_intake(cfg, Path(args.input))
        print(json.dumps(rep, indent=2))
        return 0
    return 1
