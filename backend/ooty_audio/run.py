"""Train, score and use the audio model."""

from __future__ import annotations

import copy
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from ooty_audio import embed, field, noise
from ooty_audio.head import Bag, Head, field_check, is_group, measure, train, untrained
from ooty_data.core.runrecord import model_record
from ooty_data.io import write_json


def bag(cfg: dict, root: Path, name: str, m: pd.DataFrame) -> Bag:
    """The saved windows of the recordings in `m`, with row numbers of `m`."""
    d = np.load(root / cfg["work"] / f"windows_{name}.npz")
    row = pd.Series(np.arange(len(m)), index=m.id).reindex(d["id"].astype(str)).to_numpy()
    keep = ~np.isnan(row)
    x = d["x"][keep].astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    return Bag(x, d["own"][keep], d["rest"][keep], row[keep].astype(int), len(m))


def load(cfg: dict, root: Path) -> tuple[pd.DataFrame, Bag]:
    """Recordings and noise clips that could be read, in one table with one set of windows."""
    m = pd.concat([embed.recordings(cfg, root), embed.esc50(cfg, root)], ignore_index=True)
    have = np.concatenate([np.load(root / cfg["work"] / f"windows_{n}.npz")["id"] for n in ("clean", "noise")])
    m = m[m.id.isin(set(have.astype(str)))].reset_index(drop=True)
    a, b = (bag(cfg, root, n, m) for n in ("clean", "noise"))
    return m, Bag(*(np.concatenate([getattr(a, k), getattr(b, k)]) for k in ("x", "own", "rest", "rec")), len(m))


def load_field(cfg: dict, root: Path) -> tuple[pd.DataFrame, Bag]:
    """The raw field recordings (`embed field`)."""
    m = field.recordings(cfg, root)
    b = bag(cfg, root, "field", m)
    have = np.unique(b.rec)
    return m.iloc[have].reset_index(drop=True), b.take(have)


def load_all(cfg: dict, root: Path) -> tuple[pd.DataFrame, Bag]:
    """Everything the sound model is fitted on: `load` and the field recordings."""
    (m, a), (f, b) = load(cfg, root), load_field(cfg, root)
    joined = [np.concatenate([getattr(a, k), getattr(b, k)]) for k in ("x", "own", "rest")]
    return pd.concat([m, f], ignore_index=True), Bag(*joined, np.concatenate([a.rec, b.rec + len(m)]), len(m) + len(f))


def record(cfg: dict, root: Path) -> dict:
    return model_record(
        cfg,
        root,
        manifest_sha256=hashlib.sha256((root / cfg["work"] / "manifest.parquet").read_bytes()).hexdigest(),
        encoder_sha256=cfg["encoder"]["sha256"],
    )


def noisy(cfg: dict, root: Path, m: pd.DataFrame, h: Head, split: str, name: str) -> dict:
    """The same held-out recordings with noise added that training never heard."""
    known, out = m[is_group(m, split, "known")].reset_index(drop=True), {}
    for db in cfg["stress_snr_db"]:
        if (root / cfg["work"] / f"windows_{name}{db}.npz").exists():
            r = measure(known, bag(cfg, root, f"{name}{db}", known), h, split)["known"]
            out[str(db)] = {k: r[k] for k in ("best_guess_right", "named_and_right", "right_when_named", "buckets")}
    return out


def fit(cfg: dict, root: Path) -> dict:
    """Choices are made on val only; the test recordings are not looked at here."""
    m, b = load_all(cfg, root)
    extra, classes = bag(cfg, root, "mixed", m), list(cfg["known"])
    h, info = train(m, b, extra, classes, cfg)
    h.save(root / cfg["work"] / "head.npz")
    out = {
        "val": measure(m, b, h, "val"),
        "val_field": field_check(*load_field(cfg, root), h, "val"),
        "val_untrained": untrained(m, b, classes, "val"),
        "chosen": {k: getattr(h, k) for k in ("blend", "sharp", "temperature", "bio_at", "familiar_at", "name_at")},
        **info,
        "train_recordings": m[m.split == "train"].group.value_counts().to_dict(),
        "record": record(cfg, root),
    }
    write_json(root / cfg["work"] / "training.json", out)
    return out


def fit_noise(cfg: dict, root: Path) -> dict:
    """The kinds of noise only: the sound model itself is not touched. Choices are made on val only."""
    k, info = noise.fit(*load(cfg, root), cfg)
    k.save(root / cfg["work"] / noise.FILE)
    out = info | {"record": record(cfg, root)}
    write_json(root / cfg["work"] / "noise_training.json", out)
    return out


def ablate(cfg: dict, root: Path) -> dict:
    """What each part adds, on val."""
    m, b = load_all(cfg, root)
    no_field = m.group.where(~m.group.str.startswith("field"), "left_out")
    extra, classes, out = bag(cfg, root, "mixed", m), list(cfg["known"]), {}
    all_windows, no_blend = copy.deepcopy(cfg), copy.deepcopy(cfg)
    all_windows["rules"]["keep_window"] = 0
    no_blend["rules"]["try_blend"] = [0.0]
    for name, c, e in (
        ("as_configured", cfg, extra),
        ("without_field_recordings", cfg, extra),
        ("without_added_noise", cfg, None),
        ("every_window_used", all_windows, extra),
        ("without_the_networks_own_scores", no_blend, extra),
    ):
        t = m.assign(group=no_field) if name == "without_field_recordings" else m
        h = train(t, b, e, classes, c)[0]
        r = measure(m, b, h, "val")
        out[name] = {
            "best_guess_right": r["known"]["best_guess_right"],
            "class_average": r["known"]["best_guess_right_class_average"],
            "named_and_right": r["known"]["named_and_right"],
            "right_when_named": r["known"]["right_when_named"],
            "unknown_auroc": r["unknown"]["auroc"],
            "unknown_wrongly_named": r["unknown"]["wrongly_named"],
            "noise_rejected": r["noise"]["rejected"],
            "field": field_check(*load_field(cfg, root), h, "val"),
            "animals_of_the_noise_collection_called_noise": r["animals_from_the_noise_collection"]["called_noise"],
            "with_noise_added_db": noisy(cfg, root, m, h, "val", "valnoise"),
        }
    write_json(root / cfg["work"] / "ablation.json", {"variants": out, "record": record(cfg, root)})
    return out


def evaluate(cfg: dict, root: Path) -> dict:
    """The test recordings: scored once, after every choice."""
    m, b = load(cfg, root)
    h = Head.load(root / cfg["work"] / "head.npz")
    k = noise.NoiseKind.load(root / cfg["work"] / noise.FILE)
    out = {
        "noise_kinds": noise.measure(m, b, h, k, cfg, "test") if k else None,
        "test": measure(m, b, h, "test"),
        "field": field_check(*load_field(cfg, root), h, "test"),
        "untrained": untrained(m, b, h.classes, "test"),
        "with_noise_added_db": noisy(cfg, root, m, h, "test", "stress"),
        "recordists_shared_with_training": len(
            set(m.recordist[m.split == "test"]) & set(m.recordist[m.split == "train"])
        ),
        "record": record(cfg, root),
    }
    write_json(root / cfg["work"] / "metrics.json", out)
    return out
