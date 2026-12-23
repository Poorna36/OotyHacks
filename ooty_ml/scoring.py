"""Shared open-set scoring and single-modality bucket decision.

T9 (threshold fitting), evaluate and predict all import these functions, so a score and
its threshold are always computed the same way and in the same units.
"""

from __future__ import annotations

from typing import Any

import numpy as np

SCORE_TYPES = ("msp", "energy", "cosine_knn")


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def knn_sim(Q: np.ndarray, bank: np.ndarray, k: int = 10) -> np.ndarray:
    """Mean cosine similarity of each query to its k nearest rows of an L2-normalised bank."""
    Qn = Q / np.maximum(np.linalg.norm(Q, axis=1, keepdims=True), 1e-12)
    sims = Qn @ bank.T
    k = min(k, bank.shape[0])
    return np.sort(sims, axis=1)[:, -k:].mean(axis=1)


def open_set_score(
    score_type: str,
    logits: np.ndarray,
    temperature: float,
    *,
    emb: np.ndarray | None = None,
    bank: np.ndarray | None = None,
    k: int = 10,
) -> np.ndarray:
    """Open-set score per row; higher means more likely a known species.

    logits: (n, K) clip-level ensemble logits. emb/bank are needed only for cosine_knn.
    """
    logits = np.atleast_2d(np.asarray(logits, dtype=np.float64))
    z = logits / float(temperature)
    if score_type == "msp":
        return _softmax(z).max(axis=1)
    if score_type == "energy":
        zc = np.clip(z, -20.0, 20.0)
        return np.log(np.exp(zc).sum(axis=1))
    if score_type == "cosine_knn":
        if emb is None or bank is None:
            raise ValueError("cosine_knn needs emb and bank")
        return knn_sim(np.atleast_2d(emb), bank, k=k)
    raise ValueError(f"unknown score_type {score_type!r}; expected one of {SCORE_TYPES}")


def bucket_objective(s_known: np.ndarray, s_unk: np.ndarray, tau_known: float, tau_unknown: float) -> float:
    """Balanced accuracy over val-known and val-unknown, with 'ambiguous' worth half credit.

    known:   score >= tau_known            (correct for known)
    unknown: score <  tau_unknown          (correct for unknown)
    between: ambiguous                     (0.5 credit for either)
    """
    def credit(s: np.ndarray, want_known: bool) -> float:
        k = s >= tau_known
        u = s < tau_unknown
        a = ~(k | u)
        hit = k if want_known else u
        return float(hit.mean() + 0.5 * a.mean())

    return 0.5 * (credit(s_known, True) + credit(s_unk, False))


def pick_bucket_thresholds(s_known: np.ndarray, s_unk: np.ndarray, *, n_grid: int = 101) -> dict[str, float]:
    """Grid-search tau_unknown <= tau_known on VALIDATION scores to maximise bucket_objective."""
    s_known = np.asarray(s_known, dtype=np.float64)
    s_unk = np.asarray(s_unk, dtype=np.float64)
    allv = np.concatenate([s_known, s_unk])
    grid = np.unique(np.quantile(allv, np.linspace(0.0, 1.0, n_grid)))
    best = (-1.0, float(grid[0]), float(grid[0]))
    for i, tu in enumerate(grid):
        for tk in grid[i:]:
            obj = bucket_objective(s_known, s_unk, float(tk), float(tu))
            # prefer the narrower ambiguous band on ties
            if obj > best[0] + 1e-9 or (abs(obj - best[0]) <= 1e-9 and (tk - tu) < (best[1] - best[2])):
                best = (obj, float(tk), float(tu))
    obj, tk, tu = best
    return {"tau_known": round(tk, 6), "tau_unknown": round(tu, 6), "val_objective": round(obj, 4)}


def decide_bucket(
    *,
    p_noise: float,
    tau_noise: float,
    score: float,
    tau_known: float,
    tau_unknown: float,
) -> tuple[str, str]:
    """Single-modality bucket rule: noise gate first, then the open-set score's own thresholds."""
    if p_noise >= tau_noise:
        return "noise", "noise"
    if score >= tau_known:
        return "known", "confident"
    if score < tau_unknown:
        return "unfamiliar_biological", "novel"
    return "ambiguous", "between_thresholds"


def thresholds_for(thresh_cfg: dict[str, Any], modality: str) -> tuple[str, float, float]:
    """Read (score_type, tau_known, tau_unknown) for a modality and refuse inconsistent configs."""
    m = thresh_cfg[modality]
    st = str(m["score_type"])
    if st not in SCORE_TYPES:
        raise ValueError(f"{modality}: unknown score_type {st!r}")
    if m.get("threshold_score_type", st) != st:
        raise ValueError(f"{modality}: thresholds were fitted for {m['threshold_score_type']!r}, not {st!r}")
    tk, tu = float(m["tau_known"]), float(m["tau_unknown"])
    if tu > tk:
        raise ValueError(f"{modality}: tau_unknown {tu} > tau_known {tk}")
    return st, tk, tu
