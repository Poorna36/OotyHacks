"""Export the fusion parity cases that the browser's fusion.ts is tested against.

frontendDocs/05 § 8: 20 cases covering every row of § 6, missing modalities and a vacuous
opinion. Each case carries its inputs plus the bucket, reason, conflict and uncertainty this
Python reference produces. `python -m ooty_models_stub parity` writes them to
frontend/web/src/mocks/fixtures/fusion-cases.json.

The rules live in one place (frontendDocs/05) and are implemented twice, here and in
frontend/web/src/lib/fusion.ts, because the browser re-runs them for the what-if sliders.
Two implementations of a scored rule need something that fails when they drift: this file is
the producer, `backend/tests/contract/test_fusion_parity.py` checks the committed JSON still
matches this code, and `fusion.test.ts` checks the TypeScript agrees with the JSON.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ooty_models_stub.fusion import ORDER, Opinion, Thresholds, fuse

OUT = Path("frontend/web/src/mocks/fixtures/fusion-cases.json")
LAMBDA = 0.6
TH = Thresholds()


def _mod(
    modality: str,
    *,
    present: bool = True,
    quality: float = 0.9,
    energy_norm: float = 0.1,
    evidence: dict[str, float] | None = None,
    novelty: float = 0.1,
    p_noise: float = 0.05,
) -> dict[str, Any]:
    return {
        "modality": modality,
        "present": present,
        "quality": quality,
        "energy_norm": energy_norm,
        "evidence": evidence or {},
        "novelty": novelty,
        "p_noise": p_noise,
    }


# Inputs only. Expected values are filled in by running the reference implementation, never by
# hand -- a hand-written expectation would just encode whatever someone believed at the time.
CASES: list[dict[str, Any]] = [
    # -- rule 1: low quality / nothing present ------------------------------------------------
    {"name": "no modality present", "mods": [_mod("audio", present=False, evidence={"a": 5})]},
    {
        "name": "every present modality below the quality floor",
        "mods": [
            _mod("audio", quality=0.10, evidence={"a": 9, "b": 1}),
            _mod("image", quality=0.05, evidence={"a": 8}),
        ],
    },
    {
        "name": "quality exactly at the floor is not low quality",
        "mods": [_mod("audio", quality=0.15, evidence={"a": 9, "b": 1})],
    },
    # -- rule 2: noise ------------------------------------------------------------------------
    {"name": "noise above the line", "mods": [_mod("audio", p_noise=0.85, evidence={"a": 9, "b": 1})]},
    {"name": "noise exactly on the line", "mods": [_mod("audio", p_noise=TH.tau_noise, evidence={"a": 9, "b": 1})]},
    {
        "name": "noise takes the minimum across modalities, so one clean modality rescues it",
        "mods": [_mod("audio", p_noise=0.9, evidence={"a": 9}), _mod("image", p_noise=0.05, evidence={"a": 9})],
    },
    # -- rule 3: novelty ----------------------------------------------------------------------
    {"name": "novel above the line", "mods": [_mod("audio", novelty=0.8, evidence={"a": 9, "b": 1})]},
    {"name": "novel exactly on the line", "mods": [_mod("audio", novelty=TH.tau_novel, evidence={"a": 9, "b": 1})]},
    {
        "name": "novelty is weighted by reliability across modalities",
        "mods": [_mod("audio", novelty=0.9, quality=0.9), _mod("image", novelty=0.1, quality=0.2, evidence={"a": 9})],
    },
    {
        "name": "noise wins over novelty when both fire",
        "mods": [_mod("audio", p_noise=0.9, novelty=0.9, evidence={"a": 9})],
    },
    # -- rule 4: conflict ---------------------------------------------------------------------
    {
        "name": "two confident modalities naming different species",
        "mods": [_mod("audio", evidence={"a": 40, "b": 0}), _mod("image", evidence={"a": 0, "b": 40})],
    },
    {
        "name": "conflict with a shared winner keeps co_occurrence_hint false",
        "mods": [_mod("audio", evidence={"a": 40, "b": 1}), _mod("image", evidence={"a": 30, "b": 1})],
    },
    {
        "name": "total conflict: the combine guard trips",
        "mods": [_mod("audio", evidence={"a": 5000, "b": 0}), _mod("image", evidence={"a": 0, "b": 5000})],
    },
    # -- rule 5: uncertainty ------------------------------------------------------------------
    {"name": "thin evidence leaves a vacuous opinion", "mods": [_mod("audio", evidence={"a": 0.2, "b": 0.1})]},
    {"name": "no evidence at all from a present modality", "mods": [_mod("audio", evidence={})]},
    # -- rule 6: margin -----------------------------------------------------------------------
    {"name": "two classes almost tied", "mods": [_mod("audio", evidence={"a": 20, "b": 19})]},
    # -- rule 7: known ------------------------------------------------------------------------
    {"name": "one clear winner", "mods": [_mod("audio", evidence={"a": 60, "b": 2, "c": 1})]},
    {
        "name": "two modalities agreeing",
        "mods": [_mod("audio", evidence={"a": 50, "b": 2}), _mod("image", evidence={"a": 40, "b": 3})],
    },
    # -- missing modalities -------------------------------------------------------------------
    {
        "name": "an absent modality contributes nothing",
        "mods": [
            _mod("audio", evidence={"a": 60, "b": 2}),
            _mod("image", present=False, quality=1.0, evidence={"b": 99}),
        ],
    },
    {
        "name": "image only, audio never offered",
        "mods": [_mod("image", evidence={"a": 60, "b": 2})],
    },
    # -- probes for places the two implementations could disagree ------------------------------
    # This file builds the class space from PRESENT modalities only; fusion.ts builds it from
    # every modality it is handed. A key that exists only on an absent modality changes k, and
    # k moves u/k into every class probability -- so it can move the margin and the bucket.
    {
        "name": "probe: an absent modality carries a class nobody present mentions",
        "mods": [
            _mod("audio", evidence={"a": 20, "b": 19}),
            _mod("image", present=False, quality=1.0, evidence={"zz_absent_only": 99}),
        ],
    },
    # Doc 05 § 6 orders the rules noise (2) before conflict (4), and fusion.ts follows that. This
    # file returns early on the combine guard, which sits above the noise check. A case that is
    # both totally conflicted and noisy therefore separates the two orderings.
    {
        "name": "probe: the combine guard trips while p_noise is also over the line",
        "mods": [
            _mod("audio", quality=1.0, energy_norm=0.0, p_noise=0.95, evidence={"a": 1e7, "b": 0}),
            _mod("image", quality=1.0, energy_norm=0.0, p_noise=0.95, evidence={"a": 0, "b": 1e7}),
        ],
        # KNOWN DIVERGENCE, awaiting a ruling from C (see REQUESTS.md).
        # Doc 05 § 4 states the guard as "if 1 - C < 1e-6, set bucket ambiguous, reason conflict",
        # which reads as an immediate override, and this file implements it that way -- the guard
        # is checked before noise. Doc 05 § 6 instead orders the rules with noise at 2 and conflict
        # at 4, which is what fusion.ts implements. A case that is both totally conflicted and
        # noisy is the only place the two readings differ. Until § 4 and § 6 are reconciled the
        # parity test asserts the difference rather than hiding it.
        "divergence": {
            "ts": {"bucket": "noise", "reason": "noise"},
            "why": "doc 05 § 4 guard (immediate) vs § 6 rule order (noise before conflict)",
        },
    },
]


def build() -> dict[str, Any]:
    cases = []
    for case in CASES:
        ops = {
            m["modality"]: Opinion(
                present=m["present"],
                quality=m["quality"],
                energy_norm=m["energy_norm"],
                evidence=dict(m["evidence"]),
                novelty=m["novelty"],
                p_noise=m["p_noise"],
            )
            for m in case["mods"]
        }
        f = fuse(ops, LAMBDA, TH)
        entry = {
            "name": case["name"],
            "mods": case["mods"],
            "expected": {
                "bucket": f.bucket,
                "reason": f.reason,
                "conflict": round(f.conflict, 12),
                "uncertainty": round(f.uncertainty, 12),
            },
        }
        if "divergence" in case:
            entry["divergence"] = case["divergence"]
        cases.append(entry)
    return {
        "_comment": (
            "Generated by `python -m ooty_models_stub parity` from backend/ooty_models_stub/fusion.py, "
            "the reference implementation of frontendDocs/05. Do not edit by hand."
        ),
        "lambda": LAMBDA,
        "order": list(ORDER),
        "thresholds": {
            "tau_noise": TH.tau_noise,
            "tau_novel": TH.tau_novel,
            "tau_conflict": TH.tau_conflict,
            "tau_uncertainty": TH.tau_uncertainty,
            "tau_margin": TH.tau_margin,
        },
        "cases": cases,
    }


def write(root: Path | None = None) -> Path:
    path = (root or Path.cwd()) / OUT
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(build(), indent=2) + "\n", encoding="utf-8")
    return path
