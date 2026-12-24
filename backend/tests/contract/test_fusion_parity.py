"""The committed fusion parity fixture must still match this Python reference.

The other half of frontendDocs/05 § 8. `fusion.test.ts` checks the browser agrees with
frontend/web/src/mocks/fixtures/fusion-cases.json; this checks the JSON agrees with
backend/ooty_models_stub/fusion.py. Together they fail whichever side drifts:

    change fusion.py   -> this test fails (fixture is stale, regenerate it)
    change fusion.ts   -> fusion.parity.test.ts fails

Regenerate with `python -m ooty_models_stub parity` after an intended rule change, and only
after frontendDocs/05 has been updated first (RULES § 2 -- the rules are owned by C).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ooty_models_stub.parity import OUT, build

ROOT = Path(__file__).resolve().parents[3]
FIXTURE = ROOT / OUT


def _committed() -> dict:
    if not FIXTURE.exists():
        pytest.fail(f"{OUT} is missing: run `python -m ooty_models_stub parity`")
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def test_fixture_matches_the_python_reference():
    committed, current = _committed(), build()
    if committed != current:
        names = {c["name"] for c in current["cases"]} ^ {c["name"] for c in committed["cases"]}
        drifted = [
            c["name"]
            for c, o in zip(current["cases"], committed["cases"], strict=False)
            if c["name"] == o["name"] and c["expected"] != o["expected"]
        ]
        pytest.fail(
            "frontend/web/src/mocks/fixtures/fusion-cases.json is out of step with "
            "ooty_models_stub/fusion.py.\n"
            f"  cases added or removed: {sorted(names) or 'none'}\n"
            f"  cases whose result changed: {drifted or 'none'}\n"
            "If the rule change was intended: update frontendDocs/05 first (RULES § 2), then run "
            "`python -m ooty_models_stub parity` and check fusion.ts still agrees."
        )


def test_every_bucket_rule_is_covered():
    """Doc 05 § 6 has seven rows; a parity fixture that misses one proves nothing about it."""
    reasons = {c["expected"]["reason"] for c in _committed()["cases"]}
    missing = {"low_quality", "noise", "novel", "conflict", "high_uncertainty", "low_margin", "confident"} - reasons
    assert not missing, f"no parity case produces these reasons: {sorted(missing)}"


def test_the_fixture_has_at_least_the_twenty_cases_the_doc_asks_for():
    assert len(_committed()["cases"]) >= 20


def test_known_divergences_are_documented_not_silent():
    """A case marked as diverging must say what the browser does instead, and why."""
    for case in _committed()["cases"]:
        if (d := case.get("divergence")) is not None:
            assert d["ts"]["bucket"] and d["ts"]["reason"], f"{case['name']}: no browser result recorded"
            assert d["why"], f"{case['name']}: no reason recorded"
            assert (d["ts"]["bucket"], d["ts"]["reason"]) != (
                case["expected"]["bucket"],
                case["expected"]["reason"],
            ), f"{case['name']}: marked as diverging but both sides agree -- drop the marker"
