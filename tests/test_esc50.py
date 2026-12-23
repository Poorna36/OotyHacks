"""Offline unit tests for ESC-50 regrouping."""

from __future__ import annotations

import pytest

from ooty_data.sources.esc50 import ESC50_REGROUP, regroup_category


def test_esc50_has_50_categories_and_probes() -> None:
    assert len(ESC50_REGROUP) == 50
    for cat in ("dog", "rooster", "pig", "cow", "frog", "cat", "hen", "insects", "sheep", "crow", "crickets", "chirping_birds"):
        _, role, _ = regroup_category(cat)
        assert role == "probe", f"{cat} must be probe, never noise"
    for cat in ("rain", "wind", "thunderstorm"):
        group, role, _ = regroup_category(cat)
        assert role == "noise" and group == "abiotic"
    for cat in ("chainsaw", "engine", "helicopter"):
        group, role, _ = regroup_category(cat)
        assert role == "noise" and group == "anthrophony"
    with pytest.raises(ValueError):
        regroup_category("not_a_real_category")
