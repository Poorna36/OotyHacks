"""Offline unit tests for GBIF predicate matching sources/D3."""

from __future__ import annotations

from ooty_data.sources.gbif import build_gbif_predicate


def test_gbif_predicate_exact_d3() -> None:
    pred = build_gbif_predicate()
    assert pred == {
        "type": "and",
        "predicates": [
            {
                "type": "within",
                "geometry": "POLYGON((76.2 11.1, 77.15 11.1, 77.15 11.75, 76.2 11.75, 76.2 11.1))",
            },
            {"type": "equals", "key": "HAS_COORDINATE", "value": "true"},
            {"type": "equals", "key": "OCCURRENCE_STATUS", "value": "PRESENT"},
        ],
    }
