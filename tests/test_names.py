"""Offline unit tests for ooty_data.build.names."""

from __future__ import annotations

from ooty_data.build.names import evaluate_name_flags


def test_exact_clean_match_not_flagged() -> None:
    flagged, reasons = evaluate_name_flags(
        "Elephas maximus",
        "Mammalia",
        {"matchType": "EXACT", "confidence": 99, "status": "ACCEPTED", "rank": "SPECIES", "class": "Mammalia"},
    )
    assert not flagged
    assert reasons == []


def test_flag_rules_and_traps() -> None:
    # Fuzzy + low confidence + synonym + class mismatch
    flagged, reasons = evaluate_name_flags(
        "Foo bar",
        "Mammalia",
        {"matchType": "FUZZY", "confidence": 75, "status": "SYNONYM", "rank": "GENUS", "class": "Aves"},
    )
    assert flagged
    assert any(r.startswith("match_type:FUZZY") for r in reasons)
    assert any(r.startswith("low_confidence:") for r in reasons)
    assert any(r.startswith("status:SYNONYM") for r in reasons)
    assert any(r.startswith("rank:GENUS") for r in reasons)
    assert any(r.startswith("class_mismatch:") for r in reasons)

    # Known traps
    for trap_name in ("Nilgiritragus hylocrius", "Bos gaurus", "Muntiacus vaginalis", "Raorchestes", "Ichthyophis"):
        f, rs = evaluate_name_flags(
            trap_name,
            None,
            {"matchType": "EXACT", "confidence": 99, "status": "ACCEPTED", "rank": "SPECIES"},
        )
        assert f and any(r.startswith("trap_") for r in rs)

    # LILA tahr trap
    f, rs = evaluate_name_flags(
        "himalayan tahr",
        "Mammalia",
        {"matchType": "EXACT", "confidence": 99, "status": "ACCEPTED", "rank": "SPECIES", "class": "Mammalia"},
        source="wcs",
    )
    assert f and "trap_lila_tahr" in rs
