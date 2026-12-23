"""Offline unit tests for acceptance checks."""

from __future__ import annotations

import pandas as pd

from ooty_data.build.checks import (
    check_exact_duplicates,
    check_genus_disjoint_aux,
    check_grouped_splits,
    check_licences,
    check_species_roles,
)


def test_checks_pass_and_fail() -> None:
    good = pd.DataFrame(
        [
            {"source": "animalclap", "species_key": "s1", "scientific_name": "Bufo bufo", "role": "known", "split": "train", "group_id": "a1", "sha256": "h1", "status": "ok", "licence": "CC-BY-4.0", "attribution": "A"},
            {"source": "animalclap", "species_key": "s1", "scientific_name": "Bufo bufo", "role": "known", "split": "test", "group_id": "a2", "sha256": "h2", "status": "ok", "licence": "CC-BY-4.0", "attribution": "A"},
            {"source": "birdclef", "species_key": "b1", "scientific_name": "Corvus splendens", "role": "aux", "split": "train", "group_id": "a3", "sha256": "h3", "status": "ok", "licence": "CC-BY-4.0", "attribution": "B"},
            {"source": "animalclap", "species_key": "u1", "scientific_name": "Raorchestes charius", "role": "test_unknown", "split": "test", "group_id": "a4", "sha256": "h4", "status": "ok", "licence": "CC-BY-4.0", "attribution": "C"},
        ]
    )
    assert check_licences(good).status == "PASS"
    assert check_species_roles(good).status == "PASS"
    assert check_genus_disjoint_aux(good).status == "PASS"
    assert check_grouped_splits(good).status == "PASS"
    assert check_exact_duplicates(good).status == "PASS"

    # Break role uniqueness, genus disjointness, grouping, dupes, licence
    bad = good.copy()
    bad.loc[1, "role"] = "test_unknown"
    bad.loc[1, "group_id"] = "a1"
    bad.loc[1, "sha256"] = "h1"
    bad.loc[2, "scientific_name"] = "Raorchestes foo"
    bad.loc[0, "licence"] = ""
    assert check_licences(bad).status == "FAIL"
    assert check_species_roles(bad).status == "FAIL"
    assert check_genus_disjoint_aux(bad).status == "FAIL"
    assert check_exact_duplicates(bad).status == "FAIL"
