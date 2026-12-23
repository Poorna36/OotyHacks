"""Offline unit tests for ooty_data.build.splits."""

from __future__ import annotations

import pandas as pd

from ooty_data.build.splits import (
    assign_groups_to_splits,
    build_audio_species_splits,
    compute_split_hash,
    select_clips_round_robin,
    select_coco_frames,
)


def _base_cfg() -> dict:
    return {
        "seed": 2026,
        "audio": {
            "classes": ["Amphibia", "Mammalia", "Insecta"],
            "exclude_orders": ["Chiroptera"],
            "reserved_only_classes": ["Reptilia"],
            "known": {
                "count": 4,
                "quotas": {"Amphibia": 2, "Mammalia": 1, "Insecta": 1},
                "min_clips": 25,
                "min_groups": 3,
                "cap": 40,
                "split": [0.6, 0.2, 0.2],
            },
            "unknown_candidate": {"min_clips": 5, "cap": 25},
            "test_unknown": {"near": 1, "far": 2},
            "val_unknown": {"near": 1, "far": 1, "genus_disjoint_from_test": True, "non_indian": True},
            "aux": {"birds_max_species": 2, "other_max_species": 1, "cap": 10, "exclude_unknown_genera": True},
            "shared_known": ["Duttaphrynus melanostictus"],
            "reserved_test_unknown": ["Raorchestes", "Hemidactylus"],
            "wg_families": ["Bufonidae", "Cervidae", "Gryllidae"],
        },
        "images": {
            "known_wcs": [{"key": "sambar", "scientific": "Rusa unicolor", "cap": 10}],
            "known_inat": [{"key": "asian_common_toad", "scientific": "Duttaphrynus melanostictus", "cap": 10}],
            "val_unknown": [],
            "test_unknown": [{"key": "leopard", "scientific": "Panthera pardus", "cap": 10, "kind": "near", "source": "wcs"}],
            "discovery_demo": [{"key": "nilgiri_marten", "scientific": "Martes gwatkinsii", "source": "inat"}],
        },
    }


def _fixture_species() -> pd.DataFrame:
    rows = [
        # Shared known amphibian
        ("duttaphrynus_melanostictus", "Duttaphrynus melanostictus", "Amphibia", "Anura", "Bufonidae", "Duttaphrynus", 90, 10, 9),
        # Another amphibian eligible for known
        ("hyla_arborea", "Hyla arborea", "Amphibia", "Anura", "Hylidae", "Hyla", 60, 8, 0),
        # Near amphibian unknown (same family Bufonidae, diff genus)
        ("bufo_bufo", "Bufo bufo", "Amphibia", "Anura", "Bufonidae", "Bufo", 30, 5, 0),
        # Near amphibian candidate (same genus as reserved Raorchestes? should not become val_unknown)
        ("raorchestes_charius", "Raorchestes charius", "Amphibia", "Anura", "Rhacophoridae", "Raorchestes", 15, 4, 15),
        # Reserved reptile gecko (must survive class filter!)
        ("hemidactylus_frenatus", "Hemidactylus frenatus", "Reptilia", "Squamata", "Gekkonidae", "Hemidactylus", 10, 3, 2),
        # Non-reserved reptile (must be excluded!)
        ("naja_naja", "Naja naja", "Reptilia", "Squamata", "Elapidae", "Naja", 40, 5, 5),
        # Bat (Chiroptera — must be excluded!)
        ("myotis_myotis", "Myotis myotis", "Mammalia", "Chiroptera", "Vespertilionidae", "Myotis", 100, 10, 0),
        # Image-known mammal with too few audio clips (must NOT become unknown or aux!)
        ("rusa_unicolor", "Rusa unicolor", "Mammalia", "Artiodactyla", "Cervidae", "Rusa", 12, 3, 5),
        # Eligible mammal known
        ("canis_aureus", "Canis aureus", "Mammalia", "Carnivora", "Canidae", "Canis", 50, 6, 3),
        # Far mammal unknown
        ("procyon_lotor", "Procyon lotor", "Mammalia", "Carnivora", "Procyonidae", "Procyon", 20, 4, 0),
        # Eligible insect known
        ("gryllus_campestris", "Gryllus campestris", "Insecta", "Orthoptera", "Gryllidae", "Gryllus", 45, 5, 0),
        # Far insect unknown
        ("magicicada_septendecim", "Magicicada septendecim", "Insecta", "Hemiptera", "Cicadidae", "Magicicada", 20, 4, 0),
        # Same genus as reserved test_unknown — must NOT become aux!
        ("raorchestes_other", "Raorchestes glandulosus", "Amphibia", "Anura", "Rhacophoridae", "Raorchestes", 10, 3, 0),
        # Birds (aux only!)
        ("corvus_splendens", "Corvus splendens", "Aves", "Passeriformes", "Corvidae", "Corvus", 100, 10, 20),
        ("parus_major", "Parus major", "Aves", "Passeriformes", "Paridae", "Parus", 80, 10, 0),
    ]
    return pd.DataFrame(rows, columns=["species_key", "scientific_name", "class", "order", "family", "genus", "n_clips", "n_groups", "n_india"])


def test_audio_splits_determinism_and_rules() -> None:
    cfg = _base_cfg()
    sp = _fixture_species()
    r1 = build_audio_species_splits(sp, cfg, seed=2026)
    r2 = build_audio_species_splits(sp, cfg, seed=2026)
    pd.testing.assert_frame_equal(r1, r2)

    role_of = dict(zip(r1["species_key"], r1["role"]))
    # Bats excluded
    assert "myotis_myotis" not in role_of
    # Reserved gecko survives as test_unknown far; non-reserved reptile excluded
    assert role_of["hemidactylus_frenatus"] == "test_unknown"
    assert "naja_naja" not in role_of
    # Shared known prioritized
    assert role_of["duttaphrynus_melanostictus"] == "known"
    # Reserved Raorchestes is test_unknown
    assert role_of["raorchestes_charius"] == "test_unknown"
    # Image-known rusa_unicolor with <25 clips is NEVER unknown or aux
    assert role_of["rusa_unicolor"] == "discovery_demo"
    # Birds are aux ONLY
    assert role_of["corvus_splendens"] == "aux"
    assert role_of["parus_major"] == "aux"
    # aux genus-disjoint from val/test unknown
    unk_genera = set(r1[r1["role"].isin(["val_unknown", "test_unknown"])]["genus"])
    aux_genera = set(r1[r1["role"] == "aux"]["genus"])
    assert not (unk_genera & aux_genera)


def test_group_assignment_disjoint_and_deterministic() -> None:
    groups = {"g1": 10, "g2": 8, "g3": 6, "g4": 4, "g5": 2}
    a1 = assign_groups_to_splits(groups, (0.6, 0.2, 0.2))
    a2 = assign_groups_to_splits(groups, (0.6, 0.2, 0.2))
    assert a1 == a2
    assert set(a1.keys()) == set(groups.keys())
    assert set(a1.values()) == {"train", "val", "test"}


def test_round_robin_caps() -> None:
    rows = [{"item_id": f"i{i}", "group_id": f"g{i % 3}", "quality_grade": "research", "duration_s": 20.0} for i in range(15)]
    picked = select_clips_round_robin(pd.DataFrame(rows), cap=6)
    assert len(picked) == 6
    assert picked["group_id"].nunique() == 3


def test_coco_excludes_humans_and_caps_seq() -> None:
    images = [
        {"id": 1, "file_name": "a.jpg", "location": "L1", "seq_id": "S1", "datetime": "2025-01-01 12:00:00"},
        {"id": 2, "file_name": "b.jpg", "location": "L1", "seq_id": "S1", "datetime": "2025-01-01 12:00:02"},
        {"id": 3, "file_name": "c.jpg", "location": "L1", "seq_id": "S1", "datetime": "2025-01-01 12:00:04"},
        {"id": 4, "file_name": "h.jpg", "location": "L1", "seq_id": "S2", "datetime": "2025-01-01 12:00:06"},
    ]
    anns = [
        {"image_id": 1, "category_id": 1},
        {"image_id": 2, "category_id": 1},
        {"image_id": 3, "category_id": 1},
        {"image_id": 4, "category_id": 1},
        {"image_id": 4, "category_id": 2},  # human!
    ]
    cats = {1: "sambar", 2: "human"}
    sp_map = {"sambar": {"key": "sambar", "scientific": "Rusa unicolor", "role": "known", "cap": 10}}
    out = select_coco_frames(images, anns, cats, sp_map, max_per_seq=2, empty_day_cap=0, empty_night_cap=0)
    ids = {r["item_id"] for r in out}
    assert "4" not in ids
    assert len(ids) == 2


def test_split_hash_order_invariant() -> None:
    h1 = compute_split_hash([("a", "known", "audio", "1", "train"), ("b", "aux", "audio", "2", "train")])
    h2 = compute_split_hash([("b", "aux", "audio", "2", "train"), ("a", "known", "audio", "1", "train")])
    assert h1 == h2


def test_find_group_leaks() -> None:
    import pandas as pd

    from ooty_data.build.splits import find_group_leaks

    # Different species sharing a recordist across splits is allowed
    ok_df = pd.DataFrame([
        {"species_key": "sp_a", "group_id": "rec1", "split": "train"},
        {"species_key": "sp_b", "group_id": "rec1", "split": "val"},
        {"species_key": "sp_a", "group_id": "rec2", "split": "none"},
        {"species_key": "sp_a", "group_id": "rec2", "split": "train"},
    ])
    assert find_group_leaks(ok_df).empty

    # Same (species, group_id) spanning train and val is a leak
    bad_df = pd.DataFrame([
        {"species_key": "sp_a", "group_id": "rec1", "split": "train"},
        {"species_key": "sp_a", "group_id": "rec1", "split": "val"},
    ])
    leaks = find_group_leaks(bad_df)
    assert len(leaks) == 1


def test_select_clips_round_robin_max_per_group() -> None:
    import pandas as pd

    from ooty_data.build.splits import select_clips_round_robin

    rows = [{"item_id": f"a_{i}", "group_id": "rec_big", "quality_grade": "research", "duration_s": 10.0} for i in range(25)]
    rows += [{"item_id": f"b_{i}", "group_id": "rec_small", "quality_grade": "research", "duration_s": 10.0} for i in range(3)]
    df = pd.DataFrame(rows)
    picked = select_clips_round_robin(df, cap=80, max_per_group=10)
    counts = picked["group_id"].value_counts().to_dict()
    assert counts["rec_big"] == 10
    assert counts["rec_small"] == 3
    assert len(picked) == 13


def test_find_duplicate_media() -> None:
    import pandas as pd

    from ooty_data.build.splits import find_duplicate_media

    df = pd.DataFrame([
        {"item_id": "1", "url": "https://example.com/a.wav", "sha256": "abc"},
        {"item_id": "2", "url": "https://example.com/a.wav", "sha256": "def"},
        {"item_id": "3", "url": "https://example.com/b.wav", "sha256": ""},
        {"item_id": "4", "url": "", "sha256": ""},
    ])
    dups = find_duplicate_media(df)
    assert list(dups["item_id"]) == ["1", "2"]
