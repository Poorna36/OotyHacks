"""Offline unit tests for full taxonomy enrichment and taxonomic sorting."""

from __future__ import annotations

import pandas as pd

from ooty_data.build.taxonomy import TAXONOMY_COLUMNS, enrich_dataframe_taxonomy, sort_taxonomic


def test_taxonomy_enrichment_and_genus_suppression() -> None:
    df = pd.DataFrame(
        [
            {"source": "animalclap", "item_id": "1", "species_key": "raorchestes", "scientific_name": "Raorchestes", "species_raw": "Raorchestes"},
            {"source": "animalclap", "item_id": "2", "species_key": "anaxyrus_americanus", "scientific_name": "Anaxyrus americanus", "species_raw": "Anaxyrus americanus"},
            {"source": "wcs", "item_id": "3", "species_key": "tiger", "scientific_name": "Panthera tigris", "species_raw": "panthera tigris"},
        ]
    )
    lookup = {
        "raorchestes": {
            "species_key": "raorchestes",
            "kingdom": "Animalia",
            "phylum": "Chordata",
            "class": "Amphibia",
            "order": "Anura",
            "family": "Rhacophoridae",
            "genus": "Raorchestes",
            "species": "",
            "matched_name": "Raorchestes Biju et al., 2010",
            "canonical_name": "Raorchestes",
            "source_common": "Bush frogs",
            "accepted_key": 8999549,
            "rank": "GENUS",
            "match_type": "EXACT",
            "status": "ACCEPTED",
        },
        "anaxyrus americanus": {
            "species_key": "anaxyrus_americanus",
            "kingdom": "Animalia",
            "phylum": "Chordata",
            "class": "Amphibia",
            "order": "Anura",
            "family": "Bufonidae",
            "genus": "Anaxyrus",
            "species": "Anaxyrus americanus",
            "matched_name": "Anaxyrus americanus (Holbrook, 1836)",
            "canonical_name": "Anaxyrus americanus",
            "source_common": "American Toad",
            "accepted_key": 2422284,
            "rank": "SPECIES",
            "match_type": "EXACT",
            "status": "ACCEPTED",
        },
        "panthera tigris": {
            "species_key": "panthera_tigris",
            "kingdom": "Animalia",
            "phylum": "Chordata",
            "class": "Mammalia",
            "order": "Carnivora",
            "family": "Felidae",
            "genus": "Panthera",
            "species": "Panthera tigris",
            "matched_name": "Panthera tigris (Linnaeus, 1758)",
            "canonical_name": "Panthera tigris",
            "source_common": "Tiger",
            "accepted_key": 5219416,
            "rank": "SPECIES",
            "match_type": "EXACT",
            "status": "ACCEPTED",
        },
    }
    out = sort_taxonomic(enrich_dataframe_taxonomy(df, lookup))
    for col in TAXONOMY_COLUMNS:
        assert col in out.columns
    # Sorted: Amphibia/Bufonidae -> Amphibia/Rhacophoridae -> Mammalia/Felidae
    assert list(out["family"]) == ["Bufonidae", "Rhacophoridae", "Felidae"]
    # Genus-level Raorchestes keeps species empty!
    rao = out[out["species_key"] == "raorchestes"].iloc[0]
    assert rao["species"] == ""
    assert rao["scientific_name"] == "Raorchestes"
    # Known species keeps authorship + accepted key
    tig = out[out["species_key"] == "tiger"].iloc[0]
    assert "Linnaeus" in tig["scientific_name"]
    assert int(tig["gbif_accepted_key"]) == 5219416
    assert tig["resolution_status"] == "EXACT:ACCEPTED"
