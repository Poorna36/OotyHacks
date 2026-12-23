# D6 — IUCN Red List categories (via GBIF)

| Owner | Step | Size | Licence | Key needed |
|---|---|---|---|---|
| A | E7 | KB | IUCN terms: use internally; **do not redistribute** the data | None |

## Why we use it
Threat status weights the scientific priority score (Blueprint v4) and shows as a badge on the ecology card. GBIF exposes the category for a species key, so no IUCN API token is needed.

## Method
For every accepted species key from E1b (AnimalCLAP/InsectSet targets, WCS/SWG, iNat targets) and the GBIF registry species list:
```
GET https://api.gbif.org/v1/species/{key}/iucnRedListCategory
→ {"category":"VULNERABLE","code":"VU","usageKey":…,"scientificName":…,"taxonomicStatus":…,"iucnTaxonID":…}
```
- 404 or empty → `NE` (not evaluated).
- Cache each response as `data/bronze/iucn/<key>.json`; ≤ 3 requests/s.
- Output table `data/bronze/iucn/categories.parquet`: `gbif_key, scientific_name, code, category, iucn_taxon_id, retrieved_at`.

## Priority weights (used later in gold)
CR 1.0 · EN 0.8 · DD 0.9 · NE 0.7 · VU 0.5 · NT 0.3 · LC 0.1 (Dataset Plan v2 §7: Data Deficient and Not Evaluated rank high because an unassessed species deserves attention). For an unknown cluster: the highest value among the registry's shortlist of candidate species (in the region, not in training).

## Checks
A category for ≥ 90% of matched species (DD and NE count as answered) · the Nilgiri tahr row is EN (expected; sanity check).
