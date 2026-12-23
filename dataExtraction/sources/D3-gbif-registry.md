# D3 — GBIF registry, Nilgiris core box

| Owner | Steps | Size (est.) | Licence | Key needed |
|---|---|---|---|---|
| A | E6a submit, E6b fetch | ≈ 0.3 GB zipped | Per dataset (e.g. eBird CC BY 4.0, iNaturalist CC BY-NC 4.0); cite the download DOI | GBIF account |

## Why we use it
Real occurrence records around Ooty: the **location / month / elevation priors** for the ecology card, the regional species list, the messy table for the requirement-4A cleaning demo, and the input for Adaption's Adaptive Data report.

## Facts checked live (19 Dec 2026)
- Box: latitude 11.10–11.75 N, longitude 76.20–77.15 E (Nilgiris core).
- **748,666** occurrences with coordinates and status PRESENT.
- Only **1,989 (0.27%)** have an `elevation` value → elevation comes from the DEM (D7).

## Request (E6a)
```bash
curl -s -u "$GBIF_USER:$GBIF_PWD" -H "Content-Type: application/json" \
  -X POST https://api.gbif.org/v1/occurrence/download/request -d @data/state/gbif_request.json
# → prints the download key, saved to data/state/gbif_download.json
```
`gbif_request.json` (the module fills `creator` and the address from `.env`):
```json
{
  "creator": "<GBIF_USER>",
  "notificationAddresses": ["<GBIF_EMAIL>"],
  "sendNotification": true,
  "format": "SIMPLE_CSV",
  "predicate": {
    "type": "and",
    "predicates": [
      { "type": "within", "geometry": "POLYGON((76.2 11.1, 77.15 11.1, 77.15 11.75, 76.2 11.75, 76.2 11.1))" },
      { "type": "equals", "key": "HAS_COORDINATE", "value": "true" },
      { "type": "equals", "key": "OCCURRENCE_STATUS", "value": "PRESENT" }
    ]
  }
}
```
No quality filters on purpose: the messy rows are the 4A demo. (WKT is longitude-latitude, counter-clockwise.)

## Fetch (E6b)
1. `GET https://api.gbif.org/v1/occurrence/download/{key}` every 60 s → `status` (`PREPARING`, `RUNNING`, `SUCCEEDED`, `FAILED`, `KILLED`), `totalRecords`, `doi`, `downloadLink`.
2. On `SUCCEEDED`: `GET https://api.gbif.org/v1/occurrence/download/request/{key}.zip` → `data/bronze/gbif/<key>/`. A SIMPLE_CSV zip holds one tab-separated file, `<key>.csv`.
3. Save the status JSON as `download.json` and write the citation: "GBIF.org (<date>) GBIF Occurrence Download https://doi.org/<doi>".

## Reading the file
Tab-separated, **no quote character**, read everything as text first:
```python
duckdb.read_csv(path, delim="\t", quote="", header=True, all_varchar=True)
# or pandas: pd.read_csv(path, sep="\t", quoting=csv.QUOTE_NONE, dtype=str, low_memory=False)
```
Key columns: `gbifID, datasetKey, kingdom, phylum, class, order, family, genus, species, taxonRank, scientificName, verbatimScientificName, decimalLatitude, decimalLongitude, coordinateUncertaintyInMeters, elevation, eventDate, year, month, day, taxonKey, speciesKey, basisOfRecord, license, rightsHolder, recordedBy, issue`.

## Manifest
One row for the zip (role `registry`) with `sha256`, the DOI in `attribution`, `licence` = `per-record (see license column)`. Row-level licences stay in the table.

## Checks
Row count within ±5% of 748,666 · DOI recorded · file parses with the expected columns.

## Fallback (no account, or the job is too slow)
`python -m ooty_data gbif fallback`:
- `GET /v1/occurrence/search?geometry=<same WKT>&classKey=<k>&hasCoordinate=true&occurrenceStatus=PRESENT&limit=300&offset=…` for Mammalia, Amphibia and Reptilia (class keys resolved at runtime with `species/match`); paging stops at 100k records (verify).
- Insecta: `facet=speciesKey&facetLimit=2000&limit=0` gives the species list with counts. Birds are non-target, so the location prior doesn't need them.
- The citation becomes the list of query URLs and the date.
