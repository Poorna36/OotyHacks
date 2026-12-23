# D12 — LILA SWG + Small Animals camera traps (Asian mammals, reptiles and amphibians in real trap frames)

| Owner | Step | Size (est.) | Licence | Key needed |
|---|---|---|---|---|
| C | E1 (metadata), E4b (frames) | ≈ 0.5 GB | Per LILA dataset page (SWG: CDLA-Permissive 1.0; Small Animals: **verify**) | None |

## Why we use it
Our known reptiles and amphibians come from iNaturalist **photos** (D5). Standard PIR camera traps trigger poorly on cold-blooded animals, so real herp camera-trap frames are rare. These LILA sets have them. We use them to **test the photo→trap domain gap**, as herp val-unknowns, and for trap-domain outlier exposure.

From the LILA taxonomy mapping (checked live on 19 Dec 2026), classes per dataset (mammal / reptile / amphibian):
| Dataset | M / R / A | What we take |
|---|---|---|
| **SWG Camera Traps** (Vietnam/Laos, 2.04 M images) | 60 / 4 / 0 | **Bengal monitor** frames (extra trap-domain images for a known Indian reptile); Asian-forest mammals for val-unknowns (porcupine, serow) |
| **California Small Animals** | 93 / 83 / 12 | Skinks, whiptails, racers, kingsnakes, gartersnakes, treefrogs, toads, salamanders |
| **Ohio Small Animals** | 16 / 17 / 4 | Gartersnakes, ratsnakes, skinks, bullfrog, toads, leopard frog |
| **Indiana Small Animals** | 47 / 9 / 5 | Box turtle, racerunner, skinks, toads, salamanders |

## What we take
- SWG: Bengal monitor (all, up to 150) + val-unknown mammals per `splits.yaml`.
- Small Animals: val-unknowns *Thamnophis* and *Ambystoma* (100 each) + 300 **herp trap-domain test** frames, genus-disjoint from all unknowns.

## Method
Same as D4 (WCS): fetch each dataset's COCO-CT JSON from the URL in LILA's dataset index (`lila_camera_trap_datasets.csv`), join images → annotations → categories, map categories through the LILA taxonomy mapping, then:
1. Exclude frames with a `human` annotation.
2. At most 2 frames per sequence; spread across locations by round-robin.
3. Download frames by URL from the dataset's bucket (GCP; AWS/Azure mirrors as fallback), 16 workers.

## Manifest fields
As D4, with `source` = `swg` / `small_animals_ca` / `small_animals_oh` / `small_animals_in`, `group_id` = location, and `domain = trap`.

## Checks
Counts per role · decode · licence per dataset recorded · no location in two splits · herp test frames genus-disjoint from unknowns.

## Verify on first run
Metadata URLs from the LILA index · Small Animals licences · whether the Small Animals sets use time-lapse or PIR triggers (note it in the report).
