# D5 — iNaturalist photos of Indian mammals, reptiles and amphibians (via GBIF)

| Owner | Step | Size (est.) | Licence | Key needed |
|---|---|---|---|---|
| C | E5 | ≈ 1 GB (~25 species × ≤ 120, plus unknowns) | Per photo: CC0, CC-BY or CC-BY-NC; store rights holder; **never re-host NC photos** | None |

> **Widened in Dataset Plan v5:** from 4 mammal endemics to the Western Ghats mammals, reptiles and amphibians in `splits.yaml` (`known_inat`, `test_unknown` with `source: inat`, `discovery_demo`). The file name is kept for link stability.

## Why we use it
WCS camera traps cover large mammals, but not Nilgiri endemics, and hardly any reptiles or amphibians (standard PIR traps trigger poorly on cold-blooded animals). Research-grade iNaturalist photos from India fill these classes. They are cleaner than trap frames, so they are **known-class training** (with IR/blur/low-res augmentation), and robustness is always measured on real trap frames (WCS, SWG, Small Animals).

**Photos in India (GBIF, iNaturalist research-grade, checked live 19 Dec 2026):**
| Group | Species (photos) |
|---|---|
| Mammals | Nilgiri tahr 369 · Nilgiri langur 495 · Indian giant squirrel 1,692 · gaur 1,517 · bonnet macaque 3,199 · three-striped palm squirrel 1,787 · lion-tailed macaque 315 · sloth bear 431 · Indian crested porcupine 454 · Nilgiri marten 16 |
| Reptiles | Bengal monitor 1,633 · oriental garden lizard 8,487 · Indian rat snake 2,059 · spectacled cobra 1,528 · Russell's viper 885 · keeled grass skink 1,227 · Malabar pit viper 1,130 · Western Ghats flying lizard 340 · Indian rock python 626 · Horsfield's spiny lizard 37 |
| Amphibians | Asian common toad 4,507 · Indian bullfrog 1,624 · common tree frog 1,757 · Indian skipper frog 839 · Malabar gliding frog 880 · *Raorchestes* 1,847 · *Nyctibatrachus* 243 · *Micrixalus* 324 · *Uperodon* 2,356 |

## Query (one per species)
```
GET https://api.gbif.org/v1/occurrence/search
    ?taxonKey=<accepted key from E1b>
    &datasetKey=50c9509d-22c7-4a22-a47d-8c48425ef4a7      # iNaturalist research-grade (checked live)
    &mediaType=StillImage&country=IN
    &license=CC0_1_0&license=CC_BY_4_0&license=CC_BY_NC_4_0
    &limit=300&offset=0
```
| Species | Trap handling |
|---|---|
| Nilgiri tahr *Nilgiritragus hylocrius* | GBIF key is *Hemitragus hylocrius*: use it; never widen beyond India (endemic) |
| Gaur *Bos gaurus* | GBIF resolves to *Bos frontalis*: keep only records whose `verbatimScientificName` starts with "Bos gaurus" |
| Genus-level herps (*Raorchestes*, *Nyctibatrachus*, *Micrixalus*, *Uperodon*) | Query by genus key; label at genus level only |
| Endemics (tahr, langur, marten, Horsfield's spiny lizard, WG flying lizard, Malabar gliding frog, *Nyctibatrachus*, *Micrixalus*) | Never widen beyond India |

## Selection
- One photo per occurrence (the first `media` item of type `StillImage`).
- Use the photo's **own** licence (`media[].license`); drop photos with no licence or "all rights reserved", even if the record licence is open.
- At most 10 photos per `recordedBy` so one photographer doesn't dominate; newest first.
- Image size "large" (≈ 1024 px) instead of "original": replace `/original.` with `/large.` in the iNat photo URL (verify the URL pattern on the first run).
- Fewer than the cap in India → widen to all countries (never for endemics) and record the shortfall.
- Snakes and frogs are often photographed in hand or on roads: drop photos with a person detected by MegaDetector (privacy + domain).

## Manifest fields
`item_id` = `<gbifID>_1` · `species_raw` = `verbatimScientificName` · `scientific_name` (display) · `gbif_key` · class · `licence` from the photo · `attribution` = rights holder / creator + occurrence URL · `lat`, `lon`, `recorded_at` · `group_id` = `recordedBy` (splits grouped by photographer) · `domain = photo` · `role` from the plan.

## Checks
Cap per species reached (or shortfall recorded) · every photo has a licence and attribution · no gaur rows that are actually gayal · endemics only from India.
