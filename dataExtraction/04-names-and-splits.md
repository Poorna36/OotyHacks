# 04 — Name matching and species splits (step E1b)

This is the one decision point in extraction: it fixes which species are "known", which are hidden as "unknown", and therefore which files E2/E4/E5 download. It must be deterministic (seed `OOTY_SEED=2026`), reviewed by the team for 10 minutes, then frozen.

> **Species scope (Dataset Plan v5, `../docs/DATASET_PLAN_v5_Wildlife.md`):** targets are **mammals, reptiles and amphibians** (camera-visible) plus **insects** (audio). Birds are **non-target**: auxiliary outliers and Western Ghats soundscapes only. Reptiles are image-only (almost silent); bats are excluded from audio (ultrasonic).

## 1. Name matching
**Inputs** — scientific + common names from:
- AnimalCLAP `all_metadata.csv` (class, order, family, genus columns included)
- InsectSet459 annotations
- WCS / SWG / Small Animals categories (+ LILA taxonomy mapping)
- the iNat target list (`splits.yaml`)
- the image unknown lists
- BirdCLEF `train_metadata.csv` (auxiliary birds only)
- later, the GBIF registry species

**Call** — `GET https://api.gbif.org/v1/species/match?name=<scientific>&kingdom=Animalia&strict=false&verbose=true` (cache every response in `data/bronze/names/match/<slug>.json`; ≤ 3 requests/s).

**Stored per name** — `source, source_name, source_common, matched_name, canonical_name, usage_key, accepted_key, rank, status, match_type, confidence, class, order, family, genus`.

**Flag for human review when any is true**
- `match_type` ≠ `EXACT` (FUZZY, HIGHERRANK, NONE)
- `confidence` < 90
- `status` is `SYNONYM` or `DOUBTFUL` (join on `accepted_key`, keep the source name for display)
- `rank` ≠ `SPECIES` (genus-level targets such as *Raorchestes* are allowed but flagged)
- matched `class` differs from the expected class (targets must be Mammalia, Reptilia, Amphibia or Insecta; auxiliary birds Aves)
- the name is on the **known-traps list** below

**Known traps (found live on 19 Dec 2026)**
| Source name | What happens | Rule |
|---|---|---|
| LILA "tahr" | LILA maps New Zealand's Himalayan tahr to *Nilgiritragus hylocrius* | Never use LILA "tahr" frames as Nilgiri tahr |
| *Bos gaurus* (gaur) | GBIF backbone resolves to *Bos frontalis* (merges gayal) | Keep "gaur / *Bos gaurus*" for display; filter iNat records by `verbatimScientificName` |
| *Nilgiritragus hylocrius* | GBIF uses *Hemitragus hylocrius* | Join on the accepted key; display *Nilgiritragus* |
| *Muntiacus vaginalis* (AnimalCLAP/iNat) vs *Muntiacus muntjak* (WCS) | GBIF treats *M. vaginalis* as a synonym | Join on the accepted key so audio and image muntjac are the same species |
| Genus-level herp names (*Raorchestes*, *Nyctibatrachus*, *Micrixalus*, *Uperodon*) | Many cryptic, recently split species; iNat IDs are often genus-only | Treat these as **genus-level** classes/unknowns; never claim species level |
| *Ichthyophis* (caecilians) | `species/match` returned HIGHERRANK (matched a much higher rank) | Resolve manually or drop |

**Review sheet** — `data/review/name_flags.csv`: every flagged row plus columns `decision` (`accept` / `override` / `drop`), `override_key`, `reviewer`, `note`. `splits` refuses to run while a flagged row has an empty `decision` (use `--accept-all-flags` only for smoke tests).

**Display rule** — the app shows the common name and the source's scientific name; joins and IUCN lookups use the GBIF `accepted_key`.

**One role per species across modalities.** A species is known, val-unknown, test-unknown or auxiliary in *both* audio and images. A known species gets a head class only in modalities where it has enough training items (audio ≥ 25 clips, images ≥ 80 photos/frames). Otherwise it is "image-only known" or "audio-only known", and its few items in the other modality are kept out of the known test and used for Discovery Loop few-shot demos.

## 2. Audio splits (AnimalCLAP frogs/mammals/insects + InsectSet459)
**Species table** built from AnimalCLAP `all_metadata.csv` filtered to `class ∈ {Amphibia, Mammalia, Insecta}`, `order ≠ Chiroptera`, preferring `source = inat` (direct static URLs). Also keep rows of `reserved_only_classes` (Reptilia) that match `reserved_test_unknown` (gecko calls); no other reptile audio is used. Add InsectSet459 for Orthoptera/Cicadidae and GBIF India sound occurrences for Indian candidates.
Columns: `species_key` (slug of the accepted name), scientific, common, class, order, family, genus, `n_clips`, `n_groups` (distinct recordists, or observations if the recordist isn't fetched; see D10), `n_india`.

Algorithm (ties broken by `species_key` ascending, randomness from `numpy.random.default_rng(seed)`):
1. **Eligibility.** Known candidates: `n_clips ≥ 25` and `n_groups ≥ 3`. Unknown candidates: `n_clips ≥ 5`. **Image roles come first:** a species listed in `images` keeps that role in audio. Image-known species can only be audio-known (if eligible) or left out, never an audio unknown or auxiliary. Image validation-unknown or test-unknown species can only take the same unknown role in audio or be left out.
2. **Shared species first.** Species known in **both** modalities (`splits.yaml: shared_known`: Asian common toad, wild boar, muntjac, sambar, three-striped palm squirrel) are known if audio-eligible. They give the real species-level fusion pairs.
3. **Reserve Indian / Western Ghats test-unknowns** from `splits.yaml: reserved_test_unknown` (e.g. *Raorchestes*, *Nyctibatrachus*, *Uperodon*, gecko calls). Indian giant squirrel and Nilgiri langur are image-known, so their few clips are left out of audio metrics (Discovery Loop demo only).
4. **Known (≈ 30)** with class quotas: about 12 Amphibia, 10 Mammalia, 8 Insecta. Fill each quota by `n_clips`, preferring families present in the Western Ghats (`splits.yaml: wg_families`), excluding reserved species.
5. **Test-unknown (12).** The reserved species, plus random picks up to 6 **near** (genus or family present among known) and 6 **far** (family absent from known), preferring distinct families. Reptile (gecko) calls count as far.
6. **Validation-unknown (4).** 2 near + 2 far, **genus-disjoint** from all test-unknowns, non-Indian. Used only to choose the open-set score and thresholds; never reported as a result.
7. **Auxiliary outliers.** Up to 60 **bird** species from BirdCLEF 2024 (D1) plus up to 20 non-target insect/frog species, with every genus in val/test-unknowns removed; 10 clips each.
8. **Clip selection per species.** Caps: known 40, unknowns 25, auxiliary 10. Order by `quality_grade = research` first, then round-robin across groups, prefer duration ≤ 60 s (longer clips are trimmed to 60 s at download).
9. **Known clip split 60/20/20 grouped by recordist** (observation if the recordist is unknown). Assign whole groups greedily (largest first) to train/val/test per species; a group never appears in two splits of the same species.
10. **Soundscapes.** 150 Western Ghats soundscapes from BirdCLEF 2024 `unlabeled_soundscapes/` at random: 120 `soundscape_train` (self-training + clustering; frogs, insects and mammals call at dusk and night), 30 `soundscape_demo` (held back).
11. **Probes.** ESC-50 animal classes 0–9 (frog 4, insects 7, mammals) and crickets 13 are biological probes; rooster/hen/crow and chirping_birds 14 are non-target biological. None are ever noise.

At the default caps this is ≈ 30×40 + 16×25 + 80×10 ≈ 2,400 clips (est.).

## 3. Image splits
| Role | Species | Source | Cap |
|---|---|---|---|
| Known — mammals | sambar, wild boar, Indian muntjac, Asian elephant, tiger, Asian palm civet | WCS trap frames | 150 each |
| Known — mammals | Nilgiri tahr, Nilgiri langur, Indian giant squirrel, gaur, bonnet macaque, three-striped palm squirrel | iNat via GBIF (D5) | 120 each |
| Known — reptiles | Bengal monitor (+ SWG trap frames), oriental garden lizard, Indian rat snake, spectacled cobra, Russell's viper, keeled grass skink | iNat (D5) + SWG (D12) | 120 each |
| Known — amphibians | Asian common toad, Indian bullfrog, common tree frog, Indian skipper frog | iNat (D5) | 120 each |
| Validation-unknown | Malayan porcupine (*Hystrix brachyura*), mainland serow (*Capricornis sumatraensis*); gartersnake (*Thamnophis*), a salamander (*Ambystoma*) | WCS/SWG; Small Animals (D12) | 100 each (verify counts in E1) |
| Test-unknown — near | leopard (*Panthera*), leopard cat (Felidae), small Indian civet (Viverridae), Western Ghats flying lizard *Draco dussumieri* (Agamidae, endemic), Malabar gliding frog *Rhacophorus malabaricus* (Rhacophoridae, endemic) | WCS; iNat | ≤ 100 (small Indian civet has 88) |
| Test-unknown — far | dhole (Canidae), Indian rock python (Pythonidae), night frogs *Nyctibatrachus* (endemic family) | WCS; iNat | ≤ 100 |
| Discovery Loop demo (not in metrics) | Horsfield's spiny lizard *Salea horsfieldii* (Nilgiri endemic, 37 photos), Nilgiri marten (16 photos) | iNat | all |
| Herp trap-domain test | US skinks, snakes, frogs, toads in real trap frames (genus-disjoint from unknowns) | Small Animals (D12) | 300 total |
| Noise | empty frames: 300 day + 300 night/IR (false triggers) | WCS | 600 |

Note for the slides: standard PIR camera traps trigger poorly on cold-blooded animals, so herp known classes come from photos and are tested on real herp trap frames.

WCS / SWG / Small Animals frame selection:
1. Exclude any image that has a `human` annotation (privacy; not needed).
2. Per species, group frames by `seq_id` (verify the field name) and keep at most 2 frames per sequence.
3. Spread across camera `location`s by round-robin.
4. Assign **locations** to train/val/test (60/20/20 of locations, per species where possible); test-unknown frames are test-only.
5. Night/IR empties: pick by `datetime` hour 19:00–05:00, then confirm greyscale after download (mean channel difference < 3); replace failures.

## 4. Freezing
`python -m ooty_data splits --freeze` writes:
- `data/manifests/plan_audio.parquet`, `plan_images.parquet`, `plan_soundscapes.parquet` (what E2/E4/E5 download)
- `data/review/splits.md` (tables of species per role, counts, families, modalities — the team sign-off sheet)
- `split_hash` = SHA-256 of the sorted `(species_key, role, modality, item_id, split)` rows, stored in the run record

After freezing, changing splits means a new hash and re-running E2/E4/E5 for the changed rows.
