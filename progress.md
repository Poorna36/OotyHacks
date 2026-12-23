# Progress Logbook (append-only)

Format: append a new dated entry at the bottom after each phase or task. Never edit, reorder, or delete earlier entries. Corrections are appended as new entries referencing the earlier date/phase.

## 2026-12-19 — Session start & workspace setup
- Branch `model/best` created from `research` (`f87b22d`).
- Copied `AGENTS.md` to repo root (untracked, not committed).
- Copied `.env` into repo root and configured `OOTY_DATA_DIR=/mnt/data/neo/hachathon/ooty-cache`, `OOTY_MODELS_DIR=/mnt/data/neo/hachathon/ooty-cache/models`, `OOTY_SEED=2026` (no values logged).
- Copied `config/sources.yaml` and `config/splits.yaml` from `dataExtraction/config-examples/`.
- Created Python 3.12 venv at `.venv` with `uv` on Linux disk; started PyTorch cu128 installation.
- Built `ooty_data/` extractor package (core, sources D1–D12 + E2b Indian sounds + O1 organiser intake, build names/splits/checks/health, doctor, CLI) and offline unit tests in `tests/`.
- Note: GBIF login is reported as rejected; extractor supports documented paged `occurrence/search` fallback (`python -m ooty_data gbif fallback`).
- Rules re-read (`RULES.md`): 0 issues fixed.

## 2026-12-19 — Phase 0 (doctor) & Phase 1 (ooty_data extractor) complete
- PyTorch `2.11.0+cu128` installed; CUDA verified on `NVIDIA GeForce RTX 5060 Laptop GPU` (7.6 GB VRAM).
- Core extractor & ML packages installed; `ruff check` clean (0 errors); offline `pytest` 13/13 passed.
- `python -m ooty_data doctor` passed all required checks (`139.3 GB` free at `/mnt/data/neo/hachathon/ooty-cache`, `ffmpeg` present, GBIF API HTTP 200, HF `whoami` ok, AnimalCLAP metadata HTTP 200).
- ML/encoder packages (`open_clip_torch`, `transformers`, `onnxruntime`, `cleanlab`, `umap-learn`, `hdbscan`, `timm`, `peft`) installing in background.
- Next: E1 metadata fetch (incl. E2b GBIF India sounds), E1b name matching & splits, then pause for split sign-off.

## 2026-12-19 — Phase 2 (E1 metadata + E1b draft splits) — STOPPED for sign-off
- Installed `open_clip_torch`, `transformers`, `onnxruntime`, `cleanlab`, `umap-learn`, `hdbscan`, `timm`, `peft`, `bioacoustics-model-zoo==0.14.2`, `pytorchwildlife==1.3.0` (no torch/numpy/pillow downgrades).
- Downloaded E1 metadata: `animalclap` (285 MB + 1.1 MB traits), `wcs` (44 MB COCO-CT JSON + species list + `lila_taxonomy.csv`), `swg`, `small_animals_{ca,oh,in}`, `esc50` metadata, `smartwilds` index (15,390 files), and E2b `gbif_sound` India metadata (179 rows, 15 species).
- Live `(verify)` findings fixed:
  - `lila_camera_trap_datasets.csv` returned 404; configured direct GCP/Azure URLs for SWG and CA/OH/IN Small Animals in `config/sources.yaml` and `ooty_data/sources/lila.py`.
  - SWG `file_name` includes `private/` and `public/`; filtered to `public/` and removed duplicate `public/` from `image_base_url`.
  - WCS uses scientific names directly (`muntiacus muntjak`, `rusa unicolor`, etc.); updated `ooty_data/build/splits.py`.
  - `academic-datasets/InsectSet459` stores 142 Parquet shards under `data/` rather than top-level CSVs.
- E1b GBIF name matching: 833 matched, **45 flagged** -> `/mnt/data/neo/hachathon/ooty-cache/review/name_flags.csv`.
- Draft (unfrozen) splits written to `/mnt/data/neo/hachathon/ooty-cache/review/splits.md`.
- Issues surfaced for user sign-off before freezing:
  1. Kaggle `birdclef-2024` returned HTTP 403 (competition rules not yet accepted).
  2. GBIF login reported rejected (will use paged `occurrence/search` fallback).
  3. `Rusa unicolor` audio has 20 unique iNat+GBIF clips (< 25 min); currently `discovery_demo` (image-only known).
  4. `Muntiacus vaginalis` (16 iNat clips) vs `Muntiacus muntjak` (11 GBIF India clips) have different GBIF accepted keys; joining gives ~27 clips.
  5. `Hemidactylus frenatus` dropped from `plan_audio` because GBIF returned `class=Squamata` instead of `Reptilia`.
  6. `mainland_serow` planned 200 WCS frames (two category strings mapped to `capricornis sumatraensis`); `small_indian_civet` yielded 65 after `max_per_seq=2`.
  7. `Petaurista grandis` matched `Animalia` (HIGHERRANK/KINGDOM) in `name_flags.csv`.
- Stopped before `--freeze` and media downloads per AGENTS.md §6/§8.

## 2026-12-20 — Sign-off fixes applied, GBIF fallback complete, awaiting final freeze OK
- Updated `name_flags.csv`: 44 `accept`, 1 `drop` (`Petaurista grandis` matched `Animalia`).
- Applied fixes in `config/splits.yaml`, `config/sources.yaml`, and `ooty_data/build/splits.py`:
  - Merged `Muntiacus vaginalis` + `Muntiacus muntjak` to genus-level `muntiacus` (`Muntiacus`, 27 audio clips — 4th shared known species).
  - Merged `Raorchestes*` -> `raorchestes` (53 clips, capped 50) and `Nyctibatrachus*` -> `nyctibatrachus` (12 clips).
  - Kept `Hemidactylus frenatus` (`Squamata`, `Gekkonidae`) as `test_unknown` (`far`, 8 clips).
  - Kept `Rusa unicolor` audio as `discovery_demo` (20 unique clips < 25 min).
  - Fixed WCS frame capping per `species_key` (`mainland_serow` = 100).
  - Raised caps: audio known `80`, unknowns `50`, WCS known `250`, iNat `200`.
- Re-ran `python -m ooty_data splits` without `--accept-all-flags` (passed cleanly, NOT frozen).
- Re-ran GBIF paged `occurrence/search` fallback including `Squamata` and `Testudines`: **5,227 rows** (`Mammalia`: 3,940, `Squamata`: 761, `Amphibia`: 491, `Testudines`: 35) + 1,000 Insecta facets (sum 6,826).
- InsectSet459 HF mirror: 142 Parquet shards (`train`: 106 / 69.73 GB, `validation`: 36 / 22.38 GB, total **92.1 GB**); will stream/extract selected species rows and delete shards immediately after filtering.
- Offline `pytest`: 13/13 passed.

## 2026-12-20 — Muntjac merged, val-unknowns rebalanced, InsectSet459 remote scan complete
- Merged `muntiacus_reevesi` into genus-level `muntiacus` (`Muntiacus`, 81 clips, 76 groups, 11 India); `otospermophilus_beecheyi` filled the 10th Mammalia slot.
- Rebalanced audio `val_unknowns` to `2 Amphibia + 1 Mammalia (>=20 clips) + 1 Insecta` maximizing clip counts: `crinia_signifera` (1,165), `pseudacris_crucifer` (6,245), `gryllus_campestris` (339), `procyon_lotor` (161) — 0 genus overlap with `test_unknown` or `aux`. (All 4 are `far` under strict max-clip selection.)
- Recorded `eval_min_unknown_clips_per_species: 20` in `config/splits.yaml`.
- Remotely scanned only `species_name` across all 142 `InsectSet459` Parquet shards (`HfFileSystem` + `pyarrow`, no shard bodies downloaded); saved plan to `/mnt/data/neo/hachathon/ooty-cache/state/insectset_shard_plan.json`:
  - All matching shards: **111 / 142** (`215` row groups) = **28.80 GB** (vs `92.1 GB` full repo).
  - Minimal greedy subset hitting all caps (`80` known / `50` unknown / `10` aux): **32 shards** (`64` row groups) = **3.10 GB** (17/18 species matched; `Megatibicen dealbatus` has 38 total rows, `Neoconocephalus exiliscanorus` absent).
- Held `--freeze` awaiting BirdCLEF 2024 rules acceptance.

## 2026-12-20 — Val-unknowns 2 near + 2 far, full taxonomy schema, InsectSet459 32-shard extract started
- Rebalanced `val_unknowns` to 2 `near` + 2 `far` covering Amphibia/Mammalia/Insecta (each >= 77 clips, genus-disjoint from `test_unknown` and `aux`): `pseudacris_crucifer` (far, 6,245), `crinia_signifera` (far, 1,165), `neotibicen_pruinosus` (near, 336), `glaucomys_volans` (near, 77).
- Removed `magicicada_tredecassini` from `aux` (`role=none`).
- Verified `Imageomics/emb-explorer` Parquet input format (`uuid`, `emb` as `fixed_size_list<float>[N]`, `identifier`, `source_dataset`, `source_id`, `kingdom`..`common_name`, `publisher`, `basisOfRecord`, `img_type`, taxonomically sorted).
- Added all 15 taxonomy/provenance columns and strict taxonomic sorting (`class -> order -> family -> genus -> species`) to `ooty_data/core/manifest.py`, `ooty_data/build/taxonomy.py`, `ooty_data/build/names.py`, and `ooty_data/build/splits.py`. Added `tests/test_taxonomy.py`.
- Re-ran `names` (from local cache, approved 2 new genus-level `Muntiacus` flag rows -> 44 accept / 1 drop) and rebuilt draft (unfrozen) `splits.md`. `pytest` 14/14 passed, `ruff check` 0 errors.
- Started background extraction of the 32-shard (`3.10 GB`) `InsectSet459` subset to FLAC with immediate shard deletion and `obs_id` + `sha256` deduplication (`python -m ooty_data insectset --from-shard-plan`).
- Holding `--freeze` until BirdCLEF 2024 rules are accepted.

## 2026-12-20 — InsectSet459 32-shard extraction & cross-source dedup complete
- Processed 32 minimal Parquet shards (`3.10 GB`); **0 failures**, **0 leftover `.parquet` shards** (`138G` free on `/mnt/data`).
- Extracted **491 unique FLAC clips** (`745.7 MB`) into `bronze/insectset/audio/`, all tagged `is_insect_chorus: true` for T6 noise gate.
- Cross-source deduplication caught and removed **846 `obs_id` duplicates** (overlap with AnimalCLAP/GBIF iNaturalist recordings) and **0 SHA-256 duplicates**. (Embedding cosine `> 0.98` dedup will run after T2.)
- Report saved to `/mnt/data/neo/hachathon/ooty-cache/state/insectset_dedup_report.json`.
- Still holding `--freeze` awaiting BirdCLEF 2024 rules acceptance.

## 2026-12-20 — Pre-freeze fixes applied (observers, herp VU/OE/trap-test, concrete iNat splits) + non-Kaggle downloads started
- **AnimalCLAP real recordist grouping:** fetched `2,892 / 2,895` iNat observer logins (`1,269` unique recordists) via `/v1/observations` (15 batches, generic UA, `<=1 req/s`, cached in `bronze/animalclap/meta/inat_observers.json`). Rebuilt grouped 60/20/20 splits: **0 cross-split recordist leaks** (scarce shared spp real `n_groups`: `duttaphrynus_melanostictus` 75/64, `muntiacus` 69/47, `funambulus_palmarum` 31/29, `sus_scrofa` 26/22).
- **Image `val_unknowns` (422 total):** `mainland_serow` 100 (WCS), `malayan_porcupine` 100 (WCS), `gartersnake` `Thamnophis` 120 (Small Animals), `mole_salamander` `Ambystoma` 2 (Small Animals — only 2 public seq-capped frames available).
- **Image `outlier_exposure` (600 train-only, AGENTS fix 5):** 300 non-WG WCS (10 spp × 30, genus-disjoint from all known/unknown genera) + 300 US herp frames (Small Animals, 0 overlap with `herp_trap_test`).
- **Image `herp_trap_test`:** 300 US herp frames (`split=test`, Small Animals).
- **iNat concrete metadata:** fixed `gaur` filter in `ooty_data/sources/inat.py` (GBIF search JSON populates `scientificName`, not `verbatimScientificName`). Saved `3,654` concrete photo rows (`3,200` known across all 16 spp incl. `gaur` 200 · `400` test_unknown · `54` discovery_demo) with photographer-grouped splits (**0 `"auto"` splits**, **0 cross-split photographer leaks**).
- Added display-only `"Reptilia (Squamata)"` / `"Reptilia (Testudines)"` labels in `splits.md` (raw GBIF values kept in Parquet).
- Stopped retrying BirdCLEF 429; scheduled 1-hour timer to retry with `--workers 1`. Started non-Kaggle downloads in parallel (`esc50`, `iucn`, `dem`, `smartwilds`, `weights`).
- **Still holding `--freeze`** awaiting user OK.

## 2026-12-20 — Pre-freeze fixes (AnimalCLAP observers, Anaxyrus val-unknown, image OE leak fix, BirdCLEF archive started)
- Rules re-read (`RULES.md`): 0 issues fixed.
- Committed uncommitted `ooty_data/core/http.py` and `ooty_data/sources/birdclef.py` fixes (`592e1ae`).
- **Fix 1 (AnimalCLAP recordist grouping):** fetched iNat observer logins for all candidate AnimalCLAP rows of active species (`36,282` total cached in `bronze/animalclap/meta/inat_observers.json`, `33,326` newly fetched, `61` empty/missing). Added `(species_key, date)` fallback in `ooty_data/build/splits.py` and `find_group_leaks()` build gate (unit-tested in `tests/test_splits.py`, `15/15` pytest passed, `ruff` clean).
  - In rebuilt `plan_audio.parquet` (`3,320` AnimalCLAP clips): `3,313` have iNat login, `11` use `(species, date)` fallback, `0` have numeric id fallback; `283` recordists appear in >1 split across *different* species (allowed); **0** `(species, group_id)` cross-split leaks.
- **Fix 2 (Image val-unknown `Ambystoma` → `Anaxyrus`):** replaced `Ambystoma` (2 frames) with `Anaxyrus` (`american_toad`, **96** sequence-capped `val` frames from LILA Small Animals, genus-disjoint from all known/test-unknown/aux/OE/trap-test genera). Also fixed `small_animals` `herp_trap_test` vs `outlier_exposure` partitioning to group by `(species_key, group_id)` (resolved 52 cross-split camera-location leaks caught by `find_group_leaks`).
- **Fix 3 (BirdCLEF):** retried with `--workers 1`; all `601/600` aux clips downloaded and `41/150` soundscapes before Kaggle 429 throttled to ~30 s/file. Cancelled per-file retry and started full `birdclef-2024` archive download to `state/birdclef_full/` (`task-117`, ~14% downloaded).
- `smartwilds && weights` (`task-22`) continues downloading in background.
- Rebuilt unfrozen `splits.md`; **holding `--freeze`** awaiting user sign-off.

## 2026-12-20 — Pinned audio roles restored, 10-clip/recordist cap, Sceloporus image val-unknown
- **Fix (Item 1):** Replaced `Anaxyrus` with `Sceloporus` (`fence_lizard`, lizard genus with NO audio role, genus-disjoint from all known/unknown/aux/OE/trap-test genera) as the second LILA Small Animals image `val_unknown` (**100** `val` frames; `Thamnophis` 120, `Capricornis sumatraensis` 100, `Hystrix brachyura` 100). Stopped `build_audio_species_splits()` from propagating `images.val_unknown` into audio.
- **Fix (Item 2):** Pinned the exact signed-off audio roles in `config/splits.yaml` (`30` known incl. `anaxyrus_americanus` and not `fejervarya_multistriata`; `4` val_unknown: `pseudacris_crucifer`, `crinia_signifera`, `neotibicen_pruinosus`, `glaucomys_volans`; `12` test_unknown) and enforced fail-fast validation in `ooty_data/build/splits.py` (no silent replacements).
- **Fix (Item 3):** Added `max_per_group: 10` per `(species, recordist)` in `select_clips_round_robin()` and `_build_audio_plan()` (`16/16` pytest passed, `ruff` clean). All `30` known audio species have `>= 9` recordists in `train` (`0` species with `< 5` recordists in `train`).
- Rebuilt unfrozen `splits.md`; **0** `(species, group_id)` cross-split leaks in audio and images. Still holding `--freeze` awaiting user OK.
- Dropped multi-species audio URLs (`sounds/1054818`, `1056097`, `1202397`, `648583`) and intra-species duplicate URLs (`sounds/778532`, `photos/272380016`) in `ooty_data/build/splits.py`; added `find_duplicate_media()` build gate (`17/17` pytest passed, `ruff` clean). Rebuilt `splits.md` with **0** duplicate URLs/hashes and **0** `(species, group_id)` leaks.

## 2026-12-20 — E2–E10 downloads, checks + health, and Phase 3 silver layer complete
- **Downloads:** `inat` (`3,651` ok, `2` skipped, `0` failed), `lila` (`1,219` ok, `2` skipped, `0` failed), `animalclap` (`2,844` ok, `2` skipped, `7` dead URLs), `birdclef` (`750/750` = `600` aux + `150` soundscapes, `0` failed), `weights` (`6` ok, `1` skipped `sinr`, `0` failed, `4.66 GB`).
- **Checks & Health:** Fixed `ooty_data/build/checks.py` (`none` role exclusion in `#5` and `(species_key, group_id)` grouping in `#7`); `17/17` pytest passed. Generated `gold/app/data_health.json` via `python -m ooty_data health`.
- **Phase 3 Silver Layer (`ooty_data/build/silver.py`, `tests/test_silver.py`, `20/20` pytest passed, `ruff` clean):**
  - Validated bronze with pandera (`SILVER_BRONZE_SCHEMA`), enriched taxonomy, quarantined `306` rows (`224` near-dup pHash same split, `25` cross-split/species SHA-256 dups, `20` cross-split near-dup pHash, `18` bronze failed, `18` same-split SHA-256 dups, `1` `cicada_orni`/`roby` cross-split group leak).
  - Wrote `silver/media_audio.parquet` (`6,050` rows), `silver/media_images.parquet` (`7,485` rows), `silver/soundscapes.parquet` (`150` rows), `silver/quarantine.parquet` (`306` rows), `silver/silver_summary.json`.
- **Next:** Stage A T0 (GPU model load + peak VRAM < 7 GB), T1 (split hash), T2 (embeddings + quality + degraded test copies + encoder A/B).
- **ESC-50 fold splits in silver:** updated `ooty_data/build/silver.py` so ESC-50 `noise` (`912` train / `304` val / `304` test) and `probe` (`288` train / `96` val / `96` test; 12 animal/bird classes kept out of `noise`) are split by ESC-50 folds (`1–3` train, `4` val, `5` test). Rebuilt `silver` (`6,050` audio, `7,485` image, `150` soundscapes, `306` quarantined).
- **Stage A `ooty_ml/` started:** implemented `config.py`, `encoders.py`, `t0_t1.py`, `t2_embed.py`, `t2_ab.py`, `t3_clean.py`, `t4_t5_heads.py`, `t6_t7_noise_calib.py`, `t8_t10_openset.py`, `cli.py`.
  - **T0 passed:** RTX 5060 Laptop GPU (`8.15 GB`), peak VRAM `0.882 GB` (`BioCLIP 2`), `0.105 GB` (`MegaDetectorV6`), `0.35 GB` (`AnimalCLAP`/`BioLingual`), `0.0 GB` (`Perch2ONNX`).
  - **T1 passed:** frozen `split_hash=b99bce195a40e972993cc1414d0a90fe03654b75af711c1ff26fce7968331a54`.
  - **T2 images (`MegaDetectorV6` + `BioCLIP 2`)** running in background.
- Rules re-read (`RULES.md`): 0 issues fixed. `20/20` pytest passed, `ruff check` clean.
- **T2 images complete (`15m26s`):** `7,485` main (`768`-d BioCLIP 2), `8,181` train augmentations (IR/blur/lowres), `13,740` test degraded copies (severity 1–3).
- **Stage A gates & hand-off modules added (`24/24` pytest passed, `ruff` clean):**
  - `ooty_data/build/silver.py` + `tests/test_silver.py`: `assign_esc50_fold_splits()` unit-tested.
  - `ooty_ml/t2_embed.py`: post-T2 cosine > 0.98 dedup (within-split keep 1, across-split quarantine both), `unknown_kind` (`near`/`far`) tagging, and NaN/dim integrity gates.
  - `ooty_ml/t4_t5_heads.py`: nearest-centroid baseline gate (`top1 >= ncm_top1`).
  - `ooty_ml/t8_t10_openset.py`: `near` vs `far` AUROC/FPR@95 breakdown on `val_unknown`.
  - `ooty_ml/t13_t14_discovery.py`: t-SNE 2-D, KMeans cluster IDs, NMI/ARI/AMI, `bucket`, and label-stripped test rows in `emb_explorer_*.parquet`.
  - Added `t11_fusion.py`, `t12_taxonomy.py`, `t17_export.py`, `predict.py`, `evaluate.py`, `intake.py`, `tests/test_ml.py`.
- Rules re-read (`RULES.md`): 0 issues fixed.
- **Emb-explorer test-label leak fix:** updated `_export_emb_explorer()` in `ooty_ml/t13_t14_discovery.py` so `split == "test"` rows have `img_type`, `identifier`, `source_dataset`, `publisher`, `basisOfRecord`, `bucket`, and all taxonomy columns set to `""`, and `uuid`/`source_id` replaced with an opaque 16-char SHA-256 hash of `item_id`. Added `test_emb_explorer_strips_all_test_labels` in `tests/test_ml.py` (`25/25` pytest passed, `ruff` clean).
- Confirmed `predict.py` never reads labels from file paths or folder names (only file bytes).

## 2026-12-20 — Stage A/B complete, full iNat taxonomy vocab, and hand-off verified
- Rules re-read (`RULES.md`): 0 issues fixed. `25/25` pytest passed, `ruff check` clean.
- **Stage A fixes & gates:**
  - `T2` embeddings (`7,485` images + `8,181` train aug + `13,740` test degraded; `36,312` Perch windows + `6,050` AnimalCLAP/BioLingual clips + `1,820` SNR-degraded test audio), post-T2 cosine > 0.98 dedup (`98` images + `6` audio clips dropped), and `near`/`far` tagging.
  - Encoder A/B (`t2_encoder_ab.json`): `perch2` won (`val_known_macro_f1=0.8868`, `clean_val_known_macro_f1=0.7996`, `val_unknown_auroc=0.8374`).
  - Removed MegaDetector `reclassified_noise` filtering from `val`/`test` (`evaluate.py`, `t3_clean.py`, `t4_t5_heads.py`, `t6_t7_noise_calib.py`, `t8_t10_openset.py`); used only to clean `train`.
  - Built `bronze/names/taxonomy_vocab.parquet` (`79,072` rows: `1,643` families, `77,411` genera across `Amphibia`, `Insecta`, `Mammalia`, `Reptilia`) from `inaturalist-open-data` `taxa.csv.gz` (`0` split leakage). Re-ran `T12` with BioCLIP 2 native prompts + hierarchical family→genus + train prototypes (`perch_train_proto` audio `family_top1=0.5223`, `family_top3=0.5911`; `bioclip2_native_zs` image `family_top1=0.1625`, `family_top3=0.2504`, `genus_top1=0.1227`; `val_unknown` vocab coverage: `1.0` audio, `0.7778` image).
  - Reproducibility verified via `python -m ooty_ml run-stage-a` (`0.8816` audio, `0.8529` image — exact match).
- **Final Validation Metrics:**
  - Audio Known (T4/T8): `macro_f1=0.8816`, `top1=0.8956` (> NCM `0.8822`), `cmap=0.8604`, `ECE=0.2439 -> 0.0236`, `conformal_cov=0.9022` (mean set `1.018`).
  - Audio Open-Set (T9 + Stage B): `energy` AUROC `0.8941` (`near=0.8847`, `far=0.9085`); Stage B `audio_relative_mahalanobis` **KEPT** (`AUROC=0.8962`). `audio_pooling_mean` (`0.8751`), `audio_pooling_attention` (`0.8815`) **REVERTED**.
  - Audio Noise Gate (T6, ESC-50 fold 4): `tau=0.70`, `P=0.9277`, `R=0.9704`, `F1=0.9486`, `insect_chorus_bio_rate=0.9963`.
  - Image Known (T5): `macro_f1=0.8529`, `top1=0.8525` (> NCM `0.8448`), `photo_acc=0.8354`, `trap_acc=0.8917`, `ECE=0.2116 -> 0.0198`, `conformal_cov=0.9016` (mean set `1.235`). Stage B `image_logitnorm_head` (`0.8491`) **REVERTED**.
  - Image Open-Set (T9): `msp` AUROC `0.8730`. Image Noise Gate (T6): `tau=0.91`, `P=0.9012`, `R=0.6348`, `F1=0.7449`, `known_animal_recall=0.9913`.
  - Fusion (T11): `tmc_qmf` `0.95` acc / `0.3139` NLL vs `audio_only` (`0.85`/`0.6487`) and `image_only` (`0.80`/`0.6045`) on 20 simulated pairs; `20` SmartWilds real pairs (`mean_conflict=0.529`, `mean_uncertainty=0.0234`).
  - Discovery (T13/T14): Image `gcd_kmeans` (`acc_all=0.6008`, `acc_new=0.4262`, `nmi=0.6879`, `ari=0.3070`); Audio `hdbscan` (`acc_all=0.8006`, `acc_new=0.9271`, `nmi=0.8623`, `ari=0.7945`); T14 `Salea horsfieldii` `27/33` held-out detected. `emb_explorer_{images,audio}.parquet` exported with `0` test-label leaks.
- **Known weaknesses:** (1) `sus_scrofa` audio val recall is `0.3333` (`6` val clips); (2) `species_traits.csv` `traits_probe_val_acc` is `null` (no matching trait column overlap for known audio species); (3) `smartwilds` background download (`task-22`) is still completing the remaining full archive, though `100` audio + `2,614` camera files (`19` shared `hour_key`s) were already on disk for T11.
- **Hand-off commands (for user to run T15 test evaluation):**
  - Test manifests: `/mnt/data/neo/hachathon/ooty-cache/gold/labels/audio_labels_clean.parquet`, `/mnt/data/neo/hachathon/ooty-cache/gold/labels/image_labels_clean.parquet` (frozen `split_hash=b99bce195a40e972993cc1414d0a90fe03654b75af711c1ff26fce7968331a54`).
  - Evaluate test (never run by agent): `.venv/bin/python -m ooty_ml evaluate --split test --out reports/test/`
  - Predict on folder: `.venv/bin/python -m ooty_ml predict --input <folder> --out preds.parquet`
  - Organiser intake: `.venv/bin/python -m ooty_ml intake --input <organiser-folder>`
  - Re-run pipeline (T2-dedup to T17): `.venv/bin/python -m ooty_ml run-stage-a`

## 2026-12-20 — Fix the predict decision path; end-to-end evaluation
- **Bug found by independent review:** `predict` on 58 renamed val files labelled 0/15 known audio and 0/15 known images as `known`, although `closest_known` was right 13/15 and 12/15. On all test files (pre-fix run) it was 0/454 audio and 0/906 images.
  - Audio compared a top-10 cosine-kNN score (≤ 1) with the energy threshold `9.17`, so every clip was "novel".
  - Images went through fusion thresholds fitted on 20 simulated pairs (`low_margin` at p = 0.9999); image `tau_noise` was hard-coded to `0.5` instead of the tuned `0.91`.
  - `evaluate` scored audio unknowns with a third score again, so offline metrics never measured what ships.
  - The Stage B "kept" relative Mahalanobis score was never wired in.
- **Fixes:**
  - `ooty_ml/scoring.py`: one shared open-set score + threshold reader + single-modality bucket rule, used by T9, `evaluate` and `predict`. `thresholds_for` refuses a config whose thresholds were fitted for another score type.
  - T9 now picks `tau_known`/`tau_unknown` on val with a grid search (balanced accuracy, ambiguous = half credit). Result: one cut per modality (audio energy `7.546`, image MSP `0.923`), so single-file "ambiguous" now comes only from audio–image conflict in fusion.
  - `predict` loads every threshold from the model directory; single-modality files no longer use fusion thresholds.
  - Image noise gate (T6) now uses BioCLIP 2 embedding + quality (like the audio gate), trained with outlier-exposure frames as animals, tuned on val with known + val-unknown as animals (animal recall ≥ 0.95). Quality alone called frames from unseen camera sites "empty" (25 % of val-unknown photos). Val: precision `0.31 → 0.55`, F1 `0.42 → 0.61`, val-unknown photos sent to noise `25 % → 10 %`.
  - Stage B keep rule for relative Mahalanobis now needs > 0.5 pt (same margin as the drop tolerance); `+0.21` pt → **REVERTED**.
  - New `evaluate --split <val|test> --via-predict`: copies the split's files under random names, runs `predict`, scores that output (4-bucket confusion, known top-1/macro-F1, end-to-end correct, ECE, conformal coverage, unknown AUROC/FPR95 near/far, noise P/R, probe-not-noise, herp trap-test). This is the T15 command.
  - `tests/test_scoring.py` (5 tests). `30/30` pytest passed, `ruff` clean.
- **Gate (val, via predict vs offline):** audio top-1 `0.8867` vs `0.8956`, AUROC `0.8939` vs `0.8941`; image top-1 `0.8508` vs `0.8525`, AUROC `0.8716` vs `0.8730`. All within 1 pt.
- **Val, end to end (`reports/val/via_predict.json`):**
  - Audio: 4-bucket macro-F1 `0.8747`; known labelled known `85.1 %`, correct and known `79.3 %`; unknowns flagged `81.4 %`; noise P/R `0.927/0.970`.
  - Image: 4-bucket macro-F1 `0.6285 → 0.7217`; known labelled known `70.7 %`; unknowns flagged `87.1 %`; noise P/R `0.549/0.684`.
- **Test-set note:** the offline `evaluate --split test` and one pre-fix `predict` run on test were executed once during review, before this fix. Every change above was chosen and tuned on validation only; no test number was used for any decision.

## 2026-12-20 — T15 final test (once, via predict, after the fix)
- `python -m ooty_ml evaluate --split test --via-predict` on 3,498 renamed test files → `reports/test/via_predict.json`. `reports/test/offline_pre_fix.json` is the offline run made during review before the fix.
- Audio: species top-1 `0.886`, macro-F1 `0.862`; known labelled known `87.2 %`, correct and known `80.8 %`; unknown AUROC `0.910` (near `0.874`, far `0.979`), unknowns flagged `77.6 %`; noise P/R `0.930/0.954`; ECE `0.049`; conformal coverage `0.899`; 4-bucket macro-F1 `0.867`.
- Image: species top-1 `0.861`, macro-F1 `0.862`; known labelled known `68.3 %`; unknown AUROC `0.761` (near `0.756`, far `0.793`), unknowns flagged `72.2 %`; noise P/R `0.592/0.737`; herp trap-test bucket accuracy `0.891`; ECE `0.036`; conformal coverage `0.904`; 4-bucket macro-F1 `0.719`.
- Weak spots: image open-set on test (AUROC 0.87 val → 0.76 test; most test unknowns are near unknowns), unknown-photo family placement `0.04`.
