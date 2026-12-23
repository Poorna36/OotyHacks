# D2 — ESC-50 (environmental sounds)

| Owner | Step | Size | Licence | Key needed |
|---|---|---|---|---|
| B | E3 | 0.6 GB | CC BY-NC 3.0 (non-commercial; credit K. J. Piczak) | None |

## Why we use it
2,000 labelled 5-second clips (44.1 kHz, 50 classes × 40, 5 folds). It provides the **noise bank** for the noise gate and noise-subspace removal, and **biological probes** (frog, insects, crickets, domestic mammals; birds as non-target) for open-set and noise-gate testing.

## What we take
Everything: `git` archive of the repository (`audio/*.wav`, `meta/esc50.csv` with `filename, fold, target, category, esc10, src_file, take`).

## Regrouping (map by `category` name, never by number alone)
| Group | Role | Categories |
|---|---|---|
| Animals | `probe` | dog, rooster, pig, cow, frog, cat, hen, insects, sheep, crow (targets 0–9) |
| Biological soundscape | `probe` | crickets (13) — an insect chorus, biological, so **never noise** (it is broadband like rain, so the noise gate must learn it); chirping_birds (14) — non-target biological |
| Abiotic / weather | `noise` · sub-group `abiotic` | rain, sea_waves, crackling_fire, water_drops, wind, pouring_water, thunderstorm |
| Human non-speech | `noise` · `human` | crying_baby, sneezing, clapping, breathing, coughing, footsteps, laughing, brushing_teeth, snoring, drinking_sipping |
| Exterior / machines | `noise` · `anthrophony` | helicopter, chainsaw, siren, car_horn, engine, train, church_bells, airplane, fireworks, hand_saw |
| Interior / domestic | `noise` · `domestic` | door_wood_knock, mouse_click, keyboard_typing, door_wood_creaks, can_opening, washing_machine, vacuum_cleaner, clock_alarm, clock_tick, glass_breaking, toilet_flush |

Written to `data/bronze/esc50/regroup.csv` (`category, target, group, role, subgroup`).

## Method
```bash
curl -L -o data/state/esc50.zip https://github.com/karolpiczak/ESC-50/archive/refs/heads/master.zip
unzip -q data/state/esc50.zip -d data/bronze/esc50/repo
```
The module also compares the downloaded `meta/esc50.csv` with the regroup table and fails if a category is unknown.

## Manifest fields
`item_id` = file stem · `species_raw` = `category` · `role` per table · `split` = `none` (folds kept in `extra.fold`; fold 5 = test for the noise gate) · `group_id` = `src_file` (clips cut from the same source recording stay together) · `licence` = `CC-BY-NC-3.0` · `attribution` = "ESC-50, K. J. Piczak (2015); Freesound uploaders".

## Checks
2,000 files decode at 44.1 kHz · 50 categories, 40 each · every category has a group · crickets and chirping_birds are `probe`.

## Fallback
Hugging Face mirror of ESC-50 (verify the copy has the same 2,000 files and metadata).
