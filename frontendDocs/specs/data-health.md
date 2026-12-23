# Spec card: Data health

| Owner | Tier | Wave | Time box | Route | Folder |
|---|---|---|---|---|---|
| FE-1 | P1 | 2 | 60 min | `/data` | `web/src/features/data-health/` |

**Goal** — make requirement 4A visible: what was messy and what we did about it.

**Data** — `GET /api/data-health` (built from the extraction acceptance checks in `../../dataExtraction/06-acceptance-checks.md`).

**Layout** — per-source cards (AnimalCLAP audio, InsectSet459, BirdCLEF (auxiliary + soundscapes), ESC-50, GBIF, WCS, SWG + Small Animals, iNaturalist, IUCN, DEM, SmartWilds, organiser data): files/rows, missing %, duplicates removed, name flags, label issues, quarantined rows, licence, status (status palette + icon). Name-flag table (source name → matched name, match type, note — includes the tahr, gaur and muntjac traps). Adaption Adaptive Data before → after quality. Organiser intake stages with timings.

**Acceptance criteria**
1. Status colours only from the status palette, always with icon + label.
2. Every number links to its definition (tooltip).
3. Organiser intake panel updates while the intake runs (poll every 5 s).
