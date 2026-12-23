# frontendDocs — Shola Discovery Studio

Everything the two frontend people (and their AI agents) need to build the Mission 02 dashboard.
Approved plan: 19 Dec 2026. Companion docs for data and models: `../Beyond the Canopy — Data Extraction Plan (for review).pdf` and Blueprint v4 (in Downloads). PDFs are shared outside git.

## Read in this order
| # | File | Who reads it | What it is |
|---|---|---|---|
| 01 | `01-frontend-plan.md` | Everyone | The approved plan: scope, stack, ownership, timeline |
| 02 | `02-team-workflow-ai.md` | FE-1, FE-2 | How to run AI agents in parallel: worktrees, spec cards, reviews, checkpoints |
| 03 | `03-design-system.md` | FE-1 (owner), all agents | Validated colours, type, components, copy rules |
| 04 | `04-data-contract.md` | FE-2 (owner), A/B/C, all agents | Types, endpoints, media rules, SSE events |
| 05 | `05-fusion-and-buckets.md` | FE-2, C, A | The exact bucket rules and fusion maths (Python and the browser must match) |
| 06 | `06-story-script.md` + `story-script.example.json` | FE-1, whole team | The 3-minute demo narrative |
| 07 | `07-qa-checklist.md` | FE-2 (owner), all | Definition of done, checkpoints, pre-freeze checks |
| — | `agent-rules.md` | Every AI agent | Copy to `web/CLAUDE.md` and `web/AGENTS.md` at scaffold time |
| — | `specs/*.md` | One agent per card | One spec card per screen/feature; hand a card to an agent as its task |

## Spec cards
| Card | Owner | Tier | Wave |
|---|---|---|---|
| `specs/scaffold.md` | FE-1 | P0 | 0 |
| `specs/gallery.md` | FE-1 | P0 | 0 |
| `specs/fixtures.md` | FE-2 | P0 | 0 |
| `specs/api-serving.md` | FE-2 | P0 | 0–1 |
| `specs/shell.md` | FE-1 | P0 | 1 |
| `specs/overview.md` | FE-1 | P0 | 1 |
| `specs/feed.md` | FE-2 | P0 | 1 |
| `specs/evidence-board.md` | FE-1 | P0 | 1 |
| `specs/discover.md` | FE-2 | P0 | 1 |
| `specs/inbox.md` | FE-1 | P0 | 2 |
| `specs/story-mode.md` | FE-1 | P0 | 2 |
| `specs/i18n-tamil.md` | FE-1 | P0 | 2 |
| `specs/analyze.md` | FE-2 | P1 | 2 |
| `specs/trust.md` | FE-2 | P1 | 2 |
| `specs/soundscape.md` | FE-2 | P1 | 2 |
| `specs/data-health.md` | FE-1 | P1 | 2 |
| `specs/ecology.md` | FE-2 | P1 | 2 |
| `specs/presentation-mode.md` | FE-1 | P1 | 3 |
| `specs/snapshot.md` | FE-2 | P1 | 3 |
| `specs/what-if-fusion.md` | FE-1 | P2 | 3 |
| `specs/compare.md` | FE-1 | P2 | 3 |
| `specs/feedback-loop.md` | FE-2 | P2 | 3 |
| `specs/lasso-cluster.md` | FE-2 | P2 | 3 |
| `specs/field-report.md` | FE-2 | P2 | 3 |

Every card follows `specs/_template.md`. Cut order if behind: P2 cards in reverse order → `ecology` → `data-health` + `trust` (numbers move to slides). P0 is never cut.

## Rules that override everything
1. The bucket is the headline, never a forced species (see `03-design-system.md` § Copy rules).
2. Mock data is always labelled "MOCK DATA" on screen. Never screenshot mocks for slides.
3. No CDN, no runtime internet: the venue Wi-Fi is not trusted.
4. The contract (`04`) and the shared components (`03`) change only through their owners.
