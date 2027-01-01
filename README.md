# dubdub Self-Improving Crossword Engine

AI Engineer (Intern - Content Engine) assignment: a self-improving daily news crossword creator paired with a strictly frozen 3-persona player agent, built with **Google Gemini** (`google-genai` SDK) and deterministic Python grid/news/validation modules.

## Architecture

Deterministic infrastructure is strictly separated from Gemini LLM calls:

```text
src/
  config.py        # Paths, constants, persona rules, env config (no hardcoded secrets)
  news_fetcher.py  # Guardian + BBC RSS feeds with HTML full-text extraction (+ Google News fallback) & disk cache
  schema.py        # Pydantic schemas + policy normalization/bounds
  grid_builder.py  # Deterministic 9x9 connected 8-word packer (unique URLs, no shared roots, standard numbering)
  llm.py           # Thin google-genai SDK wrapper (JSON mode, 429 retryDelay handling, retries)
  creator.py       # Gemini candidate word/clue generator + editorial & clue-leak guardrails -> grid_builder.py
  player.py        # FROZEN 3-persona crossword player (stateless, temperature=0.0, no answers/topics)
  reflector.py     # Reads play telemetry + persona_had_full_article -> emits versioned state/policy_vN.json
  runner.py        # Single-command CLI: train (5 rounds), final (3 unseen days), all, ablation
state/
  policy_v0.json   # Naive baseline policy (2/2/2/2 topics, medium difficulty)
  policy_v1..5.json
  policy_final.json
outputs/
  improvement_log.json
  ablation_v0_on_final_dates.json
  rounds/round-1..5.json
  final-1.json
  final-2.json
  final-3.json
WRITEUP.md         # 1-page analysis (choices, rejected ideas, learning, ablation, player limits)
check_puzzle.py    # Official dubdub format validator
sample_puzzle.json # Official starter example
```

## Setup

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
copy .env.example .env
# Set GEMINI_API_KEY in .env (never commit .env!)
```

## Usage

Run deterministic unit tests (no API calls):

```powershell
.venv\Scripts\python.exe tests\test_deterministic.py
```

Run the 5-round self-improvement loop **in one single command**:

```powershell
.venv\Scripts\python.exe -m src.runner train --dates 2026-12-22 2026-12-23 2026-12-24 2026-12-26 2026-12-28
```

Run the frozen final creator on **3 unseen days** (including `2027-01-02`, the day before Sun 3 Jan 2027 submission):

```powershell
.venv\Scripts\python.exe -m src.runner final --dates 2026-12-31 2027-01-01 2027-01-02 --policy state/policy_final.json
.venv\Scripts\python.exe check_puzzle.py outputs/final-1.json outputs/final-2.json outputs/final-3.json
```

Or run both training + final end-to-end in a single command:

```powershell
.venv\Scripts\python.exe -m src.runner all --train-dates 2026-12-22 2026-12-23 2026-12-24 2026-12-26 2026-12-28 --final-dates 2026-12-31 2027-01-01 2027-01-02
```

## Validation & Current Results

All 5 upgraded training puzzles (`outputs/rounds/round-1..5.json`) and all 3 preserved final puzzles (`outputs/final-1..3.json`) pass `python check_puzzle.py`.

### Upgraded 5-Round Training Run (`outputs/improvement_log.json` → `state/policy_final.json`)

Includes deterministic editorial guardrails (no `__` blanks, no meta-clue words, unique article URLs, shared-root blocking) and `persona_had_full_article` tagging in `reflector.py`.

| Round | Date | Policy Used | Topics (S/E/C/O) | Solved (S / E / C) | On Target |
|---|---|---|---|---|---|
| 1 | 2026-12-22 | `v0` | 2/4/0/2 | 5\* / 6 / 5 | 3/3 |
| 2 | 2026-12-23 | `v1` | 2/2/3/1 | 5 / 6 / 4 | 2/3 |
| 3 | 2026-12-24 | `v2` | 2/2/3/1 | 7 / 6 / 6 | 2/3 |
| 4 | 2026-12-26 | `v3` | 2/2/3/1 | 7 / 7 / 5 | 1/3 |
| 5 | 2026-12-28 | `v4` | 2/1/3/2 | 3\* / 3\* / 5 | 1/3 |

Final frozen policy ([state/policy_final.json](state/policy_final.json)): `topic_targets={2,2,3,1}`, uniform `medium` difficulty, `headline_answer_ratio=0.5`, `min_crossings_target=8`.

### Preserved Unseen Final Run & Baseline Ablation (Run 1)

*Note: `outputs/final-1..3.json` currently on disk are from Run 1 (re-running `final` on `2026-12-31 / 2027-01-01 / 2027-01-02` with the upgraded `policy_final.json` is ready for Sat 2 Jan once Gemini Free Tier's 500 RPD quota resets).*

| Date | Baseline `v0` (S / E / C) | Run 1 `v5` (S / E / C) | Final File | Checker |
|---|---|---|---|---|
| 2026-12-29 | 7 / 7 / 7 (0/3 on target) | 7 / 6 / 6 (2/3 on target) | `outputs/final-1.json` | PASS |
| 2026-12-30 | 7 / 7 / 7 (0/3 on target) | 6 / 6 / 6 (3/3 on target) | `outputs/final-2.json` | PASS |
| 2026-12-31 | 4\* / 4\* / 6 (1/3 on target) | 6 / 6 / 7 (2/3 on target) | `outputs/final-3.json` | PASS |

`\*` = `gave_up: true`. See [WRITEUP.md](WRITEUP.md) for full details.
