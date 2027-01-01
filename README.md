# dubdub Self-Improving Crossword Engine

AI Engineer (Intern - Content Engine) assignment: a self-improving daily news crossword creator paired with a strictly frozen 3-persona player agent, built with **Google Gemini** (`google-genai` SDK) and deterministic Python grid/news/validation modules.

## Architecture

Deterministic infrastructure is strictly separated from Gemini LLM calls:

```text
src/
  config.py        # Paths, constants, persona rules, env config (no hardcoded secrets)
  news_fetcher.py  # Guardian + BBC RSS + complete HTML body extraction (untruncated for specialty; summary-only clearly separated; headlines only for rest)
  schema.py        # Pydantic schemas + policy normalization/bounds
  grid_builder.py  # Deterministic 9x9 connected 8-word packer (unique URLs, no shared roots, standard numbering)
  llm.py           # Thin google-genai SDK wrapper (JSON mode, 429 retryDelay handling, retries)
  creator.py       # Gemini candidate generator + whole-word grounding, editorial & clue-leak guardrails -> grid_builder.py
  player.py        # FROZEN 3-persona player (stateless, temperature=0.0, no answers/topics, stops at 3/4/6 misses)
  reflector.py     # Reads play telemetry + persona_had_full_article -> emits versioned state/policy_vN.json
  runner.py        # Single-command CLI: train (5 rounds), final (3 unseen days), all, ablation
state/
  policy_v0.json .. policy_v5.json, policy_final.json
outputs/
  improvement_log.json
  rounds/round-1..5.json
WRITEUP.md         # Concise 1-page summary
check_puzzle.py    # Official dubdub format validator
sample_puzzle.json # Official starter example
```

> Local news caches (`data/news_cache/`) and the assignment brief PDF (`docs/dubdub-assignment.pdf`) are gitignored so copyrighted article text and recruiter documents are not redistributed. Running `src.runner` fetches and caches news automatically.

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

Run the **final evaluation & paired ablation** on 3 strictly unseen dates (`2026-12-27`, `2027-01-01`, `2027-01-02` — never used in training or earlier tuning):

```powershell
.venv\Scripts\python.exe -m src.runner final --dates 2026-12-27 2027-01-01 2027-01-02 --policy state/policy_final.json
.venv\Scripts\python.exe -m src.runner ablation --dates 2026-12-27 2027-01-01 2027-01-02 --baseline state/policy_v0.json --final state/policy_final.json
.venv\Scripts\python.exe check_puzzle.py outputs/final-1.json outputs/final-2.json outputs/final-3.json
```

## Current Status & Latest Training Run

All 5 saved training puzzles (`outputs/rounds/round-1..5.json`) pass `python check_puzzle.py`.

| Round | Date | Policy Used | Topics (S/E/C/O) | Solved (S / E / C) | On Target |
|---|---|---|---|---|---|
| 1 | 2026-12-22 | `v0` | 2/4/0/2 | 5\* / 6 / 5 | 3/3 |
| 2 | 2026-12-23 | `v1` | 2/2/3/1 | 5 / 6 / 4 | 2/3 |
| 3 | 2026-12-24 | `v2` | 2/2/3/1 | 7 / 6 / 6 | 2/3 |
| 4 | 2026-12-26 | `v3` | 2/2/3/1 | 7 / 7 / 5 | 1/3 |
| 5 | 2026-12-28 | `v4` | 2/1/3/2 | 3\* / 3\* / 5 | 1/3 |

`\*` = `gave_up: true`. Current frozen policy: [state/policy_final.json](state/policy_final.json) (`topic_targets={2,2,3,1}`, uniform `medium`, `headline_answer_ratio=0.5`, `min_crossings_target=8`).

**Pending before submission (Sun, 3 Jan 2027):**
- Regenerate `outputs/final-1.json`, `outputs/final-2.json`, `outputs/final-3.json` on `2026-12-27`, `2027-01-01`, and `2027-01-02` (once Gemini Free Tier's 500 RPD quota resets and Jan 2 news is available).
- Run `ablation` comparing `policy_v0.json` vs `policy_final.json` on those same 3 unseen dates and record the actual numbers in `WRITEUP.md` and this README.
- Stale Run 1 outputs (`final-1..3.json` from Dec 29–31 and Run 1's `ablation_v0_on_final_dates.json`) were removed from the repo to keep all committed files aligned with the latest run.
