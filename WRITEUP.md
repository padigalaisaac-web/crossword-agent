# dubdub Crossword Engine — One-Page Writeup

## Key Choices
- **Deterministic core vs. Gemini agents**: Fetching (`news_fetcher.py`), Pydantic validation (`schema.py`), and 9×9 grid packing/numbering (`grid_builder.py`) are deterministic Python. Gemini (`google-genai`, `gemini-3.5-flash-lite` at ~0.5–1.1s latency) handles only candidate generation (`creator.py`), sequential solving (`player.py`), and policy reflection (`reflector.py`).
- **Grounded, complete news input**: Guardian and BBC section RSS feeds plus HTML body extraction supply real full articles filtered strictly to `published_date == news_date`. Complete extracted bodies go to specialty personas (no 1,200-char cap); unavailable full text is separated under `SUMMARY ONLY` instead of mislabeled. Non-specialty topics expose headlines only. Python copies authoritative URLs/dates from the cached article and enforces exact whole-word answer grounding plus `check_puzzle.py`'s stripped clue-leak rule.
- **Editorial guardrails**: `creator.py` rejects `__` blanks, meta-clue words (`headline`, `article`, `paragraph`), and answers absent from the cited article (catching issues like `GOODS` for `GOODREADS`, `SNOOKER`, and `BAMBOO`). `grid_builder.py` avoids duplicate source URLs and shared-root pairs (`SNAP`/`SNAPCHAT`).
- **Inspectable policy learning**: The creator updates versioned JSON (`state/policy_v0.json` → `policy_v5.json`) without editing prompts or code. Each attempt passed to `reflector.py` includes `persona_had_full_article` to prevent false visibility attributions.

## What Was Rejected
- **LLM-generated grids** (frequent adjacency/numbering bugs) and **single-pass solving** (hides how crossing letters assist sequential guesses and breaks early give-up enforcement).
- **Guardian API (`api-key=test`, HTTP 401)**, **GDELT** (TLS timeouts), and **Google News RSS as primary** (snippets repeat headlines; redirect URLs).
- **`gemini-2.5-*`** (`404` retired for new users) and **`gemini-3.5–3.8-flash`** (`503` overload spikes).

## What the Creator Learned (Latest 5-Round Run)
| Round | Date | Policy | Topics (S/E/C/O) | Solved (S / E / C) | On Target | Change |
|---|---|---|---|---|---|---|
| 1 | 2026-12-22 | `v0` | 2/4/0/2 | 5\* / 6 / 5 | 3/3 | Targets → `2/2/3/1`, crossings → 8 |
| 2 | 2026-12-23 | `v1` | 2/2/3/1 | 5 / 6 / 4 | 2/3 | CA → `easy`, headline ratio → 0.625 |
| 3 | 2026-12-24 | `v2` | 2/2/3/1 | 7 / 6 / 6 | 2/3 | Sports → `hard`, headline ratio → 0.5 |
| 4 | 2026-12-26 | `v3` | 2/2/3/1 | 7 / 7 / 5 | 1/3 | CA → `medium`, headline ratio → 0.4 |
| 5 | 2026-12-28 | `v4` | 2/1/3/2 | 3\* / 3\* / 5 | 1/3 | Sports → `medium`, headline ratio → 0.5 |

`\*` = `gave_up: true`. Earlier (without guardrails), the reflector pushed `headline_answer_ratio` to `1.0` (Goodhart's Law: shallow `__` fill-in-the-blanks). Adding guardrails and `persona_had_full_article` stopped that collapse; the reflector oscillated between tightening oversolves (`7/7/5`) and easing miss streaks (`3*/3*/5`), settling at `v5` (`2/2/3/1`, `medium`, headline ratio `0.5`).

## Was the Improvement Real?
**Not yet proven for the latest `policy_final.json`.** During the 5 training rounds, on-target count moved **down** from **3/3 (Round 1) to 1/3 (Round 5)** across different days' news. A valid claim requires comparing `policy_v0` vs. frozen `policy_final.json` on the **same 3 unseen dates** (`2026-12-27`, `2027-01-01`, `2027-01-02`) after Gemini's 500 RPD quota resets and Jan 2 news publishes. I will record the actual paired results there — even if `v5` does not beat `v0`.

## Where the Player Differs From a Real Person
- Knows obscure headlines instantly yet occasionally misses slot lengths (e.g., guessing 9 letters for a 5-letter slot).
- Hard-stops at 3/4/6 consecutive misses without rethinking or revisiting skipped clues.
- Locks in correct guesses immediately (no tentative penciling that can corrupt crossings).
- Picks greedily by confidence at `temperature=0.0`, lacking human fatigue, scanning habits, and regional bias.
