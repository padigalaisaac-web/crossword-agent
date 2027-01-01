# dubdub Crossword Engine — One-Page Writeup

## 1. Key Choices

- **Deterministic infrastructure vs. LLM agents**: News fetching (`src/news_fetcher.py`), Pydantic validation (`src/schema.py`), and 9x9 crossword layout/numbering (`src/grid_builder.py`) are 100% deterministic Python. Gemini (`google-genai` SDK) handles only candidate word/clue generation (`creator.py`), sequential solving (`player.py`), and policy reflection (`reflector.py`).
- **Source grounding without URL hallucinations**: Guardian and BBC section RSS feeds plus concurrent HTML body extraction provide real, non-paywalled full articles with strict `published_date == news_date` filtering (Google News RSS serves only as fallback). The creator cites internal IDs (`A01`, ...), and Python copies the authoritative title/URL/date from the cached bundle. Every clue is pre-filtered using the exact rule in `check_puzzle.py` (stripped answer letters cannot appear inside stripped clue text).
- **Editorial guardrails (added after inspecting initial outputs)**:
  - Reject fill-in-the-blank clues (`__`) and meta-references (`headline`, `article`, `paragraph`, `news report`, `blank`).
  - Enforce **unique source URLs per puzzle** and block shared-root pairs (e.g., `SNAP` + `SNAPCHAT`) in `grid_builder.py`.
  - Prompt rules forbid truncating words/brands to fit 9 letters (e.g., `GOODREADS` → `GOODS`) and discourage bare first names or byline surnames.
- **Explicit, inspectable self-improvement**: The creator learns solely by updating versioned JSON files (`state/policy_v0.json` → `policy_v5.json`) controlling `topic_targets`, `difficulty_by_topic`, `headline_answer_ratio`, `word_length_range`, `max_proper_nouns`, `clue_max_words`, `clue_rules`, and `grid_preferences`. No prompts or code are edited between rounds. Each attempt passed to `reflector.py` includes `persona_had_full_article` so it does not misattribute misses on full-article topics to headline-only visibility.
- **Models**: `gemini-3.5-flash-lite` runs all three roles (player strictly frozen at `temperature=0.0` with zero model fallback). Live probing showed `gemini-2.5-*` retired (`404`) and `gemini-3.5/3.6/3.7/3.8-flash` throwing `503` overload spikes; `gemini-3.5-flash-lite` responded in ~0.5–1.1s (with `gemini-3.1-flash-lite` as a `503` fallback for creator/reflector only).

## 2. What Was Rejected

- **LLM-generated grids**: Rejected because LLMs routinely break crossword adjacency, mis-index coordinates, or drop connectivity.
- **Single-pass `player` answering all 8 clues at once**: Rejected because real solvers reveal crossing letters as they go. Playing one clue at a time with confirmed letters filled into the masked grid lets crossings genuinely assist later guesses and enforces early termination (`check_puzzle.py` forbids attempts after hitting the 3/4/6 miss limit).
- **Guardian Open Platform API (`api-key=test`) & GDELT**: Rejected after live checks showed Guardian `api-key=test` returning `401` and GDELT timing out during TLS handshakes.
- **Google News RSS as primary source**: Rejected because snippets largely repeat headlines (removing the full-article vs. headline asymmetry) and URLs are opaque redirects.

## 3. What the Creator Learned (5 Rounds, One Command)

On the **initial run** (before editorial guardrails and `persona_had_full_article`), the reflector suffered mild Goodhart's Law: it misattributed a `sports_fan` miss streak to "headline visibility" and pushed `headline_answer_ratio` to `1.0`, yielding shallow fill-in-the-blank clues (`"Books, shows, __, music"` for `FILMS`) and overlapping `SNAP`/`SNAPCHAT` despite strong scores.

After adding editorial guardrails and explicit `persona_had_full_article` visibility tags, the **current 5-round run** (`outputs/improvement_log.json`) avoided runaway `headline_answer_ratio` and produced 8 distinct, enjoyable stories per puzzle (e.g., `MARMOUSH`, `SPINNING`, `WASSAIL`, `LITIGANTS`, `LESTAT`, `TUPAC`, `LEO` on 2026-12-28):

| Round | Date | Policy | Topics (S/E/C/O) | Crossings | Solved (S / E / C) | On Target | Reflector Update |
|---|---|---|---|---|---|---|---|
| 1 | 2026-12-22 | `v0` | 2/4/0/2 | 8 | 5\* / 6 / 5 | 3/3 | Targets `2/2/3/1`, crossings target → 8 |
| 2 | 2026-12-23 | `v1` | 2/2/3/1 | 8 | 5 / 6 / 4 | 2/3 | `current_affairs` → `easy`, headline ratio → 0.625 |
| 3 | 2026-12-24 | `v2` | 2/2/3/1 | 8 | 7 / 6 / 6 | 2/3 | `sports` → `hard`, headline ratio → 0.5 |
| 4 | 2026-12-26 | `v3` | 2/2/3/1 | 8 | 7 / 7 / 5 | 1/3 | `current_affairs` → `medium`, headline ratio → 0.4 |
| 5 | 2026-12-28 | `v4` | 2/1/3/2 | 7 | 3\* / 3\* / 5 | 1/3 | `sports` → `medium`, headline ratio → 0.5 |

`\*` indicates `gave_up: true`. Notice how the reflector now actively balances **both directions**: tightening difficulty/headline ratio when personas hit 7/8, then easing back when `sports_fan` and `entertainment_fan` hit miss streaks on hard sports/low-crossing boards.

## 4. Was the Improvement Real?

On the completed Run 1 paired ablation (**exact same 3 unseen dates**, same news bundles, same seeds, same frozen player), comparing baseline `policy_v0` against Run 1's frozen `policy_v5` (`3/3/2/0`, `headline_answer_ratio=1.0`):

| Unseen Date | `policy_v0` (Baseline) | `v0` On Target | Run 1 `policy_v5` | `v5` On Target |
|---|---|---|---|---|
| 2026-12-29 (`final-1`) | 7 / 7 / 7 | 0/3 | 7 / 6 / 6 | 2/3 |
| 2026-12-30 (`final-2`) | 7 / 7 / 7 | 0/3 | 6 / 6 / 6 | 3/3 |
| 2026-12-31 (`final-3`) | 4\* / 4\* / 6 | 1/3 | 6 / 6 / 7 | 2/3 |
| **Summary** | **1/9 on target, 2 give-ups, MAE=1.39** | **11%** | **7/9 on target, 0 give-ups, MAE=0.72** | **78%** |

**Yes, difficulty calibration genuinely improved** (error from midpoint 5.5 dropped 48%, give-ups dropped 2→0, target hits jumped 1/9→7/9). Two honest caveats remain: (a) small unseen sample (`n=3` days) with varying Guardian/BBC full-text density across days, and (b) pure score optimization trades off editorial quality unless guarded by deterministic clue/diversity checks. *(Note: the upgraded Run 2 `policy_final.json` is ready and validated; re-running `final` on `2026-12-31`, `2027-01-01`, and `2027-01-02` was deferred to Sat 2 Jan after hitting Gemini Free Tier's 500 requests/day quota.)*

## 5. Where the Player Differs From a Real Person

- **Unnatural world knowledge & recall**: The LLM knows obscure names and headline phrasing instantly, yet occasionally forgets slot length constraints (e.g., guessing 9-letter `GOODREADS` for a 5-letter slot or 10-letter `NEWZEALAND` for 6 letters).
- **Rigid streak patience**: Stopping hard at 3/4/6 consecutive misses ignores human behaviors like stepping back, rereading clues after crossings appear, or revisiting skipped clues.
- **No tentative penciling**: Confirmed answers lock in immediately (check-as-you-go), whereas real players can pencil wrong letters that temporarily corrupt crossings.
- **Greedy confidence ordering**: It always picks the clue it feels most certain about next, whereas humans often scan top-to-bottom or fixate on a clue.
- **Low noise floor**: Running at `temperature=0.0` keeps policy comparisons fair, but real solvers vary with mood, fatigue, and regional news familiarity.
