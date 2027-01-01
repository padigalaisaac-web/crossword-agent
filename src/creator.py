"""Creator agent: generates news-grounded candidate words/clues using Gemini,
then delegates 9x9 grid assembly to deterministic grid_builder.py.
"""

from __future__ import annotations

import json
import re
from typing import Any

from src.config import GRID_SIZE, MIN_ANSWER_LEN, NUM_WORDS, VALID_TOPICS, get_model_name
from src.grid_builder import build_crossword
from src.llm import generate_json
from src.news_fetcher import format_news_for_creator
from src.schema import CandidateWord, Policy, Puzzle

CREATOR_SYSTEM_PROMPT = """You are an expert daily news crossword creator.
Your job is to propose a large pool of high-quality, enjoyable, factually accurate crossword candidate entries grounded strictly in the provided day's news articles.

Hard rules:
1. Every candidate answer must be ONE single uppercase English word (letters A-Z only, no spaces, hyphens, digits, or apostrophes), length between 3 and 9 letters.
2. Every candidate MUST cite an exact `source_id` from the news list (e.g. "A01"). The answer and clue MUST be grounded in that article.
3. The clue must NOT contain the answer word letters consecutively even ignoring spaces/punctuation (e.g., avoid answer "ART" in a clue containing "party" or "start").
4. Make clues crisp, clever, fun to solve, and faithful to the day's news — avoid dull textbook definitions detached from the story, and avoid ultra-obscure numbers or names nobody could infer.
   - NO fill-in-the-blank clues using blanks like "__" or "___".
   - NO meta-references to "headline", "article", "news report", "story", or "paragraph".
   - NEVER chop, shorten, or truncate a word/brand to fit 9 letters (e.g., never turn "GOODREADS" into "GOODS"); choose a different complete word from the article instead.
   - Avoid op-ed author byline surnames, bare generic first names (e.g., "NICK"), or overly vague filler words (e.g., "FILMS", "MUSIC", "CHAMP") when a specific, satisfying news word exists.
   - Propose at most 2 candidates from the same article so the final 8-word grid can use 8 distinct news stories.
5. Follow the creator policy strictly: topic targets, difficulty per topic, word length range, headline-answer ratio, proper noun limits, clue style, and clue rules.
6. Maximize letter diversity (common vowels A/E/I/O/U and consonants R/S/T/N/L/C/D/M/P) so the deterministic grid builder can intersect 8 words cleanly on a 9x9 board.
7. Never duplicate the same answer twice.

Return ONLY valid JSON matching the requested schema.
"""


def _clue_fails_editorial_check(clue: str) -> bool:
    """Reject fill-in-the-blank clues and meta-references to article formatting."""
    if re.search(r"_{2,}", clue):
        return True
    low = clue.lower()
    if re.search(r"\b(headline|article|subhead|paragraph|news report|blank)\b", low):
        return True
    return False


def _answer_leaks_in_clue(answer: str, clue: str) -> bool:
    """Match check_puzzle.py strictly: answer letters cannot appear in stripped clue."""
    stripped_clue = re.sub(r"[^a-z]", "", clue.lower())
    return answer.lower() in stripped_clue


def _answer_grounded_in_article(answer: str, art: dict[str, Any]) -> bool:
    """Require the answer to appear as a whole word in the cited article."""
    haystack = " ".join(
        [
            str(art.get("title", "")),
            str(art.get("summary", "")),
            str(art.get("body", "")),
        ]
    ).lower()
    return bool(re.search(rf"\b{re.escape(answer.lower())}\b", haystack))


def _validate_candidates(
    raw_items: list[dict[str, Any]],
    bundle: dict[str, Any],
    news_date: str,
) -> list[CandidateWord]:
    articles_by_id = {a["id"]: a for a in bundle["articles"]}
    seen: set[str] = set()
    valid: list[CandidateWord] = []

    for item in raw_items:
        try:
            src_id = str(item.get("source_id", "")).strip()
            art = articles_by_id.get(src_id)
            if not art:
                continue
            # Strictly enforce published_date == news_date from authoritative cached article.
            if art["published_date"] != news_date:
                continue
            ans = str(item.get("answer", "")).strip().upper()
            clue = re.sub(r"\s+", " ", str(item.get("clue", "")).strip())
            if not clue or len(clue) < 8:
                continue
            if not re.fullmatch(r"[A-Z]+", ans) or not (MIN_ANSWER_LEN <= len(ans) <= GRID_SIZE):
                continue
            if (
                ans in seen
                or _answer_leaks_in_clue(ans, clue)
                or _clue_fails_editorial_check(clue)
                or not _answer_grounded_in_article(ans, art)
            ):
                continue
            topic = str(item.get("topic", art["topic"])).strip()
            if topic not in VALID_TOPICS:
                topic = art["topic"]
            diff = str(item.get("difficulty", "medium")).strip()
            if diff not in ("easy", "medium", "hard"):
                diff = "medium"

            cand = CandidateWord(
                answer=ans,
                clue=clue,
                topic=topic,  # type: ignore[arg-type]
                source_id=src_id,
                source_title=art["title"],
                source_url=art["url"],
                published_date=art["published_date"],
                is_headline_answer=bool(item.get("is_headline_answer", False)),
                is_proper_noun=bool(item.get("is_proper_noun", False)),
                difficulty=diff,  # type: ignore[arg-type]
                rationale=str(item.get("rationale", ""))[:200],
            )
            seen.add(cand.answer)
            valid.append(cand)
        except Exception:
            continue
    return valid


def _generate_candidate_batch(
    bundle: dict[str, Any],
    policy: Policy,
    extra_instructions: str = "",
    count: int = 30,
    temperature: float = 0.55,
) -> list[CandidateWord]:
    news_text = format_news_for_creator(bundle)
    policy_json = json.dumps(policy.model_dump(), indent=2)

    topic_plan = {
        t: max(4, policy.topic_targets.get(t, 0) * 3) if policy.topic_targets.get(t, 0) > 0 else 2
        for t in VALID_TOPICS
    }

    prompt = f"""Generate {count} unique crossword candidate entries for news_date={bundle['news_date']}.

ACTIVE CREATOR POLICY (v{policy.version}):
{policy_json}

Target candidate pool counts per topic (provide extras so the grid packer can pick the best 8 connected words):
{json.dumps(topic_plan, indent=2)}

Difficulty guide:
- "easy": widely known word clearly pointed to by the clue and/or directly present in the article headline.
- "medium": fair clue pointing to a clear concept/name/noun from the headline or key lead paragraph.
- "hard": more specific angle, tighter indirect phrasing, or detail drawn from deeper in the article body.

`is_headline_answer`: set true ONLY if the answer itself or an unambiguous direct cue for it appears in the article's TITLE/headline (meaning a persona who skimmed only headlines could reasonably deduce it).
`is_proper_noun`: set true for people's names, teams, places, brands, film titles, etc.

{extra_instructions}

Return JSON with this exact shape:
{{
  "candidates": [
    {{
      "answer": "UPPERCASEWORD",
      "clue": "Concise enjoyable news clue (max {policy.clue_max_words} words)",
      "topic": "sports|entertainment|current_affairs|other",
      "source_id": "A01",
      "is_headline_answer": true,
      "is_proper_noun": false,
      "difficulty": "easy|medium|hard",
      "rationale": "One short line explaining why this fits the policy"
    }}
  ]
}}

TODAY'S NEWS ARTICLES:
{news_text}
"""
    raw = generate_json(
        model=get_model_name("creator"),
        system_instruction=CREATOR_SYSTEM_PROMPT,
        prompt=prompt,
        temperature=temperature,
        max_retries=4,
        fallback_models=("gemini-3.1-flash-lite",),
    )
    items = raw.get("candidates", [])
    if not isinstance(items, list):
        return []
    return _validate_candidates(items, bundle, bundle["news_date"])


def create_puzzle(
    *,
    puzzle_id: str,
    bundle: dict[str, Any],
    policy: Policy,
    seed: int = 42,
) -> tuple[Puzzle, dict[str, Any]]:
    """Generate a complete valid 9x9 8-word crossword puzzle (without plays yet)."""
    # Generate in 2 smaller batches (keeps JSON calls crisp & resilient).
    candidates = _generate_candidate_batch(bundle, policy, count=18, temperature=0.55)
    avoid_1 = sorted({c.answer for c in candidates})
    batch2 = _generate_candidate_batch(
        bundle,
        policy,
        extra_instructions=(
            f"Provide a complementary set of NEW candidates (avoid: {', '.join(avoid_1[:30])}) "
            f"covering all policy topics with common crossing vowels and consonants."
        ),
        count=16,
        temperature=0.65,
    )
    seen_init = {c.answer for c in candidates}
    candidates.extend([c for c in batch2 if c.answer not in seen_init])

    # Check whether we can satisfy the policy; if thin or packing fails, top up once/twice.
    last_err: Exception | None = None
    for retry in range(3):
        try:
            grid, words, grid_meta = build_crossword(
                candidates, policy, max_seconds=4.5, max_restarts=300, seed=seed + retry
            )
            puzzle = Puzzle(
                puzzle_id=puzzle_id,
                news_date=bundle["news_date"],
                grid=grid,
                words=words,
                plays=[],
            )
            meta = {
                "policy_version": policy.version,
                "candidate_pool_size": len(candidates),
                "retries": retry,
                "grid_meta": grid_meta,
                # Keep creator-side provenance notes for reflector (not shown to player).
                "word_metadata": {
                    w.id: {
                        "topic": w.topic,
                        "length": len(w.answer),
                        "is_headline_answer": next(
                            (c.is_headline_answer for c in candidates if c.answer == w.answer),
                            False,
                        ),
                        "is_proper_noun": next(
                            (c.is_proper_noun for c in candidates if c.answer == w.answer),
                            False,
                        ),
                        "difficulty": next(
                            (c.difficulty for c in candidates if c.answer == w.answer),
                            "medium",
                        ),
                    }
                    for w in words
                },
            }
            return puzzle, meta
        except Exception as exc:
            last_err = exc
            existing = sorted({c.answer for c in candidates})
            extra = (
                f"Previous pool had {len(candidates)} words and failed to pack 8 connected words. "
                f"Generate 18 NEW words (avoid: {', '.join(existing[:30])}) that are shorter (4-7 letters) "
                f"and rich in common crossing letters (E, A, I, O, R, S, T, N, L)."
            )
            more = _generate_candidate_batch(
                bundle, policy, extra_instructions=extra, count=18, temperature=0.7
            )
            seen = {c.answer for c in candidates}
            candidates.extend([c for c in more if c.answer not in seen])

    raise RuntimeError(f"Creator failed to build valid puzzle {puzzle_id}: {last_err}")
