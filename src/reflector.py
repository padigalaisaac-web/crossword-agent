"""Reflector agent: reads ONLY how each persona played + current policy/puzzle
and outputs an updated versioned creator policy JSON (policy_vN.json).
"""

from __future__ import annotations

import json
from typing import Any

from src.config import NUM_WORDS, PERSONA_CONFIG, get_model_name
from src.llm import generate_json
from src.schema import Policy, Puzzle, normalize_policy_dict

REFLECTOR_SYSTEM_PROMPT = """You are the self-improvement module of a daily news crossword creator.
TARGET: Each of the 3 personas (sports_fan, entertainment_fan, current_affairs_fan) should solve 5 or 6 out of the 8 words.
- Fewer than 5 means the puzzle is TOO HARD for that persona (or triggered their consecutive miss limit too early).
- More than 6 (7 or 8) means the puzzle is TOO EASY for that persona.

Remember how the three personas differ structurally (they are fixed — you can ONLY adjust the creator policy):
- sports_fan: reads full articles on sports, headlines only for everything else, gives up after 3 consecutive misses.
- entertainment_fan: reads full articles on entertainment, headlines only for everything else, gives up after 4 consecutive misses.
- current_affairs_fan: reads full articles on current_affairs, headlines only for everything else, gives up after 6 consecutive misses.
- "other" topic: headlines only for ALL three personas.

Notice the mathematical constraint!
If a puzzle puts too many words in "other" or in non-headline body-text details, personas that only see headlines miss them and hit their miss limits (especially sports_fan at 3 misses!).
Conversely, if every single clue is trivially obvious from headlines or overly common words, all personas solve 7-8/8 (too easy!).
To hit 5-6/8 simultaneously for ALL THREE personas:
- Balance `topic_targets` (must sum to 8 integers >= 0).
- Tune `difficulty_by_topic` ("easy", "medium", "hard") per topic.
- Tune `headline_answer_ratio` (0.0 to 1.0), `word_length_range`, `preferred_word_length`, `max_proper_nouns`, `clue_max_words`, `clue_style`, `clue_rules`, and `grid_preferences`.
- Preserve puzzle quality: do NOT blindly push `headline_answer_ratio` to 1.0 if personas already have full-article access on that topic; check `persona_had_full_article` on every attempt before attributing a miss to headline-only visibility!
- Make focused, evidence-based adjustments grounded strictly in the observed play attempts — avoid wild oscillations when a persona is already at 5 or 6!

Return ONLY valid JSON matching the requested schema.
"""


def reflect_and_update_policy(
    *,
    current_policy: Policy,
    puzzle: Puzzle,
    creator_meta: dict[str, Any],
    history: list[dict[str, Any]],
    next_version: int,
) -> tuple[Policy, dict[str, Any]]:
    """Analyze persona play telemetry and emit updated Policy v(next_version)."""
    words_by_id = {w.id: w for w in puzzle.words}
    word_meta = creator_meta.get("word_metadata", {})

    # Build clean per-persona play report strictly from attempts/guess/words_solved/gave_up
    # joined only with creator's own clue metadata.
    play_report: list[dict[str, Any]] = []
    for play in puzzle.plays:
        detailed_attempts = []
        for att in play.attempts:
            w = words_by_id[att.word]
            wm = word_meta.get(att.word, {})
            correct = bool(att.guess) and att.guess.upper() == w.answer
            detailed_attempts.append(
                {
                    "word": att.word,
                    "guess": att.guess,
                    "correct": correct,
                    "topic": w.topic,
                    "persona_had_full_article": w.topic in PERSONA_CONFIG[play.persona]["full_article_topics"],
                    "clue": w.clue,
                    "answer_length": len(w.answer),
                    "is_headline_answer": wm.get("is_headline_answer"),
                    "is_proper_noun": wm.get("is_proper_noun"),
                    "clue_difficulty": wm.get("difficulty"),
                }
            )
        attempted_ids = {a.word for a in play.attempts}
        unattempted = [
            {
                "word": w.id,
                "topic": w.topic,
                "clue": w.clue,
                "answer_length": len(w.answer),
                "is_headline_answer": word_meta.get(w.id, {}).get("is_headline_answer"),
                "clue_difficulty": word_meta.get(w.id, {}).get("difficulty"),
            }
            for w in puzzle.words
            if w.id not in attempted_ids
        ]
        play_report.append(
            {
                "persona": play.persona,
                "miss_limit": PERSONA_CONFIG[play.persona]["max_consecutive_misses"],
                "words_solved": play.words_solved,
                "target_range": "5-6",
                "status": (
                    "on_target"
                    if play.words_solved in (5, 6)
                    else ("too_hard" if play.words_solved < 5 else "too_easy")
                ),
                "gave_up": play.gave_up,
                "attempts": detailed_attempts,
                "unattempted_due_to_give_up": unattempted,
            }
        )

    # Also compute topic solve rates across personas for crisp diagnosis.
    topic_stats: dict[str, dict[str, int]] = {}
    for w in puzzle.words:
        st = topic_stats.setdefault(w.topic, {"word_count": 0, "total_solves": 0, "total_plays": 0})
        st["word_count"] += 1
        for play in puzzle.plays:
            st["total_plays"] += 1
            att = next((a for a in play.attempts if a.word == w.id), None)
            if att and att.guess.upper() == w.answer:
                st["total_solves"] += 1

    prompt = f"""ROUND {next_version} REFLECTION
Previous policy (v{current_policy.version}):
{json.dumps(current_policy.model_dump(), indent=2)}

Previous round scores history:
{json.dumps(history, indent=2)}

Latest puzzle ({puzzle.puzzle_id}, news_date={puzzle.news_date}):
- Grid crossings: {creator_meta.get('grid_meta', {}).get('crossings')}
- Topic stats across the 3 personas: {json.dumps(topic_stats, indent=2)}

Observed play outcomes (the ONLY player signal available):
{json.dumps(play_report, indent=2)}

Analyze why each persona scored above, below, or inside the 5-6/{NUM_WORDS} target.
Then produce an updated creator policy `v{next_version}` that moves ALL 3 personas toward 5-6/{NUM_WORDS} simultaneously.

Return JSON with this exact shape:
{{
  "diagnosis": "Concise 2-4 sentence diagnosis of what happened across the 3 personas.",
  "changes_made": [
    "Specific change 1 and why",
    "Specific change 2 and why"
  ],
  "expected_effect": "What you expect to shift in the next round.",
  "updated_policy": {{
    "version": {next_version},
    "description": "Short summary of this policy version",
    "topic_targets": {{"sports": 3, "entertainment": 3, "current_affairs": 2, "other": 0}},
    "difficulty_by_topic": {{"sports": "medium", "entertainment": "medium", "current_affairs": "medium", "other": "medium"}},
    "word_length_range": [4, 8],
    "preferred_word_length": 6,
    "headline_answer_ratio": 0.625,
    "proper_noun_allowed": true,
    "max_proper_nouns": 2,
    "clue_style": "Updated clue style guidance",
    "clue_max_words": 12,
    "clue_rules": ["Rule 1", "Rule 2"],
    "grid_preferences": {{
      "min_crossings_target": 8,
      "prefer_early_accessible_clues": true,
      "early_slot_topics": ["sports"]
    }},
    "change_summary": "One sentence summarizing what changed from v{current_policy.version} to v{next_version} and why."
  }}
}}
"""
    raw = generate_json(
        model=get_model_name("reflector"),
        system_instruction=REFLECTOR_SYSTEM_PROMPT,
        prompt=prompt,
        temperature=0.2,
        max_retries=4,
        fallback_models=("gemini-3.1-flash-lite",),
    )

    updated_raw = raw.get("updated_policy")
    if not isinstance(updated_raw, dict):
        raise ValueError("Reflector response missing updated_policy object.")

    new_policy = normalize_policy_dict(updated_raw, expected_version=next_version)
    reflection_note = {
        "diagnosis": str(raw.get("diagnosis", "")).strip(),
        "changes_made": [str(c).strip() for c in raw.get("changes_made", []) if str(c).strip()],
        "expected_effect": str(raw.get("expected_effect", "")).strip(),
    }
    if not new_policy.change_summary and reflection_note["changes_made"]:
        new_policy.change_summary = "; ".join(reflection_note["changes_made"][:2])
    return new_policy, reflection_note
