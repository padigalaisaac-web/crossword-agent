"""FROZEN Player Agent: plays a crossword as 3 independent personas.

STRICT INVARIANTS (must NEVER change across rounds):
- Same prompt, same model, same temperature=0.0 across all rounds and final run.
- Zero memory between puzzles or between personas.
- NEVER receives answers, clue topics, source URLs, or creator policy.
- Receives ONLY full articles for its specialty topics and headlines only for all others.
- Stops and marks gave_up=True immediately upon reaching its consecutive miss limit:
    sports_fan: 3 | entertainment_fan: 4 | current_affairs_fan: 6
- Empty guess "" counts as a miss.
"""

from __future__ import annotations

import re
from typing import Any

from src.config import GRID_SIZE, PERSONA_CONFIG, get_model_name
from src.llm import generate_json
from src.news_fetcher import format_news_for_persona
from src.schema import Attempt, PersonaPlay, Puzzle

FROZEN_PLAYER_SYSTEM_PROMPT = """You are playing a daily news crossword as a specific reader persona.
You read ONLY the news given to you (full articles in your favorite sections, headlines only in all other sections).
You have NO access to the answers and NO memory of previous puzzles.

Play honestly and realistically like that reader:
- Pick ONE unsolved clue that you feel most confident about right now and submit your best guess.
- Your guess must contain ONLY uppercase letters A-Z and match the clue's exact length.
- Do NOT wildly hallucinate random nonsense letters. If you genuinely do not know the answer or cannot infer it from your news reading, revealed crossing letters, and everyday knowledge, return an empty string "" for guess (passing counts as a miss).
- Think carefully using any revealed crossing letters shown in the pattern (e.g. `_ R _ _ L _ _`).

Return ONLY valid JSON:
{
  "word": "<clue id like 2D>",
  "guess": "<UPPERCASE guess of exact length, or empty string>"
}
"""


def _sort_word_id(word_id: str) -> tuple[int, int]:
    m = re.match(r"^(\d+)([AD])$", word_id)
    if not m:
        return (999, 9)
    return (int(m.group(1)), 0 if m.group(2) == "A" else 1)


def _render_player_board(puzzle: Puzzle, solved_ids: set[str]) -> tuple[list[str], dict[str, str]]:
    """Return masked 9x9 board (only solved letters visible) and per-clue patterns."""
    board = [["#" if ch == "#" else "." for ch in row] for row in puzzle.grid]
    for w in puzzle.words:
        if w.id in solved_ids:
            dr, dc = (0, 1) if w.direction == "across" else (1, 0)
            for i, ch in enumerate(w.answer):
                board[w.row - 1 + dr * i][w.col - 1 + dc * i] = ch

    patterns: dict[str, str] = {}
    for w in puzzle.words:
        dr, dc = (0, 1) if w.direction == "across" else (1, 0)
        chars = [
            "_" if board[w.row - 1 + dr * i][w.col - 1 + dc * i] == "." else board[w.row - 1 + dr * i][w.col - 1 + dc * i]
            for i in range(len(w.answer))
        ]
        patterns[w.id] = " ".join(chars)
    return ["".join(r) for r in board], patterns


def _play_single_persona(
    persona: str,
    puzzle: Puzzle,
    bundle: dict[str, Any],
) -> PersonaPlay:
    cfg = PERSONA_CONFIG[persona]
    miss_limit: int = cfg["max_consecutive_misses"]
    news_digest = format_news_for_persona(bundle, cfg["full_article_topics"])

    words_by_id = {w.id: w for w in puzzle.words}
    unsolved_ids = sorted(words_by_id.keys(), key=_sort_word_id)
    solved_ids: set[str] = set()
    attempts: list[Attempt] = []
    consecutive_misses = 0
    gave_up = False

    while unsolved_ids:
        if consecutive_misses >= miss_limit:
            gave_up = True
            # check_puzzle.py forbids any attempt after reaching the miss limit.
            break

        board_rows, patterns = _render_player_board(puzzle, solved_ids)
        clue_lines = []
        for wid in unsolved_ids:
            w = words_by_id[wid]
            clue_lines.append(
                f"- {w.id} ({w.direction}, row={w.row}, col={w.col}, len={len(w.answer)}, "
                f"pattern={patterns[wid]}): {w.clue}"
            )

        prompt = f"""PERSONA: {persona}
PROFILE: {cfg['description']}
PATIENCE: You give up if you make {miss_limit} misses in a row (current miss streak: {consecutive_misses}/{miss_limit}).

YOUR DAY'S NEWS ({puzzle.news_date}):
{news_digest}

CURRENT GRID ('#' = black square, '.' = blank letter, A-Z = confirmed solved letter):
{chr(10).join(board_rows)}

UNSOLVED CLUES:
{chr(10).join(clue_lines)}

Pick ONE unsolved clue id from [{', '.join(unsolved_ids)}] to attempt now, and provide your guess (exact length, A-Z only, or "" if you have no confident answer).
"""
        raw = generate_json(
            model=get_model_name("player"),
            system_instruction=FROZEN_PLAYER_SYSTEM_PROMPT,
            prompt=prompt,
            temperature=0.0,
        )

        chosen_id = str(raw.get("word", "")).strip().upper()
        if chosen_id not in unsolved_ids:
            chosen_id = unsolved_ids[0]

        guess_raw = str(raw.get("guess", "")).strip().upper()
        guess = re.sub(r"[^A-Z]", "", guess_raw) if guess_raw else ""

        true_word = words_by_id[chosen_id]
        # Note: wrong length or empty guess is a miss.
        attempts.append(Attempt(word=chosen_id, guess=guess))
        unsolved_ids.remove(chosen_id)

        if guess and guess == true_word.answer:
            solved_ids.add(chosen_id)
            consecutive_misses = 0
        else:
            consecutive_misses += 1

    # Edge case: final attempted word triggered the miss limit (all 8 attempted).
    if not gave_up and consecutive_misses >= miss_limit:
        gave_up = True

    return PersonaPlay(
        persona=persona,  # type: ignore[arg-type]
        attempts=attempts,
        gave_up=gave_up,
        words_solved=len(solved_ids),
    )


def play_puzzle(puzzle: Puzzle, bundle: dict[str, Any]) -> list[PersonaPlay]:
    """Run all 3 frozen personas independently on the exact same puzzle."""
    plays: list[PersonaPlay] = []
    for persona in ("sports_fan", "entertainment_fan", "current_affairs_fan"):
        plays.append(_play_single_persona(persona, puzzle, bundle))
    return plays
