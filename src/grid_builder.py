"""Deterministic 9x9 connected crossword builder (no LLM calls)."""

from __future__ import annotations

import random
import time
from collections import deque
from dataclasses import dataclass
from typing import Any

from src.config import GRID_SIZE, NUM_WORDS, VALID_TOPICS
from src.schema import CandidateWord, Policy, PuzzleWord, SourceInfo

EMPTY = "#"


@dataclass(frozen=True)
class Placed:
    cand: CandidateWord
    row: int  # 0-indexed
    col: int  # 0-indexed
    direction: str  # "across" | "down"


def _empty_board() -> list[list[str]]:
    return [[EMPTY for _ in range(GRID_SIZE)] for _ in range(GRID_SIZE)]


def _in_bounds(r: int, c: int) -> bool:
    return 0 <= r < GRID_SIZE and 0 <= c < GRID_SIZE


def _can_place(
    board: list[list[str]],
    word: str,
    r: int,
    c: int,
    direction: str,
    require_crossing: bool,
) -> int:
    """Return number of crossings if word can be legally placed, else -1."""
    length = len(word)
    dr, dc = (0, 1) if direction == "across" else (1, 0)
    pr, pc = (1, 0) if direction == "across" else (0, 1)

    end_r = r + dr * (length - 1)
    end_c = c + dc * (length - 1)
    if not (_in_bounds(r, c) and _in_bounds(end_r, end_c)):
        return -1

    # Must not touch another letter immediately before or after along same axis.
    br, bc = r - dr, c - dc
    ar, ac = end_r + dr, end_c + dc
    if _in_bounds(br, bc) and board[br][bc] != EMPTY:
        return -1
    if _in_bounds(ar, ac) and board[ar][ac] != EMPTY:
        return -1

    crossings = 0
    new_cells = 0
    for i, ch in enumerate(word):
        rr, cc = r + dr * i, c + dc * i
        existing = board[rr][cc]
        if existing != EMPTY:
            if existing != ch:
                return -1
            crossings += 1
        else:
            new_cells += 1
            # Perpendicular neighbors must be empty to prevent accidental 2+ letter runs.
            n1r, n1c = rr - pr, cc - pc
            n2r, n2c = rr + pr, cc + pc
            if _in_bounds(n1r, n1c) and board[n1r][n1c] != EMPTY:
                return -1
            if _in_bounds(n2r, n2c) and board[n2r][n2c] != EMPTY:
                return -1

    if new_cells == 0:
        return -1
    if require_crossing and crossings == 0:
        return -1
    return crossings


def _apply(board: list[list[str]], word: str, r: int, c: int, direction: str) -> list[tuple[int, int]]:
    dr, dc = (0, 1) if direction == "across" else (1, 0)
    changed: list[tuple[int, int]] = []
    for i, ch in enumerate(word):
        rr, cc = r + dr * i, c + dc * i
        if board[rr][cc] == EMPTY:
            board[rr][cc] = ch
            changed.append((rr, cc))
    return changed


def _undo(board: list[list[str]], changed: list[tuple[int, int]]) -> None:
    for rr, cc in changed:
        board[rr][cc] = EMPTY


def _extract_runs(board: list[list[str]]) -> list[tuple[int, int, str, str]]:
    """Extract all maximal horizontal and vertical runs of length >= 2."""
    runs: list[tuple[int, int, str, str]] = []
    # Across runs
    for r in range(GRID_SIZE):
        c = 0
        while c < GRID_SIZE:
            if board[r][c] != EMPTY:
                start = c
                while c < GRID_SIZE and board[r][c] != EMPTY:
                    c += 1
                if c - start >= 2:
                    runs.append((r, start, "across", "".join(board[r][start:c])))
            else:
                c += 1
    # Down runs
    for c in range(GRID_SIZE):
        r = 0
        while r < GRID_SIZE:
            if board[r][c] != EMPTY:
                start = r
                while r < GRID_SIZE and board[r][c] != EMPTY:
                    r += 1
                if r - start >= 2:
                    word = "".join(board[rr][c] for rr in range(start, r))
                    runs.append((start, c, "down", word))
            else:
                r += 1
    return runs


def _is_connected(board: list[list[str]]) -> bool:
    cells = [(r, c) for r in range(GRID_SIZE) for c in range(GRID_SIZE) if board[r][c] != EMPTY]
    if not cells:
        return False
    seen = {cells[0]}
    q = deque([cells[0]])
    while q:
        r, c = q.popleft()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if _in_bounds(nr, nc) and board[nr][nc] != EMPTY and (nr, nc) not in seen:
                seen.add((nr, nc))
                q.append((nr, nc))
    return len(seen) == len(cells)


def verify_layout_strict(board: list[list[str]], placed: list[Placed]) -> bool:
    if len(placed) != NUM_WORDS:
        return False
    if len({p.cand.answer for p in placed}) != NUM_WORDS:
        return False
    if not _is_connected(board):
        return False
    runs = _extract_runs(board)
    expected = {(p.row, p.col, p.direction, p.cand.answer) for p in placed}
    return set(runs) == expected


def _assign_numbering(placed: list[Placed]) -> list[PuzzleWord]:
    """Assign standard crossword numbering (1-indexed row/col, row-major scan)."""
    by_start: dict[tuple[int, int], dict[str, Placed]] = {}
    for p in placed:
        by_start.setdefault((p.row, p.col), {})[p.direction] = p

    words: list[PuzzleWord] = []
    num = 1
    for r in range(GRID_SIZE):
        for c in range(GRID_SIZE):
            entry = by_start.get((r, c))
            if not entry:
                continue
            for direction in ("across", "down"):
                if direction in entry:
                    p = entry[direction]
                    suffix = "A" if direction == "across" else "D"
                    words.append(
                        PuzzleWord(
                            id=f"{num}{suffix}",
                            direction=direction,  # type: ignore[arg-type]
                            row=r + 1,
                            col=c + 1,
                            answer=p.cand.answer,
                            clue=p.cand.clue,
                            topic=p.cand.topic,
                            source=SourceInfo(
                                title=p.cand.source_title,
                                url=p.cand.source_url,
                                published_date=p.cand.published_date,
                            ),
                        )
                    )
            num += 1
    return words


def _count_crossings(placed: list[Placed]) -> int:
    cell_count: dict[tuple[int, int], int] = {}
    for p in placed:
        dr, dc = (0, 1) if p.direction == "across" else (1, 0)
        for i in range(len(p.cand.answer)):
            pos = (p.row + dr * i, p.col + dc * i)
            cell_count[pos] = cell_count.get(pos, 0) + 1
    return sum(1 for v in cell_count.values() if v >= 2)


def _score_layout(placed: list[Placed], policy: Policy) -> float:
    """Higher is better: balances policy topic targets, crossings, headline ratio, and length."""
    score = 0.0

    # 1. Topic target adherence (strongest weight).
    counts = {t: sum(1 for p in placed if p.cand.topic == t) for t in VALID_TOPICS}
    topic_diff = sum(abs(counts[t] - policy.topic_targets.get(t, 0)) for t in VALID_TOPICS)
    score -= topic_diff * 18.0

    # 2. Crossing density (connected 8-word puzzle has minimum 7 crossings).
    crossings = _count_crossings(placed)
    target_crossings = policy.grid_preferences.min_crossings_target
    if crossings >= target_crossings:
        score += 12.0 + (crossings - target_crossings) * 2.5
    else:
        score -= (target_crossings - crossings) * 4.0

    # 3. Balance of across vs down words (looks/plays like a real crossword).
    across_cnt = sum(1 for p in placed if p.direction == "across")
    score -= abs(across_cnt - 4) * 2.0

    # 4. Headline-answer ratio closeness.
    hl_ratio = sum(1 for p in placed if p.cand.is_headline_answer) / NUM_WORDS
    score -= abs(hl_ratio - policy.headline_answer_ratio) * 14.0

    # 5. Proper noun constraint.
    pn_cnt = sum(1 for p in placed if p.cand.is_proper_noun)
    if not policy.proper_noun_allowed and pn_cnt > 0:
        score -= pn_cnt * 10.0
    elif pn_cnt > policy.max_proper_nouns:
        score -= (pn_cnt - policy.max_proper_nouns) * 6.0

    # 6. Word length preference.
    lo, hi = policy.word_length_range
    pref = policy.preferred_word_length
    for p in placed:
        L = len(p.cand.answer)
        if L < lo or L > hi:
            score -= 5.0
        score -= abs(L - pref) * 0.8

    # 7. Difficulty match bonus.
    for p in placed:
        if p.cand.difficulty == policy.difficulty_by_topic.get(p.cand.topic, "medium"):
            score += 2.0

    # 8. Optional early-slot accessibility preference.
    if policy.grid_preferences.prefer_early_accessible_clues:
        early_topics = set(policy.grid_preferences.early_slot_topics)
        ordered = sorted(placed, key=lambda p: (p.row, p.col, 0 if p.direction == "across" else 1))
        for p in ordered[:3]:
            if p.cand.is_headline_answer:
                score += 1.5
            if early_topics and p.cand.topic in early_topics:
                score += 2.0

    # 9. Strong editorial diversity: strongly penalize reusing the same article URL
    # or pairing shared-root answers (e.g. SNAP / SNAPCHAT).
    distinct_urls = len({p.cand.source_url for p in placed})
    duplicate_url_count = len(placed) - distinct_urls
    score -= duplicate_url_count * 40.0
    score += distinct_urls * 1.5

    answers = [p.cand.answer for p in placed]
    for i in range(len(answers)):
        for j in range(i + 1, len(answers)):
            a, b = answers[i], answers[j]
            short, long_ = (a, b) if len(a) <= len(b) else (b, a)
            if len(short) >= 4 and short in long_:
                score -= 50.0
            elif len(short) >= 5 and a[:5] == b[:5]:
                score -= 30.0

    return score


def _all_valid_placements(
    board: list[list[str]],
    word: str,
    require_crossing: bool,
) -> list[tuple[int, int, str, int]]:
    out: list[tuple[int, int, str, int]] = []
    for direction in ("across", "down"):
        max_r = GRID_SIZE - (len(word) if direction == "down" else 1)
        max_c = GRID_SIZE - (len(word) if direction == "across" else 1)
        for r in range(max_r + 1):
            for c in range(max_c + 1):
                cr = _can_place(board, word, r, c, direction, require_crossing)
                if cr >= 0:
                    out.append((r, c, direction, cr))
    return out


def _dedupe_candidates(candidates: list[CandidateWord]) -> list[CandidateWord]:
    seen: set[str] = set()
    out: list[CandidateWord] = []
    for c in candidates:
        if c.answer in seen:
            continue
        seen.add(c.answer)
        out.append(c)
    return out


def _build_single_attempt(
    pool: list[CandidateWord],
    policy: Policy,
    rng: random.Random,
    relaxed: bool = False,
) -> tuple[list[list[str]], list[Placed]] | None:
    """Randomized greedy construction with limited backtracking."""
    # Partition candidates by topic so we prioritize unmet topic quotas.
    by_topic: dict[str, list[CandidateWord]] = {t: [] for t in VALID_TOPICS}
    for c in pool:
        by_topic[c.topic].append(c)
    for t in by_topic:
        rng.shuffle(by_topic[t])

    # Choose seed word (prefer longer words in high-target topics placed near center).
    seed_pool = [c for c in pool if policy.topic_targets.get(c.topic, 0) > 0] or list(pool)
    seed_pool.sort(key=lambda c: (-len(c.answer), rng.random()))
    seed = rng.choice(seed_pool[: max(1, min(6, len(seed_pool)))])

    board = _empty_board()
    seed_dir = rng.choice(["across", "down"])
    if seed_dir == "across":
        sr = rng.randint(2, GRID_SIZE - 3)
        sc = max(0, min(GRID_SIZE - len(seed.answer), (GRID_SIZE - len(seed.answer)) // 2 + rng.randint(-1, 1)))
    else:
        sr = max(0, min(GRID_SIZE - len(seed.answer), (GRID_SIZE - len(seed.answer)) // 2 + rng.randint(-1, 1)))
        sc = rng.randint(2, GRID_SIZE - 3)

    if _can_place(board, seed.answer, sr, sc, seed_dir, require_crossing=False) < 0:
        return None
    _apply(board, seed.answer, sr, sc, seed_dir)
    placed: list[Placed] = [Placed(seed, sr, sc, seed_dir)]
    used_answers: set[str] = {seed.answer}
    used_urls: set[str] = {seed.source_url}

    remaining_quota = {t: policy.topic_targets.get(t, 0) for t in VALID_TOPICS}
    remaining_quota[seed.topic] = max(0, remaining_quota[seed.topic] - 1)

    for _step in range(NUM_WORDS - 1):
        # Pick candidates prioritizing topics with unmet quota (unless relaxed).
        def _shares_root(ans: str) -> bool:
            for u in used_answers:
                short, long_ = (ans, u) if len(ans) <= len(u) else (u, ans)
                if len(short) >= 4 and short in long_:
                    return True
                if len(short) >= 5 and ans[:5] == u[:5]:
                    return True
            return False

        def _eligible(c: CandidateWord) -> bool:
            if c.answer in used_answers:
                return False
            if not relaxed:
                if c.source_url in used_urls:
                    return False
                if _shares_root(c.answer):
                    return False
            return True

        need_topics = [t for t, q in remaining_quota.items() if q > 0]
        if need_topics and not relaxed:
            step_cands = [c for c in pool if _eligible(c) and c.topic in need_topics]
            if not step_cands:
                step_cands = [c for c in pool if _eligible(c)]
        else:
            step_cands = [c for c in pool if _eligible(c)]
        rng.shuffle(step_cands)

        options: list[tuple[float, CandidateWord, int, int, str]] = []
        for cand in step_cands:
            placements = _all_valid_placements(board, cand.answer, require_crossing=True)
            if not placements:
                continue
            # Score local placement options.
            for r, c, direction, cr in placements:
                local_score = cr * 5.0 + rng.random() * 2.0
                if remaining_quota.get(cand.topic, 0) > 0:
                    local_score += 8.0
                if cand.is_headline_answer and policy.headline_answer_ratio >= 0.5:
                    local_score += 1.0
                if cand.is_proper_noun and not policy.proper_noun_allowed:
                    local_score -= 6.0
                if cand.source_url in used_urls:
                    local_score -= 25.0
                if _shares_root(cand.answer):
                    local_score -= 30.0
                # Slight balance for across/down.
                same_dir = sum(1 for p in placed if p.direction == direction)
                local_score -= same_dir * 0.8
                options.append((local_score, cand, r, c, direction))

        if not options:
            return None
        options.sort(key=lambda x: x[0], reverse=True)
        # Weighted pick among top options for diversity across restarts.
        top_k = options[: min(12, len(options))]
        _, chosen_cand, r, c, direction = rng.choice(top_k)
        _apply(board, chosen_cand.answer, r, c, direction)
        placed.append(Placed(chosen_cand, r, c, direction))
        used_answers.add(chosen_cand.answer)
        used_urls.add(chosen_cand.source_url)
        if remaining_quota.get(chosen_cand.topic, 0) > 0:
            remaining_quota[chosen_cand.topic] -= 1

    if verify_layout_strict(board, placed):
        return board, placed
    return None


def build_crossword(
    candidates: list[CandidateWord],
    policy: Policy,
    max_seconds: float = 6.0,
    max_restarts: int = 600,
    seed: int = 42,
) -> tuple[list[str], list[PuzzleWord], dict[str, Any]]:
    """Build the highest-scoring valid 9x9 8-word connected crossword from candidates."""
    pool = _dedupe_candidates(candidates)
    if len(pool) < NUM_WORDS:
        raise ValueError(f"Need at least {NUM_WORDS} unique valid candidates, got {len(pool)}.")

    rng = random.Random(seed)
    deadline = time.monotonic() + max_seconds
    best_score = float("-inf")
    best_board: list[list[str]] | None = None
    best_placed: list[Placed] | None = None
    valid_found = 0

    for attempt_idx in range(max_restarts):
        if time.monotonic() >= deadline and best_board is not None:
            break
        relaxed = attempt_idx >= max_restarts // 2 and best_board is None
        result = _build_single_attempt(pool, policy, rng, relaxed=relaxed)
        if result is None:
            continue
        valid_found += 1
        board, placed = result
        sc = _score_layout(placed, policy)
        if sc > best_score:
            best_score = sc
            best_board = board
            best_placed = placed

    if best_board is None or best_placed is None:
        raise RuntimeError(
            f"Could not assemble a valid 9x9 connected {NUM_WORDS}-word crossword "
            f"from {len(pool)} candidates."
        )

    grid = ["".join(row) for row in best_board]
    words = _assign_numbering(best_placed)
    meta = {
        "valid_layouts_evaluated": valid_found,
        "best_layout_score": round(best_score, 2),
        "crossings": _count_crossings(best_placed),
        "topic_counts": {t: sum(1 for w in words if w.topic == t) for t in VALID_TOPICS},
        "headline_answer_count": sum(1 for p in best_placed if p.cand.is_headline_answer),
        "proper_noun_count": sum(1 for p in best_placed if p.cand.is_proper_noun),
    }
    return grid, words, meta
