"""Strict data schemas and deterministic validators for puzzles and policy."""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from src.config import GRID_SIZE, MIN_ANSWER_LEN, NUM_WORDS, VALID_TOPICS

Topic = Literal["sports", "entertainment", "current_affairs", "other"]
Difficulty = Literal["easy", "medium", "hard"]
Direction = Literal["across", "down"]
PersonaName = Literal["sports_fan", "entertainment_fan", "current_affairs_fan"]


class SourceInfo(BaseModel):
    title: str
    url: str
    published_date: str


class PuzzleWord(BaseModel):
    id: str
    direction: Direction
    row: int = Field(ge=1, le=GRID_SIZE)
    col: int = Field(ge=1, le=GRID_SIZE)
    answer: str
    clue: str
    topic: Topic
    source: SourceInfo

    @field_validator("answer")
    @classmethod
    def check_answer(cls, v: str) -> str:
        if not re.fullmatch(r"[A-Z]+", v) or len(v) < MIN_ANSWER_LEN:
            raise ValueError(f"Answer must be uppercase A-Z, min {MIN_ANSWER_LEN} letters: {v!r}")
        if len(v) > GRID_SIZE:
            raise ValueError(f"Answer exceeds grid size {GRID_SIZE}: {v!r}")
        return v


class Attempt(BaseModel):
    word: str
    guess: str


class PersonaPlay(BaseModel):
    persona: PersonaName
    attempts: list[Attempt]
    gave_up: bool
    words_solved: int = Field(ge=0, le=NUM_WORDS)


class Puzzle(BaseModel):
    puzzle_id: str
    news_date: str
    grid: list[str]
    words: list[PuzzleWord]
    plays: list[PersonaPlay] = Field(default_factory=list)


class CandidateWord(BaseModel):
    answer: str
    clue: str
    topic: Topic
    source_id: str
    source_title: str
    source_url: str
    published_date: str
    is_headline_answer: bool = False
    is_proper_noun: bool = False
    difficulty: Difficulty = "medium"
    rationale: str = ""

    @field_validator("answer")
    @classmethod
    def normalize_and_validate(cls, v: str) -> str:
        cleaned = v.strip().upper()
        if not re.fullmatch(r"[A-Z]+", cleaned):
            raise ValueError(f"Answer must contain only A-Z letters: {v!r}")
        if len(cleaned) < MIN_ANSWER_LEN or len(cleaned) > GRID_SIZE:
            raise ValueError(f"Answer length must be {MIN_ANSWER_LEN}-{GRID_SIZE}: {cleaned!r}")
        return cleaned


class GridPreferences(BaseModel):
    min_crossings_target: int = Field(default=7, ge=7, le=16)
    prefer_early_accessible_clues: bool = False
    early_slot_topics: list[Topic] = Field(default_factory=list)


class Policy(BaseModel):
    version: int = Field(ge=0)
    description: str
    topic_targets: dict[Topic, int]
    difficulty_by_topic: dict[Topic, Difficulty]
    word_length_range: list[int] = Field(min_length=2, max_length=2)
    preferred_word_length: int = Field(ge=MIN_ANSWER_LEN, le=GRID_SIZE)
    headline_answer_ratio: float = Field(ge=0.0, le=1.0)
    proper_noun_allowed: bool = True
    max_proper_nouns: int = Field(ge=0, le=NUM_WORDS)
    clue_style: str
    clue_max_words: int = Field(default=14, ge=6, le=22)
    clue_rules: list[str] = Field(default_factory=list)
    grid_preferences: GridPreferences = Field(default_factory=GridPreferences)
    change_summary: str = ""

    @model_validator(mode="after")
    def validate_bounds(self) -> "Policy":
        # Ensure all 4 topics exist.
        for t in VALID_TOPICS:
            if t not in self.topic_targets:
                self.topic_targets[t] = 0
            if t not in self.difficulty_by_topic:
                self.difficulty_by_topic[t] = "medium"
        # Ensure topic targets are non-negative and sum to NUM_WORDS (8).
        total = sum(max(0, int(v)) for v in self.topic_targets.values())
        if total != NUM_WORDS:
            raise ValueError(
                f"topic_targets must sum to {NUM_WORDS}, got {total}: {self.topic_targets}"
            )
        lo, hi = self.word_length_range
        lo = max(MIN_ANSWER_LEN, min(lo, GRID_SIZE))
        hi = max(lo, min(hi, GRID_SIZE))
        self.word_length_range = [lo, hi]
        self.preferred_word_length = max(lo, min(self.preferred_word_length, hi))
        return self


def normalize_policy_dict(raw: dict[str, Any], expected_version: int) -> Policy:
    """Clamp/repair minor numeric drift from LLM reflector output while keeping choices."""
    data = dict(raw)
    data["version"] = expected_version

    # Ensure topic_targets sums cleanly to NUM_WORDS (8).
    targets = {t: max(0, int(data.get("topic_targets", {}).get(t, 0))) for t in VALID_TOPICS}
    total = sum(targets.values())
    if total == 0:
        targets = {"sports": 2, "entertainment": 2, "current_affairs": 2, "other": 2}
    elif total != NUM_WORDS:
        # Scale proportionally then adjust remainder on largest entries.
        scaled = {t: targets[t] * NUM_WORDS / total for t in VALID_TOPICS}
        floored = {t: int(scaled[t]) for t in VALID_TOPICS}
        rem = NUM_WORDS - sum(floored.values())
        order = sorted(VALID_TOPICS, key=lambda t: (scaled[t] - floored[t], targets[t]), reverse=True)
        for t in order[:rem]:
            floored[t] += 1
        targets = floored
    data["topic_targets"] = targets

    # Ensure valid difficulty values.
    diff_raw = data.get("difficulty_by_topic", {})
    valid_diffs = {"easy", "medium", "hard"}
    data["difficulty_by_topic"] = {
        t: (diff_raw.get(t, "medium") if diff_raw.get(t, "medium") in valid_diffs else "medium")
        for t in VALID_TOPICS
    }

    # Clamp word_length_range.
    wlr = data.get("word_length_range", [4, 8])
    if not isinstance(wlr, list) or len(wlr) != 2:
        wlr = [4, 8]
    lo = max(MIN_ANSWER_LEN, min(int(wlr[0]), GRID_SIZE - 1))
    hi = max(lo + 1, min(int(wlr[1]), GRID_SIZE))
    data["word_length_range"] = [lo, hi]
    pref = int(data.get("preferred_word_length", round((lo + hi) / 2)))
    data["preferred_word_length"] = max(lo, min(pref, hi))

    data["headline_answer_ratio"] = max(0.0, min(1.0, float(data.get("headline_answer_ratio", 0.5))))
    data["max_proper_nouns"] = max(0, min(NUM_WORDS, int(data.get("max_proper_nouns", 3))))
    data["clue_max_words"] = max(6, min(22, int(data.get("clue_max_words", 12))))

    gp = data.get("grid_preferences") or {}
    early_topics = [t for t in gp.get("early_slot_topics", []) if t in VALID_TOPICS]
    data["grid_preferences"] = {
        "min_crossings_target": max(7, min(16, int(gp.get("min_crossings_target", 7)))),
        "prefer_early_accessible_clues": bool(gp.get("prefer_early_accessible_clues", False)),
        "early_slot_topics": early_topics,
    }

    # Keep clue rules crisp and deduplicated.
    seen_rules: set[str] = set()
    clean_rules: list[str] = []
    for r in data.get("clue_rules", []):
        rs = str(r).strip()
        if rs and rs.lower() not in seen_rules:
            seen_rules.add(rs.lower())
            clean_rules.append(rs)
    data["clue_rules"] = clean_rules[:10]

    return Policy.model_validate(data)
