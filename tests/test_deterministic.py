"""Deterministic tests for grid_builder, schema validation, and check_puzzle compatibility."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from check_puzzle import check as checker_validate
from src.creator import (
    _answer_grounded_in_article,
    _answer_leaks_in_clue,
    _clue_fails_editorial_check,
)
from src.grid_builder import build_crossword
from src.news_fetcher import format_news_for_persona
from src.schema import CandidateWord, Policy, normalize_policy_dict


def _make_candidates() -> list[CandidateWord]:
    raw = [
        ("WICKET", "It fell on the final delivery", "sports"),
        ("MEDAL", "Podium prize for the sprinter", "sports"),
        ("STRIKE", "Clean hit past the keeper", "sports"),
        ("PITCH", "Turf strip prepared for bowlers", "sports"),
        ("TRAILER", "Two-minute preview for a sci-fi film", "entertainment"),
        ("ALBUM", "Midnight release with eleven tracks", "entertainment"),
        ("ACTOR", "Lead performer turning director", "entertainment"),
        ("SINGER", "Vocalist adding arena dates", "entertainment"),
        ("CINEMA", "Big-screen hall hosting the premiere", "entertainment"),
        ("BUDGET", "Annual spending outline", "current_affairs"),
        ("MERGER", "Deal uniting two airlines", "current_affairs"),
        ("TARIFF", "Border duty on imported goods", "current_affairs"),
        ("SENATE", "Upper chamber voting today", "current_affairs"),
        ("COMET", "Icy visitor spotted by skywatchers", "other"),
        ("CORAL", "Reef organism tracked by divers", "other"),
        ("GLACIER", "Slow-moving ice mass studied", "other"),
    ]
    return [
        CandidateWord(
            answer=ans,
            clue=clue,
            topic=topic,  # type: ignore[arg-type]
            source_id=f"A{i:02d}",
            source_title=f"Story {i}",
            source_url=f"https://example.com/news/{i}",
            published_date="2026-12-30",
            is_headline_answer=(i % 2 == 0),
            is_proper_noun=False,
            difficulty="medium",
        )
        for i, (ans, clue, topic) in enumerate(raw, start=1)
    ]


def test_grid_builder_passes_checker() -> None:
    policy = Policy.model_validate(
        json.loads((ROOT / "state" / "policy_v0.json").read_text(encoding="utf-8"))
    )
    grid, words, meta = build_crossword(_make_candidates(), policy, seed=42)
    assert len(grid) == 9
    assert all(len(r) == 9 for r in grid)
    assert len(words) == 8
    assert meta["crossings"] >= 7

    puzzle_dict = {
        "puzzle_id": "test-1",
        "news_date": "2026-12-30",
        "grid": grid,
        "words": [w.model_dump() for w in words],
        "plays": [
            {
                "persona": "sports_fan",
                "attempts": [{"word": words[0].id, "guess": ""}, {"word": words[1].id, "guess": ""}, {"word": words[2].id, "guess": ""}],
                "gave_up": True,
                "words_solved": 0,
            },
            {
                "persona": "entertainment_fan",
                "attempts": [{"word": w.id, "guess": w.answer} for w in words[:5]]
                + [{"word": w.id, "guess": ""} for w in words[5:]],
                "gave_up": False,
                "words_solved": 5,
            },
            {
                "persona": "current_affairs_fan",
                "attempts": [{"word": w.id, "guess": w.answer} for w in words[:6]]
                + [{"word": w.id, "guess": ""} for w in words[6:]],
                "gave_up": False,
                "words_solved": 6,
            },
        ],
    }
    errs = checker_validate(puzzle_dict)
    assert errs == [], f"check_puzzle failed: {errs}"


def test_clue_leak_matches_checker() -> None:
    assert _answer_leaks_in_clue("ART", "A lively party scene") is True
    assert _answer_leaks_in_clue("ERA", "Major operation announced") is True
    assert _answer_leaks_in_clue("MEDAL", "Podium prize won yesterday") is False


def test_editorial_guardrails() -> None:
    assert _clue_fails_editorial_check("Books, shows, __, music") is True
    assert _clue_fails_editorial_check("City in music headline") is True
    assert _clue_fails_editorial_check("Described in today's article") is True
    assert _clue_fails_editorial_check("Podium prize won on Sunday") is False

    # Ensure grid builder avoids duplicate URLs and shared-root pairs like SNAP / SNAPCHAT.
    cands = _make_candidates()
    cands.extend(
        [
            CandidateWord(
                answer="SNAP",
                clue="Photo messaging parent company",
                topic="current_affairs",
                source_id="A99",
                source_title="Story 99",
                source_url="https://example.com/news/99",
                published_date="2026-12-30",
            ),
            CandidateWord(
                answer="SNAPCHAT",
                clue="App agreeing to safety settlement",
                topic="current_affairs",
                source_id="A99",
                source_title="Story 99",
                source_url="https://example.com/news/99",
                published_date="2026-12-30",
            ),
        ]
    )
    policy = Policy.model_validate(
        json.loads((ROOT / "state" / "policy_v0.json").read_text(encoding="utf-8"))
    )
    _, words, _ = build_crossword(cands, policy, seed=42)
    assert len({w.source.url for w in words}) == 8
    answers = {w.answer for w in words}
    assert not ({"SNAP", "SNAPCHAT"} <= answers)


def test_source_grounding_check() -> None:
    art = {
        "title": "Why book lovers are leaving Goodreads",
        "summary": "Readers seek alternatives to Goodreads.",
        "body": "Many book lovers are switching platforms away from Goodreads.",
    }
    assert _answer_grounded_in_article("GOODREADS", art) is True
    assert _answer_grounded_in_article("GOODS", art) is False
    assert _answer_grounded_in_article("BAMBOO", art) is False


def test_persona_visibility_and_no_truncation() -> None:
    long_body = ("Full article paragraph text. " * 90) + "UNIQUE_END_MARKER_12345"
    bundle = {
        "news_date": "2027-01-01",
        "articles": [
            {
                "topic": "sports",
                "title": "Cricket match headline",
                "summary": "Short cricket summary",
                "body": long_body,
                "has_full_text": True,
            },
            {
                "topic": "sports",
                "title": "Unavailable full-text sports item",
                "summary": "Brief sports teaser only",
                "body": "Brief sports teaser only",
                "has_full_text": False,
            },
            {
                "topic": "entertainment",
                "title": "Film premiere headline",
                "summary": "SECRET_ENT_SUMMARY",
                "body": "SECRET_ENT_BODY",
                "has_full_text": True,
            },
        ],
    }
    out = format_news_for_persona(bundle, ("sports",))
    # Complete article text preserved without 1200-char truncation.
    assert "UNIQUE_END_MARKER_12345" in out
    # Unavailable full text is separated, NOT mislabeled under FULL ARTICLES.
    full_section, rest = out.split("=== SUMMARY ONLY", 1)
    assert "Cricket match headline" in full_section
    assert "Unavailable full-text sports item" not in full_section
    assert "Brief sports teaser only" in rest
    # Non-specialty topic strictly exposes headline only.
    assert "Film premiere headline" in rest
    assert "SECRET_ENT_SUMMARY" not in out
    assert "SECRET_ENT_BODY" not in out


def test_policy_normalization() -> None:
    bad = {
        "description": "drift test",
        "topic_targets": {"sports": 3, "entertainment": 3, "current_affairs": 3, "other": 1},
        "difficulty_by_topic": {"sports": "easy", "entertainment": "weird", "current_affairs": "hard", "other": "medium"},
        "word_length_range": [2, 12],
        "preferred_word_length": 15,
        "headline_answer_ratio": 1.4,
        "max_proper_nouns": 20,
        "clue_style": "concise",
        "clue_rules": ["Rule A", "rule a", "Rule B"],
    }
    pol = normalize_policy_dict(bad, expected_version=3)
    assert pol.version == 3
    assert sum(pol.topic_targets.values()) == 8
    assert pol.difficulty_by_topic["entertainment"] == "medium"
    assert pol.word_length_range == [3, 9]
    assert pol.preferred_word_length == 9
    assert pol.headline_answer_ratio == 1.0
    assert pol.max_proper_nouns == 8
    assert len(pol.clue_rules) == 2


if __name__ == "__main__":
    test_grid_builder_passes_checker()
    test_clue_leak_matches_checker()
    test_editorial_guardrails()
    test_source_grounding_check()
    test_persona_visibility_and_no_truncation()
    test_policy_normalization()
    print("ALL DETERMINISTIC TESTS PASSED")
