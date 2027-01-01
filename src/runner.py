"""Single-command orchestrator for the dubdub self-improving crossword engine.

Modes:
  train    Run 5 self-improvement rounds on 5 distinct days' news (no manual edits).
  final    Run frozen final creator on 3 unseen days -> outputs/final-{1,2,3}.json.
  all      Run train (5 rounds) then final (3 unseen days) end-to-end.
  ablation Compare baseline policy_v0 vs final policy on the same dates (for writeup).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.config import (
    LOGS_DIR,
    OUTPUTS_DIR,
    ROOT_DIR,
    ROUNDS_DIR,
    STATE_DIR,
    ensure_dirs,
    get_model_name,
)
from src.creator import create_puzzle
from src.news_fetcher import fetch_news_for_date
from src.player import play_puzzle
from src.reflector import reflect_and_update_policy
from src.schema import Policy, Puzzle


def load_policy(path: Path) -> Policy:
    return Policy.model_validate(json.loads(path.read_text(encoding="utf-8")))


def save_policy(policy: Policy, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(policy.model_dump(), indent=2, ensure_ascii=False), encoding="utf-8")


def save_puzzle(puzzle: Puzzle, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(puzzle.model_dump(), indent=2, ensure_ascii=False), encoding="utf-8")


def validate_with_checker(puzzle_path: Path) -> tuple[bool, str]:
    checker = ROOT_DIR / "check_puzzle.py"
    if not checker.exists():
        return False, f"Missing checker script: {checker}"
    proc = subprocess.run(
        [sys.executable, str(checker), str(puzzle_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    output = (proc.stdout + "\n" + proc.stderr).strip()
    return proc.returncode == 0, output


def _scores_map(puzzle: Puzzle) -> dict[str, int]:
    return {p.persona: p.words_solved for p in puzzle.plays}


def _gave_up_map(puzzle: Puzzle) -> dict[str, bool]:
    return {p.persona: p.gave_up for p in puzzle.plays}


def _on_target_count(scores: dict[str, int]) -> int:
    return sum(1 for v in scores.values() if v in (5, 6))


def _print_round_summary(label: str, news_date: str, puzzle: Puzzle, grid_meta: dict[str, Any], ok: bool) -> None:
    scores = _scores_map(puzzle)
    gave_up = _gave_up_map(puzzle)
    status = "PASS" if ok else "FAIL"
    print(
        f"[{label}] date={news_date} | check={status} | "
        f"topics={grid_meta.get('topic_counts')} | crossings={grid_meta.get('crossings')} | "
        f"sports={scores.get('sports_fan')}{'*' if gave_up.get('sports_fan') else ''} "
        f"ent={scores.get('entertainment_fan')}{'*' if gave_up.get('entertainment_fan') else ''} "
        f"ca={scores.get('current_affairs_fan')}{'*' if gave_up.get('current_affairs_fan') else ''} "
        f"| on_target={_on_target_count(scores)}/3"
    )


def run_training(train_dates: list[str], start_policy_path: Path, seed: int = 100) -> Path:
    ensure_dirs()
    if len(train_dates) != 5:
        raise ValueError(f"Expected exactly 5 training dates, got {len(train_dates)}: {train_dates}")
    if len(set(train_dates)) != len(train_dates):
        raise ValueError(f"Training dates must be distinct: {train_dates}")

    current_policy = load_policy(start_policy_path)
    improvement_log: list[dict[str, Any]] = []
    history_summary: list[dict[str, Any]] = []

    print(f"=== Starting 5-round self-improvement loop (start={start_policy_path.name}) ===")
    print(
        f"Models: creator={get_model_name('creator')}, "
        f"player={get_model_name('player')} (FROZEN), "
        f"reflector={get_model_name('reflector')}"
    )

    for idx, news_date in enumerate(train_dates, start=1):
        t0 = time.monotonic()
        bundle = fetch_news_for_date(news_date, per_topic=8)
        puzzle_id = f"round-{idx}"
        puzzle, creator_meta = create_puzzle(
            puzzle_id=puzzle_id,
            bundle=bundle,
            policy=current_policy,
            seed=seed + idx * 17,
        )
        puzzle.plays = play_puzzle(puzzle, bundle)

        round_path = ROUNDS_DIR / f"{puzzle_id}.json"
        save_puzzle(puzzle, round_path)
        ok, check_msg = validate_with_checker(round_path)
        if not ok:
            raise RuntimeError(f"check_puzzle.py FAILED on {round_path}:\n{check_msg}")

        scores = _scores_map(puzzle)
        gave_up = _gave_up_map(puzzle)
        _print_round_summary(puzzle_id, news_date, puzzle, creator_meta["grid_meta"], ok)

        # Save creator metadata for auditability.
        meta_path = LOGS_DIR / f"{puzzle_id}-meta.json"
        meta_path.write_text(json.dumps(creator_meta, indent=2), encoding="utf-8")

        next_version = current_policy.version + 1
        new_policy, reflection_note = reflect_and_update_policy(
            current_policy=current_policy,
            puzzle=puzzle,
            creator_meta=creator_meta,
            history=history_summary,
            next_version=next_version,
        )

        new_policy_path = STATE_DIR / f"policy_v{next_version}.json"
        save_policy(new_policy, new_policy_path)

        elapsed = round(time.monotonic() - t0, 1)
        entry = {
            "round": idx,
            "puzzle_id": puzzle_id,
            "news_date": news_date,
            "policy_used": f"policy_v{current_policy.version}.json",
            "policy_produced": f"policy_v{new_policy.version}.json",
            "words_solved": scores,
            "gave_up": gave_up,
            "on_target_personas": _on_target_count(scores),
            "target_per_persona": "5-6",
            "puzzle_topic_counts": creator_meta["grid_meta"]["topic_counts"],
            "crossings": creator_meta["grid_meta"]["crossings"],
            "checker_passed": ok,
            "elapsed_seconds": elapsed,
            "diagnosis": reflection_note["diagnosis"],
            "changes_made": reflection_note["changes_made"],
            "expected_effect": reflection_note["expected_effect"],
            "policy_diff": {
                "topic_targets": {
                    "before": current_policy.topic_targets,
                    "after": new_policy.topic_targets,
                },
                "difficulty_by_topic": {
                    "before": current_policy.difficulty_by_topic,
                    "after": new_policy.difficulty_by_topic,
                },
                "headline_answer_ratio": {
                    "before": current_policy.headline_answer_ratio,
                    "after": new_policy.headline_answer_ratio,
                },
                "max_proper_nouns": {
                    "before": current_policy.max_proper_nouns,
                    "after": new_policy.max_proper_nouns,
                },
                "word_length_range": {
                    "before": current_policy.word_length_range,
                    "after": new_policy.word_length_range,
                },
            },
            "change_summary": new_policy.change_summary,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        }
        improvement_log.append(entry)
        history_summary.append(
            {
                "round": idx,
                "news_date": news_date,
                "policy_used": f"v{current_policy.version}",
                "scores": scores,
                "gave_up": gave_up,
                "topic_counts": creator_meta["grid_meta"]["topic_counts"],
            }
        )

        # Persist improvement_log.json incrementally after every round.
        log_path = OUTPUTS_DIR / "improvement_log.json"
        log_path.write_text(json.dumps(improvement_log, indent=2, ensure_ascii=False), encoding="utf-8")

        current_policy = new_policy
        print(f"  -> Reflected: {new_policy.change_summary}")

    final_policy_path = STATE_DIR / "policy_final.json"
    save_policy(current_policy, final_policy_path)
    print(f"=== Training complete. Final frozen policy saved to {final_policy_path} ===")
    return final_policy_path


def run_final(final_dates: list[str], policy_path: Path, seed: int = 500) -> None:
    ensure_dirs()
    if len(final_dates) != 3:
        raise ValueError(f"Expected exactly 3 final unseen dates, got {len(final_dates)}: {final_dates}")
    if len(set(final_dates)) != len(final_dates):
        raise ValueError(f"Final dates must be distinct: {final_dates}")

    frozen_policy = load_policy(policy_path)
    print(f"=== Running FROZEN creator ({policy_path.name}, v{frozen_policy.version}) on 3 unseen dates ===")

    summary: list[dict[str, Any]] = []
    for idx, news_date in enumerate(final_dates, start=1):
        bundle = fetch_news_for_date(news_date, per_topic=8)
        puzzle_id = f"final-{idx}"
        puzzle, creator_meta = create_puzzle(
            puzzle_id=puzzle_id,
            bundle=bundle,
            policy=frozen_policy,
            seed=seed + idx * 31,
        )
        puzzle.plays = play_puzzle(puzzle, bundle)

        out_path = OUTPUTS_DIR / f"{puzzle_id}.json"
        save_puzzle(puzzle, out_path)
        ok, check_msg = validate_with_checker(out_path)
        if not ok:
            raise RuntimeError(f"check_puzzle.py FAILED on {out_path}:\n{check_msg}")

        meta_path = LOGS_DIR / f"{puzzle_id}-meta.json"
        meta_path.write_text(json.dumps(creator_meta, indent=2), encoding="utf-8")
        _print_round_summary(puzzle_id, news_date, puzzle, creator_meta["grid_meta"], ok)

        summary.append(
            {
                "puzzle_id": puzzle_id,
                "news_date": news_date,
                "policy_version": frozen_policy.version,
                "words_solved": _scores_map(puzzle),
                "gave_up": _gave_up_map(puzzle),
                "on_target_personas": _on_target_count(_scores_map(puzzle)),
                "topic_counts": creator_meta["grid_meta"]["topic_counts"],
                "crossings": creator_meta["grid_meta"]["crossings"],
                "checker_passed": ok,
                "file": str(out_path.relative_to(ROOT_DIR)),
            }
        )

    (LOGS_DIR / "final_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print("=== Final run complete. All 3 puzzles passed check_puzzle.py ===")


def run_ablation(dates: list[str], baseline_path: Path, final_path: Path, seed: int = 900) -> None:
    """Compare policy_v0 vs frozen policy on the exact same news days."""
    ensure_dirs()
    results: list[dict[str, Any]] = []
    for label, ppath in (("baseline_v0", baseline_path), ("final", final_path)):
        policy = load_policy(ppath)
        print(f"=== Ablation: {label} ({ppath.name}) ===")
        for idx, news_date in enumerate(dates, start=1):
            bundle = fetch_news_for_date(news_date, per_topic=8)
            puzzle_id = f"ablation-{label}-{idx}"
            puzzle, creator_meta = create_puzzle(
                puzzle_id=puzzle_id,
                bundle=bundle,
                policy=policy,
                seed=seed + idx * 31,
            )
            puzzle.plays = play_puzzle(puzzle, bundle)
            scores = _scores_map(puzzle)
            gave_up = _gave_up_map(puzzle)
            out_path = LOGS_DIR / f"{puzzle_id}.json"
            save_puzzle(puzzle, out_path)
            ok, _ = validate_with_checker(out_path)
            _print_round_summary(puzzle_id, news_date, puzzle, creator_meta["grid_meta"], ok)
            results.append(
                {
                    "variant": label,
                    "policy_version": policy.version,
                    "news_date": news_date,
                    "words_solved": scores,
                    "gave_up": gave_up,
                    "on_target_personas": _on_target_count(scores),
                    "total_abs_error_from_5_5": round(
                        sum(abs(v - 5.5) for v in scores.values()), 2
                    ),
                    "topic_counts": creator_meta["grid_meta"]["topic_counts"],
                    "crossings": creator_meta["grid_meta"]["crossings"],
                    "checker_passed": ok,
                }
            )
    ab_path = OUTPUTS_DIR / "ablation_v0_vs_final.json"
    ab_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"=== Ablation saved to {ab_path} ===")


def main() -> None:
    parser = argparse.ArgumentParser(description="dubdub self-improving crossword engine")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_train = sub.add_parser("train", help="Run 5 self-improvement rounds")
    p_train.add_argument("--dates", nargs=5, required=True, help="5 distinct YYYY-MM-DD dates")
    p_train.add_argument("--start-policy", default=str(STATE_DIR / "policy_v0.json"))
    p_train.add_argument("--seed", type=int, default=100)

    p_final = sub.add_parser("final", help="Run frozen final creator on 3 unseen dates")
    p_final.add_argument("--dates", nargs=3, required=True, help="3 distinct YYYY-MM-DD dates")
    p_final.add_argument("--policy", default=str(STATE_DIR / "policy_final.json"))
    p_final.add_argument("--seed", type=int, default=500)

    p_all = sub.add_parser("all", help="Run 5 training rounds + 3 final unseen puzzles in one command")
    p_all.add_argument("--train-dates", nargs=5, required=True)
    p_all.add_argument("--final-dates", nargs=3, required=True)
    p_all.add_argument("--start-policy", default=str(STATE_DIR / "policy_v0.json"))
    p_all.add_argument("--seed", type=int, default=100)

    p_ab = sub.add_parser("ablation", help="Compare policy_v0 vs policy_final on same dates")
    p_ab.add_argument("--dates", nargs="+", required=True)
    p_ab.add_argument("--baseline", default=str(STATE_DIR / "policy_v0.json"))
    p_ab.add_argument("--final", default=str(STATE_DIR / "policy_final.json"))
    p_ab.add_argument("--seed", type=int, default=900)

    args = parser.parse_args()
    if args.cmd == "train":
        run_training(args.dates, Path(args.start_policy), seed=args.seed)
    elif args.cmd == "final":
        run_final(args.dates, Path(args.policy), seed=args.seed)
    elif args.cmd == "all":
        overlap = set(args.train_dates) & set(args.final_dates)
        if overlap:
            raise ValueError(f"Final dates must be unseen (overlap with train_dates): {overlap}")
        final_pol = run_training(args.train_dates, Path(args.start_policy), seed=args.seed)
        run_final(args.final_dates, final_pol, seed=args.seed + 400)
    elif args.cmd == "ablation":
        run_ablation(args.dates, Path(args.baseline), Path(args.final), seed=args.seed)


if __name__ == "__main__":
    main()
