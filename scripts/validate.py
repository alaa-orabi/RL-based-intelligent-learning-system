"""Standalone content-bank validation script — Phase 2.

Usage:  python3 scripts/validate.py
Loads all JSON, runs validate_content, prints a validation report,
exits 0 on valid, 1 on invalid. No scoring/state/eligibility logic.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.content.loader import load_all_content  # noqa: E402
from src.content.validator import validate_content  # noqa: E402


def main() -> int:
    content = load_all_content()
    result = validate_content(
        content["topics"], content["lessons"], content["exercises"],
        {"diagnostic": content["diagnostic_questions"],
         "practice": content["practice_questions"],
         "final": content["final_questions"]},
        content["prerequisites"])
    print("=== Personalized Learning — content bank validation (contract v1.2.0) ===")
    print(f"Topics: {len(content['topics'])}")
    print(f"Lessons: {len(content['lessons'])}")
    print(f"Exercises: {len(content['exercises'])}")
    print(f"Diagnostic questions: {len(content['diagnostic_questions'])}")
    print(f"Practice questions: {len(content['practice_questions'])}")
    print(f"Final questions: {len(content['final_questions'])}")
    print(f"Sample learners: {len(content['learners'])}")
    print("Exercise -> lesson/skill/questions mapping:")
    for ex in content["exercises"]:
        print(f"  {ex['exercise_id']} -> {ex['lesson_id']} "
              f"({ex['skill_id']}) {ex['question_ids']}")
    print(f"Valid: {result['valid']}")
    for err in result["errors"]:
        print(f"  ERROR {err['code']}: {err['message']}")
    for warn in result["warnings"]:
        print(f"  WARNING: {warn}")
    return 0 if result["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
