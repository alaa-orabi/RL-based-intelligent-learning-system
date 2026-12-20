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
        content["topics"],
        content["lessons"],
        content["exercises"],
        {
            "diagnostic": content["diagnostic_questions"],
            "practice": content["practice_questions"],
            "final": content["final_questions"],
        },
        content["prerequisites"],
    )
    from src.content.settings import curriculum_settings

    curriculum_settings()
    from src.content.enrichment import extension_bank, validate_extensions

    legacy_ids = {
        q["question_id"]
        for bank in ("diagnostic_questions", "practice_questions", "final_questions")
        for q in content[bank]
    }
    validate_extensions(extension_bank(), legacy_ids)
    print(
        f"Extension forms: {len(extension_bank()['activities'])}; extension items: {len(extension_bank()['questions'])}"
    )
    from src.learner.persistence import _validate_state

    for learner in content["learners"]:
        _validate_state(learner)
    print("=== Personalized Learning — content bank validation (contract v1.3.0) ===")
    print(f"Topics: {len(content['topics'])}")
    print(f"Lessons: {len(content['lessons'])}")
    print(f"Exercises: {len(content['exercises'])}")
    print(f"Diagnostic questions: {len(content['diagnostic_questions'])}")
    print(f"Practice questions: {len(content['practice_questions'])}")
    print(f"Final questions: {len(content['final_questions'])}")
    print(f"Sample learners: {len(content['learners'])}")
    print("Exercise -> lesson/skill/questions mapping:")
    for ex in content["exercises"]:
        print(
            f"  {ex['exercise_id']} -> {ex['lesson_id']} "
            f"({ex['skill_id']}) {ex['question_ids']}"
        )
    print(f"Valid: {result['valid']}")
    for err in result["errors"]:
        print(f"  ERROR {err['code']}: {err['message']}")
    for warn in result["warnings"]:
        print(f"  WARNING: {warn}")
    return 0 if result["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
