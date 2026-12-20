"""Extension forms and their common readiness rules."""

from functools import lru_cache
from src.content.loader import DATA_DIR, load_json
from src.common.constants import SKILL_IDS, LESSON_IDS


@lru_cache(maxsize=1)
def extension_bank():
    return load_json(DATA_DIR / "assessments" / "extension_questions.json")


@lru_cache(maxsize=1)
def extension_index():
    return {a["activity_id"]: a for a in extension_bank()["activities"]}


def validate_extensions(bank, legacy_ids):
    from src.assessment.scoring import _validate_question

    activities = bank["activities"]
    questions = bank["questions"]
    by_id = {q["question_id"]: q for q in questions}
    mapped = []
    if len(by_id) != len(questions) or set(by_id) & set(legacy_ids):
        raise ValueError("Extension items must be disjoint and unique.")
    if len({a["activity_id"] for a in activities}) != len(activities):
        raise ValueError("Duplicate extension activity.")
    expected = {
        (skill, kind) for skill in SKILL_IDS for kind in ("challenge", "checkpoint")
    }
    if {(a["skill_id"], a["activity_type"]) for a in activities} != expected:
        raise ValueError("Every skill requires a challenge and a checkpoint")
    for a in activities:
        if (
            a["skill_id"] not in SKILL_IDS
            or a["lesson_id"] not in LESSON_IDS
            or a["activity_type"] not in ("challenge", "checkpoint")
        ):
            raise ValueError("Unknown extension activity metadata.")
        if len(a["question_ids"]) != 2 or (
            a["activity_type"] == "challenge" and a["difficulty"] != 3
        ):
            raise ValueError("Check extension form size or challenge difficulty.")
        for qid in a["question_ids"]:
            q = by_id[qid]
            _validate_question(q)
            if (
                any(q[k] != a[k] for k in ("skill_id", "difficulty", "topic_id"))
                or q["assessment_type"] != a["activity_type"]
            ):
                raise ValueError("Extension item metadata disagrees with its form.")
            mapped.append(qid)
    if len(mapped) != len(set(mapped)) or set(mapped) != set(by_id):
        raise ValueError("Every extension item must belong to exactly one form.")


def ready_for_extension(a, state, parents, threshold):
    if (
        a["activity_id"] in state["completed_activities"]
        or a["lesson_id"] not in state["completed_lessons"]
    ):
        return False
    skill = a["skill_id"]
    if any(
        not state["skills"][p]["has_evidence"]
        or state["skills"][p]["mastery"] + 1e-12 < threshold
        for p in parents.get(skill, [])
    ):
        return False
    evidence = state["skills"][skill]
    if a["activity_type"] == "challenge":
        return (
            evidence["evidence_count"] >= 4 and evidence["mastery"] + 1e-12 >= threshold
        )
    return (
        sum(
            skill in r.get("skill_scores", {}) and r["activity_type"] == "practice"
            for r in state["attempt_history"]
        )
        >= 2
    )
