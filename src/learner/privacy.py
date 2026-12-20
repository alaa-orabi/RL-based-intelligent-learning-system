"""Data-minimised export, erasure and nonpunitive engagement indicators."""

from pathlib import Path
from copy import deepcopy
from functools import lru_cache
import re
from src.content.content_bank import get_internal_question

NOTICE = (
    "This local learning prototype uses pseudonymous codes and minimal progress data. "
    "It does not diagnose learning disabilities or make high-stakes decisions. "
    "An educator can review and override recommendations."
)


def engagement_flag(answers):
    if not answers:
        return None
    values = [
        str(v).strip().casefold() if v is not None else "" for v in answers.values()
    ]
    if not any(values):
        return "BLANK_SET"
    if len(values) > 1 and len(set(values)) == 1:
        return "IDENTICAL_SET"
    return None


@lru_cache(maxsize=128)
def _question(qid):
    return get_internal_question(qid)


def bounded_answers(answers):
    """Keep valid course responses; discard unrelated free text."""
    if answers is None:
        return None
    result = {}
    for qid, value in answers.items():
        q = _question(qid)
        if value is None or not str(value).strip():
            result[qid] = None
            continue
        token = " ".join(str(value).strip().split())
        options = q.get("options", []) if q["question_type"] == "mcq" else []
        allowed = next(
            (
                x
                for x in [*options, q["correct_answer"]]
                if str(x).casefold() == token.casefold()
            ),
            None,
        )
        if allowed is not None:
            result[qid] = value if len(str(value)) <= 80 else allowed
        elif (
            len(token) <= 12
            and sum(c.isdigit() for c in token) <= 6
            and re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", token)
        ):
            result[qid] = value
        else:
            result[qid] = "[other response]"
    return result


def export_learner_data(state):
    keys = (
        "schema_version",
        "learner_id",
        "curriculum_id",
        "skills",
        "completed_lessons",
        "completed_exercises",
        "completed_activities",
        "learning_status",
        "learning_attempt_count",
        "course_completed",
        "termination_reason",
        "final_assessment",
        "preferences",
        "goals",
        "onboarding",
        "educator_audit",
        "quality_flags",
    )
    result = {k: deepcopy(state[k]) for k in keys if k in state}
    result["attempts"] = [
        {
            key: deepcopy(a[key])
            for key in (
                "attempt_id",
                "activity_id",
                "activity_type",
                "created_at",
                "skill_scores",
                "mastery_after",
                "engagement_flag",
            )
            if key in a
        }
        for a in state.get("attempt_history", [])
    ]
    return result


def delete_learner_data(learner_id, directory):
    from src.learner.persistence import load_learner_state, write_guard

    if not isinstance(learner_id, str) or not re.fullmatch(
        r"[a-zA-Z0-9_-]{1,64}", learner_id
    ):
        raise ValueError("Invalid learner code.")
    directory = Path(directory)
    if not directory.is_dir():
        return False
    with write_guard(directory):
        for path in directory.glob("*_state.json"):
            if path.name.casefold() != f"{learner_id}_state.json".casefold():
                continue
            if (
                path.is_symlink()
                or load_learner_state(path)["learner_id"].casefold()
                != learner_id.casefold()
            ):
                raise ValueError("File and learner code do not match.")
            path.unlink()
            return True
    return False
