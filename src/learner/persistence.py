"""Atomic JSON persistence and strict schema validation for learner state (schema v1.3.0)."""

from __future__ import annotations

from copy import deepcopy
import json
import math
from numbers import Real
import os
from pathlib import Path
import tempfile
import sqlite3
from hashlib import sha256
from uuid import uuid4
from contextlib import contextmanager

from src.common.constants import (
    ASSESSMENT_IDS,
    DIAGNOSTIC_ASSESSMENT_ID,
    EXERCISE_IDS,
    FINAL_ASSESSMENT_ID,
    FINAL_PASS_THRESHOLD,
    LESSON_IDS,
    MASTERY_PRIOR_ALPHA,
    MASTERY_PRIOR_BETA,
    MASTERY_STATUSES,
    MAX_LEARNING_ACTIVITY_ATTEMPTS,
    SCHEMA_VERSION,
    SKILL_IDS,
)
from src.content.enrichment import extension_index
from src.learner.mastery import mastery_status

_VALID_ACTIVITY_IDS = (
    set(LESSON_IDS)
    | set(EXERCISE_IDS)
    | set(extension_index())
    | {
        DIAGNOSTIC_ASSESSMENT_ID,
        FINAL_ASSESSMENT_ID,
    }
)
_VALID_PRACTICE_ASSESSMENT_IDS = set(ASSESSMENT_IDS["practice"])
_VALID_ATTEMPT_TYPES = {
    "lesson",
    "practice",
    "exercise",
    "diagnostic",
    "final",
    "challenge",
    "checkpoint",
}


def _require_nonbool_number(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be numeric")
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError(f"{name} must be finite")
    return numeric


def _validate_unique_id_list(
    items, allowed: set[str], field: str
) -> list[str]:
    if not isinstance(items, list):
        raise ValueError(f"{field} must be a list")
    for item in items:
        if not isinstance(item, str) or item not in allowed:
            raise ValueError(f"{field} contains invalid ID: {item!r}")
    if len(set(items)) != len(items):
        raise ValueError(f"{field} must not contain duplicate IDs")
    return items


def _validate_skill_entry(skill: str, item: dict) -> None:
    if not isinstance(item, dict):
        raise ValueError(f"Invalid skill state: {skill}")
    for field in ("alpha", "beta", "mastery", "evidence_count", "has_evidence", "mastery_status"):
        if field not in item:
            raise ValueError(f"Skill {skill} is missing {field}")

    alpha = _require_nonbool_number(item["alpha"], f"skills.{skill}.alpha")
    beta = _require_nonbool_number(item["beta"], f"skills.{skill}.beta")
    mastery = _require_nonbool_number(item["mastery"], f"skills.{skill}.mastery")
    if alpha <= 0 or beta <= 0:
        raise ValueError(f"Skill {skill} alpha and beta must be positive")
    if not 0.0 <= mastery <= 1.0:
        raise ValueError(f"Skill {skill} mastery must be between 0.0 and 1.0")

    expected_mastery = alpha / (alpha + beta)
    if not math.isclose(mastery, expected_mastery, rel_tol=0.0, abs_tol=1e-4):
        raise ValueError(
            f"Skill {skill} mastery {mastery} is inconsistent with alpha/(alpha+beta)={expected_mastery}"
        )

    count = item["evidence_count"]
    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
        raise ValueError(f"Skill {skill} evidence_count must be a non-negative integer")

    has_evidence = item["has_evidence"]
    if not isinstance(has_evidence, bool):
        raise ValueError(f"Skill {skill} has_evidence must be boolean")

    status = item["mastery_status"]
    if not has_evidence:
        if count != 0:
            raise ValueError(f"Skill {skill} has_evidence=False requires evidence_count=0")
        if not (
            math.isclose(alpha, MASTERY_PRIOR_ALPHA, rel_tol=0.0, abs_tol=1e-9)
            and math.isclose(beta, MASTERY_PRIOR_BETA, rel_tol=0.0, abs_tol=1e-9)
        ):
            raise ValueError(f"Skill {skill} without evidence must keep Beta prior parameters")
        if status is not None:
            raise ValueError(f"Skill {skill} without evidence must have mastery_status=None")
    else:
        if count < 1:
            raise ValueError(f"Skill {skill} has_evidence=True requires evidence_count >= 1")
        if alpha < MASTERY_PRIOR_ALPHA - 1e-9 or beta < MASTERY_PRIOR_BETA - 1e-9:
            raise ValueError(f"Skill {skill} alpha/beta cannot fall below Beta prior")
        if status not in MASTERY_STATUSES:
            raise ValueError(f"Skill {skill} has invalid mastery_status: {status!r}")
        expected_status = mastery_status(mastery)
        if status != expected_status:
            raise ValueError(
                f"Skill {skill} mastery_status {status!r} disagrees with {expected_status!r}"
            )


def _validate_final_assessment(state: dict) -> None:
    final = state.get("final_assessment")
    course_completed = state.get("course_completed", False)
    if not isinstance(course_completed, bool):
        raise ValueError("course_completed must be boolean")
    if final is None:
        if course_completed:
            raise ValueError("course_completed cannot be True without final_assessment")
        return
    if not isinstance(final, dict):
        raise ValueError("final_assessment must be a dictionary or None")
    if final.get("assessment_id") != FINAL_ASSESSMENT_ID:
        raise ValueError(f"Invalid final assessment_id: {final.get('assessment_id')!r}")

    score = _require_nonbool_number(final.get("score"), "final_assessment.score")
    if not 0.0 <= score <= 1.0:
        raise ValueError("final_assessment.score must be between 0.0 and 1.0")
    percentage = _require_nonbool_number(final.get("percentage"), "final_assessment.percentage")
    if not 0.0 <= percentage <= 100.0 or not math.isclose(
        percentage, score * 100.0, rel_tol=0.0, abs_tol=1e-3
    ):
        raise ValueError("final_assessment.percentage is inconsistent with score")

    passed = final.get("passed")
    if not isinstance(passed, bool):
        raise ValueError("final_assessment.passed must be boolean")
    if passed != (score >= FINAL_PASS_THRESHOLD):
        raise ValueError("final_assessment.passed disagrees with FINAL_PASS_THRESHOLD")

    mode = final.get("mode", "official_final")
    if mode not in {"official_final", "exit_evaluation"}:
        raise ValueError(f"Invalid final_assessment.mode: {mode!r}")

    expected_completed = bool(passed and mode == "official_final")
    if final.get("course_completed") != expected_completed:
        raise ValueError("final_assessment.course_completed is inconsistent")
    if "course_completed" in state and course_completed != expected_completed:
        raise ValueError("course_completed is inconsistent with final_assessment")


def _validate_state(state: dict) -> None:
    if not isinstance(state, dict):
        raise TypeError("learner_state must be a dictionary")
    if state.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"Unsupported schema_version: {state.get('schema_version')}")

    required = {
        "learner_id",
        "curriculum_id",
        "skills",
        "completed_lessons",
        "completed_activities",
        "attempt_history",
        "learning_attempt_count",
    }
    missing = required - set(state)
    if missing:
        raise ValueError(
            f"Invalid learner state; missing fields: {', '.join(sorted(missing))}"
        )
    if not isinstance(state["learner_id"], str) or not state["learner_id"].strip():
        raise ValueError("Invalid learner_id")
    if (
        not isinstance(state["curriculum_id"], str)
        or not state["curriculum_id"].strip()
    ):
        raise ValueError("Invalid curriculum_id")

    skills = state["skills"]
    if not isinstance(skills, dict):
        raise ValueError("Invalid skills object")
    if set(skills) != set(SKILL_IDS):
        raise ValueError(
            f"Learner state skills {sorted(skills)} must match {list(SKILL_IDS)}"
        )
    for skill in SKILL_IDS:
        _validate_skill_entry(skill, skills[skill])

    completed_lessons = _validate_unique_id_list(
        state["completed_lessons"], set(LESSON_IDS), "completed_lessons"
    )
    completed_activities = _validate_unique_id_list(
        state["completed_activities"], _VALID_ACTIVITY_IDS, "completed_activities"
    )
    if not set(completed_lessons).issubset(set(completed_activities)):
        raise ValueError("completed_lessons must be reflected in completed_activities")

    if "completed_exercises" in state:
        completed_exercises = _validate_unique_id_list(
            state["completed_exercises"], set(EXERCISE_IDS), "completed_exercises"
        )
        if not set(completed_exercises).issubset(set(completed_activities)):
            raise ValueError(
                "completed_exercises must be reflected in completed_activities"
            )
    if "completed_practice_assessments" in state:
        _validate_unique_id_list(
            state["completed_practice_assessments"],
            _VALID_PRACTICE_ASSESSMENT_IDS,
            "completed_practice_assessments",
        )

    attempt_history = state["attempt_history"]
    if not isinstance(attempt_history, list):
        raise ValueError("attempt_history must be a list")
    seen_attempt_ids: set[str] = set()
    for idx, entry in enumerate(attempt_history):
        if not isinstance(entry, dict):
            raise ValueError(f"attempt_history[{idx}] must be a dictionary")
        aid = entry.get("attempt_id")
        if not isinstance(aid, str) or not aid.strip():
            raise ValueError(f"attempt_history[{idx}] has invalid attempt_id")
        if aid in seen_attempt_ids:
            raise ValueError(f"Duplicate attempt_id in attempt_history: {aid}")
        seen_attempt_ids.add(aid)
        if entry.get("learner_id") != state["learner_id"]:
            raise ValueError(f"attempt_history[{idx}] learner_id mismatch")
        if entry.get("activity_type") not in _VALID_ATTEMPT_TYPES:
            raise ValueError(f"attempt_history[{idx}] invalid activity_type")
        if entry.get("status") != "submitted":
            raise ValueError(f"attempt_history[{idx}] status must be 'submitted'")

    for field in ("activity_history", "submission_records"):
        if field in state and not isinstance(state[field], list):
            raise ValueError(f"{field} must be a list")
    if "assessment_attempts" in state and not isinstance(
        state["assessment_attempts"], dict
    ):
        raise ValueError("assessment_attempts must be a dictionary")

    count = state["learning_attempt_count"]
    if (
        isinstance(count, bool)
        or not isinstance(count, int)
        or not 0 <= count <= MAX_LEARNING_ACTIVITY_ATTEMPTS
    ):
        raise ValueError(
            f"learning_attempt_count must be an integer between 0 and {MAX_LEARNING_ACTIVITY_ATTEMPTS}"
        )

    learning_status = state.get("learning_status", "active")
    if learning_status not in {"active", "terminated"}:
        raise ValueError(f"Invalid learning_status: {learning_status!r}")
    if learning_status == "terminated":
        reason = state.get("termination_reason")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("Terminated state must include termination_reason")
    else:
        if (
            state.get("termination_reason") is not None
            or state.get("terminated_at") is not None
        ):
            raise ValueError(
                "Active state must not have termination_reason or terminated_at"
            )

    if "preferences" in state or "goals" in state:
        from src.learner.context import with_context

        pref = state.get("preferences", {})
        if not isinstance(pref, dict) or set(pref) - {"pace", "format"}:
            raise ValueError("Invalid learner preferences")
        with_context(
            state,
            state.get("goals", []),
            pref.get("pace", "no preference"),
            pref.get("format", "no preference"),
        )
    if state.get("onboarding", "diagnostic") not in ("diagnostic", "default"):
        raise ValueError("Invalid onboarding mode")
    if "educator_audit" in state:
        from src.learner.oversight import validate_audit

        validate_audit(state["educator_audit"], len(attempt_history))
    _validate_final_assessment(state)


@contextmanager
def write_guard(directory):
    # The local coordinator contains no learner rows. SQLite provides a real
    # cross-process lock and releases it if a writer dies.
    conn = sqlite3.connect(str(Path(directory) / ".state-writes.sqlite3"), timeout=10)
    try:
        conn.execute("BEGIN IMMEDIATE")
        yield
        conn.commit()
    finally:
        conn.close()


def _destination_token(path):
    return sha256(os.fsencode(os.path.normcase(str(Path(path).resolve())))).hexdigest()


def save_learner_state(learner_state: dict, file_path: str | os.PathLike) -> None:
    """Validate and atomically save state; persisted submissions become feedback-eligible."""
    from src.learner.state import migrate_state

    learner_state = migrate_state(learner_state)
    _validate_state(learner_state)
    destination = Path(file_path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with write_guard(destination.parent):
        expected = learner_state.get("persistence", {}).get("revision")
        source = learner_state.get("persistence", {}).get("source_token")
        if expected is not None and (source is None or source == _destination_token(destination)):
            raw = destination.read_bytes() if destination.exists() else b""
            current = json.loads(raw) if raw else {}
            revision = current.get("persistence", {}).get("revision") or (
                "legacy-" + sha256(raw).hexdigest() if raw else "absent"
            )
            if revision != expected:
                raise ValueError("The learner record changed. Refresh and retry.")
        _write_payload(learner_state, destination)


def _write_payload(learner_state, destination):
    payload = deepcopy(learner_state)
    for record in payload.get("submission_records", []):
        record["persisted"] = True
    payload["persistence"] = {
        "schema_version": SCHEMA_VERSION,
        "persisted": True,
        "revision": uuid4().hex,
    }

    fd, temp_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=str(destination.parent)
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_name, destination)
    except Exception:
        try:
            os.unlink(temp_name)
        except OSError:
            pass
        raise


def load_learner_state(file_path: str | os.PathLike) -> dict:
    """Load and validate a persisted learner state."""
    path = Path(file_path).expanduser()
    if not path.exists():
        raise FileNotFoundError(str(path))
    try:
        raw = path.read_bytes()
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid learner-state JSON: {exc}") from exc
    if (
        payload.get("schema_version") == "1.2.0"
        and payload.get("persistence", {}).get("schema_version") == "1.2.0"
    ):
        payload["schema_version"] = SCHEMA_VERSION
        payload["persistence"]["schema_version"] = SCHEMA_VERSION
    _validate_state(payload)
    if (
        payload.get("persistence", {}).get("schema_version") != SCHEMA_VERSION
        or payload.get("persistence", {}).get("persisted") is not True
    ):
        raise ValueError("Learner state is not a verified persisted record")
    payload["persistence"].setdefault("revision", "legacy-" + sha256(raw).hexdigest())
    payload["persistence"]["source_token"] = _destination_token(path)
    return payload
