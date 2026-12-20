"""Content validation — Phase 2/3.

Validates the curriculum/content bank only. Does NOT score answers,
update learner state, or decide eligibility. Contract v1.2.0.
"""

from __future__ import annotations

from decimal import Decimal, InvalidOperation
import math

from src.common.constants import PREREQUISITES, SKILL_IDS

VALID_SKILLS = set(SKILL_IDS)
VALID_ASSESSMENT_TYPES = {"diagnostic", "practice", "final"}
VALID_QUESTION_TYPES = {"mcq", "numeric", "code_trace"}


def _err(errors: list[dict], code: str, message: str) -> None:
    errors.append({"code": code, "message": message})


def _is_nonempty_str(value) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _is_int_in_range(value, low: int, high: int) -> bool:
    return not isinstance(value, bool) and isinstance(value, int) and low <= value <= high


def _is_positive_number(value) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
        and value > 0
    )


def _is_str_list(value, *, non_empty: bool = False) -> bool:
    if not isinstance(value, list):
        return False
    if non_empty and not value:
        return False
    return all(_is_nonempty_str(item) for item in value)


def _is_finite_decimal(value) -> bool:
    if isinstance(value, bool) or value is None:
        return False
    try:
        dec = Decimal(str(value).strip())
    except (InvalidOperation, ValueError, AttributeError):
        return False
    return dec.is_finite()


def _validate_required_str_fields(
    item: dict,
    fields: tuple[str, ...],
    label: str,
    errors: list[dict],
) -> None:
    for field in fields:
        if not _is_nonempty_str(item.get(field)):
            _err(errors, "MISSING_FIELD", f"{label} is missing or has invalid {field}")


def _validate_topics(
    topics: list,
    errors: list[dict],
    unique_id,
) -> tuple[dict[str, dict], set[str]]:
    topic_by_id: dict[str, dict] = {}
    skill_ids: set[str] = set()
    for idx, t in enumerate(topics):
        if not isinstance(t, dict):
            _err(errors, "INVALID_TYPE", f"Topic at index {idx} must be a dictionary")
            continue
        tid = t.get("topic_id")
        unique_id("topic", tid, "topics")
        if _is_nonempty_str(tid):
            topic_by_id[tid] = t
        _validate_required_str_fields(
            t, ("topic_id", "name", "description"), f"Topic {tid!r}", errors
        )
        skill = t.get("skill_id")
        if skill not in VALID_SKILLS:
            _err(errors, "UNKNOWN_SKILL",
                 f"Topic {tid} references unknown skill {skill}")
        elif skill in skill_ids:
            _err(errors, "DUPLICATE_SKILL",
                 f"Topic {tid} duplicates skill {skill}")
        else:
            skill_ids.add(skill)
        if not _is_int_in_range(t.get("difficulty"), 1, 3):
            _err(errors, "INVALID_DIFFICULTY",
                 f"Topic {tid} has difficulty {t.get('difficulty')!r}")
        prereqs = t.get("prerequisites")
        if not _is_str_list(prereqs):
            _err(errors, "INVALID_FIELD",
                 f"Topic {tid} has invalid prerequisites {prereqs!r}")
        else:
            for p in prereqs:
                if p not in VALID_SKILLS:
                    _err(errors, "UNKNOWN_PREREQUISITE",
                         f"Topic {tid} depends on unknown skill {p}")
                if p == skill:
                    _err(errors, "SELF_PREREQUISITE",
                         f"Topic {tid} skill {skill} depends on itself")
        if not _is_str_list(t.get("learning_objectives"), non_empty=True):
            _err(errors, "MISSING_FIELD",
                 f"Topic {tid} must include non-empty learning_objectives")
    return topic_by_id, skill_ids


def _validate_prerequisites(
    prerequisite_map: dict,
    topic_by_id: dict[str, dict],
    errors: list[dict],
) -> None:
    if set(prerequisite_map) != VALID_SKILLS:
        _err(errors, "PREREQUISITE_COVERAGE",
             f"Prerequisite map keys {sorted(prerequisite_map)} do not match skills {sorted(VALID_SKILLS)}")

    for skill, prereqs in prerequisite_map.items():
        if skill not in VALID_SKILLS:
            _err(errors, "UNKNOWN_SKILL",
                 f"Prerequisite map references unknown skill {skill}")
            continue
        if not _is_str_list(prereqs):
            _err(errors, "INVALID_FIELD",
                 f"Prerequisites for {skill} must be a list of skill IDs")
            continue
        if len(set(prereqs)) != len(prereqs):
            _err(errors, "DUPLICATE_PREREQUISITE",
                 f"Skill {skill} has duplicate prerequisites: {prereqs}")
        for p in prereqs:
            if p not in VALID_SKILLS:
                _err(errors, "UNKNOWN_PREREQUISITE",
                     f"Skill {skill} depends on unknown skill {p}")
            if p == skill:
                _err(errors, "SELF_PREREQUISITE",
                     f"Skill {skill} depends on itself")

    # Cycle detection (DFS)
    visiting: set[str] = set()
    visited: set[str] = set()

    def _visit(skill: str, path: list[str]) -> None:
        if skill in visited:
            return
        if skill in visiting:
            _err(errors, "CIRCULAR_PREREQUISITE",
                 f"Circular prerequisite: {' -> '.join(path + [skill])}")
            return
        visiting.add(skill)
        deps = prerequisite_map.get(skill, [])
        if isinstance(deps, list):
            for p in deps:
                if isinstance(p, str):
                    _visit(p, path + [skill])
        visiting.discard(skill)
        visited.add(skill)

    for skill in prerequisite_map:
        _visit(skill, [])

    # Consistency between topics, prerequisite_map, and canonical PREREQUISITES
    canonical = {k: list(v) for k, v in PREREQUISITES.items()}
    normalized_map = {
        k: list(v) for k, v in prerequisite_map.items() if isinstance(v, list)
    }
    if normalized_map != canonical:
        _err(errors, "PREREQUISITE_MISMATCH",
             "prerequisite_map does not match canonical PREREQUISITES constant")

    for tid, t in topic_by_id.items():
        skill = t.get("skill_id")
        topic_prereqs = t.get("prerequisites")
        if (
            skill in prerequisite_map
            and isinstance(topic_prereqs, list)
            and isinstance(prerequisite_map[skill], list)
            and list(topic_prereqs) != list(prerequisite_map[skill])
        ):
            _err(errors, "PREREQUISITE_MISMATCH",
                 f"Topic {tid} prerequisites {topic_prereqs} differ from prerequisite_map[{skill}] {prerequisite_map[skill]}")


def _validate_lessons(
    lessons: list,
    topic_by_id: dict[str, dict],
    skill_ids: set[str],
    exercise_by_id: dict[str, dict],
    errors: list[dict],
    unique_id,
) -> dict[str, dict]:
    lesson_by_id: dict[str, dict] = {}
    for idx, le in enumerate(lessons):
        if not isinstance(le, dict):
            _err(errors, "INVALID_TYPE", f"Lesson at index {idx} must be a dictionary")
            continue
        lid = le.get("lesson_id")
        unique_id("lesson", lid, "lessons")
        if _is_nonempty_str(lid):
            lesson_by_id[lid] = le
        _validate_required_str_fields(
            le, ("lesson_id", "title", "content"), f"Lesson {lid!r}", errors
        )
        tid = le.get("topic_id")
        skill = le.get("skill_id")
        if tid not in topic_by_id:
            _err(errors, "UNKNOWN_TOPIC",
                 f"Lesson {lid} references unknown topic {tid}")
        if skill not in skill_ids:
            _err(errors, "UNKNOWN_SKILL",
                 f"Lesson {lid} references unknown skill {skill}")
        if tid in topic_by_id and skill != topic_by_id[tid].get("skill_id"):
            _err(errors, "SKILL_TOPIC_MISMATCH",
                 f"Lesson {lid} skill {skill} does not match topic {tid} skill {topic_by_id[tid].get('skill_id')}")
        if not _is_int_in_range(le.get("difficulty"), 1, 3):
            _err(errors, "INVALID_DIFFICULTY",
                 f"Lesson {lid} has difficulty {le.get('difficulty')!r}")
        if not _is_positive_number(le.get("estimated_minutes")):
            _err(errors, "INVALID_ESTIMATED_MINUTES",
                 f"Lesson {lid} has invalid estimated_minutes {le.get('estimated_minutes')!r}")
        if not _is_str_list(le.get("learning_objectives"), non_empty=True):
            _err(errors, "MISSING_FIELD",
                 f"Lesson {lid} must include non-empty learning_objectives")
        examples = le.get("examples")
        if not isinstance(examples, list) or not examples:
            _err(errors, "MISSING_FIELD", f"Lesson {lid} must include non-empty examples")
        else:
            for ex_idx, example in enumerate(examples):
                if (
                    not isinstance(example, dict)
                    or not _is_nonempty_str(example.get("code"))
                    or not _is_nonempty_str(example.get("explanation"))
                ):
                    _err(errors, "INVALID_FIELD",
                         f"Lesson {lid} example[{ex_idx}] must include code and explanation")
        related = le.get("related_exercises")
        if not _is_str_list(related):
            _err(errors, "INVALID_FIELD",
                 f"Lesson {lid} related_exercises must be a list of exercise IDs")
        else:
            if len(set(related)) != len(related):
                _err(errors, "DUPLICATE_REFERENCE",
                     f"Lesson {lid} has duplicate related_exercises: {related}")
            for ex_id in related:
                if ex_id not in exercise_by_id:
                    _err(errors, "UNKNOWN_EXERCISE",
                         f"Lesson {lid} references unknown exercise {ex_id}")
                elif exercise_by_id[ex_id].get("lesson_id") != lid:
                    _err(errors, "EXERCISE_LESSON_MISMATCH",
                         f"Lesson {lid} lists {ex_id}, whose lesson_id is {exercise_by_id[ex_id].get('lesson_id')}")
    return lesson_by_id


def _validate_exercises(
    exercises: list,
    topic_by_id: dict[str, dict],
    lesson_by_id: dict[str, dict],
    skill_ids: set[str],
    practice_q_by_id: dict[str, dict],
    errors: list[dict],
    unique_id,
) -> None:
    for idx, e in enumerate(exercises):
        if not isinstance(e, dict):
            _err(errors, "INVALID_TYPE", f"Exercise at index {idx} must be a dictionary")
            continue
        eid = e.get("exercise_id")
        unique_id("exercise", eid, "exercises")
        _validate_required_str_fields(
            e, ("exercise_id", "title", "description"), f"Exercise {eid!r}", errors
        )
        lid = e.get("lesson_id")
        tid = e.get("topic_id")
        skill = e.get("skill_id")
        if lid not in lesson_by_id:
            _err(errors, "UNKNOWN_LESSON",
                 f"Exercise {eid} references unknown lesson {lid}")
        if tid not in topic_by_id:
            _err(errors, "UNKNOWN_TOPIC",
                 f"Exercise {eid} references unknown topic {tid}")
        if skill not in skill_ids:
            _err(errors, "UNKNOWN_SKILL",
                 f"Exercise {eid} references unknown skill {skill}")
        if tid in topic_by_id and skill != topic_by_id[tid].get("skill_id"):
            _err(errors, "SKILL_TOPIC_MISMATCH",
                 f"Exercise {eid} skill {skill} does not match topic {tid} skill {topic_by_id[tid].get('skill_id')}")
        if lid in lesson_by_id:
            lesson = lesson_by_id[lid]
            if tid != lesson.get("topic_id") or skill != lesson.get("skill_id"):
                _err(errors, "EXERCISE_LESSON_MISMATCH",
                     f"Exercise {eid} topic/skill ({tid}/{skill}) disagrees with lesson {lid} ({lesson.get('topic_id')}/{lesson.get('skill_id')})")
            related = lesson.get("related_exercises")
            if isinstance(related, list) and eid not in related:
                _err(errors, "EXERCISE_LESSON_MISMATCH",
                     f"Exercise {eid} references lesson {lid} but is missing from its related_exercises")
        if not _is_int_in_range(e.get("difficulty"), 1, 3):
            _err(errors, "INVALID_DIFFICULTY",
                 f"Exercise {eid} has difficulty {e.get('difficulty')!r}")
        if e.get("activity_type") != "practice":
            _err(errors, "INVALID_ACTIVITY_TYPE",
                 f"Exercise {eid} has activity_type {e.get('activity_type')!r}, expected 'practice'")
        if not _is_positive_number(e.get("estimated_minutes")):
            _err(errors, "INVALID_ESTIMATED_MINUTES",
                 f"Exercise {eid} has invalid estimated_minutes {e.get('estimated_minutes')!r}")
        if not _is_str_list(e.get("tags"), non_empty=True):
            _err(errors, "MISSING_FIELD", f"Exercise {eid} must include non-empty tags")
        if not isinstance(e.get("completion_criteria"), dict):
            _err(errors, "INVALID_FIELD",
                 f"Exercise {eid} completion_criteria must be a dictionary")

        qids = e.get("question_ids")
        if not _is_str_list(qids, non_empty=True):
            _err(errors, "MISSING_FIELD",
                 f"Exercise {eid} must include non-empty question_ids")
        else:
            if len(set(qids)) != len(qids):
                _err(errors, "DUPLICATE_REFERENCE",
                     f"Exercise {eid} has duplicate question_ids: {qids}")
            for qid in qids:
                q = practice_q_by_id.get(qid)
                if q is None:
                    _err(errors, "UNKNOWN_QUESTION",
                         f"Exercise {eid} references nonexistent practice question {qid}")
                else:
                    if q.get("skill_id") != skill or q.get("topic_id") != tid:
                        _err(errors, "QUESTION_SKILL_MISMATCH",
                             f"Exercise {eid} ({tid}/{skill}) references question {qid} ({q.get('topic_id')}/{q.get('skill_id')})")


def _validate_questions(
    questions: dict,
    exercises: list,
    topic_by_id: dict[str, dict],
    skill_ids: set[str],
    errors: list[dict],
    unique_id,
) -> None:
    if set(questions) != VALID_ASSESSMENT_TYPES:
        missing = sorted(VALID_ASSESSMENT_TYPES - set(questions))
        if missing:
            _err(errors, "MISSING_ASSESSMENT_BANK",
                 f"Missing question banks: {', '.join(missing)}")

    seen_texts: dict[str, str] = {}
    for bank, qs in questions.items():
        if bank not in VALID_ASSESSMENT_TYPES:
            _err(errors, "UNKNOWN_ASSESSMENT_TYPE", f"Unknown question bank {bank!r}")
            continue
        if not isinstance(qs, list) or not qs:
            _err(errors, "EMPTY_QUESTION_BANK",
                 f"Question bank {bank!r} must be a non-empty list")
            continue
        for idx, q in enumerate(qs):
            if not isinstance(q, dict):
                _err(errors, "INVALID_TYPE",
                     f"Question at index {idx} in {bank} bank must be a dictionary")
                continue
            qid = q.get("question_id")
            unique_id("question", qid, f"{bank} bank")
            if q.get("assessment_type") != bank:
                _err(errors, "WRONG_ASSESSMENT_TYPE",
                     f"Question {qid} has assessment_type {q.get('assessment_type')!r} in {bank} bank")
            tid = q.get("topic_id")
            skill = q.get("skill_id")
            if tid not in topic_by_id:
                _err(errors, "UNKNOWN_TOPIC",
                     f"Question {qid} references unknown topic {tid}")
            if skill not in skill_ids:
                _err(errors, "UNKNOWN_SKILL",
                     f"Question {qid} references unknown skill {skill}")
            if tid in topic_by_id and skill != topic_by_id[tid].get("skill_id"):
                _err(errors, "SKILL_TOPIC_MISMATCH",
                     f"Question {qid} skill {skill} does not match topic {tid} skill {topic_by_id[tid].get('skill_id')}")
            if not _is_int_in_range(q.get("difficulty"), 1, 3):
                _err(errors, "INVALID_DIFFICULTY",
                     f"Question {qid} has difficulty {q.get('difficulty')!r}")
            qtype = q.get("question_type")
            if qtype not in VALID_QUESTION_TYPES:
                _err(errors, "UNKNOWN_QUESTION_TYPE",
                     f"Question {qid} has question_type {qtype!r}")
            _validate_required_str_fields(
                q, ("question_id", "question_text", "explanation"), f"Question {qid!r}", errors
            )
            if not _is_str_list(q.get("tags"), non_empty=True):
                _err(errors, "MISSING_FIELD", f"Question {qid} must include non-empty tags")

            ans = q.get("correct_answer")
            valid_ans = (
                _is_nonempty_str(ans)
                or (
                    not isinstance(ans, bool)
                    and isinstance(ans, (int, float))
                    and math.isfinite(float(ans))
                )
            )
            if not valid_ans:
                _err(errors, "MISSING_ANSWER",
                     f"Question {qid} has missing or invalid correct_answer {ans!r}")

            points = q.get("points")
            if not _is_positive_number(points):
                _err(errors, "INVALID_POINTS",
                     f"Question {qid} has points {points!r}")

            if qtype == "mcq":
                options = q.get("options")
                if not _is_str_list(options, non_empty=True) or len(options) < 2:
                    _err(errors, "INVALID_MCQ_OPTIONS",
                         f"Question {qid} MCQ options must contain at least 2 non-empty strings")
                elif len(set(options)) != len(options):
                    _err(errors, "INVALID_MCQ_OPTIONS",
                         f"Question {qid} MCQ options contain duplicates")
                elif ans not in options:
                    _err(errors, "MCQ_ANSWER_NOT_IN_OPTIONS",
                         f"Question {qid} correct_answer {ans!r} not in options")
            elif qtype == "numeric" and valid_ans and not _is_finite_decimal(ans):
                _err(errors, "INVALID_NUMERIC_ANSWER",
                     f"Numeric question {qid} has non-numeric correct_answer {ans!r}")
            elif qtype == "code_trace":
                if not _is_nonempty_str(q.get("code")):
                    _err(errors, "MISSING_FIELD", f"Code-trace question {qid} must include non-empty code")
                output_type = q.get("output_type")
                if output_type not in (None, "text", "number"):
                    _err(errors, "INVALID_OUTPUT_TYPE", f"Question {qid} has an unknown code-trace output type")
                elif output_type == "text" and not _is_nonempty_str(ans):
                    _err(errors, "INVALID_TEXT_ANSWER", f"Question {qid} requires a text answer key")
                elif output_type == "number" and not _is_finite_decimal(ans):
                    _err(errors, "INVALID_NUMERIC_ANSWER", f"Question {qid} requires a numeric answer key")

            text_key = " ".join(
                (str(q.get("question_text", "")) + " || "
                 + str(q.get("code", ""))).split()).strip().lower()
            if text_key in seen_texts:
                _err(errors, "QUESTION_REUSED_ACROSS_BANKS",
                     f"Question {qid} reuses the exact content of {seen_texts[text_key]}")
            else:
                seen_texts[text_key] = str(qid)

    # Every practice question must belong to exactly one exercise
    pr_to_exercise: dict[str, list[str]] = {}
    for e in exercises:
        if not isinstance(e, dict):
            continue
        qids = e.get("question_ids")
        eid = e.get("exercise_id")
        if isinstance(qids, list) and _is_nonempty_str(eid):
            for qid in qids:
                if isinstance(qid, str):
                    pr_to_exercise.setdefault(qid, []).append(eid)
    practice_qs = questions.get("practice", [])
    if isinstance(practice_qs, list):
        for q in practice_qs:
            if not isinstance(q, dict) or not _is_nonempty_str(q.get("question_id")):
                continue
            qid = q["question_id"]
            owners = pr_to_exercise.get(qid, [])
            if len(owners) != 1:
                _err(errors, "PRACTICE_QUESTION_MAPPING",
                     f"Practice question {qid} belongs to {len(owners)} exercises {owners}, expected exactly 1")


def validate_content(topics, lessons, exercises, questions, prerequisite_map):
    """Validate all curriculum and assessment content.

    questions: dict mapping assessment_type -> list of question dicts.
    Returns {"valid": bool, "errors": [{"code", "message"}], "warnings": []}.
    Does not raise for ordinary content errors; malformed input types
    may raise TypeError.
    """
    if not isinstance(topics, list) or not isinstance(lessons, list) \
            or not isinstance(exercises, list) or not isinstance(questions, dict) \
            or not isinstance(prerequisite_map, dict):
        raise TypeError("validate_content received malformed input types")
    errors: list[dict] = []
    warnings: list[str] = []

    seen: dict[str, str] = {}

    def _unique(kind: str, value, where: str) -> None:
        if not _is_nonempty_str(value):
            _err(errors, "MISSING_ID", f"{where} has missing or invalid ID {value!r}")
            return
        if value in seen:
            _err(errors, "DUPLICATE_ID",
                 f"{kind} ID {value} in {where} duplicates {seen[value]}")
        else:
            seen[value] = f"{kind} {where}"

    exercise_by_id = {
        e["exercise_id"]: e
        for e in exercises
        if isinstance(e, dict) and _is_nonempty_str(e.get("exercise_id"))
    }
    practice_list = questions.get("practice")
    practice_q_by_id = {
        q["question_id"]: q
        for q in (practice_list if isinstance(practice_list, list) else [])
        if isinstance(q, dict) and _is_nonempty_str(q.get("question_id"))
    }

    topic_by_id, skill_ids = _validate_topics(topics, errors, _unique)
    _validate_prerequisites(prerequisite_map, topic_by_id, errors)
    lesson_by_id = _validate_lessons(
        lessons, topic_by_id, skill_ids, exercise_by_id, errors, _unique
    )
    _validate_exercises(
        exercises, topic_by_id, lesson_by_id, skill_ids, practice_q_by_id, errors, _unique
    )
    _validate_questions(
        questions, exercises, topic_by_id, skill_ids, errors, _unique
    )

    return {"valid": len(errors) == 0, "errors": errors, "warnings": warnings}


def validate_student_payload(payload) -> dict:
    """Fail if a student-facing payload contains the answer key.

    Returns {"valid": bool, "errors": [...]}. Used by tests and by
    content_bank.get_student_question(s) as a self-check.
    """
    errors: list[dict] = []

    def _walk(obj, where: str) -> None:
        if isinstance(obj, dict):
            for key in ("correct_answer", "explanation"):
                if key in obj:
                    _err(errors, "ANSWER_KEY_LEAKED",
                         "Answer key leaked into student-facing question view")
                    return
            for k, v in obj.items():
                _walk(v, f"{where}.{k}")
        elif isinstance(obj, list):
            for i, v in enumerate(obj):
                _walk(v, f"{where}[{i}]")

    _walk(payload, "payload")
    return {"valid": len(errors) == 0, "errors": errors}
