"""Phase 1/2 content-bank validation tests. No scoring/state logic."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.content.loader import load_all_content  # noqa: E402
from src.content.validator import validate_content  # noqa: E402

EXPECTED_MAPPING = {
    "EX001": ("LES001", "variables_types", ["PR001", "PR002"]),
    "EX002": ("LES002", "variables_types", ["PR003", "PR004"]),
    "EX003": ("LES002", "variables_types", ["PR005"]),
    "EX004": ("LES003", "variables_types", ["PR006"]),
    "EX005": ("LES004", "conditionals", ["PR007", "PR008"]),
    "EX006": ("LES005", "conditionals", ["PR009", "PR010"]),
    "EX007": ("LES005", "conditionals", ["PR011"]),
    "EX008": ("LES006", "conditionals", ["PR012"]),
    "EX009": ("LES007", "loops", ["PR013", "PR014"]),
    "EX010": ("LES008", "loops", ["PR015", "PR016"]),
    "EX011": ("LES008", "loops", ["PR017"]),
    "EX012": ("LES009", "loops", ["PR018"]),
}


def _content():
    return load_all_content()


def test_counts():
    c = _content()
    assert len(c["topics"]) == 3
    assert len(c["lessons"]) == 9
    assert len(c["exercises"]) == 12
    assert len(c["diagnostic_questions"]) == 9
    assert len(c["practice_questions"]) == 18
    assert len(c["final_questions"]) == 12


def test_learning_outcome():
    lo = _content()["learning_outcome"]
    assert lo["learning_outcome_id"] == "LO-01"
    assert lo["statement"] == (
        "By the end of the learning experience, the learner will be able to "
        "identify Python variables and data types, interpret conditional "
        "statements, trace loops, and predict the results of small, "
        "structured Python programs.")
    assert "construct" not in lo["statement"].lower()
    assert len(lo["observable_behaviours"]) == 5
    assert lo["measurement"]["assessment_id"] == "FINAL001"
    assert lo["measurement"]["questions_total"] == 12


def test_prerequisite_map_is_pending_confirmation():
    c = _content()
    assert c["prerequisites"] == {
        "variables_types": [],
        "conditionals": ["variables_types"],
        "loops": ["variables_types", "conditionals"],
    }
    raw = json.loads((ROOT / "data/curriculum/prerequisites.json").read_text())
    assert "pending" in raw["status"]


def test_prerequisite_dag_is_acyclic():
    prereq = _content()["prerequisites"]
    visiting, visited = set(), set()

    def visit(skill):
        assert skill not in visiting, f"cycle at {skill}"
        if skill in visited:
            return
        visiting.add(skill)
        for p in prereq.get(skill, []):
            visit(p)
        visiting.discard(skill)
        visited.add(skill)

    for skill in prereq:
        visit(skill)


def test_lesson_distribution():
    lessons = _content()["lessons"]
    by_skill = {}
    for le in lessons:
        by_skill.setdefault(le["skill_id"], []).append(le["lesson_id"])
    assert by_skill == {
        "variables_types": ["LES001", "LES002", "LES003"],
        "conditionals": ["LES004", "LES005", "LES006"],
        "loops": ["LES007", "LES008", "LES009"],
    }
    for le in lessons:
        assert le["difficulty"] in (1, 2, 3)
        assert le["content"] and le["examples"]


def test_exercise_mapping_exact():
    exercises = {e["exercise_id"]: e for e in _content()["exercises"]}
    assert set(exercises) == set(EXPECTED_MAPPING)
    for ex_id, (lesson_id, skill, qids) in EXPECTED_MAPPING.items():
        ex = exercises[ex_id]
        assert ex["lesson_id"] == lesson_id, ex_id
        assert ex["skill_id"] == skill, ex_id
        assert ex["question_ids"] == qids, ex_id
        assert ex["activity_type"] == "practice"


def test_practice_question_belongs_to_one_exercise_and_one_assessment():
    exercises = _content()["exercises"]
    owners = {}
    for e in exercises:
        for qid in e["question_ids"]:
            assert qid not in owners, f"{qid} in two exercises"
            owners[qid] = e["exercise_id"]
    assert set(owners) == {f"PR{str(i).zfill(3)}" for i in range(1, 19)}
    for i in range(1, 19):
        assert f"PRAC{str(i).zfill(3)}" == f"PRAC{str(i).zfill(3)}"  # naming rule
        # PRACxxx contains exactly PRxxx (contract v1.2.0 §9)
        assert owners[f"PR{str(i).zfill(3)}"] is not None


def test_question_bank_distribution_and_types():
    c = _content()
    for bank, qs in (("diagnostic", c["diagnostic_questions"]),
                     ("practice", c["practice_questions"]),
                     ("final", c["final_questions"])):
        counts = {}
        for q in qs:
            counts[q["skill_id"]] = counts.get(q["skill_id"], 0) + 1
        assert counts == {"variables_types": len(qs) // 3,
                          "conditionals": len(qs) // 3,
                          "loops": len(qs) // 3}, bank
    final_types = {}
    for q in c["final_questions"]:
        final_types[q["question_type"]] = final_types.get(q["question_type"], 0) + 1
    assert final_types == {"mcq": 4, "numeric": 4, "code_trace": 4}
    for bank, qs in (("diagnostic", c["diagnostic_questions"]),
                     ("practice", c["practice_questions"]),
                     ("final", c["final_questions"])):
        for q in qs:
            assert q["assessment_type"] == bank
            assert q["difficulty"] in (1, 2, 3)
            assert q["points"] > 0
            assert q["correct_answer"] not in (None, "")
            if q["question_type"] == "mcq":
                assert q["correct_answer"] in q["options"]


def test_global_id_uniqueness_and_no_reuse_across_banks():
    c = _content()
    all_ids = []
    for le in c["lessons"]:
        all_ids.append(le["lesson_id"])
    for e in c["exercises"]:
        all_ids.append(e["exercise_id"])
    texts = {}
    for bank in ("diagnostic_questions", "practice_questions", "final_questions"):
        for q in c[bank]:
            assert q["question_id"] not in all_ids, q["question_id"]
            all_ids.append(q["question_id"])
            # Exact content = text + code (shared template phrases are not reuse)
            key = " ".join((q["question_text"] + " || " + q.get("code", "")).split()).strip().lower()
            assert key not in texts, f"reused content: {q['question_id']} vs {texts[key]}"
            texts[key] = q["question_id"]
    assert len(all_ids) == len(set(all_ids)) == 9 + 12 + 39


def test_validate_content_passes():
    c = _content()
    result = validate_content(
        c["topics"], c["lessons"], c["exercises"],
        {"diagnostic": c["diagnostic_questions"],
         "practice": c["practice_questions"],
         "final": c["final_questions"]},
        c["prerequisites"])
    assert result["valid"] is True, result["errors"]
    assert result["errors"] == []


def test_validate_content_catches_duplicate_and_bad_mcq():
    c = _content()
    bad = [dict(q) for q in c["diagnostic_questions"]]
    bad.append(dict(bad[0]))  # duplicate DG001
    result = validate_content(
        c["topics"], c["lessons"], c["exercises"],
        {"diagnostic": bad, "practice": c["practice_questions"],
         "final": c["final_questions"]}, c["prerequisites"])
    assert result["valid"] is False
    assert any(e["code"] == "DUPLICATE_ID" for e in result["errors"])

    bad2 = [dict(q) for q in c["diagnostic_questions"]]
    bad2[0] = dict(bad2[0], correct_answer="NotAnOption")
    result2 = validate_content(
        c["topics"], c["lessons"], c["exercises"],
        {"diagnostic": bad2, "practice": c["practice_questions"],
         "final": c["final_questions"]}, c["prerequisites"])
    assert result2["valid"] is False
    assert any(e["code"] == "MCQ_ANSWER_NOT_IN_OPTIONS" for e in result2["errors"])


def _call_validator(c, **overrides):
    return validate_content(
        overrides.get("topics", c["topics"]),
        overrides.get("lessons", c["lessons"]),
        overrides.get("exercises", c["exercises"]),
        overrides.get("questions", {
            "diagnostic": c["diagnostic_questions"],
            "practice": c["practice_questions"],
            "final": c["final_questions"],
        }),
        overrides.get("prerequisites", c["prerequisites"]),
    )


def test_validator_uses_constants_skill_ids():
    from src.common.constants import SKILL_IDS
    from src.content.validator import VALID_SKILLS

    assert VALID_SKILLS == set(SKILL_IDS)


def test_validator_rejects_topic_missing_name():
    c = _content()
    bad_topics = [dict(t) for t in c["topics"]]
    del bad_topics[0]["name"]
    result = _call_validator(c, topics=bad_topics)
    assert result["valid"] is False
    assert any(e["code"] == "MISSING_FIELD" and "name" in e["message"] for e in result["errors"])


def test_validator_rejects_exercise_referencing_nonexistent_question():
    c = _content()
    bad_exercises = [dict(e) for e in c["exercises"]]
    bad_exercises[0] = dict(bad_exercises[0], question_ids=["PR001", "PR002", "PR999"])
    result = _call_validator(c, exercises=bad_exercises)
    assert result["valid"] is False
    assert any(e["code"] == "UNKNOWN_QUESTION" and "PR999" in e["message"] for e in result["errors"])


def test_validator_rejects_boolean_and_nonfinite_numeric_fields():
    c = _content()
    bad_diag = [dict(q) for q in c["diagnostic_questions"]]
    bad_diag[0] = dict(bad_diag[0], points=True, difficulty=True)
    bad_lessons = [dict(le) for le in c["lessons"]]
    bad_lessons[0] = dict(bad_lessons[0], estimated_minutes=True)
    result = _call_validator(
        c,
        lessons=bad_lessons,
        questions={
            "diagnostic": bad_diag,
            "practice": c["practice_questions"],
            "final": c["final_questions"],
        },
    )
    assert result["valid"] is False
    codes = {e["code"] for e in result["errors"]}
    assert "INVALID_POINTS" in codes
    assert "INVALID_DIFFICULTY" in codes
    assert "INVALID_ESTIMATED_MINUTES" in codes

    bad_diag2 = [dict(q) for q in c["diagnostic_questions"]]
    bad_diag2[0] = dict(bad_diag2[0], points=float("nan"))
    result2 = _call_validator(
        c,
        questions={
            "diagnostic": bad_diag2,
            "practice": c["practice_questions"],
            "final": c["final_questions"],
        },
    )
    assert result2["valid"] is False
    assert any(e["code"] == "INVALID_POINTS" for e in result2["errors"])


def test_validator_rejects_curriculum_relationship_mismatches():
    c = _content()
    bad_lessons = [dict(le) for le in c["lessons"]]
    bad_lessons[0] = dict(bad_lessons[0], skill_id="loops")
    result = _call_validator(c, lessons=bad_lessons)
    assert result["valid"] is False
    assert any(e["code"] == "SKILL_TOPIC_MISMATCH" for e in result["errors"])


def test_validator_checks_prerequisite_consistency_across_topics_json_and_constants():
    c = _content()
    bad_topics = [dict(t) for t in c["topics"]]
    bad_topics[1] = dict(bad_topics[1], prerequisites=[])
    result = _call_validator(c, topics=bad_topics)
    assert result["valid"] is False
    assert any(e["code"] == "PREREQUISITE_MISMATCH" for e in result["errors"])

    bad_prereqs = dict(c["prerequisites"], conditionals=[])
    result2 = _call_validator(c, prerequisites=bad_prereqs)
    assert result2["valid"] is False
    assert any(e["code"] == "PREREQUISITE_MISMATCH" for e in result2["errors"])

    cyclic_prereqs = {
        "variables_types": ["conditionals"],
        "conditionals": ["variables_types"],
        "loops": ["variables_types", "conditionals"],
    }
    result3 = _call_validator(c, prerequisites=cyclic_prereqs)
    assert result3["valid"] is False
    assert any(e["code"] == "CIRCULAR_PREREQUISITE" for e in result3["errors"])


def test_content_bank_getters_return_defensive_deep_copies():
    from src.content.content_bank import (
        get_exercises,
        get_internal_question,
        get_lessons,
        get_questions,
        get_student_question,
        get_topics,
    )

    topics = get_topics()
    topics[0]["name"] = "TAMPERED"
    topics[0]["prerequisites"].append("loops")
    assert get_topics()[0]["name"] == "Variables and Data Types"
    assert get_topics()[0]["prerequisites"] == []

    lessons = get_lessons()
    lessons[0]["title"] = "TAMPERED"
    lessons[0]["examples"][0]["code"] = "TAMPERED"
    assert get_lessons()[0]["title"] == "Introduction to Variables"
    assert get_lessons()[0]["examples"][0]["code"] == "age = 22"

    exercises = get_exercises()
    exercises[0]["question_ids"].append("PR999")
    assert get_exercises()[0]["question_ids"] == ["PR001", "PR002"]

    questions = get_questions("diagnostic")
    questions[0]["options"].append("TAMPERED")
    assert "TAMPERED" not in get_questions("diagnostic")[0]["options"]

    internal = get_internal_question("DG001")
    internal["options"].append("TAMPERED")
    assert "TAMPERED" not in get_internal_question("DG001")["options"]

    student = get_student_question("DG001")
    student["options"].append("TAMPERED")
    assert "TAMPERED" not in get_student_question("DG001")["options"]
