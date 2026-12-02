"""Answer-key protection tests — Phase 2. No scoring/state logic.

Student-facing views must NEVER contain correct_answer or explanation.
The internal record is the only place the answer key lives.
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.content.content_bank import (  # noqa: E402
    get_internal_question, get_student_question, get_student_questions)
from src.content.validator import validate_student_payload  # noqa: E402


def test_student_question_view_omits_answer_key():
    for qid in ("DG001", "PR001", "FN001", "FN009", "PR012"):
        view = get_student_question(qid)
        assert "correct_answer" not in view
        assert "explanation" not in view
        assert "code" not in view  # code_trace uses code_snippet, not code
        for field in ("question_id", "assessment_type", "skill_id",
                      "difficulty", "question_text", "question_type", "points"):
            assert field in view, (qid, field)


def test_student_questions_list_omits_answer_key():
    for atype in ("diagnostic", "practice", "final"):
        views = get_student_questions(atype)
        assert len(views) == {"diagnostic": 9, "practice": 18, "final": 12}[atype]
        for view in views:
            assert "correct_answer" not in view
            assert "explanation" not in view
            assert validate_student_payload(view)["valid"] is True


def test_student_view_preserves_contextual_code_without_answer_key():
    mcq_with_code = get_student_question("DG001")
    assert mcq_with_code["options"] == ["String", "Integer", "Float", "Boolean"]
    assert mcq_with_code["code_snippet"] == "name = 'Nada'"
    trace = get_student_question("FN009")
    assert "code_snippet" in trace
    assert "options" not in trace
    numeric_with_code = get_student_question("PR003")
    assert "code_snippet" in numeric_with_code
    assert numeric_with_code["code_snippet"] == "x = 3.5\nresult = int(x)"
    mcq_without_code = get_student_question("DG003")
    assert "code_snippet" not in mcq_without_code
    for view in (mcq_with_code, trace, numeric_with_code, mcq_without_code):
        assert "correct_answer" not in view
        assert "explanation" not in view


def test_internal_question_has_answer_key():
    q = get_internal_question("PR001")
    assert q["correct_answer"] == "Integer"
    assert q["explanation"]


def test_validate_content_rejects_answer_key_in_student_payload():
    leaked = {"question_id": "DG001", "correct_answer": "String"}
    result = validate_student_payload(leaked)
    assert result["valid"] is False
    assert result["errors"][0]["code"] == "ANSWER_KEY_LEAKED"
    leaked2 = {"question_id": "DG001", "explanation": "10 is an integer."}
    assert validate_student_payload(leaked2)["valid"] is False


def test_unknown_question_raises_value_error():
    with pytest.raises(ValueError):
        get_student_question("XX999")
    with pytest.raises(ValueError):
        get_student_questions("midterm")
