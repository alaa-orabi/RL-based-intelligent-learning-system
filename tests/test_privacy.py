import json
import pytest
from src.api import initialize_learner_state, save_learner_state, load_learner_state
from src.learner.privacy import (
    bounded_answers,
    delete_learner_data,
    engagement_flag,
    export_learner_data,
    NOTICE,
)


def test_export_deletion_and_guards(tmp_path):
    s = initialize_learner_state("STU081")
    path = tmp_path / "STU081_state.json"
    save_learner_state(s, path)
    s["submission_records"] = [
        {"answers": {"FN001": "private"}, "activity_result": {"question_results": [{}]}}
    ]
    value = json.dumps(export_learner_data(s))
    assert "private" not in value and "question_results" not in value
    assert delete_learner_data("STU081", tmp_path) and not path.exists()
    assert not delete_learner_data("STU081", tmp_path)
    with pytest.raises(ValueError):
        delete_learner_data("../STU081", tmp_path)


def test_engagement_notice_and_free_text_minimisation():
    assert engagement_flag({"a": "", "b": None}) == "BLANK_SET"
    assert engagement_flag({"a": " 1", "b": 1}) == "IDENTICAL_SET"
    assert engagement_flag({"a": 1, "b": 2}) is None
    assert (
        bounded_answers({"DG001": "private@example.test"})["DG001"]
        == "[other response]"
    )
    assert all(
        t in NOTICE
        for t in ("learning disabilities", "high-stakes", "educator", "pseudonymous")
    )


def test_stale_writer_cannot_undo_guidance_or_erasure(tmp_path):
    path = tmp_path / "STU082_state.json"
    save_learner_state(initialize_learner_state("STU082"), path)
    old = load_learner_state(path)
    save_learner_state({**old, "goals": ["loops"]}, path)
    with pytest.raises(ValueError, match="changed"):
        save_learner_state(old, path)
    latest = load_learner_state(path)
    copy = tmp_path / "exported-copy.json"
    save_learner_state(latest, copy)
    assert load_learner_state(copy)["goals"] == ["loops"]
    delete_learner_data("STU082", tmp_path)
    with pytest.raises(ValueError, match="changed"):
        save_learner_state(latest, path)
