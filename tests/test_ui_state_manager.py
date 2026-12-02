"""Phase 1 tests for shared UI theme and dynamic learner state manager."""
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.ui.state_manager import (  # noqa: E402
    MAX_LEARNER_ID_LENGTH,
    build_assessment_catalog,
    build_full_activity_catalog,
    build_persisted_submission_outcome,
    commit_learner_state,
    compute_learner_snapshot,
    create_new_demo_learner,
    get_active_learner_state,
    get_demo_state_dir,
    get_demo_state_path,
    list_available_learners,
    reset_learner_state,
    validate_learner_id,
)
from app.ui.theme import MASTERY_STATUS_COLORS, mastery_color_spec  # noqa: E402
from src.api import (  # noqa: E402
    generate_attempt_id,
    get_internal_question,
    initialize_learner_state,
    save_learner_state,
    score_assessment_by_id,
    update_learner_state,
)


def test_list_available_learners_discovers_samples_and_persisted_demos(tmp_path):
    initial_ids = [item["learner_id"] for item in list_available_learners(tmp_path)]
    assert "STU001" in initial_ids
    assert "STU002" in initial_ids

    created, path, label = create_new_demo_learner("DEMO-PHASE1", base_dir=tmp_path)
    assert created["learner_id"] == "DEMO-PHASE1"
    assert path.exists()
    assert "Persisted" in label

    updated_ids = [item["learner_id"] for item in list_available_learners(tmp_path)]
    assert "DEMO-PHASE1" in updated_ids

    with pytest.raises(ValueError, match="reserved sample"):
        create_new_demo_learner("STU001", base_dir=tmp_path)


def test_sample_learner_updates_persist_separately_without_mutating_source_json(tmp_path):
    sample_file = ROOT / "data" / "learners" / "sample_learner.json"
    before_text = sample_file.read_text(encoding="utf-8")

    state, path, source_label = get_active_learner_state("STU001", base_dir=tmp_path)
    assert "Sample" in source_label
    assert state["learning_attempt_count"] == 0

    attempt_id = generate_attempt_id(state)
    updated = update_learner_state(state, "LES001", attempt_id, "lesson")
    reloaded = commit_learner_state(updated, path)

    assert reloaded["completed_lessons"] == ["LES001"]
    assert reloaded["learning_attempt_count"] == 1
    assert sample_file.read_text(encoding="utf-8") == before_text

    # Re-reading snapshot picks up persisted demo state, then reset restores baseline.
    snap = compute_learner_snapshot("STU001", base_dir=tmp_path)
    assert snap["summary"]["completed_lessons"] == 1
    assert "Persisted Demo" in snap["source_label"]

    reset_state, _, reset_label = reset_learner_state("STU001", base_dir=tmp_path)
    assert reset_state["completed_lessons"] == []
    assert "Sample" in reset_label


def test_shared_catalogs_and_theme_colors():
    full = build_full_activity_catalog()
    assessments = build_assessment_catalog()
    assert any(item["activity_id"] == "DIAG001" for item in full)
    assert any(item["assessment_id"] == "PRAC018" for item in assessments)
    for label in ("Not yet assessed", "Weak", "Developing", "Proficient", "Mastered"):
        assert label in MASTERY_STATUS_COLORS
        assert mastery_color_spec(label)["hex"].startswith("#")


def test_strict_learner_id_validation_prevents_collisions_and_mismatches(monkeypatch, tmp_path):
    # A/B must NOT silently sanitize to AB and collide with AB.
    with pytest.raises(ValueError):
        validate_learner_id("A/B")
    with pytest.raises(ValueError):
        get_demo_state_path("A/B", base_dir=tmp_path)
    assert validate_learner_id("AB") == "AB"
    assert get_demo_state_path("AB", base_dir=tmp_path).name == "AB_state.json"

    # Invalid path separators, traversal, spaces, empty, and over-length IDs are rejected everywhere.
    invalid_ids = ["", "   ", "a/b", r"a\b", "../evil", "DEMO 1", "X" * (MAX_LEARNER_ID_LENGTH + 1)]
    for bad in invalid_ids:
        for fn in (
            lambda v: get_demo_state_path(v, base_dir=tmp_path),
            lambda v: create_new_demo_learner(v, base_dir=tmp_path),
            lambda v: get_active_learner_state(v, base_dir=tmp_path),
            lambda v: reset_learner_state(v, base_dir=tmp_path),
        ):
            with pytest.raises(ValueError):
                fn(bad)

    # Case-insensitive normalization & duplicate prevention (important on Windows).
    created, created_path, _ = create_new_demo_learner("demo_case_01", base_dir=tmp_path)
    assert created["learner_id"] == "DEMO_CASE_01"
    assert created_path.name == "DEMO_CASE_01_state.json"
    with pytest.raises(ValueError, match="already exists"):
        create_new_demo_learner("Demo_Case_01", base_dir=tmp_path)
    with pytest.raises(ValueError, match="reserved sample"):
        create_new_demo_learner("stu002", base_dir=tmp_path)

    # Persisted JSON with mismatched internal learner_id must never be returned as another learner.
    foreign_state = initialize_learner_state("INTRUDER99")
    save_learner_state(foreign_state, get_demo_state_path("VICTIM01", base_dir=tmp_path))
    with pytest.raises(ValueError, match="Learner ID mismatch"):
        get_active_learner_state("VICTIM01", base_dir=tmp_path)

    # Default runtime directory is project-local .runtime/learner_states (unless PLS_DEMO_STATE_DIR is set).
    monkeypatch.delenv("PLS_DEMO_STATE_DIR", raising=False)
    default_dir = get_demo_state_dir()
    assert default_dir == ROOT / ".runtime" / "learner_states"
    monkeypatch.setenv("PLS_DEMO_STATE_DIR", str(tmp_path))
    assert get_demo_state_dir() == tmp_path


def test_persisted_submission_outcome_recovers_feedback_without_session_cache(tmp_path):
    state, state_path, _ = create_new_demo_learner("RECOVER01", base_dir=tmp_path)
    q = get_internal_question("DG001")
    answers = {"DG001": q["correct_answer"]}
    res = score_assessment_by_id("DIAG001", answers)
    attempt_id = generate_attempt_id(state)
    updated = update_learner_state(state, "DIAG001", attempt_id, "diagnostic", res, "DIAG001", answers)
    persisted = commit_learner_state(updated, state_path)

    outcome = build_persisted_submission_outcome(persisted)
    assert outcome is not None
    assert outcome["source"] == "persisted"
    assert outcome["attempt_id"] == attempt_id
    assert outcome["assessment_id"] == "DIAG001"
    assert outcome["feedback"]["mode"] == "per_question"
    assert outcome["feedback"]["items"][0]["correct"] is True
    assert outcome["state"]["persistence"]["persisted"] is True
