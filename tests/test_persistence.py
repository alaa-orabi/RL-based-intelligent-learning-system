"""Learner-state JSON persistence tests."""
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.learner.state import initialize_learner_state, update_learner_state  # noqa: E402
from src.learner.persistence import save_learner_state, load_learner_state  # noqa: E402


def test_save_load_round_trip_and_persist_submission_records(tmp_path):
    state = initialize_learner_state("PERSIST")
    state = update_learner_state(state, "LES001", "ATT-PERSIST-0001", "lesson")
    path = tmp_path / "learner.json"
    save_learner_state(state, path)
    loaded = load_learner_state(path)
    assert loaded["learner_id"] == state["learner_id"]
    assert loaded["completed_lessons"] == ["LES001"]
    assert loaded["persistence"]["persisted"] is True


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_learner_state(tmp_path / "missing.json")


def test_invalid_json_raises_value_error(tmp_path):
    path = tmp_path / "broken.json"
    path.write_text("{bad", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid learner-state JSON"):
        load_learner_state(path)


def test_unsupported_schema_version_is_rejected(tmp_path):
    state = initialize_learner_state("OLD")
    state["schema_version"] = "1.0.0"
    with pytest.raises(ValueError, match="Unsupported schema_version"):
        save_learner_state(state, tmp_path / "old.json")


def test_configurable_evidence_weight_persists_cleanly(tmp_path):
    from src.learner.mastery import update_mastery

    state = initialize_learner_state("WEIGHT")
    state["skills"]["variables_types"] = update_mastery(
        state["skills"]["variables_types"], 1.0, weight=5.0
    )
    path = tmp_path / "weighted.json"
    save_learner_state(state, path)
    loaded = load_learner_state(path)
    assert loaded["skills"]["variables_types"]["alpha"] == 6.0
    assert loaded["skills"]["variables_types"]["evidence_count"] == 1


def test_invalid_or_contradictory_learner_states_rejected(tmp_path):
    from copy import deepcopy
    import json

    base = update_learner_state(initialize_learner_state("BAD"), "LES001", "ATT-BAD-0001", "lesson")

    mutations = [
        lambda s: s["skills"]["variables_types"].update({"mastery": 9.0}),
        lambda s: s["skills"]["variables_types"].update({"alpha": 2.0, "beta": 1.0, "mastery": 0.1, "evidence_count": 1, "has_evidence": True, "mastery_status": "Weak"}),
        lambda s: s["skills"]["variables_types"].update({"alpha": 0.5, "beta": 1.5, "mastery": 0.25, "evidence_count": 1, "has_evidence": True, "mastery_status": "Weak"}),
        lambda s: s["skills"]["variables_types"].update({"has_evidence": True, "evidence_count": 0, "mastery_status": "Developing"}),
        lambda s: s["skills"]["variables_types"].update({"alpha": 2.0, "beta": 1.0, "mastery": 2.0 / 3.0, "evidence_count": 1, "has_evidence": True, "mastery_status": "Mastered"}),
        lambda s: s["completed_lessons"].append("LES999"),
        lambda s: s.update({"learning_attempt_count": 61}),
        lambda s: s.update({"learning_status": "terminated", "termination_reason": None}),
        lambda s: s.update({"final_assessment": {"assessment_id": "FINAL001", "score": 0.5, "percentage": 50.0, "passed": True, "mode": "official_final", "course_completed": True}, "course_completed": True}),
    ]

    for idx, mutate in enumerate(mutations):
        bad = deepcopy(base)
        mutate(bad)
        with pytest.raises(ValueError):
            save_learner_state(bad, tmp_path / f"bad_{idx}.json")

    # Tampered JSON file on disk must also be rejected on load.
    good_path = tmp_path / "good.json"
    save_learner_state(base, good_path)
    raw = json.loads(good_path.read_text(encoding="utf-8"))
    raw["skills"]["loops"]["mastery"] = 9.0
    good_path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError):
        load_learner_state(good_path)
