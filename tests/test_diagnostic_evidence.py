import json
from src.api import (
    get_questions,
    initialize_learner_state,
    update_learner_state,
    identify_gaps,
    score_assessment_by_id,
    load_learner_state,
    save_learner_state,
)


def test_equal_totals_distinct_mastery_gaps():
    bank = get_questions("diagnostic")
    gaps = []
    for skill in ("variables_types", "loops"):
        answers = {
            q["question_id"]: q["correct_answer"]
            for q in bank
            if q["skill_id"] == skill
        }
        result = score_assessment_by_id("DIAG001", answers)
        state = update_learner_state(
            initialize_learner_state("STU010"),
            "DIAG001",
            "ATT-STU010-0001",
            "diagnostic",
            result,
        )
        assert state["skills"][skill]["mastery"] == 0.8
        assert {v["evidence_count"] for v in state["skills"].values()} == {3}
        gaps.append({g["skill_id"] for g in identify_gaps(state)})
    assert gaps == [{"conditionals", "loops"}, {"variables_types", "conditionals"}]


def test_legacy_snapshot_migrates_without_inventing_evidence(tmp_path):
    path = tmp_path / "state.json"
    state = initialize_learner_state("STU010")
    save_learner_state(state, path)
    old = json.loads(path.read_text())
    old["schema_version"] = old["persistence"]["schema_version"] = "1.2.0"
    path.write_text(json.dumps(old))
    assert load_learner_state(path)["skills"] == state["skills"]
    advanced=update_learner_state(old,"LES001","ATT-STU010-0002","lesson")
    assert advanced["schema_version"]=="1.3.0" and old["schema_version"]=="1.2.0"
