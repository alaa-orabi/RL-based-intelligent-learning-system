import json
from src.api import initialize_learner_state
from src.progress.cohort import summarize_cohort


def test_suppression_deduplicates_and_releases_no_small_cells():
    rows = [initialize_learner_state("PRIVATE-%d" % i) for i in range(5)]
    assert summarize_cohort(rows[:4] * 8) == {"suppressed": True, "minimum_cohort": 5}
    rows[0]["skills"]["loops"]["has_evidence"] = True
    out = summarize_cohort(rows)
    assert out["learners"] == 5 and "loops" not in out["mastery"]
    assert "PRIVATE-" not in json.dumps(out) and "learner_id" not in json.dumps(out)
    assert out["average_attempts"] == 0


def test_material_and_first_response_difficulty():
    rows = [initialize_learner_state("STU%d" % i) for i in range(5)]
    for i, s in enumerate(rows):
        r = dict(
            activity_id="EX001",
            assessment_id="PRAC001",
            skill_scores={"variables_types": int(i > 1)},
        )
        s["attempt_history"] = [r, r]
        s["submission_records"] = [
            {
                "activity_result": {
                    "question_results": [
                        {"question_id": q, "correct": i > 1} for q in ("PR001", "DG002")
                    ]
                }
            }
        ]
    out = summarize_cohort(rows)
    assert out["material"][0]["repeat_rate"] == 1
    assert abs(out["items"]["PR001"]["difficulty"] - 0.4) < 1e-8
    assert out["items"]["PR001"]["discrimination"] > 0.99
