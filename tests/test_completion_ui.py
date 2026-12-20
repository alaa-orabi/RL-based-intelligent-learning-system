from pathlib import Path
from streamlit.testing.v1 import AppTest
from src.api import initialize_learner_state, save_learner_state, load_learner_state
from app.student_flow import current_stage
from scripts.journey_demo import journey
from src.rl import QLearningPolicy

ROOT = Path(__file__).resolve().parents[1]


def page(name):
    return AppTest.from_file(str(ROOT / "app/pages" / f"{name}.py")).run(timeout=30)


def test_educator_pin_and_student_default_in_real_pages(tmp_path, monkeypatch):
    monkeypatch.setenv("PLS_DEMO_STATE_DIR", str(tmp_path))
    state = initialize_learner_state("STU001")
    path = tmp_path / "STU001_state.json"
    save_learner_state(state, path)
    tutor = page("educator_view")
    assert not tutor.exception
    next(x for x in tutor.selectbox if x.label == "Target").select("ACT-L-LES002")
    next(b for b in tutor.button if b.label == "Save guidance").click().run(timeout=30)
    assert (
        not tutor.exception
        and load_learner_state(path)["educator_audit"][-1]["target"] == "ACT-L-LES002"
    )
    student = page("student_app")
    assert not student.exception
    next(
        b for b in student.button if b.label == "Begin with a default baseline"
    ).click().run(timeout=30)
    assert (
        not student.exception and current_stage(load_learner_state(path)) == "learning"
    )
    assert any("Recommended by educator" in n.value for n in student.info)
    assert {"Why this?", "What else could I do?"} <= {e.label for e in student.expander}
    assert any("high-stakes" in c.value for c in student.caption)


def test_institution_suppression_and_responsible_page(tmp_path, monkeypatch):
    monkeypatch.setenv("PLS_DEMO_STATE_DIR", str(tmp_path))
    for i in range(4):
        code = f"STU-PRIVATE-{i}"
        save_learner_state(
            initialize_learner_state(code), tmp_path / f"{code}_state.json"
        )
    ins = page("institution_view")
    assert (
        not ins.exception
        and not ins.metric
        and any("hidden" in x.value for x in ins.info)
    )
    assert not ins.selectbox
    ins.radio[0].set_value("Simulated demonstration").run(timeout=30)
    assert not ins.exception and len(ins.metric) == 4
    privacy = page("responsible_use")
    assert not privacy.exception and any(
        "learning disabilities" in r.value for r in privacy.markdown
    )
    assert len(privacy.get("download_button")) == 1
    privacy.checkbox[0].check().run(timeout=30)
    next(b for b in privacy.button if b.label == "Delete learner data").click().run(
        timeout=30
    )
    assert not privacy.exception and len(list(tmp_path.glob("*_state.json"))) == 3


def test_recovery_precedes_challenge_and_strong_student_skips_review():
    policy = QLearningPolicy.load()
    low = journey("beginner", 2_300_000, policy)
    high = journey("advanced", 2_300_001, policy)
    assert low["first_conditional_review"] < low["first_conditional_challenge"]
    assert high["first_conditional_challenge"] < low["first_conditional_challenge"]
    assert (
        not high["first_conditional_review"]
        or high["first_conditional_review"] > high["first_conditional_challenge"]
    )
