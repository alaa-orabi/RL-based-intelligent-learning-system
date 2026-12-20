"""Integration tests: simulator + Person 1 / Person 2 code + consumers (Person 3)."""

from pathlib import Path
import re

from src.api import (
    generate_progress_summary,
    get_eligible_activities,
    get_exercises,
    get_lessons,
    get_topics,
    initialize_learner_state,
    load_learner_state,
    save_learner_state,
    score_assessment_by_id,
    update_learner_state,
)
from src.common.constants import FINAL_PASS_THRESHOLD, PREREQUISITES, SKILL_IDS
from src.simulator import (
    GapTargetingDemoPolicy,
    LearningEnv,
    RandomPolicy,
    read_trajectory,
    run_episode,
    validate_trajectory,
    write_trajectory,
)

ROOT = Path(__file__).resolve().parents[1]
SIM_DIR = ROOT / "src" / "simulator"


def _finished_env(profile="advanced", seed=0):
    env = LearningEnv()
    run_episode(env, GapTargetingDemoPolicy(env.action_table), profile=profile, seed=seed)
    return env


def test_final_state_is_a_valid_person2_state_and_progress_summary_works():
    env = _finished_env()
    state = env._state
    catalog = [{"activity_id": a["content_id"], "activity_type": "lesson"}
               for a in env.action_table.values() if a["action_type"] == "lesson"]
    eligible = get_eligible_activities(catalog, state, PREREQUISITES, get_lessons(), {})
    summary = generate_progress_summary(state, get_topics(), get_lessons(), get_exercises(), eligible)
    assert summary["learner_id"] == state["learner_id"]
    assert summary["final_assessment"]["passed"] is True
    assert summary["activity_budget"]["used"] == state["learning_attempt_count"]


def test_state_round_trips_through_persistence(tmp_path):
    env = _finished_env()
    path = tmp_path / "state.json"
    save_learner_state(env._state, str(path))
    loaded = load_learner_state(str(path))
    assert loaded["learning_attempt_count"] == env._state["learning_attempt_count"]
    assert loaded["completed_lessons"] == env._state["completed_lessons"]


def test_replaying_trajectory_through_existing_api_reproduces_mastery():
    """Independent re-computation proves the simulator only orchestrates P1/P2 code."""
    env = LearningEnv()
    traj = run_episode(env, RandomPolicy(seed=2), profile="intermediate", seed=2)
    learner_id = traj["metadata"]["learner_id"]
    state = initialize_learner_state(learner_id)
    diag = traj["diagnostic"]
    state = update_learner_state(
        state,
        "DIAG001",
        diag["attempt_id"],
        "diagnostic",
        score_assessment_by_id("DIAG001", diag["submitted_answers"]),
        "DIAG001",
        diag["submitted_answers"],
    )
    for step in traj["steps"]:
        for attempt in step["attempts"]:
            if step["action_type"] == "lesson":
                state = update_learner_state(
                    state, attempt["activity_id"], attempt["attempt_id"], "lesson"
                )
                continue
            result = score_assessment_by_id(
                attempt["assessment_id"], attempt["submitted_answers"]
            )
            kind = (
                "practice"
                if step["action_type"] in ("exercise", "practice_question")
                else step["action_type"]
            )
            if kind == "final":
                result["assessment_mode"] = traj["steps"][-1]["result"][
                    "assessment_mode"
                ]
            state = update_learner_state(
                state,
                attempt["activity_id"],
                attempt["attempt_id"],
                kind,
                result,
                attempt["assessment_id"],
                attempt["submitted_answers"],
            )
    for skill in SKILL_IDS:
        assert (
            abs(
                state["skills"][skill]["mastery"]
                - traj["outcome"]["final_mastery_estimates"][skill]
            )
            < 1e-12
        )
    assert state["learning_attempt_count"] == traj["outcome"]["attempts_used"]


def test_final_pass_flag_matches_threshold_rule():
    env = _finished_env("intermediate", 3)
    final = env.get_trajectory()["outcome"]["final_assessment"]
    if final:
        assert final["passed"] == (final["score"] >= FINAL_PASS_THRESHOLD)


def test_diagnostic_is_not_repeatable_inside_an_episode():
    env = LearningEnv(seed=0)
    obs, _ = env.reset()
    assert "DIAG001" not in obs["eligible_actions"]


def test_trajectory_json_round_trip_and_validation(tmp_path):
    env = LearningEnv()
    traj = run_episode(env, RandomPolicy(seed=1), profile="beginner", seed=1)
    path = write_trajectory(traj, tmp_path / "t.json")
    loaded = read_trajectory(path)
    assert loaded == traj
    validate_trajectory(loaded)


def test_consumer_can_build_rl_transitions_without_simulator_internals():
    """Mimics Person 4: (obs, action, signals, next_obs, done) from the JSON only."""
    env = LearningEnv()
    traj = run_episode(env, RandomPolicy(seed=5), profile="advanced", seed=5)
    transitions = [
        (s["observation"], s["action_id"], s["signals"], s["next_observation"],
         s["terminated"] or s["truncated"])
        for s in traj["steps"]
    ]
    assert transitions and transitions[-1][4] is True
    assert all(t[1] in t[0]["eligible_actions"] for t in transitions)
    assert all(not t[4] for t in transitions[:-1])


def test_simulator_does_not_import_ui_code_or_execute_code():
    pattern_forbidden = re.compile(r"\b(eval|exec|subprocess|__import__)\s*\(|import streamlit|from app")
    for path in SIM_DIR.glob("*.py"):
        assert not pattern_forbidden.search(path.read_text(encoding="utf-8")), path.name


def test_simulator_does_not_reimplement_existing_logic():
    text = "\n".join(p.read_text(encoding="utf-8") for p in SIM_DIR.glob("*.py"))
    for name in ("def score_answer", "def score_assessment", "def update_mastery",
                 "def check_eligibility", "def update_learner_state", "def generate_attempt_id"):
        assert name not in text


def test_existing_files_are_importable_after_adding_simulator():
    import src.api  # noqa: F401  (the public API must still import cleanly)


def test_sample_trajectories_if_generated_are_valid():
    folder = ROOT / "data" / "simulator_samples"
    files = sorted(folder.glob("*.json")) if folder.exists() else []
    for file in files:
        if file.name == "manifest.json":
            continue
        validate_trajectory(read_trajectory(file))
