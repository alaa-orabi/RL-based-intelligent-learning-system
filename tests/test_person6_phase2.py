"""Person 6 (Phase 2): two-agent demo with XAI, results page, navigation."""
import csv
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.final_eval.joint_demo import (  # noqa: E402
    ALGORITHMS,
    DEFAULT_CASE,
    TRAINING_SEEDS,
    compare_techniques,
    episode_markdown,
    policy_paths,
    run_explained_episode,
)

EPISODES = ROOT / "outputs" / "phase2" / "person5_final" / "episodes_multiagent.csv"


@pytest.fixture(scope="module")
def default_episode():
    return run_explained_episode(**DEFAULT_CASE)


@pytest.fixture(scope="module")
def person5_rows():
    with EPISODES.open(encoding="utf-8") as handle:
        return {(r["policy"], r["profile"], r["seed"]): r for r in csv.DictReader(handle)}


def test_every_policy_pair_of_person4_exists():
    for algorithm in ALGORITHMS:
        for seed in TRAINING_SEEDS:
            for path in policy_paths(algorithm, seed):
                assert path.exists(), path


@pytest.mark.parametrize("algorithm,profile,seed", [
    ("q_learning", "beginner", 1_000_003),
    ("sarsa", "intermediate", 1_000_000),
    ("dqn", "advanced", 1_000_150),
])
def test_demo_episode_equals_person5_evaluation(person5_rows, algorithm, profile, seed):
    out = run_explained_episode(algorithm, 1200, profile, seed, explain=False)["outcome"]
    row = person5_rows[(f"{algorithm}_default_1200", profile, str(seed))]
    assert out["passed"] == bool(int(row["passed"]))
    assert out["steps"] == int(row["steps"])
    assert out["attempts_used"] == int(row["attempts"])
    assert out["tutor_return"] == pytest.approx(float(row["tutor_return"]), abs=1e-9)
    assert out["assessor_return"] == pytest.approx(float(row["assessor_return"]), abs=1e-9)


def test_explanations_do_not_change_the_decisions():
    with_xai = run_explained_episode(**DEFAULT_CASE)
    without = run_explained_episode(**DEFAULT_CASE, explain=False)
    assert with_xai["outcome"] == without["outcome"]
    assert [s["tutor"]["action"] if s["tutor"] else None for s in with_xai["steps"]] == \
           [s["tutor"]["action"] if s["tutor"] else None for s in without["steps"]]


def test_default_case_shows_both_explanation_methods(default_episode):
    counts = default_episode["xai_counts"]
    assert default_episode["outcome"]["passed"]
    assert counts["assessor_flipped"] >= 1
    assert counts["tutor_with_attribution"] >= 1
    both = [s for s in default_episode["steps"] if s["assessor"]["explanation"]["status"] == "flipped"
            and s["tutor"] and s["tutor"]["explanation"]["applicable"]]
    assert both, "the inspector's default step needs both explanations"


def test_every_decision_is_explained(default_episode):
    for step in default_episode["steps"]:
        a = step["assessor"]["explanation"]
        assert a["method"] == "counterfactual" and a["sentence"]
        assert (a["status"] == "forced") == step["assessor"]["forced"]
        if a["status"] == "flipped":
            assert a["top_counterfactual"]["steps"] and a["smallest_change"]
        if step["tutor"] is not None:
            t = step["tutor"]["explanation"]
            assert t["method"] == "feature_importance" and t["available"] and t["summary"]


def test_attributions_add_up_to_the_decision_margin(default_episode):
    explained = [s["tutor"]["explanation"] for s in default_episode["steps"]
                 if s["tutor"] and s["tutor"]["explanation"]["applicable"]]
    assert explained
    for ex in explained:
        assert ex["decision_source"] == "learned_q_value"
        assert ex["margin"] != 0
        assert sum(ex["attributions"].values()) == pytest.approx(ex["margin"], abs=1e-9)


def test_dqn_tutor_is_reported_without_attribution():
    episode = run_explained_episode("dqn", 1200, "advanced", 1_000_000)
    tutor = [s["tutor"]["explanation"] for s in episode["steps"] if s["tutor"]]
    assert tutor and all(not ex["available"] for ex in tutor)
    assert all(s["assessor"]["explanation"]["sentence"] for s in episode["steps"])


def test_only_held_out_learners_and_known_profiles():
    with pytest.raises(ValueError):
        run_explained_episode("q_learning", 1200, "beginner", 1200)
    with pytest.raises(ValueError):
        run_explained_episode("q_learning", 1200, "expert", 1_000_000)
    with pytest.raises(ValueError):
        policy_paths("ppo", 1200)


def test_technique_comparison_matches_single_runs():
    rows = compare_techniques("advanced", 1_000_001, 1200)
    assert [r["algorithm"] for r in rows] == list(ALGORITHMS)
    for r in rows:
        alone = run_explained_episode(r["algorithm"], 1200, "advanced", 1_000_001, explain=False)["outcome"]
        assert r["steps"] == alone["steps"] and r["passed"] == alone["passed"]


def test_markdown_log_has_one_row_per_step(default_episode):
    text = episode_markdown(default_episode)
    table_lines = [line for line in text.splitlines() if line.startswith("|")]
    assert len(table_lines) == len(default_episode["steps"]) + 2  # header and separator rows


def test_navigation_lists_the_phase2_pages():
    source = (ROOT / "app" / "ui" / "state_manager.py").read_text(encoding="utf-8")
    for page in ("pages/multiagent_demo.py", "pages/phase2_results.py"):
        assert page in source
        assert (ROOT / "app" / page).exists()


def _run_page(name):
    from streamlit.testing.v1 import AppTest
    return AppTest.from_file(str(ROOT / "app" / "pages" / name)).run(timeout=120)


def test_demo_page_runs_and_explains_the_default_case():
    at = _run_page("multiagent_demo.py")
    assert not at.exception
    labels = [s.label for s in at.selectbox]
    assert {"RL technique", "Training seed", "Learner profile", "Decision to explain"} <= set(labels)
    page = " ".join(m.value for m in at.markdown)
    assert "It would take the final instead" in page or "It would continue" in page
    assert "What would change its mind" in page and "What pushed it toward this activity" in page
    at.radio(key="p6_ma_filter").set_value("Tutor explained by learned values").run(timeout=120)
    assert not at.exception


def test_demo_page_tells_the_story_and_steps_through_decisions(default_episode):
    at = _run_page("multiagent_demo.py")
    out = default_episode["outcome"]
    page = " ".join(m.value for m in at.markdown)
    assert f"for {out['steps']} steps" in page and "Passed the official final" in page
    for title in ("The episode, step by step", "Same learner, three techniques", "Assessor", "Tutor"):
        assert title in page
    assert page.count('class="p2-cell') == len(default_episode["steps"])  # one strip cell per step
    picker = at.selectbox(key="p6_ma_step_{algorithm}_{training_seed}_{profile}_{learner_seed}".format(**DEFAULT_CASE))
    start = picker.value
    next_button = next(b for b in at.button if b.label == "Next ▶")
    next_button.click().run(timeout=120)
    assert not at.exception
    assert at.selectbox(key=picker.key).value == start + 1
    previous = next(b for b in at.button if b.label == "◀ Previous")
    previous.click().run(timeout=120)
    assert at.selectbox(key=picker.key).value == start


def test_tie_note_only_for_equal_positive_signals():
    # Load only the helper, so the test does not render the page.
    source = (ROOT / "app" / "pages" / "multiagent_demo.py").read_text(encoding="utf-8")
    namespace = {}
    start = source.index("TIE_TOLERANCE = ")
    exec(source[start:source.index("\n", start)], namespace)
    tie_src = source[source.index("def _tie_note"):source.index("def _tutor_body")]
    exec(tie_src, namespace)
    tie = namespace["_tie_note"]
    assert "share the margin equally" in tie({"a": 0.2, "b": 0.2, "c": 0.0})
    assert tie({"a": 0.3, "b": 0.2}) is None
    assert tie({"a": 0.3, "b": 0.0, "c": -0.1}) is None


def test_results_page_shows_person5_numbers():
    at = _run_page("phase2_results.py")
    assert not at.exception
    page = " ".join(m.value for m in at.markdown)
    with (ROOT / "outputs" / "phase2" / "person5_final" / "comparison_table.csv").open(encoding="utf-8") as handle:
        rule = next(r for r in csv.DictReader(handle) if r["group"] == "rule_baseline")
    assert f"{float(rule['pass_rate']) * 100:.1f}%" in page
    assert len(at.dataframe) >= 6
