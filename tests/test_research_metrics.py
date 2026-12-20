from src.final_eval.comparison import paired_difference, curves
from src.final_eval.metrics import measure_episode
from src.simulator import LearningEnv
from src.baselines import FixedSequencePolicy
from src.simulator.profiles import PROFILE_NAMES, get_profile


def test_paired_difference_has_direction_and_exact_discordance():
    rows = [
        dict(policy=p, seed=s, profile="beginner", course_completed=p == "a")
        for p in "ab"
        for s in range(5)
    ]
    r = paired_difference(rows, "a", "b", draws=100)
    assert r["risk_difference"] == r["ci_low"] == r["ci_high"] == 1
    assert r["wins"] == 5 and r["mcnemar_exact_p"] == 0.0625


def test_episode_captures_hidden_gains_and_curve_only_offline():
    r = measure_episode(
        LearningEnv(record_trajectory=False), FixedSequencePolicy(), "uneven", 1_600_008
    )
    assert "uneven" not in PROFILE_NAMES and get_profile("uneven").name == "uneven"
    assert r["hidden_gain"] > 0 and r["gain_loops"] == r["post_loops"] - r["pre_loops"]
    assert r["repeats_after_mastery"] <= r["repeats"] <= r["exercises"]
    assert (
        sum(i["n"] for i in curves([{**r, "policy": "fixed"}]) if i["profile"] == "all")
        == r["exercises"]
    )
