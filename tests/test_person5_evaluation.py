"""Tests for scripts/evaluate_comparison.py (Person 5): calculations, real-data agreement, output generation."""
import csv
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import evaluate_comparison as ec  # noqa: E402
from src.multiagent import metrics  # noqa: E402
from src.simulator import PROFILE_NAMES  # noqa: E402

CASES = [(profile, seed) for profile in PROFILE_NAMES for seed in range(1_000_000, 1_000_005)]


def read(path):
    with Path(path).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def fake_row(policy="p", profile="beginner", seed=1, passed=1, steps=30, a_ret=2.0, t_ret=30.0, seconds=0.05, **extra):
    row = dict(policy=policy, profile=profile, seed=seed, official=1, passed=passed, exit=0, truncated=0, steps=steps,
               assessor_decisions=steps, tutor_decisions=steps - 1, voluntary=10, forced=5, repeats=3, attempts=40,
               mastery_gain=5.0, tutor_return=t_ret, assessor_return=a_ret, chosen_too_early=0, forced_at_budget=0,
               forced_other=0, seconds=seconds)
    row.update(extra)
    return row


# ---------------------------------------------------------------- statistics
def test_t_critical_values():
    assert ec.t_critical(1) == 12.706
    assert ec.t_critical(2) == 4.303          # 3 training seeds
    assert ec.t_critical(30) == 2.042
    assert ec.t_critical(500) == 1.96
    with pytest.raises(ValueError):
        ec.t_critical(0)


def test_mean_ci_matches_hand_calculation():
    stat = ec.mean_ci([1, 2, 3])
    half = 4.303 * 1.0 / 3 ** 0.5
    assert stat["mean"] == 2 and stat["sd"] == 1
    assert stat["ci_low"] == pytest.approx(2 - half) and stat["ci_high"] == pytest.approx(2 + half)


def test_mean_ci_edge_cases_and_clipping():
    assert ec.mean_ci([])["mean"] is None
    single = ec.mean_ci([0.5])
    assert single["mean"] == 0.5 and single["ci_low"] is None
    clipped = ec.mean_ci([0.9, 1.0, 0.95], lower=0.0, upper=1.0)
    assert clipped["ci_high"] == 1.0 and clipped["ci_low"] < 0.95


def test_error_bars_are_never_negative():
    # Person 4's plot crashed on exactly this: Wilson(6, 6) upper bound is 0.9999999999999999
    low, high = metrics.wilson_interval(6, 6)
    assert high < 1.0
    for part in ec.err_bars([1.0, 0.0, None], [low, 4e-19, None], [high, 0.5, None]):
        assert all(v >= 0 for v in part)


# ---------------------------------------------------------------- catalogue
def test_discover_learned_finds_real_policies():
    items = ec.discover_learned(ec.POLICY_DIR, list(ec.PRETTY))
    defaults = [i for i in items if i["variant"] == "default"]
    assert {i["algorithm"] for i in defaults} == {"q_learning", "sarsa", "dqn"}
    assert len({i["train_seed"] for i in defaults}) >= 3
    assert any(i["variant"] == "tuned" for i in items)
    for item in items:
        assert (ROOT / item["assessor"]).exists() and (ROOT / item["tutor"]).exists()
    assert {i["algorithm"] for i in ec.discover_learned(ec.POLICY_DIR, ["sarsa"])} == {"sarsa"}


def test_discover_requires_both_agents(tmp_path):
    (tmp_path / "assessor_sarsa_default_5.json").write_text("{}")
    (tmp_path / "assessor_sarsa_default_6.json").write_text("{}")
    (tmp_path / "tutor_sarsa_default_6.json").write_text("{}")
    (tmp_path / "notes.json").write_text("{}")
    found = ec.discover_learned(tmp_path, ["sarsa"])
    assert [i["train_seed"] for i in found] == [6]


def test_tuned_config_name_with_underscores(tmp_path):
    for role in ("assessor", "tutor"):
        (tmp_path / f"{role}_q_learning_tuned_ql_high_decay_1200.json").write_text("{}")
    item = ec.discover_learned(tmp_path, ["q_learning"])[0]
    assert item["config"] == "tuned_ql_high_decay" and item["train_seed"] == 1200 and item["variant"] == "tuned"


# ---------------------------------------------------------------- aggregation
def test_summarise_group_values():
    rows = [fake_row(passed=1, steps=20, a_ret=4.0, t_ret=10.0, seconds=0.1),
            fake_row(passed=0, steps=40, a_ret=-2.0, t_ret=30.0, seconds=0.3)]
    s = ec.summarise_group(rows)
    assert s["episodes"] == 2 and s["pass_rate"] == 0.5
    assert s["mean_steps"] == 30 and s["mean_assessor_return"] == 1.0 and s["mean_tutor_return"] == 20.0
    assert s["mean_joint_return"] == 21.0
    assert s["mean_seconds_per_episode"] == pytest.approx(0.2)
    assert s["pass_ci_low"] <= 0.5 <= s["pass_ci_high"]


def test_policy_summaries_split_by_profile():
    rows = [fake_row(policy="a", profile="beginner", passed=1, family="baseline", algorithm="-", config="-",
                     variant="baseline", train_seed=None),
            fake_row(policy="a", profile="advanced", passed=0, family="baseline", algorithm="-", config="-",
                     variant="baseline", train_seed=None)]
    out = {(s["policy"], s["profile"]): s for s in ec.policy_summaries(rows, ["beginner", "advanced"])}
    assert out[("a", "beginner")]["pass_rate"] == 1.0 and out[("a", "advanced")]["pass_rate"] == 0.0
    assert out[("a", "all")]["pass_rate"] == 0.5


def seed_row(alg, config, seed, rate, variant="default"):
    return dict(label=ec.group_label(alg, config), policy=f"{alg}_{config}_{seed}", algorithm=alg, config=config,
                variant=variant, train_seed=seed, episodes=900, pass_rate=rate, pass_ci_low=rate - .02, pass_ci_high=rate + .02,
                mean_steps=30.0 + seed % 7, mean_attempts=40.0, mean_assessor_return=2.0, mean_tutor_return=30.0,
                mean_joint_return=32.0, mean_seconds_per_episode=0.05)


def test_multi_seed_summary_interval_and_single_seed():
    rows = [seed_row("sarsa", "default", 1, 0.8), seed_row("sarsa", "default", 2, 0.9), seed_row("sarsa", "default", 3, 0.7),
            seed_row("sarsa", "tuned_x", 1, 0.85, "tuned")]
    out = {m["config"]: m for m in ec.multi_seed_summary(rows)}
    m = out["default"]
    assert m["n_training_seeds"] == 3 and m["pass_rate"] == pytest.approx(0.8)
    assert m["pass_rate_sd"] == pytest.approx(0.1)
    assert m["pass_rate_ci_low"] == pytest.approx(0.8 - 4.303 * 0.1 / 3 ** 0.5)
    assert m["pass_rate_ci_high"] == 1.0                      # clipped: 0.8 + 0.248 would exceed 100%
    t = out["tuned_x"]
    assert t["n_training_seeds"] == 1 and t["pass_rate_ci_low"] is None and "single" in t["interval_note"]


def test_paired_table_counts_and_identical_cases():
    a = [fake_row(policy="a", profile="beginner", seed=s, passed=p) for s, p in zip(range(4), (1, 1, 0, 0))]
    b = [fake_row(policy="b", profile="beginner", seed=s, passed=p) for s, p in zip(range(4), (1, 0, 1, 0))]
    out = ec.paired_table(a + b, [("a vs b", "a", "b")], ["beginner"], 200, 0)
    r = next(x for x in out if x["profile"] == "all")
    assert r["cases"] == 4 and r["only_a_passed"] == 1 and r["only_b_passed"] == 1 and r["diff"] == 0
    with pytest.raises(ValueError):
        ec.paired_table(a + b[:3], [("a vs b", "a", "b")], ["beginner"], 50, 0)


# ---------------------------------------------------------------- convergence
def write_curves(path, seeds=(1, 2), n=30):
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["agent", "label", "algorithm", "config_name", "seed", "episode", "profile", "return"])
        for seed in seeds:
            for e in range(1, n + 1):
                for agent, scale in (("assessor", 1.0), ("tutor", 10.0)):
                    writer.writerow([agent, f"alg_default_{seed}", "alg", "default", seed, e, "beginner", scale * (e + seed)])


def test_curves_are_grouped_by_algorithm_not_by_seed(tmp_path):
    path = tmp_path / "curves.csv"
    write_curves(path)
    logs = ec.load_curves_grouped(path)
    assert set(logs) == {("assessor", "alg_default"), ("tutor", "alg_default")}
    assert set(logs[("assessor", "alg_default")]) == {"1", "2"}


def test_learning_gain_and_convergence_outputs(tmp_path):
    path = tmp_path / "curves.csv"
    write_curves(path, n=30)
    conv = ec.run_convergence(path, window=5, tolerance=0.05)
    gain = next(g for g in conv["gain_rows"] if g["agent"] == "assessor")
    assert gain["gain_mean"] == pytest.approx(25.0)           # last 5 mean minus first 5 mean of a +1 per episode line
    assert gain["runs_that_improved"] == gain["training_seeds"] == 2
    row = next(r for r in conv["summary"] if r["agent"] == "assessor")
    assert row["training_seeds"] == 2
    assert {"settled_at_5pct", "settled_at_10pct", "settled_at_20pct"} <= set(conv["sensitivity"][0])


# ---------------------------------------------------------------- agreement with real project data
def test_multiagent_evaluation_matches_person4_test_episodes():
    """Same policies, same cases -> the same episodes as Person 4's published test_episodes.csv."""
    wanted = {"rule_baseline": "rule_baseline", "q_learning_default_1200": "q_learning_default"}
    jobs = [j for j in ec.build_jobs(["q_learning"], PROFILE_NAMES, range(1_000_000, 1_000_005), True)
            if j["name"] in wanted]
    assert len(jobs) == 2
    mine = ec.evaluate_multiagent(jobs, 1)
    ref = {(r["policy"], r["profile"], int(r["seed"])): r for r in read(ROOT / "outputs/phase2/person4/test_episodes.csv")}
    assert len(mine) == 2 * len(CASES)
    for r in mine:
        other = ref[(wanted[r["policy"]], r["profile"], int(r["seed"]))]
        assert int(r["passed"]) == int(float(other["passed"]))
        assert int(r["steps"]) == int(float(other["steps"])) and int(r["attempts"]) == int(float(other["attempts"]))
        assert float(r["tutor_return"]) == pytest.approx(float(other["tutor_return"]), abs=1e-5)


def test_single_agent_evaluation_matches_phase1_episodes():
    rows = ec.run_single_agent(2, 1_000_000, PROFILE_NAMES)
    ref = {(r["policy"], r["profile"], int(r["seed"])): r for r in read(ROOT / "outputs/evaluation/episodes.csv")}
    main = [r for r in rows if r["policy"] == "single_main_rl"]
    assert len(main) == 2 * len(PROFILE_NAMES)
    for r in main:
        other = ref[("main_rl", r["profile"], r["seed"])]
        assert bool(r["passed"]) == (other["course_completed"] == "True")
        assert r["attempts"] == int(other["attempts_used"]) and r["steps"] == int(other["num_steps"])
    summary = ec.single_summaries(rows, PROFILE_NAMES)
    assert all(s["pass_ci_low"] <= s["pass_rate"] <= s["pass_ci_high"] + 1e-12 for s in summary)


# ---------------------------------------------------------------- outputs
def test_end_to_end_small_run_creates_every_output(tmp_path):
    out = tmp_path / "p5"
    assert ec.main(["--episodes", "2", "--workers", "1", "--output-dir", str(out)]) == 0
    csvs = ["episodes_multiagent", "summary_by_policy", "per_seed_results", "multi_seed_summary", "comparison_table",
            "paired_comparisons", "single_agent_episodes", "single_agent_summary", "single_vs_multi", "convergence_by_seed",
            "convergence_summary", "learning_gain", "learning_gain_per_seed", "convergence_tolerance_sensitivity",
            "reproduction_check"]
    for name in csvs[:-1]:
        assert read(out / f"{name}.csv"), name
    pngs = ["pass_rate_comparison", "metrics_panel", "multi_seed_pass_rate", "pass_rate_by_profile", "single_vs_multi",
            "learning_curves", "learning_gain"]
    for name in pngs:
        assert (out / f"{name}.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n", name
    text = (out / "results.md").read_text(encoding="utf-8")
    for heading in ("## 1. Technique comparison", "## 2. Several training seeds", "## 4. Convergence", "## 5. Two agents versus"):
        assert heading in text
    assert "simulator, not real students" in text and (out / "run_manifest.json").exists()

    episodes = read(out / "episodes_multiagent.csv")
    names = {r["policy"] for r in episodes}
    assert {"rule_baseline", "first_eligible", "random_tutor", "always_final"} <= names
    assert {"q_learning", "sarsa", "dqn"} == {r["algorithm"] for r in episodes if r["variant"] != "baseline"}
    assert all(sum(r["policy"] == n for r in episodes) == 6 for n in names)       # 2 episodes x 3 profiles
    for r in read(out / "comparison_table.csv"):
        lo, rate, hi = float(r["pass_ci_low"]), float(r["pass_rate"]), float(r["pass_ci_high"])
        assert 0 <= lo <= rate + 1e-9 and rate - 1e-9 <= hi <= 1
    groups = {r["group"]: r for r in read(out / "comparison_table.csv")}
    assert groups["Q-learning default"]["n_training_seeds"] == "3"
    assert any(g.startswith("SARSA tuned") and r["n_training_seeds"] == "1" for g, r in groups.items())


def test_delivered_reproduction_checks_all_match():
    path = ROOT / "outputs/phase2/person5/reproduction_check.csv"
    if not path.exists():
        pytest.skip("run scripts/evaluate_comparison.py first")
    rows = read(path)
    assert rows and all(r["match"] == "True" for r in rows)


def test_argument_validation():
    with pytest.raises(SystemExit):
        ec.parse_args(["--episodes", "0"])
    with pytest.raises(SystemExit):
        ec.parse_args(["--workers", "0"])
    assert ec.parse_args([]).episodes == 300
