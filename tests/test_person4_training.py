from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from src.agents.assessor import AssessorPolicy, AssessorRewardConfig, RuleAssessor
from src.agents.tutor import RuleTutor, TutorPolicy, TutorRewardConfig
from src.multiagent.dqn import (
    ASSESSOR_ACTIONS,
    TUTOR_ACTIONS,
    AssessorDQNPolicy,
    MLPQNetwork,
    TutorDQNPolicy,
)
from src.multiagent.env import ASSESSOR, TUTOR, MultiAgentEnv
from src.multiagent.joint_training import (
    analyse_convergence,
    generate_interaction_logs,
    load_config,
    to_long_curves,
    train_joint_dqn,
    train_joint_tabular,
)
from src.multiagent.loop import LOG_FIELDS
from src.simulator.observation import assert_no_hidden_information

ROOT = Path(__file__).resolve().parents[1]


def test_load_shared_config():
    cfg = load_config(ROOT / "configs/joint_training_config.json")
    assert cfg["schema_version"] == "joint-training-config/1"
    assert cfg["carry_streak"] is True
    assert all(0 <= s < 100_000 for s in cfg["train_seeds"])
    assert cfg["validation_start"] >= 2_000_000
    assert cfg["test_start"] >= 1_000_000
    assert set(cfg["tuning_grid"]) >= {"q_learning", "sarsa"}


@pytest.mark.parametrize("algorithm", ["q_learning", "sarsa"])
def test_joint_tabular_determinism_and_schemas(algorithm, tmp_path):
    a1, t1, c1, s1 = train_joint_tabular(algorithm, episodes=6, seed=10, carry_streak=True)
    a2, t2, c2, s2 = train_joint_tabular(algorithm, episodes=6, seed=10, carry_streak=True)
    assert a1.q_values == a2.q_values
    assert t1.q_values == t2.q_values
    assert c1 == c2
    assert s1 == s2
    assert len(c1) == 6
    assert a1.training_metadata["algorithm"] == f"tabular_{algorithm}"
    assert a1.training_metadata["joint_training"] is True
    assert t1.training_metadata["joint_training"] is True
    assert a1.training_metadata["carry_streak"] is True
    assert s1["assessor_updates"] > 0 or s1["assessor_forced_skipped"] > 0
    assert s1["tutor_updates"] > 0

    a_file = a1.save(tmp_path / f"assessor_{algorithm}.json")
    t_file = t1.save(tmp_path / f"tutor_{algorithm}.json")
    loaded_a = AssessorPolicy.load(a_file)
    loaded_t = TutorPolicy.load(t_file)
    assert loaded_a.q_values == a1.q_values
    assert loaded_t.q_values == t1.q_values


def test_q_learning_and_sarsa_diverge_on_joint_updates():
    hp = {
        "learning_rate": 0.25,
        "discount_factor": 0.98,
        "epsilon_start": 0.6,
        "epsilon_end": 0.05,
        "epsilon_decay": 0.9,
    }
    a_ql, t_ql, c_ql, _ = train_joint_tabular("q_learning", episodes=30, seed=50, hyperparameters=hp, carry_streak=True)
    a_sa, t_sa, c_sa, _ = train_joint_tabular("sarsa", episodes=30, seed=50, hyperparameters=hp, carry_streak=True)
    assert t_ql.q_values != t_sa.q_values
    assert a_ql.q_values != a_sa.q_values
    assert len(to_long_curves(c_ql)) == 2 * len(c_ql)
    conv = analyse_convergence(c_ql)
    assert len(conv) == 2
    assert {r["agent"] for r in conv} == {ASSESSOR, TUTOR}


def test_tabular_rejects_invalid_seed_range():
    with pytest.raises(ValueError):
        train_joint_tabular("q_learning", episodes=10, seed=1_000_000)
    with pytest.raises(ValueError):
        train_joint_tabular("invalid_algo", episodes=2, seed=0)


def test_dqn_network_save_load_and_joint_smoke(tmp_path):
    net = MLPQNetwork(input_dim=6, output_dim=3, hidden_sizes=(16, 16), learning_rate=0.001, seed=7)
    x = np.ones((4, 6), dtype=np.float64)
    a_idx = np.array([0, 1, 2, 0], dtype=np.int64)
    targets = np.array([1.0, -0.5, 0.25, 0.75], dtype=np.float64)
    loss_before = net.train_batch(x, a_idx, targets)
    assert np.isfinite(loss_before)
    rebuilt = MLPQNetwork.from_dict(net.to_dict(), learning_rate=0.001)
    assert np.allclose(net.predict(x), rebuilt.predict(x), atol=1e-6)

    a_pol, t_pol, curves, stats = train_joint_dqn(
        episodes=10,
        seed=20,
        hyperparameters={
            "hidden_sizes": [16, 16],
            "batch_size": 8,
            "buffer_capacity": 500,
            "min_replay_size": 16,
            "target_update_steps": 10,
        },
        carry_streak=True,
    )
    assert len(curves) == 10
    assert stats["tutor_updates"] > 0
    a_path = a_pol.save(tmp_path / "assessor_dqn.json")
    t_path = t_pol.save(tmp_path / "tutor_dqn.json")
    a_loaded = AssessorDQNPolicy.load(a_path)
    t_loaded = TutorDQNPolicy.load(t_path)
    assert a_loaded.actions == list(ASSESSOR_ACTIONS)
    assert t_loaded.actions == list(TUTOR_ACTIONS)

    env = MultiAgentEnv(carry_streak=True)
    views, _ = env.reset(profile="beginner", seed=1_000_000, split="test")
    a_act = a_loaded(views[ASSESSOR].observation)
    assert a_act in views[ASSESSOR].allowed_actions
    decision = t_loaded.choose(views[TUTOR].observation)
    assert decision["action"] in views[TUTOR].allowed_actions


def test_interaction_log_schema_order_and_privacy(tmp_path):
    a_pol, t_pol, _, _ = train_joint_tabular("q_learning", episodes=4, seed=30, carry_streak=True)
    log_path, summary_path = generate_interaction_logs(
        [("rule", RuleAssessor(), RuleTutor()), ("ql", a_pol, t_pol)],
        profiles=["beginner", "intermediate"],
        start_seed=1_000_000,
        episodes_per_profile=1,
        output_dir=tmp_path,
        carry_streak=True,
    )
    lines = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) > 0
    for row in lines:
        assert_no_hidden_information(row)
        for field in LOG_FIELDS:
            assert field in row
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["total_episodes"] == 4
    assert summary["assessor_events"] > 0
    assert summary["tutor_events"] > 0
    prev = None
    for row in lines:
        if (
            prev is not None
            and row["episode_id"] == prev["episode_id"]
            and row["step"] == prev["step"]
        ):
            assert prev["agent"] == ASSESSOR and row["agent"] == TUTOR
        prev = row


def test_shared_cli_script_smoke(tmp_path):
    cfg = load_config(ROOT / "configs/joint_training_config.json")
    cfg["tuning_grid"] = {
        "q_learning": [
            {"name": "ql_default", "learning_rate": 0.15, "discount_factor": 0.98, "epsilon_start": 1.0, "epsilon_end": 0.05, "epsilon_decay": 0.992}
        ],
        "sarsa": [
            {"name": "sarsa_default", "learning_rate": 0.15, "discount_factor": 0.98, "epsilon_start": 1.0, "epsilon_end": 0.05, "epsilon_decay": 0.992}
        ],
    }
    cfg_path = tmp_path / "smoke_cfg.json"
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
    out_dir = tmp_path / "out"
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/train_multiagent.py"),
            "--config",
            str(cfg_path),
            "--mode",
            "all",
            "--algorithms",
            "q_learning",
            "sarsa",
            "--episodes",
            "4",
            "--seeds",
            "100",
            "--val-episodes",
            "2",
            "--test-episodes",
            "2",
            "--workers",
            "1",
            "--output-dir",
            str(out_dir),
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Completed mode=all" in proc.stdout
    for expected in (
        "training_config.json",
        "learning_curves.csv",
        "learning_curves_long.csv",
        "learning_curves.png",
        "convergence_summary.csv",
        "tuning_results.csv",
        "best_config.json",
        "test_episodes.csv",
        "test_summary.csv",
        "paired_comparisons.csv",
        "algorithm_comparison.png",
        "interaction_log.jsonl",
        "interaction_log_summary.json",
        "delivery_manifest.json",
    ):
        assert (out_dir / expected).exists(), expected
