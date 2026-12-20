"""Person 6 (Phase 2): play one two-agent episode and explain every decision.

The episode is played by Person 3's `run_joint_episode` with Person 4's saved policies and training settings,
so its outcome is the same row Person 5's evaluation recorded for that policy and learner. Each Assessor
decision is explained with the counterfactual method (`src/xai/counterfactual.py`, Person 1) and each Tutor
decision with grouped-Shapley feature importance (`src/xai/feature_importance.py`, Person 2), both on the
exact observation the agent saw.

Feature importance reads a Q-table, so it is available for the Q-learning and SARSA Tutors only; the DQN
Tutor has no table and its decisions are reported without attribution.
"""
from __future__ import annotations

import json
from pathlib import Path

from src.agents.assessor import AssessorRewardConfig, TAKE_FINAL
from src.agents.tutor import TABLE, TutorPolicy, TutorRewardConfig
from src.common.constants import SKILL_IDS
from src.multiagent.env import ASSESSOR, TUTOR, MultiAgentEnv
from src.multiagent.joint_training import load_saved_pair
from src.multiagent.loop import run_joint_episode
from src.xai.counterfactual import explain_assessor_decision
from src.xai.feature_importance import GROUPS, explain_tutor_decision

ROOT = Path(__file__).resolve().parents[2]
POLICY_DIR = ROOT / "outputs" / "phase2" / "person4" / "policies"
CONFIG_PATH = ROOT / "configs" / "joint_training_config.json"

ALGORITHMS = {"q_learning": "Q-learning", "sarsa": "SARSA", "dqn": "Double DQN (extra)"}
TRAINING_SEEDS = (1200, 21200, 41200)
PROFILES = ("beginner", "intermediate", "advanced")
TEST_SEEDS = range(1_000_000, 1_000_300)

# Chosen by scripts/run_phase2_demo.py --search: a test learner whose Q-learning episode passes and has a step
# where the Assessor has a counterfactual and the Tutor's choice is explained by its learned values (step 21).
DEFAULT_CASE = {"algorithm": "q_learning", "training_seed": 1200, "profile": "intermediate",
                "learner_seed": 1_000_038}

GROUP_LABELS = {
    "mastery": "Mastery estimates",
    "evidence": "Amount of evidence",
    "recent_trend": "Recent scores",
    "budget": "Attempts left",
    "repetition": "Repeated content",
    "prerequisites_lessons": "Prerequisites and lessons",
    "preferences": "Learner preferences",
}
SOURCE_LABELS = {
    "learned_q_value": "learned values",
    "mask_only_one_action": "only one eligible activity",
    "mask_removed_higher_q_action": "rules removed a higher-valued activity",
    "untried_default_tie_break": "no learned value, rule tie-break",
    "deterministic_tie_break": "tied values, rule tie-break",
    "outside_greedy_set": "outside the greedy set",
}


def training_config() -> dict:
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def policy_paths(algorithm: str, training_seed: int) -> tuple[Path, Path]:
    if algorithm not in ALGORITHMS:
        raise ValueError(f"Unknown algorithm {algorithm!r}; choose one of {sorted(ALGORITHMS)}")
    stem = f"{algorithm}_default_{int(training_seed)}.json"
    return POLICY_DIR / f"assessor_{stem}", POLICY_DIR / f"tutor_{stem}"


def load_pair(algorithm: str, training_seed: int):
    assessor_path, tutor_path = policy_paths(algorithm, training_seed)
    missing = [str(p.relative_to(ROOT)) for p in (assessor_path, tutor_path) if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Person 4 policy file(s) missing: {', '.join(missing)}")
    return load_saved_pair(algorithm, assessor_path, tutor_path)


def make_env(config: dict | None = None, *, training_rewards: bool = False) -> MultiAgentEnv:
    """The environment as Person 5 evaluated the policies (default rewards, Person 4's streak setting).

    Person 5's evaluation (through Person 3's `run_cases`) scores rewards with the environment's default reward
    configs, while Person 4 trained the Assessor with `early_penalty` 6.0 instead of 2.0. Rewards never reach a
    greedy policy, so decisions, pass rates and lengths are identical either way; only the Assessor reward
    differs. The default keeps every number here equal to Person 5's tables; `training_rewards=True` scores
    with Person 4's training rewards instead.
    """
    cfg = config or training_config()
    if not training_rewards:
        return MultiAgentEnv(carry_streak=bool(cfg["carry_streak"]))
    return MultiAgentEnv(assessor_config=AssessorRewardConfig(**cfg["assessor_reward_config"]),
                         tutor_config=TutorRewardConfig(**cfg["tutor_reward_config"]),
                         carry_streak=bool(cfg["carry_streak"]))


def _mastery(obs: dict) -> dict[str, float]:
    return {sid: float(obs["skills"][sid]["mastery_estimate"]) for sid in SKILL_IDS}


def _assessor_record(obs: dict, outcome, assessor, explain: bool) -> dict:
    record = {"action": outcome.action, "forced": bool(outcome.forced), "reward": float(outcome.reward),
              "explanation": None}
    if explain:
        ex = explain_assessor_decision(obs, outcome.action, assessor)
        top = ex["counterfactuals"][0] if ex["counterfactuals"] else None
        record["explanation"] = {
            "method": "counterfactual",
            "status": ex["status"],
            "sentence": ex["sentence"],
            "why_not": ex["why_not"],
            "alternative_action": ex["alternative_action"],
            "smallest_change": ex["smallest_change"],
            "counterfactuals_found": len(ex["counterfactuals"]),
            "outcomes_examined": ex["examined"],
            "top_counterfactual": None if top is None else {
                "distance": round(float(top["distance"]), 4),
                "changed_features": top["changed_features"],
                "steps": [{**p, "title": TABLE.get(p["activity"], {}).get("title") or p["activity"]}
                          for p in top["steps"]],
            },
            "boundary_warning": (ex["boundary_warning"] or {}).get("text"),
        }
    return record


def _tutor_record(obs: dict, outcome, info: dict, tutor, explain: bool) -> dict:
    meta = TABLE[outcome.action]
    record = {"action": outcome.action, "title": meta.get("title") or outcome.action,
              "action_type": meta["action_type"], "skill_id": meta["skill_id"],
              "difficulty": meta.get("difficulty"), "forced": bool(outcome.forced),
              "repeat": bool(info.get("repeat")), "reward": float(outcome.reward), "explanation": None}
    if not explain:
        return record
    if not isinstance(tutor, TutorPolicy):
        record["explanation"] = {
            "method": "feature_importance", "available": False,
            "summary": "Feature importance explains a learned Q-table; the DQN Tutor has none, so this "
                       "decision is shown without attribution.",
        }
        return record
    ex = explain_tutor_decision(obs, outcome.action, tutor)
    record["explanation"] = {
        "method": "feature_importance", "available": True,
        "decision_source": ex["decision_source"],
        "source_label": SOURCE_LABELS.get(ex["decision_source"], ex["decision_source"]),
        "applicable": bool(ex["attribution_applicable"]),
        "summary": ex["educator_summary"],
        "margin": float(ex["margin"]),
        "attributions": {g: float(ex["attributions"].get(g, 0.0)) for g in GROUPS} if ex["attributions"] else {},
        "top_features": list(ex["top_features"]),
        "sparsity_sentence": ex["sparsity_sentence"],
        "eligible_activities": len(ex["mask_actions"]),
        "claim": ex["claim"],
    }
    return record


def run_explained_episode(algorithm: str = DEFAULT_CASE["algorithm"],
                          training_seed: int = DEFAULT_CASE["training_seed"],
                          profile: str = DEFAULT_CASE["profile"],
                          learner_seed: int = DEFAULT_CASE["learner_seed"], *,
                          explain: bool = True, pair=None, config: dict | None = None) -> dict:
    """Play one test learner with one technique and return its outcome and every explained decision."""
    if profile not in PROFILES:
        raise ValueError(f"Unknown profile {profile!r}")
    if int(learner_seed) not in TEST_SEEDS:
        raise ValueError("Learner seeds must come from the held-out test range 1,000,000 to 1,000,299")
    assessor, tutor = pair if pair is not None else load_pair(algorithm, training_seed)
    env = make_env(config)
    steps: list[dict] = []

    def on_step(views, result):
        a_obs = views[ASSESSOR].observation
        a_out, info = result.outcomes[ASSESSOR], result.info
        step = {"step": int(a_out.step), "attempts_remaining": int(a_obs["attempts_remaining"]),
                "mastery": _mastery(a_obs), "simulator_action": info.get("simulator_action"),
                "assessor": _assessor_record(a_obs, a_out, assessor, explain), "tutor": None}
        if TUTOR in result.outcomes:
            step["tutor"] = _tutor_record(views[TUTOR].observation, result.outcomes[TUTOR], info, tutor, explain)
        steps.append(step)

    row = run_joint_episode(env, assessor, tutor, profile=profile, seed=int(learner_seed), on_step=on_step)
    final_step = steps[-1] if steps else None
    took_final = bool(final_step and final_step["assessor"]["action"] == TAKE_FINAL)
    tutor_explained = [s["tutor"]["explanation"] for s in steps if s["tutor"] and s["tutor"]["explanation"]]
    assessor_explained = [s["assessor"]["explanation"] for s in steps if s["assessor"]["explanation"]]
    return {
        "case": {"algorithm": algorithm, "algorithm_label": ALGORITHMS[algorithm],
                 "training_seed": int(training_seed), "profile": profile, "learner_seed": int(learner_seed)},
        "outcome": {
            "passed": bool(row["passed"]), "official_final": bool(row["official"]),
            "exit_evaluation": bool(row["exit"]), "truncated": bool(row["truncated"]),
            "steps": int(row["steps"]), "attempts_used": int(row["attempts"]),
            "mastery_gain": float(row["mastery_gain"]), "tutor_return": float(row["tutor_return"]),
            "assessor_return": float(sum(s["assessor"]["reward"] for s in steps)),
            "tutor_decisions": int(row["tutor_decisions"]), "repeats": int(row["repeats"]),
            "final_taken_by_assessor": took_final,
        },
        "xai_counts": {
            "assessor_forced": sum(1 for e in assessor_explained if e["status"] == "forced"),
            "assessor_flipped": sum(1 for e in assessor_explained if e["status"] == "flipped"),
            "assessor_no_witness": sum(1 for e in assessor_explained if e["status"] == "no_witness"),
            "tutor_with_attribution": sum(1 for e in tutor_explained if e.get("applicable")),
            "tutor_without_attribution": sum(1 for e in tutor_explained if not e.get("applicable")),
        },
        "steps": steps,
    }


def compare_techniques(profile: str = DEFAULT_CASE["profile"], learner_seed: int = DEFAULT_CASE["learner_seed"],
                       training_seed: int = DEFAULT_CASE["training_seed"],
                       algorithms: tuple[str, ...] = tuple(ALGORITHMS)) -> list[dict]:
    """The same test learner played by each technique (decisions only, no explanations)."""
    config = training_config()
    rows = []
    for algorithm in algorithms:
        episode = run_explained_episode(algorithm, training_seed, profile, learner_seed, explain=False, config=config)
        rows.append({"technique": ALGORITHMS[algorithm], "algorithm": algorithm, **episode["outcome"]})
    return rows


def episode_markdown(episode: dict, max_rows: int | None = None) -> str:
    """Readable log of an explained episode (used for the demo output and the report evidence)."""
    case, out = episode["case"], episode["outcome"]
    lines = [
        f"# Two-agent episode: {case['algorithm_label']}, training seed {case['training_seed']}, "
        f"{case['profile']} learner {case['learner_seed']}",
        "",
        "Simulated learner from the held-out test seeds. Scores in counterfactuals are hypothetical.",
        "",
        f"Outcome: {'passed' if out['passed'] else 'did not pass'} the "
        f"{'official final' if out['official_final'] else 'exit evaluation'}; {out['steps']} joint steps, "
        f"{out['attempts_used']} learning attempts, mastery gain {out['mastery_gain']:.1f} points, "
        f"Assessor reward {out['assessor_return']:.2f}, Tutor reward {out['tutor_return']:.2f}.",
        "",
        "| step | Assessor | Assessor explanation (counterfactual) | Tutor activity | Tutor explanation (feature importance) |",
        "|---|---|---|---|---|",
    ]
    rows = episode["steps"] if max_rows is None else episode["steps"][:max_rows]
    for s in rows:
        a = s["assessor"]
        a_ex = (a["explanation"] or {}).get("sentence", "")
        t = s["tutor"]
        if t:
            t_ex = t["explanation"] or {}
            t_text = t_ex.get("summary", "")
            if t_ex.get("applicable"):
                ranked = sorted(t_ex["attributions"].items(), key=lambda kv: -abs(kv[1]))[:2]
                t_text += " Top groups: " + ", ".join(f"{GROUP_LABELS[g]} {v:+.3f}" for g, v in ranked) + "."
            activity = f"{t['title']} ({t['action_type']})"
        else:
            activity, t_text = "-", "-"
        forced = " (forced)" if a["forced"] else ""
        lines.append(f"| {s['step']} | {a['action']}{forced} | {a_ex.replace('|', '/')} | "
                     f"{activity.replace('|', '/')} | {t_text.replace('|', '/')} |")
    return "\n".join(lines) + "\n"
