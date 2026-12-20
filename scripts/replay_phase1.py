"""Measure repeat and readiness metrics against the supplied, unmodified Phase 1 checkout."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import csv
import sys


def replay(case):
    checkout, profile, start, count = case
    sys.path.insert(0, str(checkout))
    from src.simulator import LearningEnv
    from src.rl import QLearningPolicy

    env = LearningEnv()
    policy = QLearningPolicy.load(checkout / "outputs/main_policy.json")
    rows = []
    for seed in range(start, start + count):
        obs, _ = env.reset(profile=profile, seed=seed)
        repeats = exercises = mastered = premature = matched = 0
        baseline = env.debug_true_mastery()
        pre = obs["diagnostic_skill_scores"]
        recent = {s: [] for s in pre}
        exposures = {}
        post = None
        while True:
            action = policy(obs)
            meta = policy.action_table[action]
            if meta["action_type"] == "exercise":
                exercises += 1
                exposure = meta["content_id"]
                exposures[exposure] = exposures.get(exposure, 0) + 1
                skill = meta["skill_id"]
                prior = recent[skill][-2:]
                target = (
                    1
                    if prior and prior[-1] < 0.5
                    else 3
                    if len(prior) == 2 and min(prior) >= 0.8
                    else 2
                    if obs["skills"][skill]["mastery_estimate"] >= 0.55
                    else 1
                )
                matched += int(meta["difficulty"] == target)
                repeat = meta["content_id"] in obs["completed_exercises"]
                repeats += repeat
                mastered += (
                    repeat
                    and obs["skills"][meta["skill_id"]]["mastery_estimate"] >= 0.7
                )
            if action == "FINAL001" and obs["learning_status"] != "terminated":
                premature = int(
                    any(
                        v["evidence_count"] < 4 or v["mastery_estimate"] < 0.7
                        for v in obs["skills"].values()
                    )
                )
            obs, _, done, trunc, info = env.step(action)
            if meta["action_type"] == "exercise":
                recent[meta["skill_id"]].extend(a["score"] for a in info["attempts"])
            if action == "FINAL001":
                post = info["attempts"][0]["skill_scores"]
            if done or trunc:
                break
        rows.append(
            dict(
                profile=profile,
                seed=seed,
                difficulty_matches=matched,
                max_same_exercise=max(exposures.values(), default=0),
                hidden_gain=sum(env.debug_true_mastery()[s] - baseline[s] for s in pre)
                / len(pre),
                prepost_gain=sum(post[s] - pre[s] for s in pre) / len(pre)
                if post
                else None,
                attempts=obs["attempts_used"],
                completion=int(info["termination_reason"] == "course_completed"),
                exercise_actions=exercises,
                repeats=repeats,
                repeats_after_mastery=mastered,
                premature=premature,
                official=int(obs["final_assessment"]["mode"] == "official_final"),
            )
        )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("--episodes", type=int, default=300)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument(
        "--out", type=Path, default=Path("outputs/evaluation_v1/replay_main.csv")
    )
    a = parser.parse_args()
    cases = [
        (a.checkout.resolve(), p, 1_000_000 + i, min(25, a.episodes - i))
        for p in ("beginner", "intermediate", "advanced")
        for i in range(0, a.episodes, 25)
    ]
    with ProcessPoolExecutor(a.workers) as pool:
        rows = [r for chunk in pool.map(replay, cases) for r in chunk]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
