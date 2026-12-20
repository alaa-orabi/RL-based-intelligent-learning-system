"""Offline episode measurements. Hidden mastery is read outside the policy boundary."""

import json
from statistics import mean
from src.common.constants import SKILL_IDS
from src.rl.adaptive import confident, difficulty_target


def measure_episode(env, policy, profile, seed):
    obs, _ = env.reset(profile=profile, seed=seed)
    table = env.action_table
    before = env.debug_true_mastery()
    diagnostic = obs["diagnostic_skill_scores"]
    curve = []
    repeats = mastered = premature = matched = sparse = forced = 0
    exposure = {}
    final = None
    steps = 0
    while True:
        action = policy(obs)
        meta = table[action]
        steps += 1
        official = action == "FINAL001" and obs["learning_status"] != "terminated"
        if official:
            premature = int(not confident(obs))
            sparse = int(any(s["evidence_count"] < 4 for s in obs["skills"].values()))
            forced = int(premature and obs["attempts_remaining"] == 0)
        next_obs, _, done, trunc, info = env.step(action)
        if meta["action_type"] == "exercise":
            skill = meta["skill_id"]
            repeated = meta["content_id"] in obs["completed_exercises"]
            repeats += int(repeated)
            mastered += int(
                repeated and obs["skills"][skill]["mastery_estimate"] >= 0.70
            )
            exposure[action] = exposure.get(action, 0) + 1
            matched += int(meta["difficulty"] == difficulty_target(obs, skill))
            curve.append([steps, info["signals"]["score"]])
        if action == "FINAL001":
            final = info["attempts"][0]["skill_scores"]
        obs = next_obs
        if done or trunc:
            break
    after = env.debug_true_mastery()
    final_info = obs.get("final_assessment") or {}
    row = dict(
        profile=profile,
        seed=seed,
        termination_reason=info["termination_reason"],
        course_completed=info["termination_reason"] == "course_completed",
        final_score=final_info.get("score"),
        final_mode=final_info.get("mode"),
        attempts_used=obs["attempts_used"],
        num_steps=steps,
        exercises=len(curve),
        repeats=repeats,
        repeats_after_mastery=mastered,
        max_same_exercise=max(exposure.values(), default=0),
        difficulty_matches=matched,
        premature=premature,
        premature_at_budget=forced,
        sparse_official=sparse,
        official=int(final_info.get("mode") == "official_final"),
        exercise_curve=json.dumps(curve, separators=(",", ":")),
    )
    for s in SKILL_IDS:
        row["pre_" + s] = diagnostic[s]
        row["post_" + s] = final[s] if final else None
        row["gain_" + s] = final[s] - diagnostic[s] if final else None
        row["mastery_" + s] = obs["skills"][s]["mastery_estimate"]
        row["hidden_gain_" + s] = after[s] - before[s]
    row["hidden_gain"] = mean(after[s] - before[s] for s in SKILL_IDS)
    return row


def extra_summary(rows):
    def ratio(top, bottom):
        n = sum(r[bottom] for r in rows)
        return sum(r[top] for r in rows) / n if n else None

    result = dict(
        repeats_per_learner=mean(r["repeats"] for r in rows),
        repeat_share=ratio("repeats", "exercises"),
        repeats_after_mastery=mean(r["repeats_after_mastery"] for r in rows),
        max_exposures_per_learner=mean(r["max_same_exercise"] for r in rows),
        difficulty_match_rate=ratio("difficulty_matches", "exercises"),
        premature_final_rate=ratio("premature", "official"),
        premature_at_budget_rate=ratio("premature_at_budget", "official"),
        sparse_final_rate=ratio("sparse_official", "official"),
        hidden_gain=mean(r["hidden_gain"] for r in rows),
    )
    for tag in ("pre", "post", "gain", "mastery", "hidden_gain"):
        for skill in SKILL_IDS:
            key = f"{tag}_{skill}"
            scores = [r[key] for r in rows if r[key] is not None]
            result[key] = mean(scores) if scores else None
    return result
