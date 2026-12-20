"""Public decision features and interpretable constraints shared during training and inference."""

from collections import Counter, defaultdict
from src.common.constants import SKILL_IDS

MIN_EVIDENCE = 4


def interaction_features(state):
    recent = {s: [] for s in SKILL_IDS}
    forms = defaultdict(Counter)
    for a in state.get("attempt_history", []):
        if a["activity_type"] == "practice":
            forms[a["activity_id"]][a.get("assessment_id") or a["activity_id"]] += 1
        if a["activity_type"] in ("practice", "checkpoint", "challenge"):
            for skill, score in a.get("skill_scores", {}).items():
                recent[skill].append(score)
    visits = {a: max(counts.values()) for a, counts in forms.items()}
    recent = {s: scores[-2:] for s, scores in recent.items()}
    used = state.get("learning_attempt_count", 0)
    distinct = sum(
        a["activity_type"] in ("lesson", "practice", "challenge", "checkpoint")
        for a in state.get("activity_history", [])
    )
    return dict(
        recent_scores=recent,
        exercise_visits=visits,
        pace=round(used / max(1, distinct), 2),
        preferences=dict(state.get("preferences", {})),
    )


def difficulty_target(obs, skill):
    scores = obs.get("recent_scores", {}).get(skill, [])
    if scores and scores[-1] < 0.5:
        return 1
    if len(scores) >= 2 and min(scores) >= 0.8:
        return 3
    return 2 if obs["skills"][skill]["mastery_estimate"] >= 0.55 else 1


def confident(obs):
    return all(
        v["evidence_count"] >= MIN_EVIDENCE
        and v["mastery_estimate"] + 1e-12 >= obs.get("mastery_threshold", 0.70)
        for v in obs["skills"].values()
    )


def candidate_actions(obs, table, mode="full"):
    eligible = list(obs["eligible_actions"])
    if mode not in ("full", "no_difficulty") or len(eligible) < 2:
        return eligible
    if "FINAL001" in eligible:
        if confident(obs):
            return ["FINAL001"]
        eligible.remove("FINAL001")
    challenges = [
        a
        for a in eligible
        if table[a]["action_type"] == "challenge"
        and (
            mode == "no_difficulty" or difficulty_target(obs, table[a]["skill_id"]) >= 2
        )
    ]
    if challenges:
        return challenges
    # A fresh delayed measurement is particularly useful after uneven performance.
    checks = [a for a in eligible if table[a]["action_type"] == "checkpoint"]
    if checks:
        return checks
    visits = obs.get("exercise_visits", {})
    # When fresh material exists, cap repeated exposures. If the prerequisite
    # is still locked, spread remedial practice across its least seen forms.
    fresh = [
        a
        for a in eligible
        if table[a]["action_type"] != "exercise"
        or visits.get(table[a]["content_id"], 0) == 0
    ]
    if fresh:
        return fresh
    below = [
        a
        for a in eligible
        if obs["skills"][table[a]["skill_id"]]["mastery_estimate"]
        < obs.get("mastery_threshold", 0.70)
    ]
    pool = below or eligible
    least = min(visits.get(table[a]["content_id"], 0) for a in pool)
    return [a for a in pool if visits.get(table[a]["content_id"], 0) == least]


def fit_priority(action, obs, table):
    meta = table[action]
    skill = meta["skill_id"]
    if not skill:
        return 0
    if meta["action_type"] == "exercise":
        return 3 - abs(meta["difficulty"] - difficulty_target(obs, skill))
    return 1


def preference_priority(obs, meta):
    pref = obs.get("preferences", {})
    kind = meta["action_type"]
    return (
        int(pref.get("format") == "reading" and kind == "lesson")
        + int(pref.get("format") == "practice" and kind == "exercise")
        + int(pref.get("pace") == "quick" and meta.get("difficulty", 0) in (2, 3))
        + int(pref.get("pace") == "steady" and meta.get("difficulty", 0) == 1)
    )
