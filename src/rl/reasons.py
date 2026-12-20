"""Learner-visible rationales constructed only from the public observation and curriculum."""

from src.rl.adaptive import difficulty_target, MIN_EVIDENCE, fit_priority

REASON_CODES = {
    "GAP",
    "PREREQUISITE",
    "REMEDIATION",
    "READY_FOR_CHALLENGE",
    "LOW_CONFIDENCE",
    "GOAL_PRIORITY",
    "EDUCATOR_OVERRIDE",
    "BUDGET",
    "CHECKPOINT",
    "PROGRESSION",
    "READY_FOR_FINAL",
}


def explain(obs, meta, table, directed, goal, review_id=None):
    sid = meta["skill_id"]
    data = obs["skills"].get(sid, {})
    remaining = obs["attempts_remaining"]
    count = data.get(
        "evidence_count", min(v["evidence_count"] for v in obs["skills"].values())
    )
    mastery = data.get(
        "mastery_estimate", min(v["mastery_estimate"] for v in obs["skills"].values())
    )
    evidence = dict(
        estimated_mastery=mastery,
        evidence_count=count,
        attempts_left=remaining,
        attempts_per_distinct_activity=obs["pace"],
        difficulty=meta.get("difficulty"),
        target_difficulty=difficulty_target(obs, sid) if sid else None,
    )
    codes = []
    if directed:
        codes.append("EDUCATOR_OVERRIDE")
    if goal:
        codes.append("GOAL_PRIORITY")
    kind = meta["action_type"]
    if kind == "final":
        codes.append(
            "BUDGET"
            if remaining == 0 or obs["learning_status"] == "terminated"
            else "READY_FOR_FINAL"
        )
        phrase = (
            "The budget leaves one assessment"
            if "BUDGET" in codes
            else "The course requirements allow the final assessment"
        )
        label = "weakest skill"
    else:
        label = sid.replace("_", " ")
        if count < MIN_EVIDENCE:
            codes.append("LOW_CONFIDENCE")
        if mastery < obs["mastery_threshold"]:
            codes.append("GAP")
        if kind == "challenge":
            codes.append("READY_FOR_CHALLENGE")
            phrase = "Try a more demanding problem after demonstrating readiness"
        elif kind == "checkpoint":
            codes.append("CHECKPOINT")
            phrase = "Check your understanding with fresh questions after practice"
        elif review_id:
            codes.append("REMEDIATION")
            phrase = "Review the linked lesson and try the next activity after a recent error"
        else:
            codes.append(
                "PREREQUISITE"
                if kind == "lesson" and meta["skill_id"] != "loops"
                else "PROGRESSION"
            )
            phrase = (
                "Build the foundation with this lesson"
                if kind == "lesson"
                else "Practise with this exercise"
            )
    goal_note = " for your selected goal" if goal else ""
    actor = (
        "Following educator guidance, " + phrase[0].lower() + phrase[1:]
        if directed
        else phrase
    )
    mastery_label = f"{mastery:.0%}" if count else "not yet assessed"
    if not count:
        evidence["estimated_mastery"] = None
    sentence = f"{actor}{goal_note} ({label}, estimated mastery {mastery_label}, {count} evidence items, {remaining} attempts left)."
    return dict(
        reason_codes=codes,
        explanation=sentence,
        evidence=evidence,
        review_lesson_id=review_id,
    )


def alternatives(obs, chosen, table):
    allowed = [a for a in obs["eligible_actions"] if a != chosen]

    def rank(a):
        meta = table[a]
        fresh = meta["content_id"] not in obs["completed_exercises"]
        return fresh, fit_priority(a, obs, table)

    return [
        dict(
            action_id=a,
            kind=table[a]["action_type"],
            skill=table[a]["skill_id"],
            title=table[a].get("title", table[a]["content_id"]),
        )
        for a in sorted(allowed, key=rank, reverse=True)[:3]
    ]
