"""Forward counterfactual search over public, feasible practice-item outcomes."""
from __future__ import annotations

from itertools import product
from statistics import mean

from src.agents.assessor import (
    BUDGET, CONTINUE, TAKE_FINAL, AlwaysFinalAssessor, AssessorPolicy, GuardedAssessor,
    RuleAssessor, assessor_actions, assessor_state_key, decision_reason, next_streak, public_state,
)
from src.common.constants import SKILL_IDS
from src.rl.adaptive import MIN_EVIDENCE, confident

LABEL = {CONTINUE: "continue learning", TAKE_FINAL: "take the final"}
FORCED = {
    "final_locked": "the final is locked by the environment",
    "required_exit_evaluation": "only the exit evaluation is available",
    "budget_exhausted_official_final": "the learning budget is exhausted and the official final is unlocked",
    "only_final_eligible": "the final is the only eligible activity",
    "episode_finished": "this episode has ended",
    "no_eligible_action": "there is no eligible activity",
}


def _advance(s, option, scores):
    """One existing eligible exercise, with a possible sequence of binary item scores."""
    sid = option["skill"]
    item = s["skills"][sid]
    n, m = item["evidence_count"], item["mastery_estimate"]
    k = len(scores)
    new_item = dict(evidence_count=n + k, mastery_estimate=((n + 2) * m + sum(scores)) / (n + 2 + k))
    return {**s, "skills": {**s["skills"], sid: new_item},
            "recent_scores": {**s["recent_scores"], sid: (s["recent_scores"][sid] + list(scores))[-2:]},
            "attempts_remaining": s["attempts_remaining"] - k,
            "confident_continues": next_streak(s, CONTINUE)}


def _changes(original, candidate):
    changed = []
    def add(feature, old, new, scale):
        if abs(new - old) > 1e-12:
            changed.append({"feature": feature, "from": old, "to": new, "scaled": abs(new - old) / scale})
    for sid in SKILL_IDS:
        a, b = original["skills"][sid], candidate["skills"][sid]
        add(f"{sid}.mastery", a["mastery_estimate"], b["mastery_estimate"], 1)
        add(f"{sid}.evidence", a["evidence_count"], b["evidence_count"], BUDGET)
        # Empty score history has neutral mean 0.5 for ranking only.
        add(f"{sid}.recent_mean", mean(original["recent_scores"][sid] or [.5]),
            mean(candidate["recent_scores"][sid] or [.5]), 1)
    add("attempts_remaining", original["attempts_remaining"], candidate["attempts_remaining"], BUDGET)
    return changed


def _phrase(path, other, remaining):
    parts = []
    for sid in SKILL_IDS:
        scores = [v for step in path if step["skill"] == sid for v in step["scores"]]
        if scores:
            parts.append(f"{sum(scores)}/{len(scores)} correct in {sid.replace('_', ' ')}")
    return (f"After additional practice ({', '.join(parts)}), the same policy would "
            f"{LABEL[other]} with {remaining} learning attempts left.")


SKILL_NAME = {"variables_types": "variables and types"}
NUMBER = {1: "one", 2: "two", 3: "three", 4: "four"}
SPARSE_TEXT = ("This switch after a failed item comes from sparse training data around this state; "
               "an educator may want to review it.")
NONMONOTONE_TEXT = ("This switch after a failed item comes from the learned values around this state, "
                    "which are not monotone in mastery; an educator may want to review it.")
POLICY_TEXT = ("This switch after a failed item comes from the supplied policy, although the learner "
               "would still be below the readiness requirement; an educator may want to review it.")


def _skill(sid):
    return SKILL_NAME.get(sid, sid.replace("_", " "))


def plain_change(steps):
    """Describe hypothetical practice in learner terms, e.g. 'one more wrong answer in conditionals'."""
    parts = []
    for sid in SKILL_IDS:
        scores = [v for step in steps if step["skill"] == sid for v in step["scores"]]
        if not scores:
            continue
        right, wrong = sum(scores), len(scores) - sum(scores)
        bits = ([f"{NUMBER[right]} more correct"] if right else []) + ([f"{NUMBER[wrong]} more wrong"] if wrong else [])
        parts.append(f"{' and '.join(bits)} {'answer' if len(scores) == 1 else 'answers'} in {_skill(sid)}")
    return ", and ".join(parts)


def _table(policy):
    if isinstance(policy, GuardedAssessor):
        return policy.base
    return policy if isinstance(policy, AssessorPolicy) else None


def _boundary_warning(winners, other, policy):
    """Flag a witness where a failed item moves a not-yet-ready learner toward the final."""
    if other != TAKE_FINAL:
        return None
    table = _table(policy)
    for index, witness in enumerate(winners):
        after = witness["observation"]
        failed = sum(1 for step in witness["steps"] for v in step["scores"] if v == 0)
        if not failed or confident(after):
            continue
        below = [sid for sid, v in after["skills"].items() if v["mastery_estimate"] + 1e-12 < after["mastery_threshold"]]
        short = [sid for sid, v in after["skills"].items() if v["evidence_count"] < MIN_EVIDENCE]
        untried = None
        if table is not None:
            row = table.q_values.get(assessor_state_key(after))
            untried = [a for a in (CONTINUE, TAKE_FINAL) if row is None or a not in row]
            text = SPARSE_TEXT if untried else NONMONOTONE_TEXT
        else:
            text = POLICY_TEXT
        return dict(kind="failed_item_moves_toward_final", witness_index=index, failed_items=failed,
                    skills_below_threshold=below, skills_short_of_evidence=short,
                    untried_actions=untried, text=text)
    return None


def _basis(s, action, policy):
    if isinstance(policy, GuardedAssessor):
        return ("The learned table is guarded: it may not take a voluntary final until every skill meets the "
                "mastery and evidence requirements. " + _basis(s, action, policy.base))
    if isinstance(policy, AssessorPolicy):
        row = policy.q_values.get(assessor_state_key(s), {})
        wait, take = row.get(CONTINUE, 0.), row.get(TAKE_FINAL, 0.)
        if wait != take:
            return f"The learned values favour {LABEL[action]} (continue {wait:.3f}, final {take:.3f})."
        prefix = "The learned values tie, so the readiness rule decides. "
    else:
        prefix = ""
    if isinstance(policy, (RuleAssessor, AssessorPolicy)):
        target = s["mastery_threshold"]
        gaps = [f"{sid.replace('_', ' ')} {v['mastery_estimate']:.3f} mastery, {v['evidence_count']} evidence items"
                for sid, v in s["skills"].items()
                if v["evidence_count"] < MIN_EVIDENCE or v["mastery_estimate"] + 1e-12 < target]
        if gaps:
            return (f"{prefix}Readiness requires {target:.0%} mastery and {MIN_EVIDENCE} items in each skill. "
                    f"The remaining gaps are {', '.join(gaps)}.")
        return prefix + "Every skill meets the mastery and evidence requirements."
    if isinstance(policy, AlwaysFinalAssessor):
        return "This baseline takes the final at its first eligible opportunity."
    return f"The supplied policy selects {LABEL[action]} on the observed inputs."


def explain_assessor_decision(obs: dict, action: str | None, policy, *, horizon: int = 3, exploratory: bool = False) -> dict:
    """Up to three witnessed flips, ranked by distance on the declared bounded intervention grid."""
    if type(horizon) is not int or not 1 <= horizon <= 4:
        raise ValueError("Search horizon must be an integer between one and four counted attempts")
    s = public_state(obs)
    allowed = assessor_actions(s)
    if action not in allowed and not (not allowed and action is None):
        raise ValueError("The logged action is not legal in this observation")
    other = TAKE_FINAL if action == CONTINUE else CONTINUE if action == TAKE_FINAL else None
    reason = decision_reason(s)
    out = dict(action=action, alternative_action=other, reason=reason, forced=len(allowed) == 1,
               horizon=horizon, counterfactuals=[], examined=0,
               boundary_warning=None, smallest_change=None)
    if len(allowed) < 2:
        sentence = (f"The Assessor must {LABEL[action]} because {FORCED[reason]}." if action
                    else f"There is no Assessor decision because {FORCED[reason]}.")
        return {**out, "status": "forced" if action else "finished", "sentence": sentence,
                "why_not": f"The action mask offers no alternative because {FORCED[reason]}."}
    if exploratory:
        return {**out, "status":"exploration", "sentence":"This action was selected during random exploration.",
                "why_not":"A random training draw has no greedy decision boundary to explain."}
    if policy(s) != action:
        raise ValueError("The supplied policy does not reproduce the logged decision")
    frontier = [(s, [])]
    best = {}
    while frontier:
        here, path = frontier.pop()
        spent = s["attempts_remaining"] - here["attempts_remaining"]
        for option in here["practice_options"]:
            k = option["items"]
            # Preserve at least one remaining attempt so a proposed flip is voluntary.
            if k < 1 or spent + k > horizon or k >= here["attempts_remaining"]:
                continue
            for scores in product((0, 1), repeat=k):
                candidate = _advance(here, option, scores)
                next_path = [*path, {"activity":option["action_id"], "skill":option["skill"], "scores":list(scores)}]
                out["examined"] += 1
                if spent + k < horizon:
                    frontier.append((candidate, next_path))
                if policy(candidate) != other:
                    continue
                changes = _changes(s, candidate)
                # Ten bounded features: three per skill plus remaining budget.
                distance = sum(x["scaled"] for x in changes) / (3 * len(SKILL_IDS) + 1)
                signature = tuple((sid, sum(v for step in next_path if step["skill"] == sid for v in step["scores"])
                                   * 2 - sum(len(step["scores"]) for step in next_path if step["skill"] == sid))
                                  for sid in sorted({step["skill"] for step in next_path}))
                # Group by skill set and positive/zero/negative direction for diversity.
                family = tuple((sid, (v > 0) - (v < 0)) for sid, v in signature)
                path_key = tuple((step["activity"], tuple(step["scores"])) for step in next_path)
                rank = (round(distance, 12), len(changes), spent + k, path_key)
                if family not in best or rank < best[family][0]:
                    best[family] = (rank, dict(action=other, distance=distance,
                          changed_features=len(changes), changes=changes, steps=next_path, observation=candidate))
    winners = [value for _, value in sorted(best.values(), key=lambda x:x[0])[:3]]
    for item in winners:
        if policy(item["observation"]) != other:
            raise ValueError("Policy must be deterministic during explanation")
    out["counterfactuals"] = winners
    if not winners:
        sentence = (f"The Assessor chose to {LABEL[action]}. No practice outcome within {horizon} more attempts "
                    f"would change this choice (hypothetical scores tested).")
        return {**out, "status":"no_witness", "sentence":sentence,
                "why_not":_basis(s, action, policy) + " Every tested practice outcome kept the same decision."}
    top = winners[0]
    warning = _boundary_warning(winners, other, policy)
    change = plain_change(top["steps"])
    sentence = (f"The Assessor chose to {LABEL[action]}. It would {LABEL[other]} instead after {change} "
                f"(hypothetical scores).")
    if warning and warning["witness_index"] == 0:
        sentence += " Educator review suggested: the switch after a wrong answer is a boundary of the learned table."
    detail = _phrase(top["steps"], other, top["observation"]["attempts_remaining"])
    why = _basis(s, action, policy) + " " + detail + (" " + warning["text"] if warning else "")
    return {**out, "status":"flipped", "sentence":sentence, "why_not":why,
            "boundary_warning":warning, "smallest_change":change}
