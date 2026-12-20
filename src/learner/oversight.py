"""Audited, learner-scoped guidance. The policy can only restrict canonical candidates."""

from datetime import datetime, timezone
import re
from src.common.constants import SKILL_IDS

REASONS = (
    "Observed difficulty",
    "Extend a strength",
    "Align with course objective",
    "Correct prior guidance",
)


def add_override(state, kind, target, actor, reason, action_table):
    if not re.fullmatch(r"EDU-[0-9]{2,6}", actor or "") or reason not in REASONS:
        raise ValueError(
            "Select a reason and a pseudonymous educator code (e.g. EDU-01)."
        )
    if kind not in {"pin", "block", "remediate", "clear"}:
        raise ValueError("Unknown intervention.")
    if kind in {"pin", "block"} and target not in action_table:
        raise ValueError("Choose a known activity.")
    if kind == "block" and target == "FINAL001":
        raise ValueError("The required final or exit assessment must remain available.")
    if kind == "remediate" and target not in SKILL_IDS:
        raise ValueError("Choose a curriculum skill.")
    event = dict(
        kind=kind,
        target=None if kind == "clear" else target,
        actor=actor,
        reason=reason,
        timestamp=datetime.now(timezone.utc).isoformat(),
        at_attempt=len(state["attempt_history"]),
    )
    return {**state, "educator_audit": [*state.get("educator_audit", []), event]}


def apply_overrides(state, candidates, table):
    blocked = set()
    directive = None
    for event in state.get("educator_audit", []):
        kind, target = event["kind"], event["target"]
        if kind == "clear":
            blocked.clear()
            directive = None
        elif kind == "block":
            blocked.add(target)
        else:
            directive = event
    allowed = [a for a in candidates if a not in blocked]
    if not directive:
        return allowed, False, bool(blocked & set(candidates))
    kind, target = directive["kind"], directive["target"]
    since = state["attempt_history"][directive["at_attempt"] :]
    if kind == "pin":
        consumed = (
            any(r["activity_id"] == table[target]["content_id"] for r in since)
            if target in table
            else True
        )
        matches = [target] if target in allowed else []
    else:
        consumed = any(target in r.get("skill_scores", {}) for r in since)
        matches = [
            a
            for a in allowed
            if table[a]["skill_id"] == target
            and table[a]["action_type"] in ("exercise", "checkpoint")
        ]
        if not matches:
            matches = [
                a
                for a in allowed
                if table[a]["skill_id"] == target
                and table[a]["action_type"] == "lesson"
            ]
    directed = bool(matches) and not consumed
    return (matches if directed else allowed), directed, bool(blocked & set(candidates))


def validate_audit(events, attempt_count):
    from src.simulator.actions import build_action_table

    if not isinstance(events, list):
        raise ValueError("Invalid educator audit")
    table = build_action_table()
    for e in events:
        if (
            not isinstance(e, dict)
            or not re.fullmatch(r"EDU-[0-9]{2,6}", str(e.get("actor", "")))
            or e.get("reason") not in REASONS
        ):
            raise ValueError("Invalid educator identity or reason")
        if (
            e.get("kind") not in ("clear", "remediate", "pin", "block")
            or type(e.get("at_attempt")) is not int
            or not 0 <= e["at_attempt"] <= attempt_count
        ):
            raise ValueError("Invalid educator event")
        if e["kind"] in ("pin", "block") and e.get("target") not in table:
            raise ValueError("Invalid educator activity")
        if e["kind"] == "remediate" and e.get("target") not in SKILL_IDS:
            raise ValueError("Invalid remediation target")
        datetime.fromisoformat(e["timestamp"])
