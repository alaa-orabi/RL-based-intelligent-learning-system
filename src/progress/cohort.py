"""Aggregate teaching indicators from distinct learners; no record identifiers leave this module."""

from collections import defaultdict
from statistics import mean, median, correlation, StatisticsError
from src.common.constants import SKILL_IDS
from src.content.content_bank import get_questions, get_exercises, get_lessons


def summarize_cohort(records, k=5):
    if type(k) is not int or k < 2:
        raise ValueError("Minimum cohort must be at least two.")
    learners = {s["learner_id"]: s for s in records}
    if len(learners) < k:
        return {"suppressed": True, "minimum_cohort": k}
    banks = ("diagnostic", "practice", "final", "challenge", "checkpoint")
    known = set()
    for bank in banks:
        try:
            known.update(q["question_id"] for q in get_questions(bank))
        except ValueError:
            continue
    curriculum = (
        {x["exercise_id"] for x in get_exercises()}
        | {x["lesson_id"] for x in get_lessons()}
        | {"FINAL001", "DIAG001"}
    )
    curriculum.update(
        f"{prefix}{i:03d}" for i in range(1, 4) for prefix in ("CH", "CP")
    )
    material = defaultdict(list)
    item_rows = defaultdict(list)
    distributions = {}
    for skill in SKILL_IDS:
        values = sorted(
            s["skills"][skill]["mastery"]
            for s in learners.values()
            if s["skills"][skill]["has_evidence"]
        )
        if len(values) >= k:
            distributions[skill] = dict(
                contributors=len(values),
                median=median(values),
                q25=values[(len(values) - 1) // 4],
                q75=values[3 * (len(values) - 1) // 4],
            )
    for s in learners.values():
        by_activity = defaultdict(list)
        for a in s.get("attempt_history", []):
            if a["activity_id"] in curriculum and a.get("skill_scores"):
                by_activity[a["activity_id"]].append(a)
        for activity, attempts in by_activity.items():
            forms = defaultdict(int)
            scores = []
            for a in attempts:
                forms[a.get("assessment_id") or activity] += 1
                scores.append(mean(a["skill_scores"].values()))
            material[activity].append(
                (mean(x < 0.7 for x in scores), int(max(forms.values()) > 1))
            )
        first = {}
        for submission in s.get("submission_records", []):
            for q in submission.get("activity_result", {}).get("question_results", []):
                if q.get("question_id") in known:
                    first.setdefault(q["question_id"], float(q["correct"]))
        for item, score in first.items():
            rest = (
                (sum(first.values()) - score) / (len(first) - 1)
                if len(first) > 1
                else None
            )
            item_rows[item].append((score, rest))
    items = {}
    for item, rows in sorted(item_rows.items()):
        if len(rows) < k:
            continue
        paired = [(x, y) for x, y in rows if y is not None]
        discrimination = None
        if len(paired) >= k:
            try:
                discrimination = correlation(*zip(*paired))
            except StatisticsError:
                pass
        items[item] = dict(
            contributors=len(rows),
            difficulty=1 - mean(x for x, _ in rows),
            discrimination=discrimination,
        )
    materials = [
        dict(
            activity=activity,
            contributors=len(rows),
            failure_rate=mean(r[0] for r in rows),
            repeat_rate=mean(r[1] for r in rows),
        )
        for activity, rows in material.items()
        if len(rows) >= k
    ]
    return dict(
        suppressed=False,
        learners=len(learners),
        completion_rate=mean(
            bool(s.get("course_completed")) for s in learners.values()
        ),
        average_attempts=mean(s["learning_attempt_count"] for s in learners.values()),
        exit_rate=mean(
            (s.get("final_assessment") or {}).get("mode") == "exit_evaluation"
            for s in learners.values()
        ),
        mastery=distributions,
        material=sorted(
            materials,
            key=lambda x: (-x["failure_rate"], -x["repeat_rate"], x["activity"]),
        ),
        items=items,
    )
