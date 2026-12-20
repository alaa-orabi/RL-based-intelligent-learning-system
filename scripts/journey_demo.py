"""Replay two illustrative learners on conditional statements with the shipped policy."""

from pathlib import Path
import json, sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.student_flow import next_recommendation
from src.rl import QLearningPolicy
from src.simulator import LearningEnv


def journey(profile, seed, policy):
    env = LearningEnv(record_trajectory=False)
    obs, _ = env.reset(profile, seed)
    events = []
    while True:
        rec = next_recommendation(env._state, policy)
        after, _, done, trunc, info = env.step(rec["action_id"])
        events.append(
            dict(
                step=len(events) + 1,
                action=rec["action_id"],
                kind=rec["action_type"],
                skill=rec["skill_id"],
                review=rec["review_lesson_id"],
                reason=rec["reason_codes"],
                mastery=rec["estimated_mastery"],
                items=rec["evidence"]["evidence_count"],
                difficulty=rec["evidence"]["difficulty"],
                practice_target=rec["evidence"]["target_difficulty"],
                preceding_scores=obs["recent_scores"].get(rec["skill_id"], []),
                score=info["signals"]["score"],
            )
        )
        obs = after
        if done or trunc:
            break
    relevant = [r for r in events if r["skill"] == "conditionals"]
    return dict(
        profile=profile,
        seed=seed,
        first_conditional_review=next(
            (r["step"] for r in relevant if r["review"]), None
        ),
        first_conditional_challenge=next(
            (r["step"] for r in relevant if r["kind"] == "challenge"), None
        ),
        events=events,
    )


def main():
    p = QLearningPolicy.load()
    paths = [journey("beginner", 2_300_000, p), journey("advanced", 2_300_001, p)]
    out = ROOT / "outputs/demo/journey.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(paths, indent=2), encoding="utf-8")
    for row in paths:
        print({k: v for k, v in row.items() if k != "events"})


if __name__ == "__main__":
    main()
