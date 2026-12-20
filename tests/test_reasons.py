import json
from src.rl import QLearningPolicy
from src.rl.reasons import REASON_CODES
from app.student_flow import next_recommendation
from src.simulator import LearningEnv


def test_every_step_has_safe_reasons_and_alternatives():
    env = LearningEnv()
    policy = QLearningPolicy({})
    obs, _ = env.reset(seed=1_980_000)
    assert "beginner" not in obs["learner_id"] and "1980000" not in obs["learner_id"]
    while True:
        rec = next_recommendation(env._state, policy)
        assert rec["reason_codes"] and set(rec["reason_codes"]) <= REASON_CODES
        assert {a["action_id"] for a in rec["alternatives"]} <= set(
            obs["eligible_actions"]
        ) - {rec["action_id"]}
        assert (
            "attempts left" in rec["explanation"]
            and rec["evidence"]["attempts_left"] == obs["attempts_remaining"]
        )
        assert all(
            key not in json.dumps(rec)
            for key in (
                "true_mastery",
                "correct_answer",
                "submitted_answers",
                "profile_name",
            )
        )
        obs, _, done, trunc, _ = env.step(rec["action_id"])
        if done or trunc:
            break
