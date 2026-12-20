from src.rl.adaptive import candidate_actions, difficulty_target, confident
from src.rl.policy import observation_state_key
from src.simulator import LearningEnv


def test_sparse_mastery_and_difficulty_response():
    env = LearningEnv()
    obs, _ = env.reset(seed=40)
    for s in obs["skills"].values():
        s.update(mastery_estimate=0.92, evidence_count=1)
    obs["eligible_actions"] = ["FINAL001", "ACT-L-LES001"]
    assert not confident(obs)
    assert candidate_actions(obs, env.action_table) == ["ACT-L-LES001"]
    obs["recent_scores"]["loops"] = [0]
    assert difficulty_target(obs, "loops") == 1
    obs["recent_scores"]["loops"] = [1, 1]
    assert difficulty_target(obs, "loops") == 3
    key = observation_state_key(obs, env.action_table)
    for s in obs["skills"].values():
        s["evidence_count"] = 8
    assert candidate_actions(obs, env.action_table) == ["FINAL001"]
    assert key != observation_state_key(obs, env.action_table)
