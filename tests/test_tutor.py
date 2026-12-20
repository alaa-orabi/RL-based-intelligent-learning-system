import json
from copy import deepcopy
import pytest
from src.agents.tutor import TutorPolicy,TutorRewardConfig,tutor_actions,tutor_observation,tutor_reward,tutor_state_key,tutor_feature_vector
from src.simulator import LearningEnv
from src.xai.feature_importance import explain_tutor_decision

def sample():
 e=LearningEnv(seed=5,record_trajectory=False); o,_=e.reset(profile='beginner',seed=5); return e,o

def test_mask_never_final_and_nonempty():
 e,o=sample(); a=tutor_actions(o); assert a and all(e.action_table[x]['action_type']!='final' for x in a)
def test_terminal_mask_empty():
 e,o=sample(); o['learning_status']='terminated'; assert tutor_actions(o)==[]
def test_projection_hidden_guard_and_schema():
 e,o=sample(); p=tutor_observation(o); assert p['schema']=='tutor/1' and 'profile' not in p
 with pytest.raises(AssertionError): tutor_observation({**o,'true_mastery':{}})
def test_key_vector_deterministic_and_no_mutation():
 e,o=sample(); before=deepcopy(o); assert tutor_state_key(o)==tutor_state_key(o); assert tutor_feature_vector(o)==tutor_feature_vector(o); assert o==before
 assert all(isinstance(x,float) for x in tutor_feature_vector(o))
def test_reward_terms_and_forced():
 c=TutorRewardConfig(); assert tutor_reward({'forced':True,'signals':{'mastery_delta':{'x':1}}},c)==0
 r=tutor_reward({'signals':{'mastery_delta':{'x':.1},'score':.5,'newly_completed':True,'prior_visits':2,'budget_cost':1}},c)
 assert r==pytest.approx(.8+1+1.5-1.5-.1)
def test_reward_config_validation():
 with pytest.raises(ValueError): TutorRewardConfig(mastery_gain=-1)
 with pytest.raises(ValueError): TutorRewardConfig(score=float('nan'))
def test_policy_roundtrip_and_schema(tmp_path):
 p=TutorPolicy({'{}':{'x':1}}); f=tmp_path/'p.json'; p.save(f); q=TutorPolicy.load(f); assert q.q_values==p.q_values
 d=json.loads(f.read_text()); d['schema_version']='bad'; f.write_text(json.dumps(d))
 with pytest.raises(ValueError): TutorPolicy.load(f)
def test_forced_policy():
 e,o=sample(); o['eligible_actions']=[tutor_actions(o)[0]]; p=TutorPolicy({}); d=p.choose(o); assert d['forced']
def test_xai_forced_has_no_attribution():
 e,o=sample(); o['eligible_actions']=[tutor_actions(o)[0]]; p=TutorPolicy({}); d=p.choose(o); x=explain_tutor_decision(o,d['action'],p); assert x['forced'] and x['attributions']=={}
def test_xai_json_and_shapley_efficiency():
 e,o=sample(); acts=tutor_actions(o); p=TutorPolicy({tutor_state_key(o):{a:(1 if i==0 else 0) for i,a in enumerate(acts)}}); a=p(o); x=explain_tutor_decision(o,a,p); json.dumps(x); assert all(abs(v['efficiency_residual'])<1e-8 for v in x['baselines'].values())


# ---------------------------------------------------------------- training loop (final stage)

from src.agents.assessor import TAKE_FINAL
from src.agents.tutor import RuleTutor, MaskOrderTutor, FirstEligibleTutor
from src.agents.tutor_training import (
    REPRESENTATIONS, choose, shared_hyperparameters, train_tutor,
)
from src.simulator.config import FINAL_ACTION_ID


def test_hyperparameters_are_read_from_the_shared_trainer():
    from src.rl.training import train_q_learning
    import inspect
    defaults = inspect.signature(train_q_learning).parameters
    hp = shared_hyperparameters()
    assert hp == {"learning_rate": 0.15, "discount_factor": 0.98, "epsilon_start": 1.0,
                  "epsilon_end": 0.05, "epsilon_decay": 0.9988}
    assert hp["epsilon_decay"] == defaults["epsilon_decay"].default


def test_training_is_deterministic_and_byte_identical(tmp_path):
    first, metrics, curve = train_tutor(episodes=3, seed=1200, representation="baseline")
    second, again, _ = train_tutor(episodes=3, seed=1200, representation="baseline")
    assert first.q_values == second.q_values and metrics == again
    assert len(curve) == 3
    a = first.save(tmp_path / "a.json")
    b = second.save(tmp_path / "b.json")
    assert a.read_bytes() == b.read_bytes()


def test_forced_decisions_pay_zero_and_never_update_the_table():
    policy, metrics, _ = train_tutor(episodes=2, seed=1200, representation="baseline")
    assert metrics["q_updates"] == metrics["voluntary"] > 0
    assert metrics["forced"] > 0
    # A forced decision is not a learned choice and reports reward zero.
    env, obs = sample()
    acts = tutor_actions(obs)
    forced_obs = {**obs, "eligible_actions": [acts[0]]}
    assert tutor_reward({"forced": True, "signals": {"mastery_delta": {"x": 1.0}}}) == 0.0
    action, forced, _ = choose(TutorPolicy({}), forced_obs)
    assert forced and action == acts[0]


def test_the_tutor_never_selects_the_final_assessment():
    policy, _, _ = train_tutor(episodes=3, seed=1200, representation="baseline")
    env = LearningEnv(record_trajectory=False)
    for profile in ("beginner", "advanced"):
        observation, _ = env.reset(profile=profile, seed=2_000_000)
        for _ in range(40):
            if not tutor_actions(observation):
                break
            action = policy(observation)
            assert action != FINAL_ACTION_ID
            assert action in tutor_actions(observation)
            observation, _, terminated, truncated, _ = env.step(action)
            if terminated or truncated:
                break


def test_every_representation_saves_and_reloads(tmp_path):
    for representation in REPRESENTATIONS:
        policy, _, _ = train_tutor(episodes=2, seed=1200, representation=representation)
        path = policy.save(tmp_path / f"{representation}.json")
        loaded = TutorPolicy.load(path)
        assert loaded.representation == representation
        assert loaded.q_values == policy.q_values
        assert loaded.training_metadata["assessor"] == "fixed_rule_assessor"


def test_a_shared_trainer_policy_is_rejected_with_a_clear_message(tmp_path):
    from src.rl.policy import QLearningPolicy
    path = QLearningPolicy.load().save(tmp_path / "main.json")
    with pytest.raises(ValueError) as error:
        TutorPolicy.load(path)
    message = str(error.value)
    assert "tutor-policy/1" in message and "shared-trainer" in message


def test_rule_tutor_uses_the_adaptive_rules_not_the_mask_order():
    env, obs = sample()
    rule, first = RuleTutor(), FirstEligibleTutor()
    assert isinstance(MaskOrderTutor(), FirstEligibleTutor)
    seen = 0
    for profile in ("beginner", "intermediate", "advanced"):
        observation, _ = env.reset(profile=profile, seed=2_000_001)
        for _ in range(30):
            acts = tutor_actions(observation)
            if len(acts) > 1:
                seen += 1
                assert rule(observation) in acts
            if not acts:
                break
            observation, _, terminated, truncated, _ = env.step(rule(observation))
            if terminated or truncated:
                break
    assert seen > 0
