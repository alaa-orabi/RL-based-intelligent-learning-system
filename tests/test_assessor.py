"""Public contract and integration tests for Person 1."""
from copy import deepcopy
from dataclasses import FrozenInstanceError, replace
import json

import pytest

from src.agents.assessor import (CONTINUE, TAKE_FINAL, AlwaysFinalAssessor, AssessorPolicy,
    AssessorRewardConfig, RuleAssessor, assessor_actions, assessor_feature_vector,
    assessor_observation, assessor_reward, assessor_state_key, decision_reason, next_streak,
    observation_hash, public_state)
from src.common.constants import SKILL_IDS
from src.simulator import LearningEnv
from src.simulator.observation import assert_no_hidden_information


def public(eligible=("ACT-E-EX001", "ACT-E-EX005", "ACT-E-EX009", "FINAL001"),
           remaining=12, mastery=.75, evidence=6):
    return dict(skills={k:dict(mastery_estimate=mastery, evidence_count=evidence) for k in SKILL_IDS},
                recent_scores={k:[0., 1.] for k in SKILL_IDS}, mastery_threshold=.7,
                eligible_actions=list(eligible), learning_status="active", attempts_remaining=remaining,
                final_assessment=None)


def transition(s, a, after):
    return dict(observation=s, action=a, next_observation=after)


def test_projection_matches_live_simulator_and_never_mutates_it():
    obs, _ = LearningEnv(seed=17).reset()
    old = deepcopy(obs)
    s = assessor_observation(obs)
    assert_no_hidden_information(s)
    assert not set(s) & {"learner_id", "attempts_used", "completed_lessons", "completed_exercises"}
    assert obs == old and not s["final_eligible"]
    assert len(assessor_feature_vector(obs)) == 16
    assert assessor_state_key(s) == assessor_state_key(obs)
    assert observation_hash(obs) == observation_hash(s)
    s["skills"]["loops"]["evidence_count"]+=1
    assert obs == old


@pytest.mark.parametrize("fn", [assessor_observation, assessor_actions, assessor_state_key,
                               assessor_feature_vector, RuleAssessor(), AlwaysFinalAssessor(), AssessorPolicy()])
def test_forbidden_information_is_rejected_at_public_inputs(fn):
    obs = public()
    obs["extra"] = {"true_mastery":.99}
    with pytest.raises(AssertionError):
        fn(obs)


@pytest.mark.parametrize("bad", [True, float("nan"), float("inf"), -float("inf")])
def test_config_rejects_invalid_numbers(bad):
    with pytest.raises((TypeError, ValueError)):
        AssessorRewardConfig(early_penalty=bad)


@pytest.mark.parametrize("field,value", [("attempt_cost", -1), ("delay_penalty", -1), ("final_fail", 0), ("final_pass", -1)])
def test_config_enforces_signs(field, value):
    with pytest.raises(ValueError):
        AssessorRewardConfig(**{field:value})


def test_weights_are_frozen():
    cfg = AssessorRewardConfig()
    with pytest.raises(FrozenInstanceError):
        cfg.attempt_cost = 1


@pytest.mark.parametrize("allowed,r,expected", [
    (["ACT-E-EX001"], 10, [CONTINUE]), (["FINAL001", "ACT-E-EX001"], 10, [CONTINUE, TAKE_FINAL]),
    (["FINAL001", "ACT-E-EX001"], 0, [TAKE_FINAL]), (["ACT-E-EX001"], 0, []), ([], 10, [])])
def test_mask(allowed, r, expected):
    assert assessor_actions(public(allowed, remaining=r)) == expected


def test_learned_table_cannot_override_canonical_lock_or_take_a_second_final():
    raw = public(["ACT-E-EX001"])
    p = AssessorPolicy({assessor_state_key(raw):{TAKE_FINAL:1e6}})
    assert p(raw) == AlwaysFinalAssessor()(raw) == CONTINUE
    raw["final_assessment"] = {"mode":"official_final", "passed":True}
    assert assessor_actions(raw) == []
    with pytest.raises(ValueError):
        p(raw)
    assert assessor_actions(assessor_observation(public(), done=True)) == []


def test_exit_versus_official_at_budget_and_no_learning_signal():
    for mode, reason in [("active", "budget_exhausted_official_final"), ("terminated", "required_exit_evaluation")]:
        raw = public(["FINAL001"], remaining=0)
        raw["learning_status"] = mode
        s = assessor_observation(raw)
        assert decision_reason(s) == reason
        assert assessor_reward(transition(s, TAKE_FINAL, s)) == 0
    s = assessor_observation(public(["ACT-E-EX001"]))
    assert assessor_reward(transition(s, CONTINUE, s)) == 0
    with pytest.raises(ValueError):
        assessor_reward(transition(s, TAKE_FINAL, s))


@pytest.mark.parametrize("passed,mastery,expected", [(True, .75, 8), (False, .75, -6), (True, .60, 6), (False, .60, -8)])
def test_terminal_reward_is_observed_official_result(passed, mastery, expected):
    s = assessor_observation(public(mastery=mastery))
    end = deepcopy(s)
    end.update(finished=True, final_assessment={"mode":"official_final", "passed":passed})
    assert assessor_reward(transition(s, TAKE_FINAL, end)) == expected


def test_cost_delay_and_evidence_credit_have_independent_magnitudes():
    s = assessor_observation(public())
    after = deepcopy(s)
    after["attempts_remaining"]-=2
    assert assessor_reward(transition(s, CONTINUE, after)) == pytest.approx(-.20 - .45)
    s["skills"]["loops"]["evidence_count"] = 2
    assert assessor_reward(transition(s, CONTINUE, after)) == pytest.approx(-.20 + 2 * .15)
    s["skills"]["loops"]["evidence_count"] = 4
    after["skills"]["loops"]["evidence_count"] = 10
    assert assessor_reward(transition(s, CONTINUE, after)) == pytest.approx(-.65)
    with pytest.raises(AssertionError):
        assessor_reward({**transition(s, CONTINUE, after), "answer_key":[]})


def test_rule_baselines_and_public_memory():
    s = assessor_observation(public())
    assert RuleAssessor()(s) == TAKE_FINAL and next_streak(s, CONTINUE) == 1
    s["skills"]["loops"]["evidence_count"] = 3
    assert RuleAssessor()(s) == CONTINUE and AlwaysFinalAssessor()(s) == TAKE_FINAL
    assert next_streak(s, CONTINUE) == 0
    s["skills"]["loops"]["evidence_count"] = 4
    s["mastery_threshold"] = .8
    assert RuleAssessor()(s) == CONTINUE


def test_save_load_round_trip_and_reject_wrong_schema(tmp_path):
    s = assessor_observation(public())
    p = AssessorPolicy({assessor_state_key(s):{CONTINUE:2., TAKE_FINAL:-1}},
                     replace(AssessorRewardConfig(), delay_penalty=2), {"seed":18})
    file = p.save(tmp_path / "nested/policy.json")
    q = AssessorPolicy.load(file)
    assert q(s) == p(s) == CONTINUE and q.q_values == p.q_values
    assert q.training_metadata == p.training_metadata and q.reward_config == p.reward_config
    file.write_text(json.dumps({"schema":"foreign", "actions":[]}))
    with pytest.raises(ValueError):
        AssessorPolicy.load(file)
    with pytest.raises(ValueError):
        AssessorPolicy({"s":{TAKE_FINAL:float("nan")}})


def test_harness_reproducible_and_grouped_execution_matches_independent_runs(tmp_path):
    from scripts.assessor_harness import run_case, train_group
    from src.rl.policy import QLearningPolicy
    pa = {"rule":RuleAssessor(), "earliest":AlwaysFinalAssessor()}
    tutor = QLearningPolicy.load()
    def go(p):
        env = LearningEnv(record_trajectory=False)
        return run_case(env, tutor, p, "advanced", 1_000_002)
    grouped = {r["policy"]:r for r in go(pa)}
    assert all(go({n:p})[0] == grouped[n] for n, p in pa.items())
    first = train_group((19, 3, tmp_path / "a"))
    second = train_group((19, 3, tmp_path / "b"))
    assert first == second
    for f in (tmp_path / "a").glob("*.json"):
        assert f.read_bytes() == (tmp_path / "b" / f.name).read_bytes()
    with pytest.raises(ValueError):
        train_group((99_999, 3, tmp_path))


def xai_state(remaining=12):
    # Each of these unlocked practice actions has exactly one scored item.
    return assessor_observation(public(("ACT-E-EX003", "ACT-E-EX007", "ACT-E-EX011", "FINAL001"),
                                       remaining, .75, 6))


@pytest.mark.parametrize("raw,expected", [(public(["ACT-E-EX001"]), "final_locked"),
                                         (public(["FINAL001"], 0), "budget_exhausted_official_final")])
def test_forced_cases_have_no_invented_counterfactual(raw, expected):
    from src.xai.counterfactual import explain_assessor_decision
    p = RuleAssessor()
    answer = explain_assessor_decision(raw, p(raw), p)
    assert answer["status"] == "forced" and answer["reason"] == expected
    assert answer["examined"] == 0 and answer["counterfactuals"] == [] and answer["why_not"]


def test_xai_requires_the_actual_action_and_masks_random_exploration():
    from src.xai.counterfactual import explain_assessor_decision
    s = xai_state()
    with pytest.raises(ValueError):
        explain_assessor_decision(s, CONTINUE, RuleAssessor())
    assert explain_assessor_decision(s, CONTINUE, RuleAssessor(), exploratory=True)["status"] == "exploration"
    with pytest.raises(AssertionError):
        explain_assessor_decision({**s, "profile":"beginner"}, TAKE_FINAL, RuleAssessor())


def test_counterfactual_flips_rule_and_preserves_history_and_plausibility():
    from src.xai.counterfactual import explain_assessor_decision
    s = xai_state()
    s["skills"]["loops"] = {"mastery_estimate":2 / 3, "evidence_count":4}
    original = deepcopy(s)
    policy = RuleAssessor()
    ans = explain_assessor_decision(s, CONTINUE, policy)
    assert s == original and 1 <= len(ans["counterfactuals"]) <= 3
    dists = []
    for cf in ans["counterfactuals"]:
        c = cf["observation"]
        assert_no_hidden_information(c)
        assert policy(c) == cf["action"] == TAKE_FINAL and assessor_actions(c) == [CONTINUE, TAKE_FINAL]
        assert c["final_eligible"] == s["final_eligible"] and c["practice_options"] == s["practice_options"]
        assert c["attempts_remaining"] == s["attempts_remaining"] - sum(len(a["scores"]) for a in cf["steps"])
        for k in SKILL_IDS:
            assert isinstance(c["skills"][k]["evidence_count"], int)
            assert c["skills"][k]["evidence_count"] >= s["skills"][k]["evidence_count"]
            assert 0 <= c["skills"][k]["mastery_estimate"] <= 1
        dists.append(cf["distance"])
    assert dists == sorted(dists)
    assert json.loads(json.dumps(ans)) == ans
    assert "Readiness" in ans["why_not"]


def test_minimality_against_an_independent_exhaustive_one_item_search():
    from src.xai.counterfactual import explain_assessor_decision
    from statistics import mean
    s = xai_state()
    p = RuleAssessor()
    # A single failure can cross the threshold in each of the three skills.
    reference = []
    for k in SKILL_IDS:
        for score in (0, 1):
            t = deepcopy(s)
            m = t["skills"][k]["mastery_estimate"]
            n = t["skills"][k]["evidence_count"]
            new = (m * (n + 2) + score) / (n + 3)
            t["skills"][k].update(mastery_estimate=new, evidence_count=n + 1)
            t["recent_scores"][k] = [s["recent_scores"][k][-1], score]
            t["attempts_remaining"]-=1
            t["confident_continues"] = 1
            if p(t) != p(s):
                dist = (abs(new - m) + 1 / 60 + 1 / 60 + abs(mean(t["recent_scores"][k]) - mean(s["recent_scores"][k]))) / 10
                reference.append(dist)
    ans = explain_assessor_decision(s, p(s), p, horizon=1)
    assert len(ans["counterfactuals"]) == 3
    assert ans["counterfactuals"][0]["distance"] == pytest.approx(min(reference))
    assert len({v["steps"][0]["skill"] for v in ans["counterfactuals"]}) == 3


def test_jointly_needed_changes_and_visibility_of_search_limit():
    from src.xai.counterfactual import explain_assessor_decision
    s = xai_state()
    for k in ("conditionals", "loops"):
        s["skills"][k] = {"mastery_estimate":2 / 3, "evidence_count":4}
    p = RuleAssessor()
    assert explain_assessor_decision(s, p(s), p, horizon=1)["status"] == "no_witness"
    ans = explain_assessor_decision(s, p(s), p, horizon=2)
    assert ans["status"] == "flipped"
    assert {step["skill"] for step in ans["counterfactuals"][0]["steps"]} == {"loops", "conditionals"}


def test_explains_learned_values_instead_of_assuming_rule_and_is_stable():
    from src.xai.counterfactual import explain_assessor_decision
    s = xai_state()
    p = AssessorPolicy({assessor_state_key(s):{CONTINUE:2., TAKE_FINAL:-1.}})
    assert p(s) == CONTINUE and RuleAssessor()(s) == TAKE_FINAL
    near = deepcopy(s)
    near["skills"]["loops"]["mastery_estimate"]+=1e-10
    a = explain_assessor_decision(s, p(s), p)
    b = explain_assessor_decision(near, p(near), p)
    assert a["status"] == b["status"] == "flipped"
    assert a["sentence"] == b["sentence"] and "learned values" in a["why_not"]
    assert all(p(c["observation"]) == TAKE_FINAL for c in a["counterfactuals"])


def test_budget_is_never_exhausted_to_manufacture_a_flip_and_no_perpetual_final_foil():
    from src.xai.counterfactual import explain_assessor_decision
    s = xai_state(remaining=1)
    assert explain_assessor_decision(s, TAKE_FINAL, RuleAssessor())["examined"] == 0
    s = xai_state()
    assert explain_assessor_decision(s, TAKE_FINAL, AlwaysFinalAssessor())["status"] == "no_witness"
    s["finished"] = True
    assert explain_assessor_decision(s, None, RuleAssessor())["status"] == "finished"


def test_projected_inputs_reject_impossible_counts_and_invented_practice():
    s = xai_state()
    s["skills"]["loops"]["evidence_count"] = -1
    with pytest.raises(ValueError):
        AssessorPolicy()(s)
    s = xai_state()
    s["practice_options"][0]["items"] = 5
    with pytest.raises(ValueError):
        assessor_actions(s)


def test_log_observation_fingerprint_and_zero_forced_credit():
    from scripts.assessor_harness import run_case
    from src.rl.policy import QLearningPolicy
    events = []

    def record(label, state, event):
        assert event["observation_hash"] == observation_hash(state)
        assert event["action"] in assessor_actions(state)
        assert event["forced"] == (len(assessor_actions(state)) == 1)
        if event["forced"]:
            assert not event["learning_signal"] and event["reward"] == 0
        if event["action"] == CONTINUE:
            assert event["simulator_action"] != "FINAL001"
        else:
            assert event["simulator_action"] == "FINAL001"
        events.append(event)

    env = LearningEnv(record_trajectory=False)
    rows = run_case(env, QLearningPolicy.load(), {"rule": RuleAssessor()}, "advanced", 1_000_002, trace=record)
    assert events and any(e["forced"] for e in events) and any(not e["forced"] for e in events)
    assert rows[0]["common_return"] == pytest.approx(sum(e["reward"] for e in events))
