"""Final-stage tests for Person 1: reward settings, boundary audit, boundary_warning, guarded variant,
and independent re-verification of the published counterfactual examples."""
from copy import deepcopy
import csv
from dataclasses import asdict
import json
from pathlib import Path

import pytest

from scripts.assessor_harness import (BALANCED, CONFIGS, EXTENDED, NEW_CONFIGS, PILOT_ONLY, SEEDS, STUDIES,
                                      guarded_name, parse_key, table_action, table_audit)
from src.agents.assessor import (CONTINUE, TAKE_FINAL, AlwaysFinalAssessor, AssessorPolicy, GuardedAssessor, RuleAssessor,
                                 assessor_actions, assessor_observation, assessor_reward,
                                 assessor_state_key)
from src.common.constants import SKILL_IDS
from src.rl.adaptive import confident
from src.simulator.observation import assert_no_hidden_information
from src.xai.counterfactual import (NONMONOTONE_TEXT, SPARSE_TEXT, explain_assessor_decision,
                                    plain_change)
from tests.test_assessor import public, transition, xai_state

ROOT = Path(__file__).resolve().parents[1]
V2 = ROOT / "outputs/phase2/assessor_v2"
REFERENCE = ROOT / "outputs/phase2/assessor"
EXAMPLES = ROOT / "docs/phase2/counterfactual_examples.json"
LEGACY_KEYS = {"action", "alternative_action", "reason", "forced", "horizon", "counterfactuals", "examined",
               "status", "sentence", "why_not"}


def rounded(value, digits=10):
    """Round every float in a nested structure so a regenerated artifact can be compared.

    The stored explanations were produced on a different platform, where a counterfactual
    `distance` can differ in its last bit (0.05791666666666666 against 0.05791666666666667).
    Rounding the floats keeps every key, action, status, witness order and text exact.
    """
    if isinstance(value, float):
        return round(value, digits)
    if isinstance(value, dict):
        return {key: rounded(item, digits) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [rounded(item, digits) for item in value]
    return value


def test_rounded_tolerates_last_bit_differences_only():
    assert rounded({"a": [0.1 + 1e-15, {"b": 1.0}]}) == rounded({"a": [0.1, {"b": 1.0}]})
    assert rounded({"a": [0.1]}) != rounded({"a": [0.1 + 1e-6]})
    assert rounded({"a": "text", "b": None, "c": 3, "d": True}) == {"a": "text", "b": None, "c": 3, "d": True}


def rows(path):
    with Path(path).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------- reward settings

def test_reference_settings_are_unchanged_and_new_ones_change_exactly_one_weight():
    assert list(CONFIGS) == ["balanced", "early_strict", "delay_strict"]
    assert asdict(CONFIGS["early_strict"])["early_penalty"] == 6. and asdict(CONFIGS["delay_strict"])["delay_penalty"] == 1.5
    assert list(EXTENDED)[:3] == list(CONFIGS) and set(NEW_CONFIGS) == {"costly_attempts", "harsh_failure", "small_pass"}
    base = asdict(BALANCED)
    for name, cfg in NEW_CONFIGS.items():
        assert sum(v != base[k] for k, v in asdict(cfg).items()) == 1, name
    assert STUDIES["v1"][1].name == "assessor" and STUDIES["v2"][1].name == "assessor_v2"


@pytest.mark.parametrize("name", list(EXTENDED))
def test_every_setting_pays_the_declared_amounts_and_nothing_for_forced_actions(name):
    cfg = EXTENDED[name]
    ready = assessor_observation(public())                       # confident, final unlocked
    not_ready = assessor_observation(public(mastery=.60))
    for s, penalty in ((ready, 0.), (not_ready, cfg.early_penalty)):
        for passed, terminal in ((True, cfg.final_pass), (False, cfg.final_fail)):
            end = deepcopy(s)
            end.update(finished=True, final_assessment={"mode": "official_final", "passed": passed})
            assert assessor_reward(transition(s, TAKE_FINAL, end), cfg) == pytest.approx(terminal - penalty)
    after = deepcopy(not_ready)
    after["attempts_remaining"] -= 3
    assert assessor_reward(transition(not_ready, CONTINUE, after), cfg) == pytest.approx(-3 * cfg.attempt_cost)
    after = deepcopy(ready)
    after["attempts_remaining"] -= 2
    assert assessor_reward(transition(ready, CONTINUE, after), cfg) == pytest.approx(-2 * cfg.attempt_cost - cfg.delay_penalty)
    # A compulsory action is worth zero under every setting.
    locked = assessor_observation(public(["ACT-E-EX001"]))
    assert assessor_reward(transition(locked, CONTINUE, locked), cfg) == 0
    exhausted = assessor_observation(public(["FINAL001"], remaining=0))
    assert assessor_reward(transition(exhausted, TAKE_FINAL, exhausted), cfg) == 0


@pytest.mark.parametrize("name", list(NEW_CONFIGS))
def test_each_new_setting_actually_prices_something_differently_from_balanced(name):
    cfg = NEW_CONFIGS[name]
    s = assessor_observation(public(mastery=.60))
    end_pass, end_fail, spent = deepcopy(s), deepcopy(s), deepcopy(s)
    end_pass.update(finished=True, final_assessment={"mode": "official_final", "passed": True})
    end_fail.update(finished=True, final_assessment={"mode": "official_final", "passed": False})
    spent["attempts_remaining"] -= 2
    cases = [transition(s, TAKE_FINAL, end_pass), transition(s, TAKE_FINAL, end_fail), transition(s, CONTINUE, spent)]
    assert any(assessor_reward(c, cfg) != assessor_reward(c, BALANCED) for c in cases)


def test_pilot_gate_every_new_setting_changed_decisions_and_the_rejected_one_did_not():
    pilot = {r["setting"]: r for r in rows(V2 / "pilot.csv")}
    assert set(pilot) == set(EXTENDED) | set(PILOT_ONLY)
    for name in NEW_CONFIGS:
        assert pilot[name]["role"] == "new" and int(pilot[name]["decisions_changed"]) > 0
    for name in PILOT_ONLY:
        assert pilot[name]["role"] == "rejected" and int(pilot[name]["decisions_changed"]) == 0


def test_saved_tables_carry_their_declared_setting_and_seed():
    for label, cfg in EXTENDED.items():
        for seed in SEEDS:
            policy = AssessorPolicy.load(V2 / "policies" / f"{label}_{seed}.json")
            assert policy.reward_config == cfg and policy.training_metadata["seed"] == seed


def test_selection_follows_the_unchanged_rule_and_the_reference_study_is_reproduced():
    validation = rows(V2 / "selection_validation.csv")
    order = list(EXTENDED)
    winner = min(validation, key=lambda r: (-float(r["pass_rate_mean"]), float(r["chosen_too_early_mean"]),
                                            float(r["forced_at_budget_mean"]), float(r["attempts_mean"]),
                                            order.index(r["config"])))["config"]
    selection = json.loads((V2 / "selection.json").read_text(encoding="utf-8"))
    assert selection["selected"] == winner and selection["reselected"] == (winner != "early_strict")
    assert selection["representative_seed"] == SEEDS[0]
    # The held-out set was used only for reporting: reference fits keep identical scores and bytes.
    reference = {r["policy"]: r for r in rows(REFERENCE / "by_fit.csv")}
    new = {r["policy"]: r for r in rows(V2 / "by_fit.csv")}
    for label in CONFIGS:
        for seed in SEEDS:
            name = f"{label}_{seed}"
            assert reference[name] == new[name]
            assert (REFERENCE / "policies" / f"{name}.json").read_bytes() == (V2 / "policies" / f"{name}.json").read_bytes()
    assert all(r["policy_bytes_identical"] == r["test_metrics_identical"] == "1" for r in rows(V2 / "reproduction_check.csv"))


# ---------------------------------------------------------------- boundary audit

def synthetic_keys():
    below = xai_state()
    below["skills"]["conditionals"]["mastery_estimate"] = .65      # just below the 0.70 target
    ready = xai_state()
    return assessor_state_key(below), assessor_state_key(ready)


def test_table_audit_counts_a_final_below_target_whose_better_neighbour_continues():
    low, high = synthetic_keys()
    policy = AssessorPolicy({low: {TAKE_FINAL: 1.}, high: {CONTINUE: 1., TAKE_FINAL: -1.}})
    counts, examples = table_audit(policy)
    assert counts["take_final_unready"] == 1 and counts["take_final_unready_sparse"] == 1
    assert counts["nonmonotone_supported"] == 1 and counts["nonmonotone_unseen_neighbour"] == 0
    assert examples and examples[0]["kind"] == "table_nonmonotone"


def test_table_audit_separates_unseen_neighbours_and_ignores_monotone_tables():
    low, high = synthetic_keys()
    two_short = xai_state()
    for skill in ("conditionals", "loops"):
        two_short["skills"][skill]["mastery_estimate"] = .65
    counts, _ = table_audit(AssessorPolicy({assessor_state_key(two_short): {TAKE_FINAL: 1., CONTINUE: .0}}))
    assert counts["nonmonotone_supported"] == 0 and counts["nonmonotone_unseen_neighbour"] == 1
    # When the only better neighbour is fully ready, the readiness rule takes the final there: not non-monotone.
    counts, _ = table_audit(AssessorPolicy({low: {TAKE_FINAL: 1., CONTINUE: .0}}))
    assert counts["take_final_unready"] == 1 and counts["nonmonotone_unseen_neighbour"] == 0
    monotone = AssessorPolicy({low: {CONTINUE: 1., TAKE_FINAL: -1.}, high: {TAKE_FINAL: 2., CONTINUE: 0.}})
    counts, examples = table_audit(monotone)
    assert counts["take_final_unready"] == counts["nonmonotone_supported"] == 0 and examples == []
    ready_final, _ = table_audit(AssessorPolicy({high: {TAKE_FINAL: 2.}}))
    assert ready_final["take_final_rows"] == 1 and ready_final["take_final_unready"] == 0


def test_key_parser_matches_the_published_key_layout():
    low, _ = synthetic_keys()
    parsed = parse_key(low)
    assert len(parsed["skills"]) == len(SKILL_IDS) == 3 and parsed["final"] == 1
    assert parsed["skills"][SKILL_IDS.index("conditionals")][0] == 1
    assert table_action({TAKE_FINAL: .1}, parsed) == TAKE_FINAL and table_action({}, parsed) == CONTINUE


def test_committed_audit_covers_every_fit_and_agrees_with_an_independent_recount():
    audit = {r["fit"]: r for r in rows(V2 / "boundary_audit.csv")}
    learned = [f"{label}_{seed}" for label in EXTENDED for seed in SEEDS]
    assert set(learned) <= set(audit) and len(learned) == 18
    for name in learned:
        policy = AssessorPolicy.load(V2 / "policies" / f"{name}.json")
        # Independent recount straight from the stored Q rows and key digits.
        recount = 0
        for key, row in policy.q_values.items():
            digits = [int(x) for x in key.split(",")]
            all_ready = all(digits[i] == 2 for i in range(0, 6))
            qc, qt = row.get(CONTINUE, 0.), row.get(TAKE_FINAL, 0.)
            takes_final = qt > qc or (qt == qc and all_ready)
            below_target = any(digits[i] < 2 for i in range(0, 6, 2))
            recount += bool(takes_final and below_target and digits[7] == 1 and digits[6] > 0)
        r = audit[name]
        assert int(r["take_final_unready"]) == recount and int(r["table_rows"]) == len(policy.q_values)
        assert int(r["nonmonotone_supported"]) + int(r["nonmonotone_unseen_neighbour"]) <= int(r["take_final_unready"]) \
            <= int(r["take_final_rows"]) <= int(r["table_rows"])
        assert int(r["failed_item_flip_sparse"]) <= int(r["failed_item_flip_states"]) <= int(r["visited_continue_states"])
    guarded = [r for n, r in audit.items() if "_guarded_" in n]
    assert len(guarded) == 3 and all(int(r["failed_item_flip_states"]) == 0 for r in guarded)
    assert rows(V2 / "boundary_examples.csv")


# ---------------------------------------------------------------- boundary_warning

def boundary_state(table_row):
    """CONTINUE at a ready state; a failed conditionals item drops it below target into `table_row`."""
    s = xai_state()
    s["skills"]["conditionals"]["mastery_estimate"] = .72
    failed = deepcopy(s)
    item = failed["skills"]["conditionals"]
    item.update(mastery_estimate=((item["evidence_count"] + 2) * .72) / (item["evidence_count"] + 3),
                evidence_count=item["evidence_count"] + 1)
    failed.update(attempts_remaining=s["attempts_remaining"] - 1, confident_continues=1)
    failed["recent_scores"] = {**failed["recent_scores"], "conditionals": [1., 0.]}
    q = {assessor_state_key(s): {CONTINUE: 2., TAKE_FINAL: -1.}, assessor_state_key(failed): table_row}
    return s, AssessorPolicy(q)


def flagged_witness(answer):
    return answer["counterfactuals"][answer["boundary_warning"]["witness_index"]]


def test_boundary_warning_marks_a_failed_item_that_moves_an_unready_learner_to_the_final():
    s, policy = boundary_state({TAKE_FINAL: 1.})
    assert policy(s) == CONTINUE
    answer = explain_assessor_decision(s, CONTINUE, policy, horizon=1)
    warning = answer["boundary_warning"]
    assert warning["kind"] == "failed_item_moves_toward_final" and warning["failed_items"] == 1
    witness = flagged_witness(answer)
    assert policy(witness["observation"]) == TAKE_FINAL and not confident(witness["observation"])
    assert any(v == 0 for step in witness["steps"] for v in step["scores"])
    assert warning["skills_below_threshold"] == ["conditionals"] and warning["untried_actions"] == [CONTINUE]
    assert warning["text"] == SPARSE_TEXT and SPARSE_TEXT in answer["why_not"]
    assert "sparse training data" in answer["why_not"]
    assert_no_hidden_information(answer)
    assert json.loads(json.dumps(answer)) == answer


def test_boundary_warning_distinguishes_sparse_data_from_a_tried_non_monotone_table():
    s, policy = boundary_state({TAKE_FINAL: 1., CONTINUE: -1.})
    answer = explain_assessor_decision(s, CONTINUE, policy, horizon=1)
    assert answer["boundary_warning"]["untried_actions"] == [] and answer["boundary_warning"]["text"] == NONMONOTONE_TEXT
    assert "not monotone" in answer["why_not"]


def test_boundary_warning_is_absent_for_the_rule_forced_cases_and_flips_toward_continue():
    s, policy = boundary_state({TAKE_FINAL: 1.})
    rule = explain_assessor_decision(s, RuleAssessor()(s), RuleAssessor(), horizon=2)
    assert rule["boundary_warning"] is None and rule["status"] == "flipped"
    forced = explain_assessor_decision(public(["ACT-E-EX001"]), CONTINUE, RuleAssessor())
    exploring = explain_assessor_decision(s, TAKE_FINAL, policy, exploratory=True)
    finished = explain_assessor_decision({**xai_state(), "finished": True}, None, RuleAssessor())
    toward_continue = explain_assessor_decision(xai_state(), TAKE_FINAL, RuleAssessor())
    for answer in (forced, exploring, finished, toward_continue):
        assert "boundary_warning" in answer and answer["boundary_warning"] is None


def test_every_explanation_keeps_the_legacy_keys_and_adds_the_new_ones():
    s, policy = boundary_state({TAKE_FINAL: 1.})
    for answer in (explain_assessor_decision(s, CONTINUE, policy, horizon=1),
                   explain_assessor_decision(xai_state(remaining=1), TAKE_FINAL, RuleAssessor()),
                   explain_assessor_decision(public(["ACT-E-EX001"]), CONTINUE, RuleAssessor())):
        assert LEGACY_KEYS <= set(answer) and {"boundary_warning", "smallest_change"} <= set(answer)


def test_educator_sentence_is_short_plain_and_labelled_hypothetical():
    assert plain_change([{"skill": "conditionals", "scores": [0]}]) == "one more wrong answer in conditionals"
    assert plain_change([{"skill": "loops", "scores": [1, 1]}]) == "two more correct answers in loops"
    mixed = plain_change([{"skill": "conditionals", "scores": [1, 0]}, {"skill": "variables_types", "scores": [1]}])
    assert mixed == "one more correct answer in variables and types, and one more correct and one more wrong answers in conditionals"
    s, policy = boundary_state({TAKE_FINAL: 1.})
    answer = explain_assessor_decision(s, CONTINUE, policy, horizon=1)
    top = answer["counterfactuals"][0]
    assert answer["smallest_change"] == plain_change(top["steps"])
    assert answer["sentence"].startswith("The Assessor chose to continue learning.")
    assert "hypothetical" in answer["sentence"] and answer["smallest_change"] in answer["sentence"]
    assert len(answer["sentence"]) < len(answer["why_not"])
    plain = explain_assessor_decision(xai_state(), TAKE_FINAL, AlwaysFinalAssessor())
    assert plain["status"] == "no_witness" and "hypothetical" in plain["sentence"]


# ---------------------------------------------------------------- guarded variant

def test_guarded_variant_vetoes_only_voluntary_unready_finals_and_leaves_the_table_alone():
    low = xai_state()
    low["skills"]["conditionals"]["mastery_estimate"] = .65
    table = AssessorPolicy({assessor_state_key(low): {TAKE_FINAL: 5.}})
    before = deepcopy(table.q_values)
    guard = GuardedAssessor(table)
    assert table(low) == TAKE_FINAL and guard(low) == CONTINUE
    ready = xai_state()
    ready_table = AssessorPolicy({assessor_state_key(ready): {TAKE_FINAL: 5.}})
    assert GuardedAssessor(ready_table)(ready) == TAKE_FINAL
    final_only = public(["FINAL001"], remaining=0, mastery=.4)               # forced by the environment
    assert guard(final_only) == TAKE_FINAL == AssessorPolicy()(final_only)
    exit_only = public(["FINAL001"], remaining=9, mastery=.4)
    assert guard(exit_only) == TAKE_FINAL and assessor_actions(exit_only) == [TAKE_FINAL]
    locked = public(["ACT-E-EX001"], mastery=.4)
    assert guard(locked) == CONTINUE
    assert table.q_values == before and guard.reward_config == table.reward_config
    with pytest.raises(AssertionError):
        guard({**low, "true_mastery": .9})
    with pytest.raises(TypeError):
        GuardedAssessor(RuleAssessor())


def test_guarded_variant_removes_the_boundary_warning_and_is_described_as_guarded():
    s, table = boundary_state({TAKE_FINAL: 1.})
    guard = GuardedAssessor(table)
    assert explain_assessor_decision(s, CONTINUE, table, horizon=1)["boundary_warning"]
    answer = explain_assessor_decision(s, guard(s), guard, horizon=1)
    assert answer["boundary_warning"] is None
    assert "guarded" in answer["why_not"]
    assert all(guard(cf["observation"]) == answer["alternative_action"] for cf in answer["counterfactuals"])


def test_guarded_rows_are_separate_and_never_replace_the_selected_policy():
    selection = json.loads((V2 / "selection.json").read_text(encoding="utf-8"))
    guarded = {r["policy"] for r in rows(V2 / "guarded_variant.csv")}
    assert guarded == {guarded_name(f"{selection['selected']}_{seed}") for seed in SEEDS}
    assert not guarded & {r["policy"] for r in rows(V2 / "by_fit.csv")}
    assert (V2 / "policies" / f"{selection['selected']}_{SEEDS[0]}.json").exists()
    assert not list((V2 / "policies").glob("*guarded*"))


# ---------------------------------------------------------------- published examples, re-verified

def example_policies():
    selection = json.loads((V2 / "selection.json").read_text(encoding="utf-8"))
    name = f"{selection['selected']}_{selection['representative_seed']}"
    return {"rule": RuleAssessor(), name: AssessorPolicy.load(V2 / "policies" / f"{name}.json")}


def test_every_published_witness_flips_the_labelled_policy_and_the_text_is_current():
    records = json.loads(EXAMPLES.read_text(encoding="utf-8"))
    assert records == json.loads((V2 / "examples.json").read_text(encoding="utf-8"))
    policies = example_policies()
    cases = [r["case"] for r in records]
    assert len(cases) == len(set(cases))
    assert {"final_locked", "budget_exhausted_official_final", "required_exit_evaluation",
            *(f"{p}_{a}" for p in ("beginner", "intermediate", "advanced") for a in (CONTINUE, TAKE_FINAL))} <= set(cases)
    assert any(c.startswith("boundary_warning") for c in cases)
    witnesses = 0
    for record in records:
        policy, obs, answer = policies[record["policy"]], record["observation"], record["xai"]
        assert_no_hidden_information(obs)
        assert_no_hidden_information(answer)
        assert policy(obs) == record["decision"]
        for cf in answer["counterfactuals"]:
            witnesses += 1
            assert_no_hidden_information(cf["observation"])
            assert policy(cf["observation"]) == answer["alternative_action"] != record["decision"]
        if answer["status"] == "no_witness":
            assert answer["counterfactuals"] == []
        if record["xai"]["boundary_warning"]:
            flagged = answer["counterfactuals"][answer["boundary_warning"]["witness_index"]]
            assert not confident(flagged["observation"]) and policy(flagged["observation"]) == TAKE_FINAL
            assert any(v == 0 for step in flagged["steps"] for v in step["scores"])
        # Regenerating the explanation from the stored observation must reproduce the stored one.
        if answer["status"] != "forced":
            fresh = explain_assessor_decision(obs, record["decision"], policy)
            # Floats are compared rounded: a stored distance can differ in its last bit on another platform.
            assert rounded(json.loads(json.dumps(fresh))) == rounded(answer)
    assert witnesses >= 12


def test_stability_and_verification_tables_cover_every_example():
    records = json.loads(EXAMPLES.read_text(encoding="utf-8"))
    stability = rows(V2 / "xai_stability.csv")
    verification = rows(V2 / "witness_verification.csv")
    assert [r["case"] for r in stability] == [r["case"] for r in records] == [r["case"] for r in verification]
    assert all(r["same_action"] == r["same_status"] == r["same_top_witness"] == "True" for r in stability)
    assert all(r["original_reproduced"] == "1" and r["witnesses"] == r["witnesses_flipped"] for r in verification)


def test_published_boundary_examples_include_one_that_the_guard_would_not_follow():
    records = [r for r in json.loads(EXAMPLES.read_text(encoding="utf-8")) if r["xai"]["boundary_warning"]]
    assert len(records) >= 2
    for record in records:
        assert record["guarded_variant"]["decision_on_flagged_witness"] == CONTINUE
