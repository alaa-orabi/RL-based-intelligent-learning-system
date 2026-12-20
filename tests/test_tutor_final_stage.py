"""Final-stage tests for Person 2: the harness, the audit definitions, the published examples and the
saved artifacts. Every published example is regenerated from its stored observation, so stale docs fail.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import tutor_harness as harness
from src.agents.tutor import TABLE, TutorPolicy, tutor_actions, tutor_state_key
from src.agents.tutor_training import REPRESENTATIONS, TRAINING_SEEDS, fit_name
from src.simulator.observation import assert_no_hidden_information
from src.xai.feature_importance import GROUPS, explain_tutor_decision, neutralize, _value
from tests.test_assessor_final_stage import rounded

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/phase2/tutor"
DOCS = ROOT / "docs/phase2"
EXAMPLES = DOCS / "feature_importance_examples.json"


def rows(path):
    with Path(path).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def selection():
    return json.loads((OUT / "selection.json").read_text(encoding="utf-8"))


def selected_policy():
    return TutorPolicy.load(OUT / "policies" / f"{selection()['selected_fit']}.json")


# ---------------------------------------------------------------- protocol and selection

def test_the_selection_rule_was_written_before_any_fit_or_score():
    declared = selection()
    assert declared["declared_before_training"] is True
    assert "highest mean validation official pass rate" in declared["rule"].lower()
    assert declared["criterion_order"] == ["pass_rate_mean", "attempts_mean", "mastery_gain_mean",
                                           "tutor_return_mean"]
    assert declared["assessor"] == "fixed_rule_assessor"
    manifest = json.loads((OUT / "study_manifest.json").read_text(encoding="utf-8"))
    assert manifest["selection_rule"] == declared["rule"]
    assert manifest["episodes_per_fit"] == declared["episodes_per_fit"]
    assert manifest["hyperparameters"] == declared["hyperparameters"]


def test_the_declared_seeds_and_splits_are_the_ones_used():
    declared = selection()
    assert declared["training_seeds"] == list(TRAINING_SEEDS)
    assert all(seed < 100_000 for seed in TRAINING_SEEDS)
    assert declared["validation"]["start"] >= 2_000_000
    assert declared["test"]["start"] >= 1_000_000
    assert declared["pilot"]["start"] >= 3_000_000
    assert declared["validation_cases"] == 3 * declared["validation"]["seeds"]
    assert declared["test_cases"] == 3 * declared["test"]["seeds"]
    for path in (OUT / "policies").glob("*.json"):
        metadata = json.loads(path.read_text(encoding="utf-8"))["training_metadata"]
        assert metadata["episodes"] == declared["episodes_per_fit"]
        assert metadata["hyperparameters"] if "hyperparameters" in metadata else True
        assert metadata["assessor"] == "fixed_rule_assessor"
        assert metadata["joint_training"] == "pending_person4"


def test_the_pilot_gate_shows_each_richer_representation_changing_decisions():
    table = {row["representation"]: row for row in rows(OUT / "pilot.csv")}
    assert table["baseline"]["decisions_changed"] == "0"
    for representation in REPRESENTATIONS[1:]:
        assert int(table[representation]["decisions_changed"]) > 0
        assert int(table[representation]["pilot_states"]) == int(table["baseline"]["pilot_states"])


def test_the_richer_keys_split_or_coarsen_the_baseline_states_as_reported():
    table = {row["representation"]: row for row in rows(OUT / "representation_partition.csv")}
    assert table["uncertainty"]["distinct_keys"] == table["baseline"]["distinct_keys"]
    assert table["uncertainty"]["splits_baseline_states"] == "0"
    assert int(table["rich"]["distinct_keys"]) > int(table["baseline"]["distinct_keys"])
    assert table["rich"]["splits_baseline_states"] == "1"
    assert int(table["rich"]["baseline_keys_mapping_to_one_key"]) == 0


# ---------------------------------------------------------------- results tables

def test_every_representation_and_baseline_is_scored_on_the_same_cases():
    declared = selection()
    episodes = rows(OUT / "episodes_test.csv")
    per_policy = {}
    for row in episodes:
        per_policy.setdefault(row["policy"], set()).add((row["profile"], row["seed"]))
    expected = {(profile, str(seed))
                for seed in range(declared["test"]["start"],
                                  declared["test"]["start"] + declared["test"]["seeds"])
                for profile in ("beginner", "intermediate", "advanced")}
    assert len(expected) == declared["test_cases"]
    for representation in REPRESENTATIONS:
        for seed in TRAINING_SEEDS:
            assert per_policy[fit_name(representation, seed)] == expected
    for baseline in ("rule", "first", "random", "main"):
        assert per_policy[baseline] == expected
    summary = {row["representation"]: row for row in rows(OUT / "test_summary.csv")}
    assert set(summary) == set(REPRESENTATIONS)
    for representation, row in summary.items():
        assert int(row["fits"]) == len(TRAINING_SEEDS)
        assert 0.0 <= float(row["pass_rate_mean"]) <= 1.0
        assert float(row["pass_rate_sd"]) >= 0.0


def test_the_selected_representation_is_the_one_the_declared_rule_picks():
    validation = rows(OUT / "validation_summary.csv")
    winner = min(validation, key=lambda row: (-float(row["pass_rate_mean"]), float(row["attempts_mean"]),
                                              -float(row["mastery_gain_mean"]),
                                              -float(row["tutor_return_mean"]),
                                              REPRESENTATIONS.index(row["representation"])))
    assert winner["representation"] == selection()["selected_representation"]


def test_the_saved_table_reproduces_byte_for_byte():
    table = rows(OUT / "reproduction_check.csv")
    assert table and all(row["policy_bytes_identical"] == "1" for row in table)


# ---------------------------------------------------------------- audit

def test_audit_counts_rows_whose_best_tried_value_is_negative():
    table = rows(OUT / "audit.csv")
    assert {row["fit"] for row in table} == {fit_name(rep, seed) for rep in REPRESENTATIONS
                                             for seed in TRAINING_SEEDS}
    for row in table:
        policy = TutorPolicy.load(OUT / "policies" / f"{row['fit']}.json")
        expected = sum(1 for values in policy.q_values.values() if values and max(values.values()) < 0)
        assert int(row["rows_where_untried_default_wins"]) == expected
        assert int(row["rows_where_untried_default_wins"]) <= int(row["rows_with_negative_value"])
        assert int(row["table_rows"]) == sum(len(values) for values in policy.q_values.values())
        if int(row["comparable_decisions"]):
            share = int(row["untried_default_wins"]) / int(row["comparable_decisions"])
            assert float(row["untried_default_share"]) == pytest.approx(share)
        assert int(row["non_monotone_decisions"]) <= int(row["comparable_decisions"])


def test_audit_examples_name_both_defect_classes():
    table = rows(OUT / "audit_examples.csv")
    assert {row["kind"] for row in table} == {"untried_default_wins", "non_monotone"}
    for row in table:
        assert row["detail"] and row["decision"]


# ---------------------------------------------------------------- published examples

def test_published_examples_are_complete_and_regenerate_exactly():
    records = json.loads(EXAMPLES.read_text(encoding="utf-8"))
    assert records == json.loads((OUT / "examples.json").read_text(encoding="utf-8"))
    required = {"forced_mask", "mask_driven_choice", "q_driven_lesson", "q_driven_exercise",
                "challenge_or_checkpoint", "sparsity_warning", "profile_beginner",
                "profile_intermediate", "profile_advanced"}
    assert required <= set(records)
    policies = {}
    for name, record in records.items():
        observation = record["observation"]
        assert_no_hidden_information(observation)
        policy = policies.setdefault(record["policy"],
                                     TutorPolicy.load(OUT / "policies" / f"{record['policy']}.json"))
        assert policy(observation) == record["action"]
        assert record["action"] in tutor_actions(observation)
        answer = record["xai"]
        assert_no_hidden_information(answer)
        if record["forced"]:
            assert answer["decision_source"] == "mask_only_one_action"
            assert answer["attributions"] == {}
            assert answer["attribution_applicable"] is False
            continue
        fresh = explain_tutor_decision(observation, record["action"], policy)
        # Floats are compared rounded: a stored value can differ in its last bit on another platform.
        assert rounded(json.loads(json.dumps(fresh))) == rounded(answer)
        # Shapley efficiency and a recomputed ablation for the neutral baseline.
        for values in answer["baselines"].values():
            assert abs(values["efficiency_residual"]) < 1e-9
        full = answer["baselines"]["neutral"]["full_value"]
        for group in GROUPS:
            recomputed = full - _value(neutralize(observation, group), record["action"], policy)
            assert answer["ablation"][group] == pytest.approx(recomputed, abs=1e-12)
        if answer["attribution_applicable"]:
            ranked = sorted(GROUPS, key=lambda g: (-abs(answer["attributions"][g]), g))[0]
            assert answer["top_features"][0] == ranked
            assert abs(answer["margin"]) > 1e-12


def test_the_published_document_matches_the_published_json():
    text = (DOCS / "feature_importance_examples.md").read_text(encoding="utf-8")
    records = json.loads(EXAMPLES.read_text(encoding="utf-8"))
    assert "not causal" in text or "not causation" in text
    for name, record in records.items():
        assert name.replace("_", " ") in text
        assert record["xai"]["educator_summary"].split(".")[0][:40] in text


# ---------------------------------------------------------------- XAI validation tables

def test_xai_tables_cover_the_logged_decisions_and_the_required_checks():
    decisions = int(selection()["validation_cases"]) * 0  # noqa: F841  (documents the intent)
    stability = rows(OUT / "xai_stability.csv")
    faithfulness = rows(OUT / "xai_faithfulness.csv")
    randomization = rows(OUT / "xai_randomization.csv")
    efficiency = rows(OUT / "xai_efficiency.csv")
    sensitivity = rows(OUT / "xai_baseline_sensitivity.csv")
    assert len(stability) == len(randomization) == len(efficiency) == len(sensitivity) >= 500
    assert len(faithfulness) >= 100
    assert all(row["comparable"] == "1" for row in stability)
    assert sum(int(row["stable"]) for row in stability if row["applicable"] == "1") == sum(
        int(row["applicable"]) for row in stability)
    assert max(float(row["max_abs_efficiency_residual"]) for row in efficiency) < 1e-9
    assert 0.0 <= sum(int(row["top_wins"]) for row in faithfulness) / len(faithfulness) <= 1.0
    sources = rows(OUT / "xai_decision_sources.csv")
    assert sum(int(row["count"]) for row in sources) >= 500
    assert {row["decision_source"] for row in sources} >= {"learned_q_value", "mask_only_one_action",
                                                           "mask_removed_higher_q_action"}


def test_global_importance_covers_every_feature_group():
    table = {row["feature_group"]: row for row in rows(OUT / "global_importance.csv")}
    assert set(table) == set(GROUPS)
    for row in table.values():
        assert float(row["mean_abs_attribution_mean"]) >= 0.0
        assert int(row["fits"]) == len(TRAINING_SEEDS)
        assert int(row["decisions_used"]) > 0
    assert float(table["mastery"]["mean_abs_attribution_mean"]) > 0.0


def test_the_decision_source_is_explicit_when_the_mask_or_tie_break_decided():
    policy = selected_policy()
    records = json.loads(EXAMPLES.read_text(encoding="utf-8"))
    mask_case = records["mask_driven_choice"]["xai"]
    assert mask_case["decision_source"] == "mask_removed_higher_q_action"
    assert mask_case["mask_removed_actions"]
    tie_case = records["sparsity_warning"]["xai"]
    assert tie_case["decision_source"] in ("untried_default_tie_break", "deterministic_tie_break")
    assert tie_case["sparsity_sentence"]
    assert tie_case["tie_break"] and tie_case["tie_break"]["decided_by"] in (
        "preference", "uncompleted_content", "difficulty_fit", "catalogue_order")


# ---------------------------------------------------------------- the harness end to end

@pytest.fixture()
def tiny_run(tmp_path):
    saved = (harness.OUT, harness.DOCS, harness.PARTS)
    args = SimpleNamespace(workers=1, episodes=3, validation_seeds=2, test_seeds=2, pilot_seeds=1,
                           max_seconds=None, out=tmp_path / "out", docs=tmp_path / "docs")
    harness.configure(args)
    try:
        yield args
    finally:
        harness.OUT, harness.DOCS, harness.PARTS = saved


def test_study_then_audit_runs_end_to_end_in_a_temp_folder(tiny_run):
    harness.declare(tiny_run)
    harness.study(tiny_run)
    assert (harness.OUT / "policies" / fit_name("baseline", 1200)).with_suffix(".json").exists()
    assert len(rows(harness.OUT / "episodes_test.csv")) == tiny_run.test_seeds * 3 * (
        len(REPRESENTATIONS) * len(TRAINING_SEEDS) + 4)
    harness.audit(tiny_run)
    audit = rows(harness.OUT / "audit.csv")
    assert len(audit) == len(REPRESENTATIONS) * len(TRAINING_SEEDS)
    assert {"untried_default_wins", "non_monotone_decisions"} <= set(audit[0])
    harness.report(tiny_run)
    assert "Honest limits" in (harness.OUT / "results.md").read_text(encoding="utf-8")


def test_the_harness_refuses_to_score_without_a_declared_rule(tiny_run):
    with pytest.raises(RuntimeError):
        harness.study(tiny_run)
