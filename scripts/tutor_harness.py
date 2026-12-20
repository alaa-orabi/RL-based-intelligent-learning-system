"""Reproducible Person 2 Tutor artifacts. Run from the project root (full_project).

Commands, in the order the protocol requires:

  declare   write the selection rule BEFORE anything runs (selection.json)
  pilot     representation gate: does each richer representation change greedy decisions?
  study     train the three fits per representation, select on validation, score the test set once
  audit     audit the learned tables and the logged decisions of every fit
  examples  XAI validation (stability, faithfulness, randomization) and the published examples
  demo      one traced episode with both agents' decisions (interaction_example.jsonl)
  report    render results.md from the saved artifacts

Every command is resumable: finished work is written to `parts/` and skipped on the next run, so a
command that runs out of its `--max-seconds` budget can simply be called again.

Every number written here comes from a file under outputs/phase2/tutor/. Training uses the fixed
rule Assessor; joint training with Person 4 is still pending.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import asdict
from hashlib import sha256
import json
import math
from pathlib import Path
import random
from statistics import mean, stdev
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.agents.assessor import RuleAssessor
from src.agents.tutor import TABLE, TutorPolicy, TutorRewardConfig, tutor_actions, tutor_state_key
from src.agents.tutor_training import (
    BASELINES, DEFAULT_EPISODES, PILOT_CASES, PILOT_START, REPRESENTATIONS, TEST_CASES, TEST_START,
    TRAINING_SEEDS, VALIDATION_CASES, VALIDATION_START, across_fits, cases, evaluate, fit_name,
    run_episode, seeds_from, shared_hyperparameters, summarise, table_stats,
)
from src.common.constants import SKILL_IDS
from src.simulator import LearningEnv, PROFILE_NAMES
from src.xai.feature_importance import (
    GROUPS, explain_tutor_decision, faithfulness_check, global_importance, randomized_table,
    randomization_check, stability_check,
)

OUT = ROOT / "outputs/phase2/tutor"
DOCS = ROOT / "docs/phase2"
PARTS = OUT / "parts"

SELECTION_RULE = (
    "Highest mean validation official pass rate across the three fits; ties broken by "
    "(1) lower mean attempts, (2) higher mean mastery gain, (3) higher mean Tutor episode return, "
    "(4) the fixed representation order baseline, trend, uncertainty, difficulty, rich."
)
SELECTION_ORDER = ("pass_rate_mean", "attempts_mean", "mastery_gain_mean", "tutor_return_mean")
DECISION_COLUMNS = ("official", "passed", "exit", "attempts", "repeats", "steps", "voluntary", "forced")
EVAL_CHUNKS = 6
MAX_DECISIONS_PER_FIT = 300
DEADLINE = None


def configure(args):
    global OUT, DOCS, PARTS, DEADLINE
    if getattr(args, "out", None):
        OUT = Path(args.out).resolve()
    if getattr(args, "docs", None):
        DOCS = Path(args.docs).resolve()
    PARTS = OUT / "parts"
    budget = getattr(args, "max_seconds", None)
    DEADLINE = (time.time() + budget) if budget else None


def out_of_time():
    return DEADLINE is not None and time.time() > DEADLINE


# ---------------------------------------------------------------- io helpers

def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"No rows for {path}")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_rows(path):
    with Path(path).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def parallel(function, jobs, workers):
    if workers <= 1:
        return [function(job) for job in jobs]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(function, jobs))


def require_selection():
    path = OUT / "selection.json"
    if not path.exists():
        raise RuntimeError("Run `python scripts/tutor_harness.py declare` first: the selection rule "
                           "must be written before any fit or score is produced.")
    selection = read_json(path)
    if not selection.get("declared_before_training"):
        raise RuntimeError("selection.json does not record a rule declared before training")
    return selection


def learned_specs(directory=None):
    directory = Path(directory) if directory is not None else OUT / "policies"
    return {fit_name(rep, seed): ("learned", str(directory / f"{fit_name(rep, seed)}.json"))
            for rep in REPRESENTATIONS for seed in TRAINING_SEEDS}


def baseline_specs():
    return {name: (name, None) for name in BASELINES}


def all_specs():
    return {**learned_specs(), **baseline_specs()}


# ---------------------------------------------------------------- declare

def declare(args):
    OUT.mkdir(parents=True, exist_ok=True)
    payload = {
        "declared_before_training": True,
        "rule": SELECTION_RULE,
        "criterion_order": list(SELECTION_ORDER),
        "representation_order": list(REPRESENTATIONS),
        "representations": list(REPRESENTATIONS),
        "training_seeds": list(TRAINING_SEEDS),
        "pilot": {"start": PILOT_START, "seeds": args.pilot_seeds},
        "validation": {"start": VALIDATION_START, "seeds": args.validation_seeds},
        "test": {"start": TEST_START, "seeds": args.test_seeds},
        "episodes_per_fit": args.episodes,
        "reward_config": asdict(TutorRewardConfig()),
        "hyperparameters": shared_hyperparameters(),
        "baselines": list(BASELINES),
        "assessor": "fixed_rule_assessor",
        "test_set_policy": "scored once, after the selection is frozen",
    }
    path = OUT / "selection.json"
    write_json(path, payload)
    print(f"selection rule written to {path} (sha256 {sha256(path.read_bytes()).hexdigest()[:16]})")
    print(SELECTION_RULE)


# ---------------------------------------------------------------- training

def _train_job(job):
    representation, seed, episodes, directory = job
    from src.agents.tutor_training import train_tutor
    policy, metrics, curve = train_tutor(episodes=episodes, seed=seed, representation=representation)
    name = fit_name(representation, seed)
    path = Path(directory) / f"{name}.json"
    policy.save(path)
    stats = table_stats(policy)
    return {"fit": name, "representation": representation, "seed": seed, "path": str(path),
            "curve": curve, "stats": {**stats, **metrics}}


def train_fits(directory, episodes, workers, reps=None, seeds=None, parts=None):
    """Train every missing fit, at most `workers` at a time, stopping when the time budget is gone."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    reps = tuple(reps or REPRESENTATIONS)
    seeds = tuple(seeds or TRAINING_SEEDS)
    pending = [(rep, seed) for rep in reps for seed in seeds
               if not (directory / f"{fit_name(rep, seed)}.json").exists()]
    done = 0
    for start in range(0, len(pending), workers):
        if out_of_time():
            break
        batch = pending[start:start + workers]
        results = parallel(_train_job, [(rep, seed, episodes, str(directory)) for rep, seed in batch], workers)
        for result in results:
            if parts is not None:
                write_json(Path(parts) / f"fit_{result['fit']}.json",
                           {"curve": result["curve"], "stats": result["stats"]})
        done += len(batch)
        print(f"trained {done}/{len(pending)} missing fits "
              f"(last batch: {', '.join(fit_name(rep, seed) for rep, seed in batch)})", flush=True)
    remaining = [fit_name(rep, seed) for rep, seed in pending] if out_of_time() else []
    return done, remaining


# ---------------------------------------------------------------- pilot gate

def _pilot_trace(store):
    def trace(event):
        if event["agent"] == "tutor" and not event["forced"]:
            store.setdefault(event["observation_hash"], event["observation"])
    return trace


def pilot(args):
    """Gate the richer representations before any validation or test scoring.

    The seed-1200 fits are trained here, in the study folder, so the study reuses them instead of
    paying for the same fit twice.
    """
    require_selection()
    directory = OUT / "policies"
    done, remaining = train_fits(directory, args.episodes, args.workers,
                                 seeds=(TRAINING_SEEDS[0],), parts=PARTS)
    if remaining:
        print(f"pilot training incomplete ({len(remaining)} fits left); run the command again")
        return
    policies = {rep: TutorPolicy.load(directory / f"{fit_name(rep, TRAINING_SEEDS[0])}.json")
                for rep in REPRESENTATIONS}
    env = LearningEnv(record_trajectory=False)
    states = {}
    for profile, seed in cases(seeds_from(PILOT_START, args.pilot_seeds)):
        run_episode(env, policies["baseline"], RuleAssessor(), profile=profile, seed=seed,
                    trace=_pilot_trace(states))
    rows = []
    for rep in REPRESENTATIONS:
        changed = 0
        for observation in states.values():
            changed += int(policies[rep].choose(observation)["action"]
                           != policies["baseline"].choose(observation)["action"])
        visited = {}
        for profile, seed in cases(seeds_from(PILOT_START, args.pilot_seeds)):
            run_episode(env, policies[rep], RuleAssessor(), profile=profile, seed=seed,
                        trace=_pilot_trace(visited))
        keys = {tutor_state_key(observation, rep) for observation in visited.values()}
        rows.append({"representation": rep, "role": "reference" if rep == "baseline" else "richer",
                     "pilot_states": len(states), "decisions_changed": changed,
                     "share_changed": changed / len(states) if states else 0.0,
                     "own_voluntary_states": len(visited), "q_keys_visited": len(keys),
                     "table_states": len(policies[rep].q_values),
                     "changes_decisions": "" if rep == "baseline" else int(changed > 0)})
    write_csv(OUT / "pilot.csv", rows)
    for row in rows:
        print(f"{row['representation']:12} changed {row['decisions_changed']:4}/{row['pilot_states']} "
              f"({row['share_changed']:.1%}) keys visited {row['q_keys_visited']}")
    failing = [row["representation"] for row in rows
               if row["role"] == "richer" and not row["decisions_changed"]]
    if failing:
        raise RuntimeError(f"Richer representations that change no greedy decision: {failing}")


# ---------------------------------------------------------------- evaluation stages

def _chunks(items, count):
    size = max(1, math.ceil(len(items) / count))
    return [items[i:i + size] for i in range(0, len(items), size)]


def evaluate_stage(tag, specs, seeds, workers):
    """Score every policy on identical cases, one CSV per seed chunk, skipping finished chunks."""
    chunks = _chunks(list(seeds), EVAL_CHUNKS)
    for index, seed_chunk in enumerate(chunks):
        path = PARTS / f"episodes_{tag}_{index}.csv"
        if path.exists():
            continue
        if out_of_time():
            print(f"{tag}: chunk {index} postponed (time budget)")
            return False
        rows = evaluate(specs, seed_chunk, workers)
        write_csv(path, rows)
        print(f"{tag}: chunk {index + 1}/{len(chunks)} scored ({len(rows)} episodes)", flush=True)
    return True


def stage_rows(tag):
    rows = []
    for path in sorted(PARTS.glob(f"episodes_{tag}_*.csv")):
        rows.extend(read_rows(path))
    return rows


def fit_parts():
    return sorted(PARTS.glob("fit_*.json"))


def distinct_behaviour_rows(rows):
    outcome = {}
    for row in rows:
        outcome.setdefault(row["policy"], {})[(row["profile"], row["seed"])] = tuple(
            row[column] for column in DECISION_COLUMNS)
    out = []
    for seed in TRAINING_SEEDS:
        groups = []
        for label in REPRESENTATIONS:
            data = outcome[fit_name(label, seed)]
            for group in groups:
                if outcome[fit_name(group[0], seed)] == data:
                    group.append(label)
                    break
            else:
                groups.append([label])
        out.append({"training_seed": seed, "distinct_behaviours": len(groups),
                    "groups": "; ".join("{" + ", ".join(group) + "}" for group in groups)})
    return out


def select_representation(validation_summary):
    def key(row):
        return (-row["pass_rate_mean"], row["attempts_mean"], -row["mastery_gain_mean"],
                -row["tutor_return_mean"], REPRESENTATIONS.index(row["representation"]))
    return min(validation_summary, key=key)["representation"]


def reproduce(args):
    """Train one fit again into parts/repro and compare the saved table byte for byte."""
    require_selection()
    target = PARTS / "repro"
    target.mkdir(parents=True, exist_ok=True)
    name = fit_name("baseline", TRAINING_SEEDS[0])
    job = ("baseline", TRAINING_SEEDS[0], args.episodes, str(target))
    if not (target / f"{name}.json").exists():
        _train_job(job)
    rows = []
    for path in sorted(target.glob("*.json")):
        fit = path.stem
        original = OUT / "policies" / f"{fit}.json"
        rows.append({"fit": fit, "episodes": args.episodes,
                     "policy_bytes_identical": int(path.read_bytes() == original.read_bytes())})
    write_csv(OUT / "reproduction_check.csv", rows)
    print(rows)


def finalize_training():
    parts = fit_parts()
    if len(parts) < len(REPRESENTATIONS) * len(TRAINING_SEEDS):
        return False
    curves, stats = [], []
    for path in parts:
        part = read_json(path)
        name = path.stem[len("fit_"):]
        for point in part["curve"]:
            curves.append({"fit": name, **point})
        stats.append({"fit": name, **{key: value for key, value in part["stats"].items()}})
    write_csv(OUT / "training_curves.csv", curves)
    write_csv(OUT / "table_stats.csv", stats)
    return True


def study(args):
    selection = require_selection()
    if args.episodes != selection.get("episodes_per_fit"):
        raise RuntimeError("Episodes per fit differ from the declared protocol "
                           f"({args.episodes} != {selection.get('episodes_per_fit')}); re-declare first")
    write_json(OUT / "study_manifest.json", {
        "episodes_per_fit": args.episodes, "workers": args.workers,
        "training_seeds": list(TRAINING_SEEDS), "representations": list(REPRESENTATIONS),
        "hyperparameters": shared_hyperparameters(), "reward_config": asdict(TutorRewardConfig()),
        "selection_rule": selection["rule"], "assessor": "fixed_rule_assessor",
        "validation_seeds": args.validation_seeds, "test_seeds": args.test_seeds})
    done, remaining = train_fits(OUT / "policies", args.episodes, args.workers, parts=PARTS)
    if remaining:
        print(f"study: {len(remaining)} fits still to train; run the command again")
        return
    if not finalize_training():
        print("study: training tables incomplete")
        return
    validation_seeds = seeds_from(VALIDATION_START, args.validation_seeds)
    if not evaluate_stage("validation", all_specs(), validation_seeds, args.workers):
        return
    validation_by_fit = summarise(stage_rows("validation"), list(all_specs()))
    validation_summary = across_fits(validation_by_fit, REPRESENTATIONS)
    write_csv(OUT / "validation_by_fit.csv",
              [{"policy": name, **values} for name, values in validation_by_fit.items()])
    write_csv(OUT / "validation_summary.csv", validation_summary)
    winner = select_representation(validation_summary)
    selection.update({"selected_representation": winner, "representative_seed": TRAINING_SEEDS[0],
                      "selected_fit": fit_name(winner, TRAINING_SEEDS[0]),
                      "selected_on": "validation", "test_scored_after_selection": True,
                      "validation_cases": 3 * args.validation_seeds,
                      "test_cases": 3 * args.test_seeds})
    write_json(OUT / "selection.json", selection)
    test_seeds = seeds_from(TEST_START, args.test_seeds)
    learned_ready = evaluate_stage("test_learned", learned_specs(), test_seeds, args.workers)
    baseline_ready = evaluate_stage("test_baselines", baseline_specs(), test_seeds, args.workers)
    if not (learned_ready and baseline_ready):
        return
    rows = stage_rows("test_learned") + stage_rows("test_baselines")
    write_csv(OUT / "episodes_test.csv", rows)
    by_fit = summarise(rows, list(all_specs()))
    write_csv(OUT / "test_by_fit.csv", [{"policy": name, **values} for name, values in by_fit.items()])
    write_csv(OUT / "test_summary.csv", across_fits(by_fit, REPRESENTATIONS))
    write_csv(OUT / "baselines.csv", [{"policy": name, **by_fit[name]} for name in BASELINES])
    comparison = [{"policy": fit_name(winner, seed), **by_fit[fit_name(winner, seed)]}
                  for seed in TRAINING_SEEDS]
    comparison += [{"policy": name, **by_fit[name]} for name in BASELINES]
    write_csv(OUT / "comparison.csv", comparison)
    write_csv(OUT / "distinct_behaviours.csv", distinct_behaviour_rows(rows))
    print(json.dumps({"selected": winner, "test": by_fit[fit_name(winner, TRAINING_SEEDS[0])],
                      "validation_summary": validation_summary}, indent=2))


# ---------------------------------------------------------------- audit

ADVANCE = {"lesson": 1, "exercise": 2, "checkpoint": 3, "challenge": 4}


def _greedy(policy, observation):
    decision = policy.choose(observation)
    return decision["action"], bool(decision.get("forced"))


def _raise_mastery(observation, skill, step=0.2):
    """One public mastery bin upward, staying inside [0, 1]."""
    near = json.loads(json.dumps(observation))
    value = float(near["skills"][skill]["mastery_estimate"])
    target = min(0.999999, (math.floor(value / step) + 1) * step + 1e-9)
    if target <= value:
        target = min(0.999999, value + step)
    near["skills"][skill]["mastery_estimate"] = target
    return near


def table_audit(policy):
    """Rows whose best tried value is negative, so any untried action's default zero wins."""
    rows = list(policy.q_values.values())
    negative_best = sum(1 for row in rows if row and max(row.values()) < 0)
    any_negative = sum(1 for row in rows if any(value < 0 for value in row.values()))
    return {"table_states": len(rows), "table_rows": sum(len(row) for row in rows),
            "mean_tried_per_row": (sum(len(row) for row in rows) / len(rows)) if rows else 0.0,
            "rows_with_negative_value": any_negative,
            "rows_where_untried_default_wins": negative_best,
            "share_rows_where_untried_default_wins": (negative_best / len(rows)) if rows else 0.0}


def decision_audit(policy, observations):
    """Count untried-default wins and non-monotone decisions on logged greedy decisions."""
    untried_wins = nonmonotone = comparable = 0
    examples = []
    for observation in observations:
        action, forced = _greedy(policy, observation)
        if forced or action is None:
            continue
        key = tutor_state_key(observation, policy.representation)
        row = policy.q_values.get(key, {})
        acts = tutor_actions(observation)
        tried = [a for a in acts if a in row]
        if action not in row and tried and max(row[a] for a in tried) < 0:
            untried_wins += 1
            if len(examples) < 2:
                examples.append({"kind": "untried_default_wins", "decision": action,
                                 "tried_values": json.dumps({a: row[a] for a in tried}, sort_keys=True),
                                 "raised_skill": "", "raised_decision": "",
                                 "detail": "the chosen activity has no learned value and every tried "
                                           "activity in this row is negative"})
        skill = TABLE[action]["skill_id"]
        if skill is None:
            continue
        comparable += 1
        for other_skill in SKILL_IDS:
            raised = _raise_mastery(observation, other_skill)
            if tutor_state_key(raised, policy.representation) == key:
                continue
            other_action, other_forced = _greedy(policy, raised)
            if other_forced or other_action is None or TABLE[other_action]["skill_id"] != skill:
                continue
            if ADVANCE[TABLE[other_action]["action_type"]] < ADVANCE[TABLE[action]["action_type"]]:
                nonmonotone += 1
                if len(examples) < 4:
                    examples.append({"kind": "non_monotone", "decision": action, "tried_values": "",
                                     "raised_skill": other_skill, "raised_decision": other_action,
                                     "detail": f"raising {other_skill} mastery moved the choice from a "
                                               f"{TABLE[action]['action_type']} to a "
                                               f"{TABLE[other_action]['action_type']}"})
                break
    return {"logged_decisions": len(observations), "comparable_decisions": comparable,
            "untried_default_wins": untried_wins,
            "untried_default_share": (untried_wins / comparable) if comparable else 0.0,
            "non_monotone_decisions": nonmonotone,
            "non_monotone_share": (nonmonotone / comparable) if comparable else 0.0}, examples


def collect_decisions(policy, seeds, limit=None):
    env = LearningEnv(record_trajectory=False)
    stored = {}

    def trace(event):
        if event["agent"] != "tutor":
            return
        if limit is not None and len(stored) >= limit:
            return
        stored.setdefault(event["observation_hash"], event["observation"])

    for profile, seed in cases(seeds):
        run_episode(env, policy, RuleAssessor(), profile=profile, seed=seed, trace=trace)
    return list(stored.values())


def audit(args):
    require_selection()
    for rep in REPRESENTATIONS:
        for seed in TRAINING_SEEDS:
            name = fit_name(rep, seed)
            part = PARTS / f"audit_{name}.json"
            if part.exists():
                continue
            if out_of_time():
                print("audit: time budget reached; run the command again")
                return
            policy = TutorPolicy.load(OUT / "policies" / f"{name}.json")
            counts = table_audit(policy)
            observations = collect_decisions(policy, seeds_from(VALIDATION_START, args.validation_seeds))
            decisions, examples = decision_audit(policy, observations)
            row = {"fit": name, "representation": rep, "seed": seed, **counts, **decisions,
                   "explanation_depends_on_sparse_rows_share": decisions["untried_default_share"]}
            write_json(part, {"row": row, "examples": examples})
            print(f"{name:22} untried_default_rows={counts['rows_where_untried_default_wins']:4} "
                  f"untried_wins={decisions['untried_default_wins']:3}/{decisions['comparable_decisions']:4} "
                  f"non_monotone={decisions['non_monotone_decisions']:3}", flush=True)
    rows, examples = [], []
    for path in sorted(PARTS.glob("audit_*.json")):
        part = read_json(path)
        rows.append(part["row"])
        for item in part["examples"]:
            examples.append({"fit": part["row"]["fit"], "kind": item.get("kind", ""),
                             "decision": item.get("decision", ""),
                             "tried_values": item.get("tried_values", ""),
                             "raised_skill": item.get("raised_skill", ""),
                             "raised_decision": item.get("raised_decision", ""),
                             "detail": item.get("detail", "")})
    write_csv(OUT / "audit.csv", rows)
    write_csv(OUT / "audit_examples.csv", examples)


# ---------------------------------------------------------------- examples and XAI validation

def _decision_records(policy, label, seeds):
    env = LearningEnv(record_trajectory=False)
    records = []
    for profile, seed in cases(seeds):
        def trace(event, profile=profile, seed=seed):
            if event["agent"] != "tutor" or len(records) >= MAX_DECISIONS_PER_FIT:
                return
            records.append({"policy": label, "profile": profile, "seed": seed, "step": event["step"],
                            "observation": event["observation"], "action": event["action"],
                            "forced": event["forced"], "action_type": event["action_type"],
                            "observation_hash": event["observation_hash"]})
        run_episode(env, policy, RuleAssessor(), profile=profile, seed=seed, trace=trace)
        if len(records) >= MAX_DECISIONS_PER_FIT:
            break
    return records


CASE_ORDER = ["forced_mask", "mask_driven_choice", "q_driven_lesson", "q_driven_exercise",
              "challenge_or_checkpoint", "sparsity_warning", "profile_beginner",
              "profile_intermediate", "profile_advanced"]


def _take_cases(records, chosen):
    """Fill the required example slots from the records of one fit (first fit wins a slot)."""
    def take(name, predicate):
        if name in chosen:
            return
        for record in records:
            if predicate(record):
                chosen[name] = record
                return

    take("forced_mask", lambda r: r["forced"])
    take("mask_driven_choice", lambda r: r["xai"]["decision_source"] == "mask_removed_higher_q_action")
    take("q_driven_lesson", lambda r: r["xai"]["decision_source"] == "learned_q_value"
         and r["action_type"] == "lesson")
    take("q_driven_exercise", lambda r: r["xai"]["decision_source"] == "learned_q_value"
         and r["action_type"] == "exercise")
    take("challenge_or_checkpoint", lambda r: r["action_type"] in ("challenge", "checkpoint") and not r["forced"])
    take("challenge_or_checkpoint", lambda r: r["action_type"] in ("challenge", "checkpoint"))
    take("sparsity_warning", lambda r: r["xai"]["sparsity_warning"])
    for profile in PROFILE_NAMES:
        take(f"profile_{profile}", lambda r, p=profile: r["profile"] == p
             and r["xai"]["decision_source"] == "learned_q_value")
        take(f"profile_{profile}", lambda r, p=profile: r["profile"] == p)


def examples(args):
    selection = require_selection()
    winner = selection["selected_representation"]
    seeds = seeds_from(VALIDATION_START, args.validation_seeds)
    for seed in TRAINING_SEEDS:
        label = fit_name(winner, seed)
        part = PARTS / f"xai_{label}.json"
        if part.exists():
            continue
        if out_of_time():
            print("examples: time budget reached; run the command again")
            return
        policy = TutorPolicy.load(OUT / "policies" / f"{label}.json")
        shuffled = randomized_table(policy, seed=7)
        rng = random.Random(20261212)
        records = _decision_records(policy, label, seeds)
        stability_rows, faithfulness_rows, randomization_rows = [], [], []
        efficiency_rows, sensitivity_rows, explanations, counts = [], [], [], {}
        for record in records:
            explanation = explain_tutor_decision(record["observation"], record["action"], policy)
            record["xai"] = explanation
            counts[explanation["decision_source"]] = counts.get(explanation["decision_source"], 0) + 1
            if record["forced"]:
                continue
            explanations.append(explanation)
            efficiency_rows.append({"policy": label, "decision": record["action"],
                                    "applicable": int(explanation["attribution_applicable"]),
                                    "margin": explanation["margin"],
                                    "max_abs_efficiency_residual": max(
                                        abs(value["efficiency_residual"])
                                        for value in explanation["baselines"].values())})
            sensitivity_rows.append({"policy": label, "decision": record["action"],
                                     "attribution_l1_neutral_vs_low_mastery": sum(
                                         abs(explanation["baselines"]["neutral"]["shapley"][g]
                                             - explanation["baselines"]["low_mastery"]["shapley"][g])
                                         for g in GROUPS),
                                     "same_top_group": int(
                                         max(GROUPS, key=lambda g: abs(explanation["baselines"]["neutral"]["shapley"][g]))
                                         == max(GROUPS, key=lambda g: abs(explanation["baselines"]["low_mastery"]["shapley"][g])))})
            stable = stability_check(record["observation"], record["action"], policy, explanation=explanation)
            stability_rows.append({"policy": label, "decision": record["action"],
                                   "comparable": int(bool(stable.get("comparable"))),
                                   "same_action": int(bool(stable.get("same_action"))),
                                   "same_top_feature": int(bool(stable.get("same_top_feature"))),
                                   "same_sign": int(bool(stable.get("same_sign"))),
                                   "stable": int(bool(stable.get("stable"))),
                                   "applicable": int(bool(stable.get("applicable"))),
                                   "reason": stable.get("reason") or ""})
            faithful = faithfulness_check(record["observation"], record["action"], policy, rng,
                                          explanation=explanation)
            if faithful:
                faithfulness_rows.append({"policy": label, "decision": record["action"],
                                          **{key: (int(value) if isinstance(value, bool) else value)
                                             for key, value in faithful.items()}})
            changed = randomization_check(record["observation"], record["action"], policy, shuffled,
                                          explanation=explanation)
            randomization_rows.append({"policy": label, "decision": record["action"],
                                       **{key: (int(value) if isinstance(value, bool) else value)
                                          for key, value in changed.items()}})
        chosen = {}
        _take_cases(records, chosen)
        importance, used = global_importance(explanations)
        write_json(part, {"label": label, "records": len(records), "counts": counts,
                          "importance": importance, "importance_decisions": used,
                          "stability": stability_rows, "faithfulness": faithfulness_rows,
                          "randomization": randomization_rows, "efficiency": efficiency_rows,
                          "sensitivity": sensitivity_rows, "cases": chosen})
        print(f"examples: {label} {len(records)} decisions, {used} with a non-zero margin, "
              f"cases {sorted(chosen)}", flush=True)
    finalize_examples(selection)


def finalize_examples(selection):
    parts = [read_json(path) for path in sorted(PARTS.glob("xai_*.json"))]
    expected = len(TRAINING_SEEDS)
    if len(parts) < expected:
        print(f"examples: {len(parts)}/{expected} fits processed")
        return
    for name, key in (("xai_stability.csv", "stability"), ("xai_faithfulness.csv", "faithfulness"),
                      ("xai_randomization.csv", "randomization"), ("xai_efficiency.csv", "efficiency"),
                      ("xai_baseline_sensitivity.csv", "sensitivity")):
        rows = [row for part in parts for row in part[key]]
        if rows:
            write_csv(OUT / name, rows)
    source_rows = []
    for part in parts:
        for source, count in sorted(part["counts"].items()):
            source_rows.append({"policy": part["label"], "decision_source": source, "count": count,
                                "decisions": part["records"]})
    write_csv(OUT / "xai_decision_sources.csv", source_rows)
    importance_rows = []
    for group in GROUPS:
        values = [part["importance"][group] for part in parts]
        importance_rows.append({"feature_group": group, "mean_abs_attribution_mean": mean(values),
                                "mean_abs_attribution_sd": stdev(values) if len(values) > 1 else 0.0,
                                "fits": len(values),
                                "decisions_used": sum(part["importance_decisions"] for part in parts)})
    write_csv(OUT / "global_importance.csv", importance_rows)
    published = {}
    for part in parts:
        for name in CASE_ORDER:
            if name not in published and name in part["cases"]:
                published[name] = part["cases"][name]
    write_json(OUT / "examples.json", published)
    write_examples_doc(published, selection, importance_rows)
    print(json.dumps({name: {"profile": record["profile"], "action": record["action"],
                             "source": record["xai"]["decision_source"]}
                      for name, record in published.items()}, indent=2))


def _fmt(value, digits=4):
    return f"{value:.{digits}f}"


def write_examples_doc(published, selection, importance_rows):
    lines = ["# Tutor feature-importance examples (Person 2)", "",
             f"Policy: the selected **{selection['selected_representation']}** representation, fit "
             f"`{selection['selected_fit']}`; every example is a recorded greedy decision from the fixed rule "
             "Assessor's validation episodes. Each record stores the public observation, so the decision and the "
             "explanation can be regenerated (see `tests/test_tutor_final_stage.py`).", "",
             "The explained quantity is the learned Q margin for the chosen activity over the best other eligible "
             "activity. Attributions are grouped exact Shapley values under the `neutral` baseline. They describe "
             "the learned table, **not** causation and not the hidden simulator.", "",
             "## Global importance (mean |attribution| over the selected fits)", "",
             "| Feature group | Mean | SD across fits |", "|---|---:|---:|"]
    for row in importance_rows:
        lines.append(f"| {row['feature_group']} | {_fmt(row['mean_abs_attribution_mean'])} | "
                     f"{_fmt(row['mean_abs_attribution_sd'])} |")
    for name in CASE_ORDER + [key for key in published if key not in CASE_ORDER]:
        record = published.get(name)
        if record is None:
            lines += ["", f"## {name.replace('_', ' ')}", "",
                      "No decision of this type occurred in the scanned validation episodes; nothing is claimed "
                      "for it."]
            continue
        xai = record["xai"]
        observation = record["observation"]
        skills = ", ".join(f"{sid} {observation['skills'][sid]['mastery_estimate']:.3f} "
                           f"(n={observation['skills'][sid]['evidence_count']})" for sid in SKILL_IDS)
        lines += ["", f"## {name.replace('_', ' ')}", "",
                  f"{record['profile'].title()}, seed {record['seed']}, step {record['step']}, "
                  f"fit `{record['policy']}`. Observed mastery and evidence: {skills}. "
                  f"Remaining attempts: {observation['attempts_remaining']}.", "",
                  f"**Decision** — `{record['action']}` ({TABLE[record['action']]['title']}); source "
                  f"`{xai['decision_source']}`.", "",
                  f"**Educator view** — {xai['educator_summary']}"]
        if xai.get("sparsity_sentence"):
            lines.append(f"**Sparsity warning** — {xai['sparsity_sentence']}")
        if xai.get("top_features"):
            ranked = sorted(xai["attributions"].items(), key=lambda item: -abs(item[1]))
            lines.append("**Attributions (neutral baseline)** — " + ", ".join(
                f"{group} {value:+.4f}" for group, value in ranked[:4]))
            lines.append(f"**Margin** — {xai['margin']:+.4f}; Shapley efficiency residual "
                         f"{max(abs(v['efficiency_residual']) for v in xai['baselines'].values()):.2e}.")
        if xai.get("tie_break"):
            lines.append(f"**Tie-break** — tied at {xai['tie_break']['tied_value']:+.4f} among "
                         f"{', '.join(xai['tie_break']['tied_actions'])}; decided by "
                         f"`{xai['tie_break']['decided_by']}`.")
        if xai.get("mask_narrowed"):
            lines.append(f"**Rule mask** — {len(xai['mask_actions'])} of "
                         f"{len(xai['eligible_before_mask'])} eligible activities survived; removed "
                         f"{', '.join(xai.get('mask_removed_actions') or []) or 'none'}.")
    lines += ["", "## Reading these examples", "",
              "A decision can come from the rule mask (one activity left, or the mask removed the highest-valued "
              "one), from the learned values, or from the deterministic tie-break when the learned values tie. "
              "Only the learned-value case has a non-zero margin to attribute, so tie-break decisions are reported "
              "as tie-breaks rather than given a meaningless attribution. The `neutral` and `low_mastery` baselines "
              "are declared interventions on public features, not counterfactual learners."]
    DOCS.mkdir(parents=True, exist_ok=True)
    (DOCS / "feature_importance_examples.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_json(DOCS / "feature_importance_examples.json", published)


# ---------------------------------------------------------------- representation partition

def partition(args):
    """Do the richer state keys actually split the observations differently from the baseline key?"""
    selection = require_selection()
    policy = TutorPolicy.load(OUT / "policies" / f"{selection['selected_fit']}.json")
    observations = collect_decisions(policy, seeds_from(VALIDATION_START, args.validation_seeds), limit=600)
    keys = {rep: [tutor_state_key(observation, rep) for observation in observations]
            for rep in REPRESENTATIONS}
    rows = []
    for rep in REPRESENTATIONS:
        mapping = {}
        merged = 0
        for base, other in zip(keys["baseline"], keys[rep]):
            if other in mapping and mapping[other] != base:
                merged += 1
            mapping[other] = base
        refined = len(set(zip(keys["baseline"], keys[rep]))) > len(set(keys["baseline"]))
        rows.append({"representation": rep, "observations": len(observations),
                     "distinct_keys": len(set(keys[rep])),
                     "distinct_baseline_keys": len(set(keys["baseline"])),
                     "baseline_keys_mapping_to_one_key": merged,
                     "splits_baseline_states": int(refined)})
    write_csv(OUT / "representation_partition.csv", rows)
    for row in rows:
        print(row)


# ---------------------------------------------------------------- demo

def demo(args):
    selection = require_selection()
    label = selection["selected_fit"]
    policy = TutorPolicy.load(OUT / "policies" / f"{label}.json")
    env = LearningEnv(record_trajectory=False)
    events = []

    def trace(event):
        events.append({key: value for key, value in event.items() if key != "observation"})

    row = run_episode(env, policy, RuleAssessor(), profile="intermediate", seed=TEST_START, trace=trace)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "interaction_example.jsonl").open("w", encoding="utf-8") as handle:
        for event in events:
            handle.write(json.dumps(event) + "\n")
    write_json(OUT / "demo_episode.json", {"policy": label, "profile": "intermediate",
                                           "seed": TEST_START, "episode": row, "events": len(events)})
    for event in events[:12]:
        print(f"{event['agent']:9} step {event['step']:>2} {event['action']:14} "
              f"forced={int(event['forced'])} reward={event['reward']:+.3f} ({event['reward_kind']})")
    print(f"... {len(events)} events; episode {row}")


# ---------------------------------------------------------------- report

def report(args):
    selection = require_selection()
    winner = selection["selected_representation"]
    lines = ["# Tutor agent and feature-importance XAI (Person 2, final stage)", "",
             "Training uses the **fixed rule Assessor** (`RuleAssessor`): the Tutor learns only which learning "
             "activity to pick, and the Assessor decides when the final assessment is taken. Joint training with "
             "Person 4's trainer is still pending, so nothing here is a joint multi-agent result. All numbers "
             "below come from the files in this folder.", "",
             "## Protocol", "",
             f"- Fits: {len(TRAINING_SEEDS)} seeds ({', '.join(map(str, TRAINING_SEEDS))}) per representation, "
             f"{selection['episodes_per_fit']} episodes each, all with the same hyperparameters and reward.",
             f"- Q-learning settings read from `src/rl/training.py`: learning rate "
             f"{selection['hyperparameters']['learning_rate']}, discount "
             f"{selection['hyperparameters']['discount_factor']}, epsilon "
             f"{selection['hyperparameters']['epsilon_start']} to floor "
             f"{selection['hyperparameters']['epsilon_end']} with decay "
             f"{selection['hyperparameters']['epsilon_decay']} per completed episode.",
             f"- Validation: {selection['validation']['seeds']} seeds x 3 profiles (from "
             f"{selection['validation']['start']}). Test: {selection['test']['seeds']} seeds x 3 profiles (from "
             f"{selection['test']['start']}), scored once after the selection was frozen.",
             f"- Selection rule (written before any run, `selection.json`): {selection['rule']}", "",
             "## Test results: every representation and baseline", "",
             "Mean ± sample SD over the three fits; baselines are single-policy rows.", "",
             "| Policy | Official pass | Attempts | Mastery gain (pp) | Repetition rate | Tutor return | Voluntary / forced |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for row in read_rows(OUT / "test_summary.csv"):
        lines.append(f"| **{row['representation']}** (mean of {row['fits']} fits) | "
                     f"{100 * float(row['pass_rate_mean']):.2f}% ± {100 * float(row['pass_rate_sd']):.2f} pp | "
                     f"{float(row['attempts_mean']):.2f} ± {float(row['attempts_sd']):.2f} | "
                     f"{float(row['mastery_gain_mean']):.2f} ± {float(row['mastery_gain_sd']):.2f} | "
                     f"{100 * float(row['repetition_rate_mean']):.2f}% | "
                     f"{float(row['tutor_return_mean']):.2f} ± {float(row['tutor_return_sd']):.2f} | "
                     f"{float(row['voluntary_mean']):.1f} / {float(row['forced_mean']):.1f} |")
    for row in read_rows(OUT / "baselines.csv"):
        lines.append(f"| *{row['policy']} (baseline)* | {100 * float(row['pass_rate']):.2f}% | "
                     f"{float(row['attempts']):.2f} | {float(row['mastery_gain']):.2f} | "
                     f"{100 * float(row['repetition_rate']):.2f}% | {float(row['tutor_return']):.2f} | "
                     f"{float(row['voluntary']):.1f} / {float(row['forced']):.1f} |")
    lines += ["", "## Validation table (used for the selection)", "",
              "| Representation | Official pass | Attempts | Mastery gain (pp) | Tutor return |",
              "|---|---:|---:|---:|---:|"]
    for row in read_rows(OUT / "validation_summary.csv"):
        lines.append(f"| {row['representation']} | {100 * float(row['pass_rate_mean']):.2f}% ± "
                     f"{100 * float(row['pass_rate_sd']):.2f} pp | {float(row['attempts_mean']):.2f} ± "
                     f"{float(row['attempts_sd']):.2f} | {float(row['mastery_gain_mean']):.2f} | "
                     f"{float(row['tutor_return_mean']):.2f} |")
    lines += ["", f"The declared rule selected **{winner}**; the representative fit is "
                  f"`{selection['selected_fit']}`.", ""]
    pilot_path = OUT / "pilot.csv"
    if pilot_path.exists():
        lines += ["## Pilot gate: do the richer representations change decisions?", "",
                  f"One fit per representation (seed {TRAINING_SEEDS[0]}), scored on {selection['pilot']['seeds']} "
                  f"pilot seeds per profile from {selection['pilot']['start']} (disjoint from training, validation "
                  "and test). Each richer representation is compared with the baseline representation on every "
                  "voluntary state the baseline visited.", "",
                  "| Representation | States compared | Decisions changed | Share | Q keys visited | Table states |",
                  "|---|---:|---:|---:|---:|---:|"]
        for row in read_rows(pilot_path):
            lines.append(f"| {row['representation']} | {row['pilot_states']} | {row['decisions_changed']} | "
                         f"{100 * float(row['share_changed']):.2f}% | {row['q_keys_visited']} | "
                         f"{row['table_states']} |")
        lines.append("")
    lines += ["## State growth and sparsity", "",
              "| Fit | States | Tried (state, action) pairs | Tried per row | Rows with a negative value |",
              "|---|---:|---:|---:|---:|"]
    for row in read_rows(OUT / "table_stats.csv"):
        lines.append(f"| {row['fit']} | {row['states']} | {row['rows']} | "
                     f"{float(row['mean_tried_per_row']):.2f} | {row['negative_rows']} |")
    if (OUT / "representation_partition.csv").exists():
        lines += ["", "Does the richer key actually split the observations?", "",
                  "Computed on the logged example observations (`representation_partition.csv`). "
                  "`baseline_keys_mapping_to_one_key` counts baseline states that a richer key merged, so a "
                  "non-zero value means the richer key is coarser somewhere.", "",
                  "| Representation | Observations | Distinct keys | Distinct baseline keys | Merged baseline states | Splits baseline states |",
                  "|---|---:|---:|---:|---:|---:|"]
        for row in read_rows(OUT / "representation_partition.csv"):
            lines.append(f"| {row['representation']} | {row['observations']} | {row['distinct_keys']} | "
                         f"{row['distinct_baseline_keys']} | {row['baseline_keys_mapping_to_one_key']} | "
                         f"{row['splits_baseline_states']} |")
    if (OUT / "reproduction_check.csv").exists():
        rows = read_rows(OUT / "reproduction_check.csv")
        same = sum(int(row["policy_bytes_identical"]) for row in rows if row["policy_bytes_identical"] != "")
        lines += ["", f"Training the seed-{TRAINING_SEEDS[0]} baseline fit again reproduced the saved table byte "
                      f"for byte in {same} of {len(rows)} checked representations "
                      f"(`reproduction_check.csv`)."]
    if (OUT / "distinct_behaviours.csv").exists():
        lines += ["", f"Representations whose {selection['test_cases']} test-episode outcomes are identical within "
                  "one training seed (identical outcomes mean identical behaviour on these cases):", ""]
        for row in read_rows(OUT / "distinct_behaviours.csv"):
            lines.append(f"- Seed {row['training_seed']}: {row['distinct_behaviours']} distinct behaviours from "
                         f"{len(REPRESENTATIONS)} representations — {row['groups']}.")
    if (OUT / "audit.csv").exists():
        lines += ["", "## Audit of the learned tables", "",
                  "`rows_where_untried_default_wins` counts Q rows whose best tried value is negative, so any "
                  "eligible untried action's default zero would beat it. The decision columns come from replaying "
                  f"each fit greedily on the {selection['validation_cases']} validation cases: a decision counts as "
                  "an untried-default win when the chosen activity has no learned value and every tried activity in "
                  "that row is negative. A non-monotone decision is one where raising one skill's public mastery by "
                  "a bin moves the choice, in the same skill, to a less advanced activity.", "",
                  "| Fit | Rows | Untried-default rows | Logged decisions | Untried-default wins | Share | "
                  "Non-monotone | Share |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for row in read_rows(OUT / "audit.csv"):
            lines.append(f"| {row['fit']} | {row['table_rows']} | {row['rows_where_untried_default_wins']} | "
                         f"{row['comparable_decisions']} | {row['untried_default_wins']} | "
                         f"{100 * float(row['untried_default_share']):.2f}% | {row['non_monotone_decisions']} | "
                         f"{100 * float(row['non_monotone_share']):.2f}% |")
        lines.append("")
    for name, title in (("xai_decision_sources.csv", "Where the logged decisions came from"),
                        ("xai_stability.csv", "Stability under a 1e-9 mastery perturbation"),
                        ("xai_faithfulness.csv", "Faithfulness: neutralizing the top group against a random group"),
                        ("xai_randomization.csv", "Model randomization: shuffled Q values"),
                        ("xai_efficiency.csv", "Shapley efficiency"),
                        ("xai_baseline_sensitivity.csv", "Baseline sensitivity")):
        target = OUT / name
        if target.exists():
            rows = read_rows(target)
            unit = ("source rows across the fits" if name == "xai_decision_sources.csv"
                    else "logged decisions")
            lines += [f"## {title}", "", f"Source: `{name}` ({len(rows)} {unit}).", ""]
            lines += xai_summary(name, rows)
    if (OUT / "global_importance.csv").exists():
        lines += ["## Global importance", "",
                  "Mean |attribution| per feature group over the learned-value decisions of the selected fits; "
                  "mean ± sample SD across the three fits.", "",
                  "| Feature group | Mean | SD across fits |", "|---|---:|---:|"]
        for row in read_rows(OUT / "global_importance.csv"):
            lines.append(f"| {row['feature_group']} | {float(row['mean_abs_attribution_mean']):.4f} | "
                         f"{float(row['mean_abs_attribution_sd']):.4f} |")
        lines.append("")
    lines += ["## Honest limits", "",
              "- Training uses the fixed rule Assessor. Joint training with Person 4 and the integrated multi-agent "
              "loop are still open, so these are component results, not joint multi-agent results.",
              "- Feature importance explains the learned table under declared interventions. It is not causal "
              "evidence about learning, and it never reads hidden simulator state.",
              "- Pass rates are high for every policy because the Assessor decides when the final is taken; the "
              "Tutor's influence is limited to which activity is practised. Differences of a few points over the "
              "test cases should not be read as a ranking without Person 5's confidence intervals.",
              "- A learned value of zero is indistinguishable from an untried action; the audit quantifies how often "
              "that decides a logged decision, and the learned policy is reported unchanged.",
              "- Person 6's snippet uses a policy file that exists "
              "(`outputs/phase2/tutor/policies/<selected>.json`)."]
    (OUT / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {OUT / 'results.md'}")


def xai_summary(name, rows):
    if name == "xai_decision_sources.csv":
        total = {}
        for row in rows:
            total[row["decision_source"]] = total.get(row["decision_source"], 0) + int(row["count"])
        grand = sum(total.values())
        return ["| Decision source | Decisions | Share |", "|---|---:|---:|"] + [
            f"| {source} | {count} | {100 * count / grand:.2f}% |"
            for source, count in sorted(total.items(), key=lambda item: -item[1])]
    if name == "xai_stability.csv":
        comparable = [row for row in rows if row.get("comparable") == "1"]
        same_action = sum(int(row["same_action"]) for row in comparable)
        applicable = [row for row in comparable if row.get("applicable") == "1"]
        stable = sum(int(row["stable"]) for row in applicable)
        out = [f"- Comparable decisions: {len(comparable)} of {len(rows)}."]
        if comparable:
            out.append(f"- Same action after the perturbation: **{same_action} of {len(comparable)}** "
                       f"({100 * same_action / len(comparable):.2f}%).")
        if applicable:
            out.append(f"- With a non-zero margin, also the same top group and sign: **{stable} of "
                       f"{len(applicable)}** ({100 * stable / len(applicable):.2f}%).")
        return out
    if name == "xai_faithfulness.csv":
        if not rows:
            return ["No decision had a non-zero margin to test."]
        wins = sum(int(row["top_wins"]) for row in rows)
        return [f"- Decisions with a testable margin: {len(rows)}.",
                f"- Mean margin reduction from the top group: "
                f"{mean(float(row['top_reduction']) for row in rows):.4f}; from a random group: "
                f"{mean(float(row['random_reduction']) for row in rows):.4f}.",
                f"- Top group reduced the margin more often: **{wins} of {len(rows)}** "
                f"({100 * wins / len(rows):.2f}%)."]
    if name == "xai_randomization.csv":
        if not rows:
            return ["No decisions to check."]
        applicable = [row for row in rows if row.get("applicable") == "1"]
        if not applicable:
            return [f"- No decision had a non-zero attribution vector to compare ({len(rows)} logged decisions)."]
        changed_top = sum(int(row["top_feature_changed"]) for row in applicable)
        relative = [float(row["attribution_l1_relative"]) for row in applicable
                    if row["attribution_l1_relative"] != ""]
        out = [f"- Decisions with a non-zero attribution vector: {len(applicable)} of {len(rows)}.",
               f"- Top group changed after shuffling the table's values: {changed_top} of {len(applicable)} "
               f"({100 * changed_top / len(applicable):.2f}%)."]
        if relative:
            out.append(f"- Mean relative L1 change in the attribution vector: {mean(relative):.2f}.")
        return out
    if name == "xai_efficiency.csv":
        worst = max(float(row["max_abs_efficiency_residual"]) for row in rows)
        applicable = sum(int(row["applicable"]) for row in rows)
        return [f"- Decisions with a non-zero margin: {applicable} of {len(rows)}.",
                f"- Largest |sum(attributions) - value difference| over both baselines: {worst:.2e} "
                f"(exact Shapley, so this is floating-point noise)."]
    if name == "xai_baseline_sensitivity.csv":
        same = sum(int(row["same_top_group"]) for row in rows)
        return [f"- Mean L1 difference between the `neutral` and `low_mastery` attribution vectors: "
                f"{mean(float(row['attribution_l1_neutral_vs_low_mastery']) for row in rows):.4f}.",
                f"- Same top group under both baselines: {same} of {len(rows)}."]
    return []


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["declare", "pilot", "study", "audit", "examples", "demo",
                                            "report", "reproduce", "partition"])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--episodes", type=int, default=DEFAULT_EPISODES)
    parser.add_argument("--validation-seeds", type=int, default=VALIDATION_CASES)
    parser.add_argument("--test-seeds", type=int, default=TEST_CASES)
    parser.add_argument("--pilot-seeds", type=int, default=PILOT_CASES)
    parser.add_argument("--max-seconds", type=float, default=None,
                        help="stop after this long and resume on the next call")
    parser.add_argument("--out", type=Path, default=None, help="artifact folder (default outputs/phase2/tutor)")
    parser.add_argument("--docs", type=Path, default=None, help="docs folder for the example files")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    configure(args)
    {"declare": declare, "pilot": pilot, "study": study, "audit": audit,
     "examples": examples, "demo": demo, "report": report, "reproduce": reproduce,
     "partition": partition}[args.command](args)


if __name__ == "__main__":
    main()
