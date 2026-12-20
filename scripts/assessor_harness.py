"""Run from the project root: python scripts/assessor_harness.py study"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import csv
from dataclasses import asdict, replace
import json
from pathlib import Path
import random
from statistics import mean, stdev
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.agents.assessor import (
    CONTINUE, TAKE_FINAL, AssessorPolicy, AssessorRewardConfig, AlwaysFinalAssessor,
    GuardedAssessor, RuleAssessor, assessor_actions, assessor_observation, assessor_reward, assessor_state_key,
    decision_reason, next_streak, observation_hash,
)
from src.common.constants import SKILL_IDS
from src.rl.adaptive import confident
from src.rl.policy import QLearningPolicy
from src.simulator import LearningEnv, PROFILE_NAMES
from src.simulator.config import FINAL_ACTION_ID

OUT = ROOT / "outputs/phase2/assessor"            # reference study (three settings); not rewritten by default
OUT_V2 = ROOT / "outputs/phase2/assessor_v2"      # final-stage study (six settings) and audit
SEEDS = (1200, 21200, 41200)
BALANCED = AssessorRewardConfig()
CONFIGS = {"balanced": BALANCED, "early_strict": replace(BALANCED, early_penalty=6.),
           "delay_strict": replace(BALANCED, delay_penalty=1.5)}
# Final-stage additions. Each differs from balanced in a way the pilot showed can change greedy decisions.
NEW_CONFIGS = {"costly_attempts": replace(BALANCED, attempt_cost=.5),
               "harsh_failure": replace(BALANCED, final_fail=-14.),
               "small_pass": replace(BALANCED, final_pass=3.)}
EXTENDED = {**CONFIGS, **NEW_CONFIGS}
# Tried in the pilot and rejected because it changed no decision (see pilot.csv and the spec).
PILOT_ONLY = {"delay_extreme": replace(BALANCED, delay_penalty=5.)}
PILOT_SEED, PILOT_START, PILOT_N = 1200, 3_000_000, 10
AUDIT_START, AUDIT_N = 2_000_000, 30       # validation seeds; the audit never uses the test set
STUDIES = {"v1": (CONFIGS, OUT), "v2": (EXTENDED, OUT_V2)}
METRICS = ("pass_rate", "attempts", "chosen_too_early", "forced_at_budget", "native_return", "common_return")
FINAL_START, FINAL_N = 1_000_000, 300
VALID_START, VALID_N = 2_000_000, 30


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def run_case(env, tutor, policies, profile, seed, *, rngs=None, epsilon=0., trace=None):
    """Share identical Tutor prefixes. Fork the simulator only when stopping times differ."""
    obs, _ = env.reset(profile=profile, seed=seed)
    s = assessor_observation(obs)
    active = list(policies)
    returns = {name: [0., 0.] for name in active}
    decisions = {name: 0 for name in active}
    results = []
    while active:
        acts = assessor_actions(s)
        if not acts:
            raise RuntimeError("An active learner has no action")
        forced = len(acts) == 1
        groups = {CONTINUE: [], TAKE_FINAL: []}
        exploration = {}
        for name in active:
            policy = policies[name]
            explore = not forced and rngs is not None and rngs[name].random() < epsilon
            a = acts[0] if forced else (rngs[name].choice(acts) if explore else policy(s))
            groups[a].append(name)
            exploration[name] = explore
            decisions[name] += int(not forced)
        next_obs = next_s = None
        for action in (TAKE_FINAL, CONTINUE):
            names = groups[action]
            if not names:
                continue
            simulation = deepcopy(env) if action == TAKE_FINAL and groups[CONTINUE] else env
            if action == TAKE_FINAL:
                actual = FINAL_ACTION_ID
            else:
                pool = [a for a in obs["eligible_actions"] if a != FINAL_ACTION_ID]
                actual = tutor({**obs, "eligible_actions": pool})
                if actual not in pool:
                    raise ValueError("Tutor selected an action outside the non-final mask")
            following, _, end, trunc, _ = simulation.step(actual)
            after = assessor_observation(following, confident_continues=next_streak(s, action), done=end or trunc)
            transition = dict(observation=s, action=action, next_observation=after)
            common = 0. if forced else assessor_reward(transition, BALANCED)
            config_cache = {BALANCED: common}
            for name in names:
                policy = policies[name]
                cfg = getattr(policy, "reward_config", BALANCED)
                if cfg not in config_cache:
                    config_cache[cfg] = 0. if forced else assessor_reward(transition, cfg)
                reward = config_cache[cfg]
                returns[name][0] += reward
                returns[name][1] += common
                if rngs is not None and not forced:
                    key = assessor_state_key(s)
                    row = policy.q_values.setdefault(key, {})
                    future = 0.
                    following_actions = assessor_actions(after)
                    if len(following_actions) == 2:
                        q = policy.q_values.get(assessor_state_key(after), {})
                        future = max(q.get(a, 0.) for a in following_actions)
                    old = row.get(action, 0.)
                    row[action] = old + .2 * (reward + .95 * future - old)
                if trace is not None:
                    trace(name, s, dict(agent="assessor", step=obs["step_index"],
                          observation_hash=observation_hash(s), action=action, reward=reward,
                          reason=decision_reason(s) if forced else ("exploration" if exploration[name] else "policy_choice"),
                          forced=forced, learning_signal=not forced, simulator_action=actual))
                if end or trunc:
                    final = after["final_assessment"]
                    official = bool(final and final["mode"] == "official_final")
                    premature = official and not confident(s)
                    results.append(dict(policy=name, profile=profile, seed=seed, official=int(official),
                        passed=int(official and final["passed"]), exit=int(bool(final) and not official),
                        truncated=int(trunc), attempts=60 - after["attempts_remaining"],
                        chosen=int(premature and not forced),
                        forced_budget=int(premature and s["attempts_remaining"] == 0),
                        forced_other=int(premature and forced and s["attempts_remaining"] > 0),
                        decisions=decisions[name], native_return=returns[name][0], common_return=returns[name][1]))
            if action == CONTINUE:
                next_obs, next_s = following, after
                if end or trunc:
                    groups[CONTINUE] = []
        active = groups[CONTINUE]
        obs, s = next_obs, next_s
    return results


def train_group(args):
    seed, episodes, directory, *extra = args
    configs = extra[0] if extra else CONFIGS
    if not 0 <= seed < 100000 or episodes < 1 or seed + episodes > 100000:
        raise ValueError("Training episodes must use seeds below 100,000")
    tutor = QLearningPolicy.load()
    env = LearningEnv(record_trajectory=False)
    learners = {key: AssessorPolicy(reward_config=cfg, training_metadata=dict(
        algorithm="q_learning", source="person1_fixed_tutor", seed=seed, episodes=episodes,
        learning_rate=.2, discount=.95, epsilon_start=.6, epsilon_floor=.05, epsilon_decay=.98))
        for key, cfg in configs.items()}
    rngs = {key: random.Random(seed) for key in learners}
    curves = []
    for i in range(episodes):
        rows = run_case(env, tutor, learners, PROFILE_NAMES[i % len(PROFILE_NAMES)], seed + i,
                        rngs=rngs, epsilon=max(.05, .6 * .98**i))
        for r in rows:
            curves.append(dict(training_seed=seed, episode=i + 1, config=r["policy"],
                               reward=r["native_return"], voluntary_decisions=r["decisions"]))
    for key, policy in learners.items():
        policy.save(Path(directory) / f"{key}_{seed}.json")
    return curves


def guarded_name(name):
    label, seed = name.rsplit("_", 1)
    return f"{label}_guarded_{seed}"


def eval_batch(args):
    models, seeds, *extra = args
    guard = tuple(extra[0]) if extra else ()
    tutor = QLearningPolicy.load()
    env = LearningEnv(record_trajectory=False)
    if guard:   # post-hoc variants only; never part of selection
        policies = {guarded_name(k): GuardedAssessor(AssessorPolicy.load(models[k])) for k in guard}
    else:
        policies = {"rule": RuleAssessor(), "always_final": AlwaysFinalAssessor(),
                    **{k:AssessorPolicy.load(v) for k, v in models.items()}}
    rows = []
    for seed in seeds:
        for profile in PROFILE_NAMES:
            rows.extend(run_case(env, tutor, policies, profile, seed))
    return rows


def parallel(func, jobs, workers):
    if workers == 1:
        return [func(j) for j in jobs]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(func, jobs))


def evaluate(models, start, count, workers, guard=()):
    if start < 1_000_000 or count < 1:
        raise ValueError("Use held-out seeds >= 1,000,000")
    groups = [(models, range(i, min(i + 12, start + count)), tuple(guard)) for i in range(start, start + count, 12)]
    return [r for batch in parallel(eval_batch, groups, workers) for r in batch]


def metrics(rows):
    official = sum(r["official"] for r in rows)
    return dict(n=len(rows), official=official, pass_rate=mean(r["passed"] for r in rows),
                attempts=mean(r["attempts"] for r in rows),
                chosen_too_early=sum(r["chosen"] for r in rows) / official if official else None,
                forced_at_budget=sum(r["forced_budget"] for r in rows) / official if official else None,
                native_return=mean(r["native_return"] for r in rows), common_return=mean(r["common_return"] for r in rows))


def summarize(rows):
    return {n:metrics([r for r in rows if r["policy"] == n]) for n in sorted({r["policy"] for r in rows})}


def across_seeds(summary, configs=CONFIGS, infix=""):
    out = []
    for label in configs:
        group = [summary[f"{label}{infix}_{seed}"] for seed in SEEDS]
        row = dict(config=label, training_seeds=len(group))
        for field in METRICS:
            values = [g[field] for g in group]
            row[field + "_mean"], row[field + "_sd"] = mean(values), stdev(values)
        out.append(row)
    return out


def read_csv_rows(path):
    with Path(path).open(encoding="utf-8", newline="") as inp:
        return list(csv.DictReader(inp))


def study(args):
    configs = STUDIES[args.study][0]
    path = args.out
    path.mkdir(parents=True, exist_ok=True)
    saved_dir = path / "policies"
    saved_dir.mkdir(exist_ok=True)
    if args.models is None:
        jobs = [(seed, args.episodes, saved_dir, configs) for seed in SEEDS]
        curves = parallel(train_group, jobs, min(args.workers, len(SEEDS)))
        write_csv(path / "training.csv", [row for trial in curves for row in trial])
    origin = args.models or saved_dir
    models = {}
    for label, cfg in configs.items():
        for seed in SEEDS:
            name = f"{label}_{seed}"
            source = origin / f"{name}.json"
            target = saved_dir / source.name
            policy = AssessorPolicy.load(source)
            if policy.reward_config != cfg or policy.training_metadata.get("seed") != seed:
                raise ValueError(f"Model configuration or seed mismatch: {label} / {seed}")
            if source.resolve() != target.resolve():
                policy.save(target)
            models[name] = target
    validation = evaluate(models, VALID_START, VALID_N, args.workers)
    validation_fits = summarize(validation)
    validation_summary = across_seeds(validation_fits, configs)
    write_csv(path / "selection_validation.csv", validation_summary)
    write_csv(path / "validation_by_fit.csv", [dict(policy=k, **v) for k, v in validation_fits.items()])
    # The declared rule is unchanged from the reference study; configuration order breaks exact ties.
    winner = min(validation_summary, key=lambda r:(-r["pass_rate_mean"], r["chosen_too_early_mean"],
                                    r["forced_at_budget_mean"], r["attempts_mean"], list(configs).index(r["config"])))["config"]
    selection = dict(selected=winner, representative_seed=SEEDS[0], train_seeds=SEEDS,
       training_source="provided_models" if args.models else "person1_fixed_tutor_harness",
       validation_seeds=[VALID_START, VALID_START + VALID_N - 1], evaluation_seeds=[FINAL_START, FINAL_START + FINAL_N - 1],
       settings={k:asdict(v) for k, v in configs.items()}, criterion="highest validation pass, then lowest chosen early, forced early, attempts, configuration order")
    if args.study == "v2":
        selection.update(study="v2", new_settings=list(NEW_CONFIGS), reference_selected="early_strict",
                         reselected=winner != "early_strict")
    write_json(path / "selection.json", selection)
    # Post-hoc guarded variant of the selected setting. It is scored but never eligible for selection.
    guard = [f"{winner}_{seed}" for seed in SEEDS]
    guard_validation = summarize(evaluate(models, VALID_START, VALID_N, args.workers, guard))
    rows = evaluate(models, FINAL_START, FINAL_N, args.workers)     # untouched test set, after selection
    guard_episodes = evaluate(models, FINAL_START, FINAL_N, args.workers, guard)
    write_csv(path / "episodes.csv", rows)
    write_csv(path / "episodes_guarded.csv", guard_episodes)
    summary = summarize(rows)
    guard_summary = summarize(guard_episodes)
    write_csv(path / "by_fit.csv", [dict(policy=k, **v) for k, v in summary.items()])
    write_csv(path / "reward_sensitivity.csv", across_seeds(summary, configs))
    write_csv(path / "guarded_variant.csv",
              [dict(split="validation", policy=k, **v) for k, v in guard_validation.items()]
              + [dict(split="test", policy=k, **v) for k, v in guard_summary.items()])
    chosen = f"{winner}_{SEEDS[0]}"
    comparison = [dict(policy=k, **summary[k]) for k in ("rule", "always_final", chosen)]
    comparison.append(dict(policy=guarded_name(chosen), **guard_summary[guarded_name(chosen)]))
    write_csv(path / "comparison.csv", comparison)
    if args.study == "v2" and (OUT / "policies").is_dir():
        reproduction_check(path)
    if args.study == "v2":
        audit(args)
    write_study_report(path)
    print(json.dumps(comparison, indent=2))


def reproduction_check(path):
    """The nine reference fits must regenerate byte-for-byte and score identically."""
    reference = {r["policy"]: r for r in read_csv_rows(OUT / "by_fit.csv")}
    now = {r["policy"]: r for r in read_csv_rows(path / "by_fit.csv")}
    rows = []
    for label in CONFIGS:
        for seed in SEEDS:
            name = f"{label}_{seed}"
            same_bytes = (OUT / "policies" / f"{name}.json").read_bytes() == (path / "policies" / f"{name}.json").read_bytes()
            same_scores = all(reference[name][k] == now[name][k] for k in reference[name])
            rows.append(dict(fit=name, policy_bytes_identical=int(same_bytes), test_metrics_identical=int(same_scores)))
    write_csv(path / "reproduction_check.csv", rows)
    return rows


def pilot(args):
    """Small gate: does each candidate setting change greedy decisions relative to balanced?
    One fit (seed 1200), pilot states from seeds that are disjoint from training, validation and test."""
    path = args.out
    path.mkdir(parents=True, exist_ok=True)
    candidates = {**EXTENDED, **PILOT_ONLY}
    directory = path / "pilot_policies"
    train_group((PILOT_SEED, args.episodes, directory, candidates))
    learners = {k: AssessorPolicy.load(directory / f"{k}_{PILOT_SEED}.json") for k in candidates}
    tutor = QLearningPolicy.load()
    env = LearningEnv(record_trajectory=False)
    states = {}

    def collect(label, state, event):
        if not event["forced"]:
            states[observation_hash(state)] = state

    for seed in range(PILOT_START, PILOT_START + PILOT_N):
        for profile in PROFILE_NAMES:
            run_case(env, tutor, {**learners, "rule": RuleAssessor()}, profile, seed, trace=collect)
    base = learners["balanced"]
    rows = []
    for name, cfg in candidates.items():
        changed = sum(learners[name](s) != base(s) for s in states.values())
        differs = {k: v for k, v in asdict(cfg).items() if v != asdict(BALANCED)[k]}
        role = ("reference" if name == "balanced" else "existing" if name in CONFIGS
                else "new" if name in NEW_CONFIGS else "rejected")
        rows.append(dict(setting=name, role=role, differs_from_balanced=json.dumps(differs, sort_keys=True),
                         pilot_states=len(states), decisions_changed=changed, share_changed=changed / len(states),
                         table_rows=len(learners[name].q_values),
                         changes_decisions="" if name == "balanced" else int(changed > 0)))
    write_csv(path / "pilot.csv", rows)
    for r in rows:
        print(f"{r['setting']:16} {r['role']:9} changed {r['decisions_changed']:3}/{r['pilot_states']}")
    bad = [r["setting"] for r in rows if r["role"] == "new" and not r["decisions_changed"]]
    if bad:
        raise RuntimeError(f"New settings that change no decision: {bad}")


# --- boundary audit -------------------------------------------------------------------------

def parse_key(key):
    v = [int(x) for x in key.split(",")]
    return dict(skills=[(v[2 * i], v[2 * i + 1]) for i in range(3)], remaining=v[6], final=v[7], streak=v[8])


def key_text(key):
    k = parse_key(key)
    mastery = ("far below target", "just below target", "at target")
    evidence = ("0-1 items", "2-3 items", "4+ items")
    budget = ("0", "1-5", "6-15", "16+")
    skills = "; ".join(f"{sid} {mastery[m]}, {evidence[e]}" for sid, (m, e) in zip(SKILL_IDS, k["skills"]))
    return f"{skills}; budget left {budget[k['remaining']]}; streak {k['streak']}"


def ready_key(k):
    return all(m == 2 and e == 2 for m, e in k["skills"])


def table_action(row, k):
    preferred = TAKE_FINAL if ready_key(k) else CONTINUE
    return max((CONTINUE, TAKE_FINAL), key=lambda a: (row.get(a, 0.), a == preferred))


def higher_neighbours(key):
    parts = key.split(",")
    for i in range(6):
        if int(parts[i]) < 2:
            yield ",".join(parts[:i] + [str(int(parts[i]) + 1)] + parts[i + 1:])


def table_audit(policy):
    """Count learned states that take the final below target and whose higher-evidence neighbours continue."""
    out = dict(table_rows=len(policy.q_values), take_final_rows=0, take_final_unready=0, take_final_unready_sparse=0,
               nonmonotone_supported=0, nonmonotone_unseen_neighbour=0)
    examples = []
    for key in sorted(policy.q_values):
        row = policy.q_values[key]
        k = parse_key(key)
        if not (k["final"] and k["remaining"] > 0) or table_action(row, k) != TAKE_FINAL:
            continue
        out["take_final_rows"] += 1
        if all(m == 2 for m, _ in k["skills"]):
            continue
        out["take_final_unready"] += 1
        sparse = any(a not in row for a in (CONTINUE, TAKE_FINAL))
        out["take_final_unready_sparse"] += int(sparse)
        supported = unseen = None
        for up in higher_neighbours(key):
            other = policy.q_values.get(up)
            if other is not None and table_action(other, parse_key(up)) == CONTINUE:
                supported = supported or up
            elif other is None and not ready_key(parse_key(up)):
                unseen = unseen or up   # an unseen state follows the readiness rule, which continues here
        out["nonmonotone_supported"] += int(supported is not None)
        out["nonmonotone_unseen_neighbour"] += int(supported is None and unseen is not None)
        if supported or sparse:
            examples.append(dict(kind="table_nonmonotone" if supported else "table_sparse_final", key=key,
                                 description=f"TAKE_FINAL at [{key_text(key)}] with Q {json.dumps(row, sort_keys=True)}",
                                 neighbour="" if not supported else
                                 f"CONTINUE at [{key_text(supported)}] with Q {json.dumps(policy.q_values[supported], sort_keys=True)}"))
    examples.sort(key=lambda e: (e["kind"] != "table_nonmonotone", e["key"]))
    return out, examples[:2]


def audit(args):
    """Scan every saved fit. Never edits a policy; failed-item flips use the production explainer."""
    from src.xai.counterfactual import explain_assessor_decision, plain_change
    path = args.out
    selection = json.loads((path / "selection.json").read_text(encoding="utf-8")) if (path / "selection.json").exists() else {}
    fits = {f.stem: AssessorPolicy.load(f) for f in sorted((path / "policies").glob("*.json"))}
    policies = dict(fits)
    guarded = {}
    if selection:
        for seed in SEEDS:
            base = f"{selection['selected']}_{seed}"
            guarded[guarded_name(base)] = GuardedAssessor(fits[base])
    policies.update(guarded)
    tutor = QLearningPolicy.load()
    env = LearningEnv(record_trajectory=False)
    visited = {name: {} for name in policies}

    def collect(label, state, event):
        if not event["forced"] and event["action"] == CONTINUE:
            visited[label].setdefault(observation_hash(state), (state, profile_now[0], seed_now[0], event["step"]))

    profile_now, seed_now = [None], [None]
    for seed in range(AUDIT_START, AUDIT_START + AUDIT_N):
        for profile in PROFILE_NAMES:
            profile_now[0], seed_now[0] = profile, seed
            run_case(env, tutor, policies, profile, seed, trace=collect)
    rows, examples = [], []
    for name, policy in policies.items():
        label, seed = name.rsplit("_", 1)
        learned = isinstance(policy, AssessorPolicy)
        row = dict(fit=name, setting=label, seed=int(seed), kind="learned" if learned else "guarded")
        if learned:
            counts, table_examples = table_audit(policy)
            row.update(counts)
            examples += [dict(fit=name, **e) for e in table_examples]
        else:
            row.update({k: None for k in ("table_rows", "take_final_rows", "take_final_unready", "take_final_unready_sparse",
                                          "nonmonotone_supported", "nonmonotone_unseen_neighbour")})
        flagged = sparse = 0
        for state, profile, case_seed, step in visited[name].values():
            answer = explain_assessor_decision(state, CONTINUE, policy)
            warning = answer["boundary_warning"]
            if warning:
                flagged += 1
                sparse += int(bool(warning["untried_actions"]))
                if sum(e["fit"] == name and e["kind"] == "failed_item_flip" for e in examples) < 2:
                    steps = answer["counterfactuals"][warning["witness_index"]]["steps"]
                    examples.append(dict(fit=name, kind="failed_item_flip", key=assessor_state_key(state),
                                         description=f"{profile}, seed {case_seed}, step {step}: chose to continue learning; after "
                                                     f"{plain_change(steps)} (hypothetical, {warning['failed_items']} failed) it would take the final "
                                                     f"although it is still below readiness.",
                                         neighbour=warning["text"]))
        row.update(visited_continue_states=len(visited[name]), failed_item_flip_states=flagged,
                   failed_item_flip_sparse=sparse, failed_item_flip_share=flagged / len(visited[name]) if visited[name] else 0.)
        rows.append(row)
    write_csv(path / "boundary_audit.csv", rows)
    write_csv(path / "boundary_examples.csv", examples)
    for r in rows:
        print(f"{r['fit']:28} take_final_unready={r['take_final_unready']} nonmono={r['nonmonotone_supported']} "
              f"flip_states={r['failed_item_flip_states']}/{r['visited_continue_states']}")
    return rows


def write_study_report(path):
    """Render figures from the saved run so the report also works for imported tables."""
    selected = json.loads((path / "selection.json").read_text(encoding="utf-8"))
    comparison = read_csv_rows(path / "comparison.csv")
    sensitivity = read_csv_rows(path / "reward_sensitivity.csv")
    val = read_csv_rows(path / "selection_validation.csv")
    by_fit = {r["policy"]: r for r in read_csv_rows(path / "by_fit.csv")}
    final = selected.get("study") == "v2"
    lines = [
        "# Assessor timing experiment" + (" (final stage, six reward settings)" if final else ""), "",
        f"Training source: {selected['training_source']}. The fixed Tutor is the supplied v1.3 main policy.",
        "All rates below come from simulated learners. Each policy saw the same 300 seeds in each of three profiles.",
    ]
    if final:
        lines += ["This folder extends the reference study in outputs/phase2/assessor/, which is unchanged. "
                  "The three original settings and protocol are identical; three settings were added."]
        lines += ["", "## Reward settings", "",
                  "| Setting | Origin | Pass | Fail | Attempt cost | Early final | Delay | Evidence |", "|---|---|---:|---:|---:|---:|---:|---:|"]
        for name, cfg in selected["settings"].items():
            origin = "added in final stage" if name in selected["new_settings"] else "reference study"
            lines.append(f"| {name} | {origin} | {cfg['final_pass']:+g} | {cfg['final_fail']:+g} | {cfg['attempt_cost']:g} | "
                         f"{cfg['early_penalty']:g} | {cfg['delay_penalty']:g} | {cfg['evidence_bonus']:g} |")
        if (path / "pilot.csv").exists():
            lines += ["", "## Pilot gate: do the settings change greedy decisions?", "",
                      f"One fit (seed {PILOT_SEED}) per setting, scored on {PILOT_N} pilot seeds per profile starting at {PILOT_START}, "
                      "disjoint from training, validation and test. A decision is compared with balanced on every voluntary state visited by any pilot policy.", "",
                      "| Setting | Role | Changed vs balanced | Share |", "|---|---|---:|---:|"]
            for r in read_csv_rows(path / "pilot.csv"):
                lines.append(f"| {r['setting']} | {r['role']} | {r['decisions_changed']} / {r['pilot_states']} | {float(r['share_changed']):.1%} |")
    lines += ["", "## Matched held-out comparison", "",
        "| Policy | Episodes | Official finals | Official pass / all | Attempts | Chosen early / official | Forced early at budget / official | Common return | Native return |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in comparison:
        lines.append(f"| {r['policy']} | {r['n']} | {r['official']} | {float(r['pass_rate']):.2%} | "
                     f"{float(r['attempts']):.2f} | {float(r['chosen_too_early']):.2%} | "
                     f"{float(r['forced_at_budget']):.2%} | {float(r['common_return']):.3f} | "
                     f"{float(r['native_return']):.3f} |")
    lines += ["", "## Reward sensitivity", "",
              "Each entry is the mean ± sample standard deviation across three independent fits evaluated on identical cases.",
              "", "| Training reward | Official pass | Attempts | Chosen early | Forced early at budget | Common return | Native return |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for row in sensitivity:
        cells = [row["config"]]
        for field in ("pass_rate", "attempts", "chosen_too_early", "forced_at_budget", "common_return", "native_return"):
            avg, sd = float(row[field+"_mean"]), float(row[field+"_sd"])
            if field in ("pass_rate", "chosen_too_early", "forced_at_budget"):
                cells.append(f"{100*avg:.2f}% ± {100*sd:.2f} pp")
            else:
                cells.append(f"{avg:.3f} ± {sd:.3f}")
        lines.append("| " + " | ".join(cells) + " |")
    for name in ("rule", "always_final"):
        r = by_fit[name]
        lines.append(f"| *{name} (reference, one deterministic policy)* | {float(r['pass_rate']):.2%} | {float(r['attempts']):.3f} | "
                     f"{float(r['chosen_too_early']):.2%} | {float(r['forced_at_budget']):.2%} | "
                     f"{float(r['common_return']):.3f} | {float(r['native_return']):.3f} |")
    lines += ["", "## Selection before held-out scoring", "",
              f"The declared rule selected **{selected['selected']}** on disjoint validation cases. "
              f"Seed **{selected['representative_seed']}** was fixed as the representative fit in advance.",
              "", "| Reward | Validation pass, mean across fits |", "|---|---:|"]
    for row in val:
        lines.append(f"| {row['config']} | {float(row['pass_rate_mean']):.2%} |")
    if final:
        lines += ["", "The selection rule is the reference rule, unchanged. "
                  + ("A new setting won validation, so the selection was updated." if selected["reselected"]
                     else "No new setting won validation, so early_strict stays selected.")]
    rule = by_fit["rule"]
    chosen = next(r for r in comparison if r["policy"] == f"{selected['selected']}_{selected['representative_seed']}")
    three = next(r for r in sensitivity if r["config"] == selected["selected"])
    rp, rep, tp = float(rule["pass_rate"]), float(chosen["pass_rate"]), float(three["pass_rate_mean"])
    ra, ea, ta = float(rule["attempts"]), float(chosen["attempts"]), float(three["attempts_mean"])
    per_fit = [(seed, by_fit[f"{selected['selected']}_{seed}"]) for seed in SEEDS]
    lines += ["", "## Reading the selected policy against the confidence rule", "",
              f"- Representative fit {chosen['policy']}: pass {rep:.2%} against {rp:.2%} for the rule "
              f"({100*(rep-rp):+.2f} pp), attempts {ea:.2f} against {ra:.2f} ({ea-ra:+.2f}).",
              f"- Mean of three fits: pass {tp:.2%} ({100*(tp-rp):+.2f} pp against the rule), attempts {ta:.2f} ({ta-ra:+.2f}); "
              f"fit-to-fit SD is {100*float(three['pass_rate_sd']):.2f} pp for pass and {float(three['attempts_sd']):.2f} for attempts.",
              "- Each fit against the rule (pass pp / attempts): " + "; ".join(
                  f"{seed}: {100*(float(r['pass_rate'])-rp):+.2f} / {float(r['attempts'])-ra:+.2f}" for seed, r in per_fit) + ".",
              "- " + ("Mean pass is below the rule's" if tp < rp else "Mean pass is not below the rule's")
              + " and " + ("mean attempts are below the rule's" if ta < ra else "mean attempts are not below the rule's")
              + f"; fits with fewer attempts than the rule: {sum(float(r['attempts']) < ra for _, r in per_fit)} of {len(per_fit)}; "
              f"fits with higher pass than the rule: {sum(float(r['pass_rate']) > rp for _, r in per_fit)} of {len(per_fit)}."]
    if (path / "episodes.csv").exists():
        ep = read_csv_rows(path / "episodes.csv")
        cols = ("official", "passed", "exit", "truncated", "attempts", "chosen", "forced_budget", "forced_other")
        outcome = {}
        for r in ep:
            outcome.setdefault(r["policy"], {})[(r["profile"], r["seed"])] = tuple(r[c] for c in cols)
        lines += ["", "Settings whose 900 test-episode outcomes are identical within one training seed (they make the same decisions on these cases):", ""]
        for seed in SEEDS:
            groups = []
            for label in selected["settings"]:
                data = outcome[f"{label}_{seed}"]
                for group in groups:
                    if outcome[f"{group[0]}_{seed}"] == data:
                        group.append(label)
                        break
                else:
                    groups.append([label])
            lines.append(f"- Seed {seed}: {len(groups)} distinct behaviours from {len(groups[0:0]) + len(selected['settings'])} settings. "
                         + "; ".join("{" + ", ".join(g) + "}" for g in groups))
    if (path / "guarded_variant.csv").exists():
        g = read_csv_rows(path / "guarded_variant.csv")
        lines += ["", "## Guarded variant (post-hoc, not eligible for selection)", "",
                  f"The wrapper vetoes a voluntary TAKE_FINAL when some skill is not ready. It wraps the selected table, which is not modified.", "",
                  "| Split | Fit | Official pass | Attempts | Chosen early | Forced early at budget |", "|---|---|---:|---:|---:|---:|"]
        for split in ("validation", "test"):
            rows = [r for r in g if r["split"] == split]
            for r in rows:
                lines.append(f"| {split} | {r['policy']} | {float(r['pass_rate']):.2%} | {float(r['attempts']):.2f} | "
                             f"{float(r['chosen_too_early']):.2%} | {float(r['forced_at_budget']):.2%} |")
            if len(rows) > 1:
                m = lambda f: [float(r[f]) for r in rows]
                lines.append(f"| {split} | **mean ± SD of {len(rows)} fits** | {100*mean(m('pass_rate')):.2f}% ± {100*stdev(m('pass_rate')):.2f} pp | "
                             f"{mean(m('attempts')):.2f} ± {stdev(m('attempts')):.2f} | {100*mean(m('chosen_too_early')):.2f}% | "
                             f"{100*mean(m('forced_at_budget')):.2f}% |")
        if (path / "episodes_guarded.csv").exists():
            cols = ("official", "passed", "exit", "attempts", "chosen", "forced_budget")
            ruled = {(r["profile"], r["seed"]): tuple(r[c] for c in cols) for r in read_csv_rows(path / "episodes.csv") if r["policy"] == "rule"}
            shares = []
            guard_ep = read_csv_rows(path / "episodes_guarded.csv")
            for seed in SEEDS:
                mine = [r for r in guard_ep if r["policy"].endswith(f"_guarded_{seed}")]
                same = sum(tuple(r[c] for c in cols) == ruled[(r["profile"], r["seed"])] for r in mine)
                shares.append(f"{seed}: {same / len(mine):.1%}")
            lines += ["", "Share of test episodes where the guarded variant's outcome equals the confidence rule's, by fit: " + ", ".join(shares) + "."]
    if (path / "boundary_audit.csv").exists():
        audit_rows = read_csv_rows(path / "boundary_audit.csv")
        lines += ["", "## Boundary audit", "",
                  "Table columns scan the learned Q-tables: a final taken while some skill is below target, and whether a state with higher mastery or evidence "
                  "in one skill continues. 'Supported' means that neighbour has its own table row. 'Unseen neighbour' means it has none and the readiness rule would continue there. "
                  f"Failed-item columns replay each fit greedily on the {AUDIT_N * 3} validation episodes and run the explainer on every distinct voluntary CONTINUE state.", "",
                  "| Fit | Rows | Final below target | …of which sparse | Non-monotone (supported) | Non-monotone (unseen neighbour only) | CONTINUE states | Failed-item flips | …sparse |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for r in audit_rows:
            cells = [r[k] if r[k] != "" else "n/a" for k in ("table_rows", "take_final_unready", "take_final_unready_sparse",
                                                               "nonmonotone_supported", "nonmonotone_unseen_neighbour",
                                                               "visited_continue_states", "failed_item_flip_states", "failed_item_flip_sparse")]
            lines.append(f"| {r['fit']} | " + " | ".join(cells) + " |")
        if (path / "boundary_examples.csv").exists():
            shown = [e for e in read_csv_rows(path / "boundary_examples.csv") if e["fit"].startswith(selected["selected"] + "_")
                     and "_guarded_" not in e["fit"]]
            if shown:
                lines += ["", f"Concrete examples from the selected setting's fits ({len(shown)} of the rows in boundary_examples.csv, which lists every fit):", ""]
                for e in shown[:6]:
                    lines.append(f"- **{e['kind']}** ({e['fit']}): {e['description']}" + (f" Neighbour: {e['neighbour']}" if e["neighbour"] else ""))
    if (path / "reproduction_check.csv").exists():
        rep_rows = read_csv_rows(path / "reproduction_check.csv")
        ok = sum(int(r["policy_bytes_identical"]) and int(r["test_metrics_identical"]) for r in rep_rows)
        lines += ["", "## Reproduction of the reference fits", "",
                  f"{ok} of {len(rep_rows)} reference tables regenerated byte for byte and reproduced their test metrics exactly (reproduction_check.csv)."]
    lines += ["", "Native returns apply each model's own training weights. The common column rescores every policy with balanced weights.",
              "Pass uses all episodes. The two premature columns divide by official finals and exclude exit evaluations. "
              "Episode-level numerators, exit outcomes and other forced masks are in episodes.csv. Confidence intervals for the entire team evaluation belong to Person 5.",
              "", "Shared settings, training and evaluation seed ranges are recorded in selection.json. "
              "See by_fit.csv for each individual model and training.csv for local training curves when present."]
    (path / "results.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["study", "pilot", "audit", "examples", "demo", "report"])
    parser.add_argument("--study", choices=sorted(STUDIES), default="v2",
                        help="v1 = three-setting reference study, v2 = six-setting final-stage study (default)")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--episodes", type=int, default=120, help="Training episodes per seed and configuration")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--models", type=Path, help="Directory of compatible Person 4 tables, matching config_SEED.json")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.out is None:
        args.out = STUDIES[args.study][1]
    if args.command == "study":
        study(args)
    elif args.command == "pilot":
        pilot(args)
    elif args.command == "audit":
        audit(args)
    elif args.command == "report":
        write_study_report(args.out)
    else:
        make_examples(args.out, demo=args.command == "demo")


BASE_SLOTS = 9      # the nine reference case types
FORCED_SLOTS = ("final_locked", "budget_exhausted_official_final", "required_exit_evaluation")


def make_examples(path, demo=False):
    from src.xai.counterfactual import explain_assessor_decision
    selected = json.loads((path / "selection.json").read_text(encoding="utf-8"))
    name = f"{selected['selected']}_{selected['representative_seed']}"
    model_dir = path / "policies"
    policies = {"rule":RuleAssessor(), name:AssessorPolicy.load(model_dir / f"{name}.json")}
    guard = GuardedAssessor(policies[name])
    tutor = QLearningPolicy.load()
    env = LearningEnv(record_trajectory=False)
    examples, trace_rows, checks, used = {}, [], [], set()
    boundary = lambda: [k for k in examples if k.startswith("boundary_warning")]
    complete = lambda: len(examples) >= BASE_SLOTS + 3

    def add(slot, label, profile, seed, s, event, action, answer, policy):
        for cf in answer["counterfactuals"]:
            assert policy(cf["observation"]) == answer["alternative_action"]
        # A small difference in observed mastery should produce a similar local narrative.
        nearby = deepcopy(s)
        m = nearby["skills"]["loops"]["mastery_estimate"]
        nearby["skills"]["loops"]["mastery_estimate"] = m + 1e-9 if m < .999999 else m - 1e-9
        nearby_action = policy(nearby)
        nearby_answer = explain_assessor_decision(nearby, nearby_action, policy)
        same_witness = (answer["counterfactuals"][:1] and answer["counterfactuals"][0]["steps"]) == (
            nearby_answer["counterfactuals"][:1] and nearby_answer["counterfactuals"][0]["steps"])
        checks.append(dict(case=slot, perturbation="loops mastery 1e-9", same_action=nearby_action == action,
                           same_status=nearby_answer["status"] == answer["status"], same_top_witness=same_witness))
        record = dict(case=slot, profile=profile, seed=seed, policy=label, step=event["step"],
                      observation_hash=event["observation_hash"], observation=s, decision=action, xai=answer)
        if answer["boundary_warning"]:
            flagged = answer["counterfactuals"][answer["boundary_warning"]["witness_index"]]["observation"]
            record["guarded_variant"] = dict(decision_on_original=guard(s), decision_on_flagged_witness=guard(flagged))
        examples[slot] = record
        used.add((label, event["observation_hash"]))

    for seed in range(FINAL_START, FINAL_START + FINAL_N):
        for idx, profile in enumerate(PROFILE_NAMES):
            trail = []
            def collect(label, state, event):
                if seed == FINAL_START and profile == PROFILE_NAMES[0] and label == name:
                    trace_rows.append(event)
                trail.append((label, state, event))
            run_case(env, tutor, policies, profile, seed, trace=collect)
            # Prefer the last actual voluntary decisions, closest to a stopping boundary.
            for label, s, event in reversed(trail):
                action = event["action"]
                slot = None
                if event["forced"]:
                    if event["reason"] not in FORCED_SLOTS:
                        continue
                    slot = event["reason"]
                else:
                    want_learned = (idx + int(action == TAKE_FINAL)) % 2 == 0
                    if label == (name if want_learned else "rule"):
                        slot = f"{profile}_{action}"
                open_base = slot is not None and slot not in examples
                first_profile = examples[boundary()[0]]["profile"] if boundary() else None
                wants_boundary = (not event["forced"] and label == name and action == CONTINUE
                                  and len(boundary()) < 2 and profile != first_profile
                                  and (label, event["observation_hash"]) not in used)
                wants_none = not event["forced"] and "no_witness" not in examples
                if not (open_base or wants_boundary or wants_none):
                    continue
                policy = policies[label]
                answer = explain_assessor_decision(s, action, policy)
                if open_base and (event["forced"] or answer["counterfactuals"]):
                    add(slot, label, profile, seed, s, event, action, answer, policy)
                if wants_boundary and answer["boundary_warning"] and (label, event["observation_hash"]) not in used:
                    add(f"boundary_warning_{len(boundary()) + 1}", label, profile, seed, s, event, action, answer, policy)
                if wants_none and answer["status"] == "no_witness" and (label, event["observation_hash"]) not in used:
                    add("no_witness", label, profile, seed, s, event, action, answer, policy)
        if complete():
            break
    missing = [k for k in ("final_locked", "budget_exhausted_official_final", "required_exit_evaluation",
                           *(f"{p}_{a}" for p in PROFILE_NAMES for a in (CONTINUE, TAKE_FINAL))) if k not in examples]
    if missing or not boundary():
        raise RuntimeError(f"Missing demonstration cases: {missing or 'boundary_warning'}")
    if "no_witness" not in examples:
        print("No no_witness case occurred in the scanned seeds.")
    order = [k for k in examples if not k.startswith("boundary_warning") and k != "no_witness"] + sorted(boundary()) + (
        ["no_witness"] if "no_witness" in examples else [])
    records = [examples[k] for k in order]
    checks.sort(key=lambda c: order.index(c["case"]))
    # Independent re-check: re-run the labelled policy on the original and on every witness observation.
    verification = []
    for r in records:
        policy = policies[r["policy"]]
        answer = r["xai"]
        flips = [policy(cf["observation"]) == answer["alternative_action"] != r["decision"] for cf in answer["counterfactuals"]]
        verification.append(dict(case=r["case"], policy=r["policy"], original_reproduced=int(policy(r["observation"]) == r["decision"]),
                                 witnesses=len(flips), witnesses_flipped=sum(flips)))
    docs = ROOT / "docs/phase2"
    write_json(path / "examples.json", records)
    write_json(docs / "counterfactual_examples.json", records)
    write_csv(path / "xai_stability.csv", checks)
    write_csv(path / "witness_verification.csv", verification)
    with (path / "interaction_example.jsonl").open("w", encoding="utf-8") as f:
        for row in trace_rows:
            f.write(json.dumps(row) + "\n")
    lines = ["# Assessor counterfactuals", "",
             "These are recorded greedy decisions from the v1.3 simulator. Profile labels describe the case after the decision. "
             "The policy and explainer only receive the public observation. Each proposed flip was evaluated with the same policy. "
             "All scores in the explanations are hypothetical.", ""]
    for record in records:
        s = record["observation"]
        answer = record["xai"]
        skill_line = ", ".join(f"{k.replace('_', ' ')} {v['mastery_estimate']:.3f} (n={v['evidence_count']})"
                             for k, v in s["skills"].items())
        lines.extend([f"## {record['case'].replace('_', ' ')}", "",
            f"{record['profile'].title()}, seed {record['seed']}, step {record['step']}, policy {record['policy']}.",
            f"Observed mastery and evidence: {skill_line}. Remaining attempts: {s['attempts_remaining']}.",
            f"\n**Decision alone** — {record['decision']}.",
            f"\n**Educator view** — {answer['sentence']}",
            f"\n**Details** — {answer['why_not']}", ""])
        if answer["boundary_warning"]:
            w = answer["boundary_warning"]
            guarded = record["guarded_variant"]
            lines.extend([f"**Boundary warning** — {w['failed_items']} failed item(s) in the flagged witness; below target: "
                          f"{', '.join(w['skills_below_threshold']) or 'none'}; short of evidence: {', '.join(w['skills_short_of_evidence']) or 'none'}; "
                          f"actions never tried in that table row: {', '.join(w['untried_actions'] or []) or 'none'}. "
                          f"The guarded variant would {guarded['decision_on_original'].lower().replace('_', ' ')} here and "
                          f"{guarded['decision_on_flagged_witness'].lower().replace('_', ' ')} at the flagged witness.", ""])
        for j, cf in enumerate(answer["counterfactuals"], 1):
            changes = ", ".join(f"{x['feature']} {x['from']:.3g} → {x['to']:.3g}" for x in cf["changes"])
            steps = ", ".join(f"{x['activity']} {x['scores']}" for x in cf["steps"])
            lines.extend([f"- Alternative {j} (distance {cf['distance']:.5f}). {steps}. Projected changes: {changes}."])
        lines.append("")
    stable = sum(x["same_action"] and x["same_status"] and x["same_top_witness"] for x in checks)
    flipped = sum(v["witnesses_flipped"] for v in verification)
    total = sum(v["witnesses"] for v in verification)
    lines += ["## Checks run when this file was generated", "",
              f"- Stability: perturbing loops mastery by 1e-9 kept the decision, status and top witness in {stable} of {len(checks)} examples (xai_stability.csv).",
              f"- Independent re-run: the labelled policy reproduced the original decision in {sum(v['original_reproduced'] for v in verification)} of {len(verification)} examples, "
              f"and {flipped} of {total} witness observations flipped it (witness_verification.csv).",
              "", "## Reading the explanation", "",
              "An action label alone does not show whether the agent had any choice. The educator view distinguishes a budget or eligibility rule from a voluntary policy decision and names the smallest hypothetical practice outcome that would reverse the latter. "
              "Hypothetical item outcomes illustrate sensitivity. They do not predict a student's next score. A boundary warning means a failed item would move a learner who is not yet ready toward the final; "
              "that behaviour is a property of the learned table and is flagged, not corrected. The JSON includes the full replayable observations.",
              "", "Off-the-shelf integration and the ten-line app example are in ASSESSOR_SPEC.md."]
    (docs / "counterfactual_examples.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if demo:
        for r in records:
            print(f"{r['profile']:12} {r['decision']:10} {r['xai']['sentence']}")
    print(f"{len(records)} recorded examples; {stable}/{len(checks)} stable first witnesses; {flipped}/{total} witnesses re-verified.")


if __name__ == "__main__":
    main()
