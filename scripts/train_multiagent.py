from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.agents.assessor import AssessorRewardConfig, RuleAssessor
from src.agents.tutor import RuleTutor, TutorRewardConfig
from src.multiagent.joint_training import (
    ALL_ALGORITHMS,
    CURVE_FIELDS,
    EPISODE_FIELDS,
    LONG_CURVE_FIELDS,
    TABULAR_ALGORITHMS,
    _eval_worker,
    _train_worker,
    analyse_convergence,
    compute_paired_comparisons,
    generate_interaction_logs,
    load_config,
    load_saved_pair,
    plot_algorithm_comparison,
    plot_learning_curves,
    plot_tuning_results,
    run_parallel_jobs,
    selection_key,
    summarise_episodes,
    to_long_curves,
    write_csv,
    write_json,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Shared multi-agent training script for Person 4")
    parser.add_argument("--config", type=str, default="configs/joint_training_config.json")
    parser.add_argument(
        "--mode",
        type=str,
        default="all",
        choices=("all", "train", "tune", "evaluate", "log", "plot"),
    )
    parser.add_argument("--algorithms", nargs="+", choices=ALL_ALGORITHMS, default=list(ALL_ALGORITHMS))
    parser.add_argument("--episodes", type=int, default=None)
    parser.add_argument("--dqn-episodes", type=int, default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--val-episodes", type=int, default=None)
    parser.add_argument("--test-episodes", type=int, default=None)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    return parser.parse_args()


def _rel(path: str | Path) -> str:
    p = Path(path).resolve()
    try:
        return p.relative_to(ROOT).as_posix()
    except ValueError:
        return p.as_posix()


def main() -> int:
    args = parse_args()
    cfg = load_config(ROOT / args.config if not Path(args.config).is_absolute() else args.config)
    out_dir = Path(args.output_dir or cfg.get("output_dir", "outputs/phase2/person4"))
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    policy_dir = out_dir / "policies"
    tuning_policy_dir = out_dir / "tuning_policies"

    algorithms = list(args.algorithms)
    episodes = int(args.episodes if args.episodes is not None else cfg["episodes"])
    dqn_episodes = int(args.dqn_episodes if args.dqn_episodes is not None else cfg.get("dqn_episodes", episodes))
    seeds = [int(s) for s in (args.seeds if args.seeds is not None else cfg["train_seeds"])]
    rep_seed = int(cfg.get("representative_seed", seeds[0]))
    if rep_seed not in seeds:
        rep_seed = seeds[0]
    profiles = list(cfg["profiles"])
    workers = int(args.workers if args.workers is not None else cfg.get("workers", 4))
    carry_streak = bool(cfg.get("carry_streak", True))
    representation = str(cfg.get("tutor_representation", "baseline"))

    val_start = int(cfg.get("validation_start", 2_000_000))
    val_n = int(args.val_episodes if args.val_episodes is not None else cfg.get("validation_episodes_per_profile", 30))
    val_seeds = list(range(val_start, val_start + val_n))

    test_start = int(cfg.get("test_start", 1_000_000))
    test_n = int(args.test_episodes if args.test_episodes is not None else cfg.get("test_episodes_per_profile", 300))
    test_seeds = list(range(test_start, test_start + test_n))

    acfg_dict = dict(cfg["assessor_reward_config"])
    tcfg_dict = dict(cfg["tutor_reward_config"])
    acfg = AssessorRewardConfig(**acfg_dict)
    tcfg = TutorRewardConfig(**tcfg_dict)

    write_json(
        out_dir / "training_config.json",
        {
            **cfg,
            "resolved": {
                "algorithms": algorithms,
                "episodes": episodes,
                "dqn_episodes": dqn_episodes,
                "train_seeds": seeds,
                "representative_seed": rep_seed,
                "validation_episodes_per_profile": val_n,
                "test_episodes_per_profile": test_n,
                "workers": workers,
                "carry_streak": carry_streak,
                "tutor_representation": representation,
            },
        },
    )

    all_curves: list[dict] = []
    train_runs: list[dict] = []

    if args.mode in ("all", "train"):
        jobs = []
        for alg in algorithms:
            hp = dict(cfg["tabular_defaults"] if alg in TABULAR_ALGORITHMS else cfg["dqn_defaults"])
            ep_count = episodes if alg in TABULAR_ALGORITHMS else dqn_episodes
            for seed in seeds:
                jobs.append(
                    {
                        "algorithm": alg,
                        "config_name": "default",
                        "seed": seed,
                        "episodes": ep_count,
                        "hyperparameters": hp,
                        "assessor_reward_config": acfg_dict,
                        "tutor_reward_config": tcfg_dict,
                        "representation": representation,
                        "carry_streak": carry_streak,
                        "profiles": profiles,
                        "policy_dir": str(policy_dir),
                        "val_seeds": val_seeds,
                    }
                )
        results = run_parallel_jobs(_train_worker, jobs, workers)
        for res in results:
            all_curves.extend(res["curves"])
            train_runs.append(
                {
                    "algorithm": res["algorithm"],
                    "config_name": res["config_name"],
                    "seed": res["seed"],
                    "assessor_path": _rel(res["assessor_path"]),
                    "tutor_path": _rel(res["tutor_path"]),
                    "stats": res["stats"],
                    "val_summary": res.get("val_summary"),
                }
            )
        write_csv(out_dir / "learning_curves.csv", all_curves, CURVE_FIELDS)
        write_csv(out_dir / "learning_curves_long.csv", to_long_curves(all_curves), LONG_CURVE_FIELDS)
        write_csv(out_dir / "convergence_summary.csv", analyse_convergence(all_curves))
        write_json(out_dir / "training_runs.json", train_runs)
        plot_learning_curves(all_curves, out_dir / "learning_curves.png")

    tuning_rows: list[dict] = []
    best_per_alg: dict[str, dict] = {}
    tuned_selected: dict | None = None

    if args.mode in ("all", "tune"):
        tuning_grid = cfg.get("tuning_grid", {})
        tune_jobs = []
        for alg in algorithms:
            candidates = tuning_grid.get(alg, [])
            ep_count = episodes if alg in TABULAR_ALGORITHMS else dqn_episodes
            base_hp = dict(cfg["tabular_defaults"] if alg in TABULAR_ALGORITHMS else cfg["dqn_defaults"])
            for cand in candidates:
                cand_hp = {**base_hp, **{k: v for k, v in cand.items() if k != "name"}}
                tune_jobs.append(
                    {
                        "algorithm": alg,
                        "config_name": cand["name"],
                        "seed": rep_seed,
                        "episodes": ep_count,
                        "hyperparameters": cand_hp,
                        "assessor_reward_config": acfg_dict,
                        "tutor_reward_config": tcfg_dict,
                        "representation": representation,
                        "carry_streak": carry_streak,
                        "profiles": profiles,
                        "policy_dir": str(tuning_policy_dir),
                        "val_seeds": val_seeds,
                        "_cand_hp": cand_hp,
                    }
                )
        if tune_jobs:
            tune_results = run_parallel_jobs(_train_worker, tune_jobs, workers)
            for job, res in zip(tune_jobs, tune_results):
                vs = res["val_summary"]
                row = {
                    "algorithm": res["algorithm"],
                    "config_name": res["config_name"],
                    "seed": res["seed"],
                    "learning_rate": job["_cand_hp"]["learning_rate"],
                    "discount_factor": job["_cand_hp"]["discount_factor"],
                    "epsilon_start": job["_cand_hp"]["epsilon_start"],
                    "epsilon_end": job["_cand_hp"]["epsilon_end"],
                    "epsilon_decay": job["_cand_hp"]["epsilon_decay"],
                    "assessor_path": _rel(res["assessor_path"]),
                    "tutor_path": _rel(res["tutor_path"]),
                    "train_pass_rate": round(res["stats"]["train_pass_rate"], 6),
                    "mean_assessor_return": round(res["stats"]["mean_assessor_return"], 6),
                    "mean_tutor_return": round(res["stats"]["mean_tutor_return"], 6),
                    **vs,
                }
                tuning_rows.append(row)
            write_csv(out_dir / "tuning_results.csv", tuning_rows)
            plot_tuning_results(tuning_rows, out_dir / "tuning_comparison.png")
            for alg in algorithms:
                alg_rows = [r for r in tuning_rows if r["algorithm"] == alg]
                if alg_rows:
                    best_per_alg[alg] = max(alg_rows, key=selection_key)
            tuned_selected = max(tuning_rows, key=selection_key)
            best_payload = {
                "selection_criterion": cfg.get("selection_criterion", ""),
                "validation_split": {"start": val_start, "episodes_per_profile": val_n},
                "overall_best": tuned_selected,
                "best_by_algorithm": best_per_alg,
            }
            write_json(out_dir / "best_config.json", best_payload)

            if args.mode in ("all", "tune"):
                tuned_runs = []
                for alg, row in best_per_alg.items():
                    cand_def = next(
                        (c for c in tuning_grid.get(alg, []) if c["name"] == row["config_name"]),
                        None,
                    )
                    if cand_def is None:
                        continue
                    base_hp = dict(cfg["tabular_defaults"] if alg in TABULAR_ALGORITHMS else cfg["dqn_defaults"])
                    cand_hp = {**base_hp, **{k: v for k, v in cand_def.items() if k != "name"}}
                    tuned_label = f"tuned_{row['config_name']}"
                    a_src = ROOT / row["assessor_path"]
                    t_src = ROOT / row["tutor_path"]
                    a_dst = policy_dir / f"assessor_{alg}_{tuned_label}_{rep_seed}.json"
                    t_dst = policy_dir / f"tutor_{alg}_{tuned_label}_{rep_seed}.json"
                    a_dst.write_text(a_src.read_text(encoding="utf-8"), encoding="utf-8")
                    t_dst.write_text(t_src.read_text(encoding="utf-8"), encoding="utf-8")
                    tuned_runs.append(
                        {
                            "algorithm": alg,
                            "config_name": tuned_label,
                            "seed": rep_seed,
                            "assessor_path": _rel(a_dst),
                            "tutor_path": _rel(t_dst),
                            "hyperparameters": cand_hp,
                        }
                    )
                write_json(out_dir / "tuned_policies.json", tuned_runs)

    if args.mode in ("all", "evaluate"):
        eval_jobs = [
            {
                "name": "rule_baseline",
                "kind": "rule",
                "profiles": profiles,
                "seeds": test_seeds,
                "assessor_reward_config": acfg_dict,
                "tutor_reward_config": tcfg_dict,
                "carry_streak": carry_streak,
            }
        ]
        policy_names = ["rule_baseline"]

        if not train_runs and (out_dir / "training_runs.json").exists():
            train_runs = json.loads((out_dir / "training_runs.json").read_text(encoding="utf-8"))

        for alg in algorithms:
            run = next(
                (r for r in train_runs if r["algorithm"] == alg and int(r["seed"]) == rep_seed),
                None,
            )
            if run is not None:
                name = f"{alg}_default"
                eval_jobs.append(
                    {
                        "name": name,
                        "kind": alg,
                        "assessor_path": str(ROOT / run["assessor_path"]),
                        "tutor_path": str(ROOT / run["tutor_path"]),
                        "profiles": profiles,
                        "seeds": test_seeds,
                        "assessor_reward_config": acfg_dict,
                        "tutor_reward_config": tcfg_dict,
                        "carry_streak": carry_streak,
                    }
                )
                policy_names.append(name)

        if not best_per_alg and (out_dir / "best_config.json").exists():
            best_data = json.loads((out_dir / "best_config.json").read_text(encoding="utf-8"))
            best_per_alg = best_data.get("best_by_algorithm", {})
            tuned_selected = best_data.get("overall_best")

        for alg, best_row in best_per_alg.items():
            if best_row["config_name"].endswith("_default"):
                continue
            name = f"{alg}_tuned"
            eval_jobs.append(
                {
                    "name": name,
                    "kind": alg,
                    "assessor_path": str(ROOT / best_row["assessor_path"]),
                    "tutor_path": str(ROOT / best_row["tutor_path"]),
                    "profiles": profiles,
                    "seeds": test_seeds,
                    "assessor_reward_config": acfg_dict,
                    "tutor_reward_config": tcfg_dict,
                    "carry_streak": carry_streak,
                }
            )
            policy_names.append(name)

        eval_batches = run_parallel_jobs(_eval_worker, eval_jobs, workers)
        test_rows = [r for batch in eval_batches for r in batch]
        write_csv(out_dir / "test_episodes.csv", test_rows, EPISODE_FIELDS)
        summary_rows = summarise_episodes(test_rows, policy_names, profiles)
        write_csv(out_dir / "test_summary.csv", summary_rows)

        pairs = []
        for name in policy_names:
            if name != "rule_baseline":
                pairs.append((name, "rule_baseline"))
        if "q_learning_default" in policy_names and "sarsa_default" in policy_names:
            pairs.append(("q_learning_default", "sarsa_default"))
        if "q_learning_default" in policy_names and "dqn_default" in policy_names:
            pairs.append(("dqn_default", "q_learning_default"))
        if "sarsa_default" in policy_names and "dqn_default" in policy_names:
            pairs.append(("dqn_default", "sarsa_default"))

        paired_rows = compute_paired_comparisons(
            test_rows,
            pairs,
            profiles,
            resamples=int(cfg.get("bootstrap_resamples", 2000)),
            seed=int(cfg.get("bootstrap_seed", 42)),
        )
        write_csv(out_dir / "paired_comparisons.csv", paired_rows)
        plot_algorithm_comparison(summary_rows, out_dir / "algorithm_comparison.png")

    if args.mode in ("all", "log"):
        if not train_runs and (out_dir / "training_runs.json").exists():
            train_runs = json.loads((out_dir / "training_runs.json").read_text(encoding="utf-8"))
        named_pairs = [("rule_baseline", RuleAssessor(), RuleTutor())]
        for alg in algorithms:
            run = next(
                (r for r in train_runs if r["algorithm"] == alg and int(r["seed"]) == rep_seed),
                None,
            )
            if run is not None:
                a_pol, t_pol = load_saved_pair(alg, ROOT / run["assessor_path"], ROOT / run["tutor_path"])
                named_pairs.append((f"{alg}_default", a_pol, t_pol))
        generate_interaction_logs(
            named_pairs,
            profiles=profiles,
            start_seed=int(cfg.get("test_start", 1_000_000)),
            episodes_per_profile=int(cfg.get("interaction_log_episodes_per_profile", 2)),
            output_dir=out_dir,
            assessor_config=acfg,
            tutor_config=tcfg,
            carry_streak=carry_streak,
        )

    if args.mode == "plot":
        if (out_dir / "learning_curves.csv").exists():
            with (out_dir / "learning_curves.csv").open("r", encoding="utf-8") as fh:
                loaded_curves = [
                    {
                        **r,
                        "seed": int(r["seed"]),
                        "episode": int(r["episode"]),
                        "assessor_return": float(r["assessor_return"]),
                        "tutor_return": float(r["tutor_return"]),
                    }
                    for r in csv.DictReader(fh)
                ]
            plot_learning_curves(loaded_curves, out_dir / "learning_curves.png")
        if (out_dir / "test_summary.csv").exists():
            with (out_dir / "test_summary.csv").open("r", encoding="utf-8") as fh:
                loaded_sum = [
                    {
                        **r,
                        "pass_rate": float(r["pass_rate"]) if r["pass_rate"] else None,
                        "pass_ci_low": float(r["pass_ci_low"]) if r["pass_ci_low"] else None,
                        "pass_ci_high": float(r["pass_ci_high"]) if r["pass_ci_high"] else None,
                        "mean_attempts": float(r["mean_attempts"]) if r["mean_attempts"] else None,
                        "repetition_rate": float(r["repetition_rate"]) if r["repetition_rate"] else None,
                    }
                    for r in csv.DictReader(fh)
                ]
            plot_algorithm_comparison(loaded_sum, out_dir / "algorithm_comparison.png")
        if (out_dir / "tuning_results.csv").exists():
            with (out_dir / "tuning_results.csv").open("r", encoding="utf-8") as fh:
                loaded_tune = [
                    {
                        **r,
                        "pass_rate": float(r["pass_rate"]) if r["pass_rate"] else None,
                    }
                    for r in csv.DictReader(fh)
                ]
            plot_tuning_results(loaded_tune, out_dir / "tuning_comparison.png")

    manifest = {
        "schema": "person4-delivery-manifest/1",
        "training_script": "scripts/train_multiagent.py",
        "configuration": _rel(out_dir / "training_config.json"),
        "shared_config_source": _rel(ROOT / args.config if not Path(args.config).is_absolute() else args.config),
        "best_config": _rel(out_dir / "best_config.json"),
        "policies_dir": _rel(policy_dir),
        "learning_curves_csv": _rel(out_dir / "learning_curves.csv"),
        "learning_curves_long_csv": _rel(out_dir / "learning_curves_long.csv"),
        "learning_curves_png": _rel(out_dir / "learning_curves.png"),
        "convergence_summary_csv": _rel(out_dir / "convergence_summary.csv"),
        "interaction_log_jsonl": _rel(out_dir / "interaction_log.jsonl"),
        "interaction_log_summary_json": _rel(out_dir / "interaction_log_summary.json"),
        "tuning_results_csv": _rel(out_dir / "tuning_results.csv"),
        "tuning_comparison_png": _rel(out_dir / "tuning_comparison.png"),
        "test_episodes_csv": _rel(out_dir / "test_episodes.csv"),
        "test_summary_csv": _rel(out_dir / "test_summary.csv"),
        "paired_comparisons_csv": _rel(out_dir / "paired_comparisons.csv"),
        "algorithm_comparison_png": _rel(out_dir / "algorithm_comparison.png"),
        "delivered_to": {
            "person_1": ["policies", "learning_curves", "training_config"],
            "person_2": ["policies", "learning_curves", "interaction_log"],
            "person_5": ["policies", "learning_curves", "test_episodes", "test_summary", "paired_comparisons"],
            "person_6": ["policies", "learning_curves", "interaction_log", "algorithm_comparison_png"],
            "whole_team": ["scripts/train_multiagent.py", "configs/joint_training_config.json", "training_config.json"],
        },
        "note": "All results come from a simulator, not real students.",
    }
    write_json(out_dir / "delivery_manifest.json", manifest)
    print(f"Completed mode={args.mode} algorithms={algorithms} output={_rel(out_dir)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
