"""Generate tables and raster charts from measured episodes and sensitivity runs."""

import csv
import json
from statistics import mean
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.final_eval.comparison import paired_difference, curves
from src.final_eval.results_table import POLICY_ORDER, PROFILE_ORDER


def to_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def build(rows, table, out, root):
    pairs = [
        paired_difference(rows, rl, base, p)
        for rl in POLICY_ORDER[:2]
        for base in POLICY_ORDER[2:]
        for p in PROFILE_ORDER
    ]
    curve = curves(rows)
    to_csv(out / "paired_comparisons.csv", pairs)
    to_csv(out / "learning_curves.csv", curve)
    figures = []
    labels = dict(
        main_rl="Main RL",
        alternative_rl="Efficiency RL",
        rule_based="Rule based",
        fixed_sequence="Fixed sequence",
    )
    colors = ["#1656a1", "#07957d", "#d88918", "#8259a6"]
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for name, color in zip(POLICY_ORDER, colors):
        c = [r for r in curve if r["policy"] == name and r["profile"] == "all"]
        ax.plot(
            [r["activity_index"] for r in c],
            [r["mean_score"] for r in c],
            label=labels[name],
            color=color,
            linewidth=1.5,
        )
    ax.set(
        xlabel="Activity index within episode",
        ylabel="Mean exercise score",
        title="Exercise performance among learners still practising",
        ylim=(0, 1.04),
    )
    ax.legend(ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "learning_curves.png", dpi=160)
    plt.close(fig)
    overall = [
        next(r for r in table if r["policy"] == n and r["profile"] == "all")
        for n in POLICY_ORDER
    ]
    fig, axs = plt.subplots(1, 2, figsize=(9, 4.1))
    for ax, key, title in zip(
        axs,
        ["goal_completion_rate", "repeats_per_learner"],
        ["Official completion rate", "Repeated exercises per learner"],
    ):
        ax.barh(
            [labels[r["policy"]] for r in overall],
            [r[key] for r in overall],
            color=colors,
        )
        ax.set_title(title, fontsize=10)
        ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(out / "policy_comparison.png", dpi=160)
    plt.close(fig)
    exp = root / "outputs/experiments"
    extra = {
        f: read_csv(exp / (f + ".csv"))
        for f in ("reward_pareto", "training_spread", "sensitivity")
        if (exp / (f + ".csv")).exists()
    }
    if "reward_pareto" in extra:
        fig, ax = plt.subplots(figsize=(7.4, 4.3), layout="constrained")
        for r in extra["reward_pareto"]:
            ax.scatter(
                float(r["attempts"]),
                float(r["completion"]),
                s=45 + 32 * float(r["repeats"]),
            )
            ax.annotate(
                r["setting"],
                (float(r["attempts"]), float(r["completion"])),
                xytext=(3, 4),
                textcoords="offset points",
                fontsize=8,
            )
        ax.margins(0.23)
        ax.set(
            xlabel="Mean attempts",
            ylabel="Goal completion",
            title="Validation reward settings · marker area increases with repeat count",
        )
        fig.savefig(out / "reward_pareto.png", dpi=160)
        plt.close(fig)
    before = read_csv(root / "outputs/evaluation_v1/replay_main.csv")
    after = overall[0]
    compare = [
        dict(
            release="Phase 1 main",
            learners=len(before),
            completion=mean(int(r["completion"]) for r in before),
            attempts=mean(int(r["attempts"]) for r in before),
            repeats=mean(int(r["repeats"]) for r in before),
            repeat_share=sum(int(r["repeats"]) for r in before)
            / sum(int(r["exercise_actions"]) for r in before),
            after_mastery=mean(int(r["repeats_after_mastery"]) for r in before),
            premature_rate=sum(int(r["premature"]) for r in before)
            / sum(int(r["official"]) for r in before),
        ),
        dict(
            release="v1.3 main",
            learners=after["learners"],
            completion=after["goal_completion_rate"],
            attempts=after["mean_attempts_all"],
            repeats=after["repeats_per_learner"],
            repeat_share=after["repeat_share"],
            after_mastery=after["repeats_after_mastery"],
            premature_rate=after["premature_final_rate"],
        ),
    ]
    compare[0].update(
        max_same_exercise=mean(int(r["max_same_exercise"]) for r in before),
        difficulty_match=sum(int(r["difficulty_matches"]) for r in before)
        / sum(int(r["exercise_actions"]) for r in before),
        hidden_gain=mean(float(r["hidden_gain"]) for r in before),
        prepost_gain=mean(float(r["prepost_gain"]) for r in before),
    )
    compare[1].update(
        max_same_exercise=after["max_exposures_per_learner"],
        difficulty_match=after["difficulty_match_rate"],
        hidden_gain=after["hidden_gain"],
        prepost_gain=mean(
            after["gain_" + s] for s in ("variables_types", "conditionals", "loops")
        ),
    )
    to_csv(out / "before_after.csv", compare)
    for name, values in extra.items():
        to_csv(out / (name + ".csv"), values)
    (out / "analysis.json").write_text(
        json.dumps(
            dict(paired=pairs, curves=curve, before_after=compare, **extra), indent=2
        )
    )
    with (out / "results_table.md").open("a", encoding="utf-8") as f:
        f.write(
            "\n\n## Activity use and evidence by profile\n\n| Policy | Profile | Attempts (all) | Repeats/learner | Repeat share | Repeats after mastery/learner | Premature official finals | Hidden gain | Difficulty match |\n|---|---|---:|---:|---:|---:|---:|---:|---:|\n"
        )
        for r in table:
            f.write(
                "| {} | {} | {:.2f} | {:.2f} | {:.1%} | {:.2f} | {:.1%} | {:.3f} | {:.1%} |\n".format(
                    *[
                        r[k]
                        for k in (
                            "policy",
                            "profile",
                            "mean_attempts_all",
                            "repeats_per_learner",
                            "repeat_share",
                            "repeats_after_mastery",
                            "premature_final_rate",
                            "hidden_gain",
                            "difficulty_match_rate",
                        )
                    ]
                )
            )
        f.write(
            "\n## Skill estimates and different-form gain\n\n| Policy | Profile | Skill | Diagnostic | Final | Final − diagnostic | Posterior mastery | Hidden gain |\n|---|---|---|---:|---:|---:|---:|---:|\n"
        )
        from src.common.constants import SKILL_IDS

        for r in table:
            for s in SKILL_IDS:
                f.write(
                    f"| {r['policy']} | {r['profile']} | {s} | "
                    + " | ".join(
                        f"{r[k + '_' + s]:.3f}"
                        for k in ("pre", "post", "gain", "mastery", "hidden_gain")
                    )
                    + " |\n"
                )
        f.write(
            "\n[Paired risk differences, 95% bootstrap intervals and McNemar tests](paired_comparisons.csv) · [Exercise scores and denominators by activity index](learning_curves.csv) · [Sensitivity and ablation](sensitivity.csv).\n"
        )
