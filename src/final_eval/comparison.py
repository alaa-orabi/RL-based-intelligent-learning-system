"""Matched simulation analysis and activity-index learning curves."""

from collections import defaultdict
import json
from math import comb
from statistics import mean
import numpy as np


def paired_difference(rows, trained, baseline, profile="all", draws=4000):
    data = {
        name: {
            (r["profile"], r["seed"]): int(r["course_completed"])
            for r in rows
            if r["policy"] == name and (profile == "all" or r["profile"] == profile)
        }
        for name in (trained, baseline)
    }
    x, y = data[trained], data[baseline]
    if not x or x.keys() != y.keys():
        raise ValueError("Matched learners are required.")
    grouped = defaultdict(list)
    won = lost = 0
    for key in sorted(x):
        diff = x[key] - y[key]
        won += diff == 1
        lost += diff == -1
        grouped[key[1]].append(diff)
    # Resample seeds as clusters to retain the profile pairing in the pooled CI.
    cluster = np.array([mean(v) for v in grouped.values()])
    rng = np.random.default_rng(465)
    boot = rng.choice(cluster, (draws, len(cluster))).mean(axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    discord = won + lost
    p = (
        min(
            1, 2 * sum(comb(discord, j) for j in range(min(won, lost) + 1)) / 2**discord
        )
        if discord
        else 1.0
    )
    return dict(
        policy=trained,
        baseline=baseline,
        profile=profile,
        n=len(x),
        risk_difference=(won - lost) / len(x),
        ci_low=float(lo),
        ci_high=float(hi),
        wins=won,
        losses=lost,
        mcnemar_exact_p=p,
    )


def curves(rows):
    scores = defaultdict(list)
    for r in rows:
        for index, score in json.loads(r["exercise_curve"]):
            if score is not None:
                for p in (r["profile"], "all"):
                    scores[r["policy"], p, index].append(score)
    return [
        dict(policy=n, profile=p, activity_index=i, mean_score=mean(v), n=len(v))
        for (n, p, i), v in sorted(scores.items())
    ]
