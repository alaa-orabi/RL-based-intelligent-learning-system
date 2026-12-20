"""Statistics for evaluating joint policies on MultiAgentEnv (Person 3). Used by scripts/evaluate_multiagent.py.

Everything here is a pure function of the numbers it is given: no episode is simulated in this module.
Wilson intervals match `wilson_interval` in scripts/evaluate_policies.py. Premature-final flags follow
scripts/assessor_harness.py (run_case): a final is premature when it is official and the Assessor state before it
was not `confident`; `chosen_too_early` = premature and voluntary, `forced_at_budget` = premature with no attempts left.
"""
from __future__ import annotations

import math
from statistics import mean, stdev

import numpy as np

from src.rl.adaptive import confident


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple:
    """95% Wilson interval for a proportion (same formula as scripts/evaluate_policies.py)."""
    if n == 0:
        return 0.0, 0.0
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def premature_flags(final_state: dict | None, forced: bool, official: bool) -> dict:
    """Premature-final flags from the Assessor state shown just before TAKE_FINAL (None if no TAKE_FINAL)."""
    premature = bool(official and final_state is not None and not confident(final_state))
    left = final_state["attempts_remaining"] if final_state is not None else None
    return dict(chosen_too_early=int(premature and not forced),
                forced_at_budget=int(premature and left == 0),
                forced_other=int(premature and forced and left is not None and left > 0))


def summarise(rows: list) -> dict:
    """Method A row for one policy and one group of episodes (rows come from `episodes.csv`)."""
    n = len(rows)
    total = lambda key: sum(float(r[key]) for r in rows)          # noqa: E731
    passed, official = int(total("passed")), int(total("official"))
    low, high = wilson_interval(passed, n)
    tutor_decisions = total("tutor_decisions")
    return dict(
        episodes=n, passed=passed, pass_rate=passed / n if n else None, pass_ci_low=low, pass_ci_high=high,
        mean_attempts=total("attempts") / n if n else None, official_finals=official,
        chosen_too_early=int(total("chosen_too_early")),
        chosen_too_early_rate=total("chosen_too_early") / official if official else None,
        forced_at_budget=int(total("forced_at_budget")),
        forced_at_budget_rate=total("forced_at_budget") / official if official else None,
        exit_evaluations=int(total("exit")), exit_rate=total("exit") / n if n else None,
        repetition_rate=total("repeats") / tutor_decisions if tutor_decisions else None,
        mean_assessor_return=total("assessor_return") / n if n else None,
        mean_tutor_return=total("tutor_return") / n if n else None,
        mean_seconds_per_episode=total("seconds") / n if n else None)


# ---------------------------------------------------------------- paired comparison
def mcnemar_exact(only_a: int, only_b: int) -> float:
    """Two-sided exact McNemar p-value from the discordant counts (A passed only, B passed only)."""
    n = only_a + only_b
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(only_a, only_b) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def paired_bootstrap(diffs, resamples: int, seed: int) -> tuple:
    """Observed mean of per-case differences and its percentile 95% bootstrap interval."""
    values = np.asarray(diffs, dtype=float)
    if values.size == 0:
        return None, None, None
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, values.size, size=(resamples, values.size))].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(values.mean()), float(low), float(high)


def paired_comparison(passed_a: dict, passed_b: dict, resamples: int, seed: int) -> dict:
    """Compare two policies on the same cases. Inputs map (profile, seed) -> 0/1 official pass."""
    cases = sorted(set(passed_a) & set(passed_b))
    if len(cases) != len(passed_a) or len(cases) != len(passed_b):
        raise ValueError("The two policies were not evaluated on identical (profile, seed) cases")
    diffs = [passed_a[c] - passed_b[c] for c in cases]
    only_a, only_b = sum(d == 1 for d in diffs), sum(d == -1 for d in diffs)
    diff, low, high = paired_bootstrap(diffs, resamples, seed)
    return dict(cases=len(cases), pass_rate_a=sum(passed_a.values()) / len(cases) if cases else None,
                pass_rate_b=sum(passed_b.values()) / len(cases) if cases else None, diff=diff, diff_ci_low=low,
                diff_ci_high=high, only_a_passed=only_a, only_b_passed=only_b, mcnemar_p=mcnemar_exact(only_a, only_b))


# ---------------------------------------------------------------- Method B: learning curves
def moving_average(values, window: int) -> list:
    """Trailing mean over full windows only; element i covers values[i : i + window]."""
    if window < 1 or window > len(values):
        raise ValueError("window must be between 1 and the number of values")
    csum = np.concatenate([[0.0], np.cumsum(np.asarray(values, dtype=float))])
    return ((csum[window:] - csum[:-window]) / window).tolist()


def convergence_index(ma: list, tolerance: float = 0.05):
    """First index from which the moving average stays within `tolerance` (relative) of its final value.

    None if the final value is 0 (a relative band is undefined there).
    """
    final = ma[-1]
    if final == 0:
        return None
    first = len(ma) - 1
    while first > 0 and abs(ma[first - 1] - final) <= tolerance * abs(final):
        first -= 1
    return first


def analyse_curve(episodes: list, returns: list, window: int = 0, tolerance: float = 0.05) -> dict:
    """One training run: moving average, its final value and the episode where it settles.

    `convergence_episode` is the literal answer (first episode from which the moving average stays within the band).
    `settled` is True only if the band held for at least one full window of moving-average points; otherwise the
    run merely agrees with its own last values and has not shown convergence.
    """
    n = len(returns)
    w = min(window if window > 0 else max(1, n // 10), n)
    ma = moving_average(returns, w)
    index = convergence_index(ma, tolerance)
    return dict(n_episodes=n, window=w, final_ma=ma[-1], ma=ma, ma_episodes=episodes[w - 1:],
                convergence_episode=None if index is None else episodes[w - 1 + index],
                settled=index is not None and len(ma) - index >= w)


def spread(values: list) -> dict:
    """Mean, sample standard deviation (None for a single value), min and max."""
    values = [v for v in values if v is not None]
    if not values:
        return dict(n=0, mean=None, sd=None, min=None, max=None)
    return dict(n=len(values), mean=mean(values), sd=stdev(values) if len(values) > 1 else None,
                min=min(values), max=max(values))
