"""Small, dependency-free statistics for the evaluation harness.

- wilson_interval: CI for a binomial proportion (good at small n and near 0/1).
- bootstrap_mean_ci: percentile bootstrap CI for a mean (resampling scenarios).
- mcnemar_exact: paired comparison of two systems on the same scenarios.
"""
from __future__ import annotations

import math
import random
from typing import Dict, List, Sequence, Tuple

Z95 = 1.959963984540054


def wilson_interval(successes: int, n: int, z: float = Z95) -> Tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def bootstrap_mean_ci(values: Sequence[float], *, resamples: int = 2000, alpha: float = 0.05,
                      seed: int = 17) -> Tuple[float, float]:
    """Percentile bootstrap CI of the mean. Seeded so reports are reproducible."""
    vals = list(values)
    if not vals:
        return (0.0, 0.0)
    if len(vals) == 1:
        return (vals[0], vals[0])
    rng = random.Random(seed)
    n = len(vals)
    means = sorted(sum(rng.choice(vals) for _ in range(n)) / n for _ in range(resamples))
    lo = means[int((alpha / 2) * resamples)]
    hi = means[min(resamples - 1, int((1 - alpha / 2) * resamples))]
    return (lo, hi)


def mcnemar_exact(a: Sequence[bool], b: Sequence[bool]) -> Dict[str, float]:
    """Exact two-sided McNemar test on paired pass/fail outcomes.

    b01 = A failed & B passed, b10 = A passed & B failed. Under H0 the discordant
    pairs split 50/50, so p = two-sided binomial tail on min(b01, b10).
    """
    if len(a) != len(b):
        raise ValueError("paired samples must have the same length")
    b10 = sum(1 for x, y in zip(a, b) if x and not y)
    b01 = sum(1 for x, y in zip(a, b) if y and not x)
    n = b01 + b10
    if n == 0:
        p = 1.0
    else:
        k = min(b01, b10)
        p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
    return {"a_only": b10, "b_only": b01, "discordant": n, "p_value": p}


def majority(outcomes: Sequence[bool]) -> bool:
    """Scenario-level verdict across repeated runs: passes if it passed in at least half."""
    return bool(outcomes) and sum(outcomes) * 2 >= len(outcomes)


def fmt_ci(mean: float, ci: Tuple[float, float], pct: bool = True) -> str:
    if pct:
        return f"{mean * 100:.1f}% [{ci[0] * 100:.1f}, {ci[1] * 100:.1f}]"
    return f"{mean:.2f} [{ci[0]:.2f}, {ci[1]:.2f}]"


def mean(values: List[float]) -> float:
    return sum(values) / len(values) if values else 0.0
