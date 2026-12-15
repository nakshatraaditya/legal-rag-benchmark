"""Statistics for the eval harness.

Every published comparison needs to answer two questions: how precise is this
number, and is the gap between two backends real? Point estimates answer
neither. With 40 graded questions a single question moves accuracy by 2.5
points, so gaps of that size are indistinguishable from noise.

Backends answer the *same* questions, so comparisons are paired — McNemar's
test, not a two-sample test, which is both correct and more powerful.

No SciPy dependency: the exact binomial and the normal quantile are implemented
here so the core install stays lean.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass

__all__ = [
    "CI",
    "bootstrap_ci",
    "mcnemar_exact",
    "paired_diff_ci",
    "required_sample_size",
    "wilson_ci",
    "z_quantile",
]


@dataclass(frozen=True)
class CI:
    """A point estimate with a confidence interval."""

    point: float
    low: float
    high: float
    level: float = 0.95

    def __str__(self) -> str:
        return f"{self.point:.1%} [{self.low:.1%}, {self.high:.1%}]"

    @property
    def width(self) -> float:
        return self.high - self.low


def z_quantile(p: float) -> float:
    """Inverse standard normal CDF (Acklam's rational approximation).

    Accurate to ~1.15e-9 across the open interval, which is far beyond what any
    eval reporting needs.
    """
    if not 0.0 < p < 1.0:
        raise ValueError("p must be in (0, 1)")

    a = [-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02,
         1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00]
    b = [-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02,
         6.680131188771972e01, -1.328068155288572e01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00,
         -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00,
         3.754408661907416e00]

    p_low, p_high = 0.02425, 1 - 0.02425
    if p < p_low:
        q = math.sqrt(-2 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
               ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    if p > p_high:
        q = math.sqrt(-2 * math.log(1 - p))
        return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
                ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    q = p - 0.5
    r = q * q
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / \
           (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)


def wilson_ci(successes: int, n: int, level: float = 0.95) -> CI:
    """Wilson score interval for a proportion.

    Preferred over the normal approximation, which produces nonsense near 0 and
    1 — exactly where hit-rate and hallucination avoidance tend to sit.
    """
    if n == 0:
        return CI(0.0, 0.0, 0.0, level)
    z = z_quantile(1 - (1 - level) / 2)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z / denom * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return CI(p, max(0.0, centre - half), min(1.0, centre + half), level)


def bootstrap_ci(
    values: list[float],
    statistic=lambda xs: sum(xs) / len(xs),
    resamples: int = 10_000,
    level: float = 0.95,
    seed: int = 0,
) -> CI:
    """Percentile bootstrap CI — used for statistics like MRR that are not proportions."""
    if not values:
        return CI(0.0, 0.0, 0.0, level)
    rng = random.Random(seed)
    n = len(values)
    draws = []
    for _ in range(resamples):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        draws.append(statistic(sample))
    draws.sort()
    lo = int((1 - level) / 2 * resamples)
    hi = min(resamples - 1, int((1 + level) / 2 * resamples))
    return CI(statistic(values), draws[lo], draws[hi], level)


def mcnemar_exact(a_correct: list[bool], b_correct: list[bool]) -> dict:
    """Exact two-sided McNemar test for two systems on the same questions.

    Only the discordant pairs carry information: questions both systems get
    right, or both get wrong, say nothing about which is better.
    """
    if len(a_correct) != len(b_correct):
        raise ValueError("paired samples must be the same length")

    b = sum(1 for x, y in zip(a_correct, b_correct, strict=True) if x and not y)  # a only
    c = sum(1 for x, y in zip(a_correct, b_correct, strict=True) if y and not x)  # b only
    n = b + c

    if n == 0:
        p_value = 1.0
    else:
        k = min(b, c)
        tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
        p_value = min(1.0, 2 * tail)

    return {
        "a_only": b,
        "b_only": c,
        "discordant": n,
        "p_value": p_value,
        "significant_at_05": p_value < 0.05,
    }


def paired_diff_ci(
    a_correct: list[bool],
    b_correct: list[bool],
    resamples: int = 10_000,
    level: float = 0.95,
    seed: int = 0,
) -> CI:
    """Bootstrap CI for (b - a) accuracy, resampling questions as units."""
    if len(a_correct) != len(b_correct):
        raise ValueError("paired samples must be the same length")
    diffs = [float(y) - float(x) for x, y in zip(a_correct, b_correct, strict=True)]
    return bootstrap_ci(diffs, resamples=resamples, level=level, seed=seed)


def required_sample_size(p1: float, p2: float, power: float = 0.8, alpha: float = 0.05) -> int:
    """Questions needed to detect a p1 → p2 difference, per the normal approximation.

    This is the unpaired formula. A paired design needs fewer, so treat the
    result as a conservative upper bound — useful for answering "is my eval set
    big enough to make this claim?"
    """
    if p1 == p2:
        raise ValueError("p1 and p2 must differ")
    z_alpha = z_quantile(1 - alpha / 2)
    z_beta = z_quantile(power)
    pooled = (p1 + p2) / 2
    numerator = (
        z_alpha * math.sqrt(2 * pooled * (1 - pooled))
        + z_beta * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2))
    ) ** 2
    return math.ceil(numerator / (p1 - p2) ** 2)
