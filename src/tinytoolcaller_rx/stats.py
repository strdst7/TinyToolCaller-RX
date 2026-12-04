"""Statistical machinery: Wilson CI, McNemar exact test, bootstrap CI, Cohen's h.

Pure Python — no scipy/statsmodels dependency, fully unit-tested.
"""
from __future__ import annotations

import math
import random

Z95 = 1.959963984540054  # two-sided 95%


def wilson_ci(successes: int, n: int, z: float = Z95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if n == 0:
        return (0.0, 1.0)
    p = successes / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def _binom_sf(k: int, n: int, p: float) -> float:
    """P(X <= k) under Binomial(n, p), direct summation (n small: ≤ few k)."""
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    logpmf = math.lgamma(n + 1)
    total = 0.0
    for i in range(k + 1):
        logi = (logpmf - math.lgamma(i + 1) - math.lgamma(n - i + 1)
                + i * math.log(p) + (n - i) * math.log(1 - p) if 0 < i < n else
                (n * math.log(p) if i == n else n * math.log(1 - p)))
        total += math.exp(logi)
    return min(1.0, total)


def mcnemar_exact(b: int, c: int) -> float:
    """Exact McNemar p-value for discordant pairs b (only A right), c (only B right).

    Two-sided binomial test with p=0.5 over min(b,c)..b+c.
    """
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = _binom_sf(k, n, 0.5)
    return min(1.0, 2 * tail)


def bootstrap_ci_delta(a: list[int], b: list[int], n_boot: int = 10_000,
                       seed: int = 42) -> tuple[float, float]:
    """Bootstrap 95% CI of mean(a) - mean(b) over paired items (0/1 lists)."""
    assert len(a) == len(b)
    rng = random.Random(seed)
    n = len(a)
    deltas = []
    for _ in range(n_boot):
        sa = sb = 0
        for _ in range(n):
            i = rng.randrange(n)
            sa += a[i]
            sb += b[i]
        deltas.append((sa - sb) / n)
    deltas.sort()
    lo = deltas[int(0.025 * n_boot)]
    hi = deltas[min(n_boot - 1, int(0.975 * n_boot))]
    return (lo, hi)


def cohens_h(p1: float, p2: float) -> float:
    """Cohen's h effect size for two proportions."""
    def phi(p): return 2 * math.asin(math.sqrt(max(0.0, min(1.0, p))))
    return phi(p1) - phi(p2)


def analyze_counts(name: str, model_a: dict, model_b: dict | None = None,
                   item_level_a: list[int] | None = None,
                   item_level_b: list[int] | None = None) -> dict:
    """One metric level: proportions + Wilson CIs (+ McNemar/bootstrap when
    paired item-level vectors exist). model_a = tuned, model_b = base."""
    s, n = model_a["successes"], model_a["n"]
    lo, hi = wilson_ci(s, n)
    out = {"metric": name, "p_a": s / n, "ci_a": [lo, hi], "n": n}
    if model_b is not None:
        s2, n2 = model_b["successes"], model_b["n"]
        lo2, hi2 = wilson_ci(s2, n2)
        out.update({"p_b": s2 / n2, "ci_b": [lo2, hi2],
                    "cohens_h": cohens_h(s / n, s2 / n2)})
        if item_level_a is not None and item_level_b is not None:
            b_only = sum(1 for a_, b_ in zip(item_level_a, item_level_b)
                         if b_ and not a_)   # base right, tuned wrong
            c_only = sum(1 for a_, b_ in zip(item_level_a, item_level_b)
                         if a_ and not b_)   # tuned right, base wrong
            out.update({"mcnemar_p": mcnemar_exact(b_only, c_only),
                        "discordant": {"b_only_base": b_only,
                                       "c_only_tuned": c_only}})
            out["bootstrap_ci_delta"] = bootstrap_ci_delta(item_level_a,
                                                           item_level_b)
    return out
