"""Statistics for real-game outcomes: noise summaries and paired comparisons.

Pure Python, no numpy, so the runtime path and the tests stay light. Times are "smaller is
better" everywhere (game seconds or ticks to a milestone).
"""

from __future__ import annotations

import itertools
import math
import random
from dataclasses import dataclass


def summarize(xs: list[float]) -> dict[str, float]:
    """n, mean, sample std (ddof=1; 0 for n<2), standard error, min, max, and the range."""
    n = len(xs)
    if n == 0:
        raise ValueError("no samples")
    mean = math.fsum(xs) / n
    std = math.sqrt(math.fsum((x - mean) ** 2 for x in xs) / (n - 1)) if n > 1 else 0.0
    return {
        "n": float(n),
        "mean": mean,
        "std": std,
        "sem": std / math.sqrt(n),
        "min": min(xs),
        "max": max(xs),
        "range": max(xs) - min(xs),
    }


def all_identical(xs: list[float]) -> bool:
    """True when every sample is the same number (bit-identical outcomes)."""
    return len(set(xs)) <= 1


def paired_diffs(candidate: list[float], incumbent: list[float]) -> list[float]:
    """incumbent - candidate per pair: positive means the candidate was faster."""
    if len(candidate) != len(incumbent):
        raise ValueError(f"unpaired samples: {len(candidate)} against {len(incumbent)}")
    return [b - a for a, b in zip(candidate, incumbent, strict=True)]


#: Up to this many pairs the sign-flip distribution is enumerated exactly (2**n sign patterns).
EXACT_MAX_N = 16


def sign_flip_p(diffs: list[float], *, alternative: str = "greater", seed: int = 0) -> float:
    """p-value of the paired sign-flip (randomisation) test of the mean difference.

    Under the null the sign of each pair's difference is a coin flip. ``greater`` asks whether
    the mean is above 0 (the candidate is faster); ``two-sided`` uses |mean|. Exact for
    n <= EXACT_MAX_N, otherwise 20000 seeded random flips (with the observed pattern counted
    in, so p is never 0).
    """
    n = len(diffs)
    if n == 0:
        raise ValueError("no pairs")
    if alternative not in ("greater", "two-sided"):
        raise ValueError(f"unknown alternative {alternative!r}")
    total = math.fsum(diffs)
    eps = 1e-9 * max(1.0, max(abs(d) for d in diffs))

    def stat(s: float) -> float:
        return s if alternative == "greater" else abs(s)

    obs = stat(total)
    if n <= EXACT_MAX_N:
        count = 0
        for signs in itertools.product((1.0, -1.0), repeat=n):
            if stat(math.fsum(s * d for s, d in zip(signs, diffs, strict=True))) >= obs - eps:
                count += 1
        return count / 2**n
    rng = random.Random(seed)
    trials = 20000
    hits = 1
    for _ in range(trials):
        s = math.fsum(d if rng.random() < 0.5 else -d for d in diffs)
        if stat(s) >= obs - eps:
            hits += 1
    return hits / (trials + 1)


def bootstrap_ci(
    diffs: list[float], *, alpha: float = 0.05, n_boot: int = 10000, seed: int = 0
) -> tuple[float, float]:
    """Percentile bootstrap (1 - alpha) interval of the mean of `diffs`, seeded."""
    n = len(diffs)
    if n == 0:
        raise ValueError("no pairs")
    rng = random.Random(seed)
    means = sorted(math.fsum(rng.choices(diffs, k=n)) / n for _ in range(n_boot))
    lo = means[int(math.floor(alpha / 2 * n_boot))]
    hi = means[min(n_boot - 1, int(math.ceil((1 - alpha / 2) * n_boot)) - 1)]
    return lo, hi


def effect_size_dz(diffs: list[float]) -> float:
    """Cohen's d_z of paired differences: mean / sample std (inf/-inf/0 for zero spread)."""
    s = summarize(diffs)
    if s["std"] < 1e-12:
        return 0.0 if abs(s["mean"]) < 1e-12 else math.copysign(math.inf, s["mean"])
    return s["mean"] / s["std"]


@dataclass(frozen=True)
class PairedResult:
    n: int
    mean_gain: float  # incumbent - candidate, in the unit of the samples
    ci_low: float
    ci_high: float
    p_value: float  # one-sided: the candidate is faster
    dz: float
    wins: int  # pairs where the candidate was faster
    significant: bool
    method: str

    def as_dict(self) -> dict:
        return {
            "n": self.n,
            "mean_gain": self.mean_gain,
            "ci": [self.ci_low, self.ci_high],
            "p_value": self.p_value,
            "dz": self.dz,
            "wins": self.wins,
            "significant": self.significant,
            "method": self.method,
        }


def paired_decision(
    candidate: list[float],
    incumbent: list[float],
    *,
    alpha: float = 0.05,
    min_gain: float = 0.0,
    seed: int = 0,
) -> PairedResult:
    """Promote only on a significant real win.

    ``significant`` needs all of: one-sided sign-flip p < alpha, the bootstrap
    (1 - 2 alpha) interval of the mean gain wholly above ``min_gain`` (so the one-sided
    claim is the same size as a two-sided 1 - 2 alpha interval), and a mean gain above
    ``min_gain``.
    """
    diffs = paired_diffs(candidate, incumbent)
    s = summarize(diffs)
    p = sign_flip_p(diffs, alternative="greater", seed=seed)
    lo, hi = bootstrap_ci(diffs, alpha=2 * alpha, seed=seed)
    sig = p < alpha and lo > min_gain and s["mean"] > min_gain
    method = (
        f"paired sign-flip test ({'exact' if len(diffs) <= EXACT_MAX_N else '20000 flips'}), "
        f"percentile bootstrap {100 * (1 - 2 * alpha):.0f}% interval, alpha={alpha}"
    )
    return PairedResult(
        n=len(diffs),
        mean_gain=s["mean"],
        ci_low=lo,
        ci_high=hi,
        p_value=p,
        dz=effect_size_dz(diffs),
        wins=sum(1 for d in diffs if d > 0),
        significant=sig,
        method=method,
    )


def pairs_needed(sd_diff: float, gain: float, *, alpha: float = 0.05, power: float = 0.8) -> int:
    """Pairs for a one-sided paired test to detect a mean gain `gain` (normal approximation).

    n = ((z_{1-alpha} + z_{power}) * sd_diff / gain)^2, rounded up, at least 2.
    """
    if gain <= 0:
        raise ValueError("gain must be positive")
    from statistics import NormalDist

    nd = NormalDist()
    z = nd.inv_cdf(1 - alpha) + nd.inv_cdf(power)
    return max(2, math.ceil((z * sd_diff / gain) ** 2))
