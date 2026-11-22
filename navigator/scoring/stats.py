"""Topic-level statistics (spec section 6, rev 2). The topic is the unit: seeds are averaged within a
topic first, then topics are compared pairwise. Pure numerics, no LLM, no network.

topic_means drops topics with no usable seed (absent from the result, never zero); dropped_topics lists them.
H1 (C vs A) is the only confirmatory test; it is judged on the primary CI lower bound > 0, and robust_h1
additionally needs the sign to agree under the penalized mean (D35, D36).
"""
import math
import warnings
from itertools import product
from typing import NamedTuple, Optional

import numpy as np
from scipy import stats as sps

from navigator.search.sources import ForbiddenInAgent, in_agent

EXACT_MAX_N = 16
WILCOXON_MIN_N = 6


class InsufficientTopics(ValueError):
    pass


class Comparison(NamedTuple):
    diff: float
    ci95: tuple
    p_perm: float
    n_topics: int
    excluded: list
    wilcoxon_p: Optional[float]
    effect_size_dz: Optional[float]
    ci_method: str  # "bca" or "percentile"


def _guard(name: str) -> None:
    if in_agent():
        raise ForbiddenInAgent(f"{name} must never run inside the agent process")


def topic_means(scores_by_seed: dict[str, list[float | None]]) -> dict[str, float]:
    _guard("topic_means")
    out = {}
    for t, v in scores_by_seed.items():
        ok = [x for x in v if x is not None]
        if ok:
            out[t] = float(np.mean(ok))
    return out


def dropped_topics(scores_by_seed: dict[str, list[float | None]]) -> list[str]:
    _guard("dropped_topics")
    return sorted(set(scores_by_seed) - set(topic_means(scores_by_seed)))


def _finite(x) -> bool:
    return x is not None and math.isfinite(x)


def _flat(x: float, scale: float) -> bool:
    # relative tolerance: float noise (differences of 0.3 from different baselines) counts as constant
    return x <= 1e-12 * max(1.0, abs(scale))


def _perm_p(d: np.ndarray, n_boot: int, seed: int) -> float:
    if not np.all(np.isfinite(d)):
        raise ValueError("non-finite differences")
    n = len(d)
    obs = abs(d.mean())
    tol = 1e-12
    if n <= EXACT_MAX_N:
        signs = np.array(list(product((1, -1), repeat=n)))
        return float(np.mean(np.abs(signs @ d / n) >= obs - tol))
    signs = np.random.default_rng(seed).choice((1, -1), size=(n_boot, n))
    return float((1 + np.sum(np.abs(signs @ d / n) >= obs - tol)) / (1 + n_boot))


def _ci(d: np.ndarray, n_boot: int, seed: int):
    if not np.all(np.isfinite(d)):
        raise ValueError("non-finite differences")
    if len(d) >= 3 and not _flat(np.ptp(d), d.mean()):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                r = sps.bootstrap((d,), np.mean, n_resamples=n_boot, method="BCa",
                                  confidence_level=0.95, random_state=np.random.default_rng(seed)).confidence_interval
            lo, hi = float(r.low), float(r.high)
            if np.isfinite(lo) and np.isfinite(hi):
                return (lo, hi), "bca"
        except Exception:
            pass
    idx = np.random.default_rng(seed).integers(0, len(d), size=(n_boot, len(d)))
    lo, hi = np.percentile(d[idx].mean(axis=1), [2.5, 97.5])
    return (float(lo), float(hi)), "percentile"


def compare(a: dict[str, float], b: dict[str, float], n_boot: int = 10000, seed: int = 0) -> Comparison:
    _guard("compare")
    both = set(a) & set(b)
    common = sorted(t for t in both if _finite(a[t]) and _finite(b[t]))
    excluded = sorted(set(a) ^ set(b) | (both - set(common)))  # one-sided or None/NaN/inf
    if len(common) < 2:
        raise InsufficientTopics(f"need at least 2 common topics, got {len(common)}")
    d = np.array([a[t] - b[t] for t in common], dtype=float)
    n = len(d)
    ci, method = _ci(d, n_boot, seed)
    w = None
    nz = d[np.abs(d) > 1e-12 * max(1.0, abs(d.mean()))]  # scipy drops zero differences; gate on the rest
    if len(nz) >= WILCOXON_MIN_N:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                w = float(sps.wilcoxon(nz).pvalue)
            w = None if np.isnan(w) else w
        except ValueError:
            w = None
    sd = d.std(ddof=1)
    dz = None if _flat(sd, d.mean()) else float(d.mean() / sd)
    return Comparison(float(d.mean()), ci, _perm_p(d, n_boot, seed), n, excluded, w, dz, method)


def robust_h1(primary: Comparison | None, penalized: Comparison | None) -> bool:
    _guard("robust_h1")
    if primary is None or penalized is None:
        return False
    if not (math.isfinite(primary.ci95[0]) and math.isfinite(penalized.diff)):
        return False
    return bool(primary.ci95[0] > 0 and penalized.diff > 0)
