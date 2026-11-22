import math

import numpy as np
import pytest

from navigator.scoring import stats
from navigator.scoring.stats import InsufficientTopics, compare, robust_h1, topic_means
from navigator.search.sources import ForbiddenInAgent


def _pair(diffs):
    return ({f"t{i}": 5.0 + d for i, d in enumerate(diffs)}, {f"t{i}": 5.0 for i in range(len(diffs))})


def test_known_diff_ci_excludes_zero():
    a, b = _pair([1.0, 1.2, 0.8, 1.1, 0.9, 1.3, 1.0, 0.7, 1.2, 1.0])
    c = compare(a, b, n_boot=2000)
    assert c.diff == pytest.approx(1.02)
    assert c.ci95[0] > 0 and c.p_perm < 0.01 and c.n_topics == 10


def test_identical_inputs_ci_contains_zero():
    a, _ = _pair([0.0] * 10)
    c = compare(a, dict(a), n_boot=500)
    assert c.diff == 0 and c.ci95[0] <= 0 <= c.ci95[1] and c.p_perm == 1.0
    assert c.effect_size_dz is None


def test_same_seed_same_ci():
    a, b = _pair([1, -1, 2, 0.5, 3, -0.2, 1.5, 0.1, 0.9, 2.2])
    assert compare(a, b, n_boot=500, seed=3) == compare(a, b, n_boot=500, seed=3)


def test_missing_topic_excluded():
    a, b = _pair([1.0, 2.0, 3.0])
    a["zz"] = 1.0
    b["aa"] = 2.0
    c = compare(a, b, n_boot=200)
    assert c.excluded == ["aa", "zz"] and c.n_topics == 3


def test_n_below_6_skips_wilcoxon():
    a, b = _pair([1, 2, 3, 4, 5])
    assert compare(a, b, n_boot=200).wilcoxon_p is None
    a, b = _pair([1, 2, 3, 4, 5, 7])
    assert compare(a, b, n_boot=200).wilcoxon_p is not None


def test_ties_handled():
    a, b = _pair([1, 1, 1, 1, 1, 1, 0, 0, 1, 1])
    c = compare(a, b, n_boot=500)
    assert c.diff == pytest.approx(0.8) and 0 <= c.p_perm <= 1
    a, b = _pair([0.0] * 8)
    assert compare(a, b, n_boot=200).wilcoxon_p in (None, 1.0)  # all-zero diffs must not raise


def test_insufficient_topics_raises():
    with pytest.raises(InsufficientTopics):
        compare({"a": 1.0}, {"a": 0.0, "b": 1.0})


def test_permutation_exact_matches_hand_computed():
    # diffs 1,2,3: only the all-plus and all-minus flips reach |mean| >= 2 -> 2/8
    a, b = _pair([1, 2, 3])
    assert compare(a, b, n_boot=100).p_perm == pytest.approx(0.25)


def test_permutation_monte_carlo_for_large_n():
    a, b = _pair([1.0] * 20)
    c = compare(a, b, n_boot=2000)
    assert c.p_perm < 0.01  # exact value 2/2^20; MC floor is (1+0)/(1+n)


def test_effect_size_dz_known_value():
    a, b = _pair([1, 2, 3])
    assert compare(a, b, n_boot=100).effect_size_dz == pytest.approx(2.0)


def _cmp(diff, lo):
    return stats.Comparison(diff, (lo, diff + 1), 0.1, 10, [], None, None, "bca")


def test_robust_h1_rule():
    assert robust_h1(_cmp(1, 0.1), _cmp(0.5, -1))
    assert not robust_h1(_cmp(1, 0.1), _cmp(-0.1, -1))
    assert not robust_h1(_cmp(1, -0.1), _cmp(0.5, 0.2))
    assert not robust_h1(_cmp(-1, -2), _cmp(-0.5, -1))


def test_stats_forbidden_in_agent(monkeypatch):
    monkeypatch.setenv("NAVIGATOR_AGENT", "1")
    a, b = _pair([1, 2, 3])
    for f in (lambda: compare(a, b), lambda: topic_means({"a": [1.0]}),
              lambda: stats.dropped_topics({"a": [1.0]}), lambda: robust_h1(_cmp(1, 1), _cmp(1, 1))):
        with pytest.raises(ForbiddenInAgent):
            f()


def test_topic_means_ignores_none_seeds_and_reports_dropped():
    s = {"a": [1.0, None, 3.0], "b": [None, None, None], "c": []}
    assert topic_means(s) == {"a": 2.0}
    assert stats.dropped_topics(s) == ["b", "c"]


def test_bca_falls_back_to_percentile_when_degenerate():
    a, b = _pair([1.0] * 10)
    assert compare(a, b, n_boot=200).ci_method == "percentile"
    a, b = _pair([1, 2])
    assert compare(a, b, n_boot=200).ci_method == "percentile"
    a, b = _pair([1, 2, 0.5, 3, 1.5, 0.2])
    assert compare(a, b, n_boot=500).ci_method == "bca"


def test_ci_covers_true_diff_in_simulation():
    rng = np.random.default_rng(123)
    hits = 0
    for i in range(100):
        d = rng.normal(0.5, 1.0, 10)
        a, b = _pair(d)
        lo, hi = compare(a, b, n_boot=500, seed=i).ci95
        hits += lo <= 0.5 <= hi
    assert hits >= 85, hits


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), None])
def test_nonfinite_topic_excluded_and_listed(bad):
    a, b = _pair([1.0, 2.0, 3.0, 4.0, 5.0])
    a["t2"] = bad
    c = compare(a, b, n_boot=200)
    assert c.excluded == ["t2"] and c.n_topics == 4
    assert math.isfinite(c.diff) and all(math.isfinite(x) for x in c.ci95) and c.p_perm > 0
    a2, b2 = _pair([1.0, 2.0, 3.0, 4.0, 5.0])
    b2["t0"] = bad
    a2["zz"] = 1.0
    assert compare(a2, b2, n_boot=200).excluded == ["t0", "zz"]


def test_nan_topic_excluded_and_listed():
    test_nonfinite_topic_excluded_and_listed(float("nan"))


def test_inf_topic_excluded_and_listed():
    test_nonfinite_topic_excluded_and_listed(float("inf"))


def test_none_topic_excluded_and_listed():
    test_nonfinite_topic_excluded_and_listed(None)


def test_only_one_usable_topic_after_nan_exclusion_raises():
    a, b = _pair([1.0, 2.0])
    a["t1"] = float("nan")
    with pytest.raises(InsufficientTopics):
        compare(a, b)


def test_perm_and_ci_raise_on_nonfinite_input():
    d = np.array([1.0, float("nan"), 2.0])
    with pytest.raises(ValueError):
        stats._perm_p(d, 100, 0)
    with pytest.raises(ValueError):
        stats._ci(d, 100, 0)


def test_numerically_constant_differences_give_dz_none_and_percentile():
    a = {"t0": 1.3, "t1": 2.3, "t2": 3.3, "t3": 0.1 + 0.2, "t4": 10.3, "t5": 7.3}
    b = {"t0": 1.0, "t1": 2.0, "t2": 3.0, "t3": 0.0, "t4": 10.0, "t5": 7.0}
    c = compare(a, b, n_boot=200)
    assert c.effect_size_dz is None and c.ci_method == "percentile"


def test_constant_differences_from_different_baselines():
    base = [0.1, 0.7, 1.9, 3.3, 5.1, 8.8]
    a = {f"t{i}": x + 0.3 for i, x in enumerate(base)}
    b = {f"t{i}": x for i, x in enumerate(base)}
    c = compare(a, b, n_boot=200)
    assert c.effect_size_dz is None and c.ci_method == "percentile"


def test_robust_h1_returns_false_on_missing_comparison():
    ok = _cmp(1, 0.1)
    nan = stats.Comparison(float("nan"), (float("nan"),) * 2, 0.1, 10, [], None, None, "percentile")
    assert not robust_h1(None, ok) and not robust_h1(ok, None)
    assert not robust_h1(nan, ok) and not robust_h1(ok, nan)


def test_wilcoxon_gate_counts_nonzero_differences():
    a, b = _pair([0, 0, 0, 0, 0, 1])
    assert compare(a, b, n_boot=200).wilcoxon_p is None
    a, b = _pair([0, 0, 1, 2, 3, 4, 5, 6])
    assert compare(a, b, n_boot=200).wilcoxon_p is not None
