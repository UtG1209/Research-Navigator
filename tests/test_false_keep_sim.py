"""Reproducible false-keep figures for the keep/drop gate (scripts/false_keep_sim.py)."""
import importlib.util
import math
from pathlib import Path

import numpy as np

_p = Path(__file__).resolve().parents[1] / "scripts" / "false_keep_sim.py"
_spec = importlib.util.spec_from_file_location("false_keep_sim", _p)
sim = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sim)

N = 100_000


def test_known_sd_per_attempt_analytic_is_7_86_percent():
    assert sim.known_sd_per_attempt() == __import__("pytest").approx(0.0786, abs=1e-4)
    assert abs(sim.per_attempt(None, N, np.random.default_rng(0)) - 0.0786) < 0.004


def test_estimated_sd_raises_rate_and_fewer_repeats_is_worse():
    rates = [sim.per_attempt(n, N, np.random.default_rng(0)) for n in (3, 5, 10)]
    known = sim.per_attempt(None, N, np.random.default_rng(0))
    assert rates[0] > rates[1] > rates[2] > known


def test_sharing_before_and_sd_makes_at_least_one_between_single_and_independent():
    rng = np.random.default_rng(0)
    shared = sim.at_least_one(5, 5, N, rng, share_before=True, share_sd=True)
    indep = sim.at_least_one(5, 5, N, rng, share_before=False, share_sd=False)
    assert indep > shared > sim.per_attempt(5, N, np.random.default_rng(1))
    assert abs(sim.known_sd_at_least_one_exact(1) - sim.known_sd_per_attempt()) < 1e-9
    assert 0.20 < sim.known_sd_at_least_one_exact(5) < 1 - (1 - sim.known_sd_per_attempt()) ** 5
