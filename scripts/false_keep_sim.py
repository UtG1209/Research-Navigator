"""False-keep probabilities of the keep/drop gate (navigator/loop/gate.py), reproducibly. numpy only.

Model: normal noise; before and after are independent evaluations of an unchanged agent, each N(0, sd). The gate keeps
when after - before > k * sd_hat, k = 2. sd_hat is the true sd (known case) or the ddof=1 sample sd of n repeats.
`python scripts/false_keep_sim.py` prints the table.
"""
import math

import numpy as np

K = 2.0


def _phi(x):
    return 0.5 * (1.0 + np.vectorize(math.erf)(np.asarray(x) / math.sqrt(2.0)))


def known_sd_per_attempt() -> float:
    return 1.0 - float(_phi(K / math.sqrt(2.0)))


def known_sd_at_least_one_exact(n_att: int) -> float:
    """Known sd, one shared before b: 1 - E[Phi(b + k)^n_att], b ~ N(0,1), trapezoid rule."""
    b = np.linspace(-10, 10, 40001)
    f = np.exp(-b * b / 2) / math.sqrt(2 * math.pi) * _phi(b + K) ** n_att
    return 1.0 - float(np.trapezoid(f, b))


def _sd_hat(n_rep, shape, rng):
    if n_rep is None:
        return np.ones(shape)
    return rng.standard_normal(shape + (n_rep,)).std(axis=-1, ddof=1)


def per_attempt(n_rep, N, rng) -> float:
    b, a = rng.standard_normal(N), rng.standard_normal(N)
    return float(np.mean(a - b > K * _sd_hat(n_rep, (N,), rng)))


def at_least_one(n_rep, n_att, N, rng, share_before: bool, share_sd: bool) -> float:
    """P(>= 1 keep in n_att null attempts). share_before: one before for all attempts (the loop's structure until the
    first keep); share_sd: one sd estimate for all attempts (the loop's structure: noise is measured once)."""
    b = rng.standard_normal((N, 1 if share_before else n_att))
    a = rng.standard_normal((N, n_att))
    sd = _sd_hat(n_rep, (N, 1 if share_sd else n_att), rng)
    return float(np.mean((a - b > K * sd).any(axis=1)))


def main(N=400_000, seed=0) -> None:
    rows = [("known sd", None), ("3 repeats", 3), ("5 repeats", 5), ("10 repeats", 10)]
    print(f"N={N} seed={seed} k={K}, normal noise, independent evaluations")
    print(f"{'case':<11}{'per attempt':>12}{'>=1 of 5: shared before+sd':>28}{'shared before, fresh sd':>25}"
          f"{'independent':>13}")
    for name, n in rows:
        r = lambda: np.random.default_rng(seed)  # noqa: E731
        print(f"{name:<11}{per_attempt(n, N, r()):>12.2%}"
              f"{at_least_one(n, 5, N, r(), True, True):>28.2%}{at_least_one(n, 5, N, r(), True, False):>25.2%}"
              f"{at_least_one(n, 5, N, r(), False, False):>13.2%}")
    print(f"known sd per attempt, analytic: {known_sd_per_attempt():.2%}")
    print(f"known sd, >=1 of 5, shared before, exact integral: {known_sd_at_least_one_exact(5):.2%}")
    print(f"known sd, >=1 of 5, independent, analytic: {1 - (1 - known_sd_per_attempt()) ** 5:.2%}")


if __name__ == "__main__":
    main()
