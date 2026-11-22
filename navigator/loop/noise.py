"""Noise floor for the keep/revert gate (spec section 7 rev 2).

A change is kept only if the dev mean rises by more than k (2) x the standard error of the dev
mean, estimated from >= 3 repeats of the UNCHANGED agent. `run_eval(seed)` must perform one FULL
dev evaluation through the LLM shim with use_cache=False (D29); a cached run would give identical
repeats and a noise floor of zero. This module never imports the judge or the ARC runner.
"""
import json
import logging
import math
import os
import statistics
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from typing import Callable

log = logging.getLogger(__name__)
MIN_REPEATS = 3


class InsufficientRepeats(ValueError):
    pass


class NoiseProtocolMismatch(RuntimeError):
    pass


@dataclass
class NoiseResult:
    se: float
    repeat_means: list[float]
    seeds: list[int]
    n: int
    sd: float
    mean: float

    def gate_margin(self, k: float = 2.0) -> float:
        return k * self.se


def _sd(values: list[float]) -> float:
    if any(not math.isfinite(v) for v in values):
        raise ValueError("non-finite repeat mean")
    if len(values) < MIN_REPEATS:
        raise InsufficientRepeats(f"need at least {MIN_REPEATS} repeats, got {len(values)}")
    return statistics.stdev(values)


def dev_mean_se(repeat_means: list[float]) -> float:
    return _sd(repeat_means) / math.sqrt(len(repeat_means))


def se_from_seed_means(per_seed_dev_means: list[float], seeds_per_evaluation: int) -> float:
    """SE of a dev mean that AVERAGES `seeds_per_evaluation` seeds per topic.

    Valid because the per-seed dev means are independent repeats of a one-seed evaluation, and the
    gate's evaluation is their average, so its SE is sd / sqrt(seeds_per_evaluation). NOT valid if
    seeds_per_evaluation differs from the protocol the gate uses, or if the seeds are not independent.
    """
    if seeds_per_evaluation < 1:
        raise ValueError("seeds_per_evaluation must be >= 1")
    return _sd(per_seed_dev_means) / math.sqrt(seeds_per_evaluation)


def _result(means: list[float], seeds: list[int]) -> NoiseResult:
    return NoiseResult(se=dev_mean_se(means), repeat_means=list(means), seeds=list(seeds), n=len(means),
                       sd=statistics.stdev(means), mean=statistics.fmean(means))


def _read(path: Path) -> tuple[NoiseResult, dict]:
    d = json.loads(path.read_text())
    fields = {k: d[k] for k in ("se", "repeat_means", "seeds", "sd", "mean")}
    return NoiseResult(n=len(d["repeat_means"]), **fields), d.get("protocol", {})


def load_noise(path: Path, expected_meta: dict) -> NoiseResult:
    res, proto = _read(Path(path))
    for k, v in expected_meta.items():
        if k not in proto or proto[k] != v:
            raise NoiseProtocolMismatch(f"noise file protocol differs on {k!r}")
    return res


def measure(run_eval: Callable[[int], float], repeats: int = 3, *, seeds: list[int] | None = None,
            out_path: Path = Path("runs/noise.json"), meta: dict | None = None,
            overwrite: bool = False) -> NoiseResult:
    meta = meta or {}
    seeds = list(seeds) if seeds is not None else [1000 + i for i in range(repeats)]
    if len(seeds) != repeats:
        raise ValueError("need one seed per repeat")
    if len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be distinct")
    if repeats < MIN_REPEATS:
        raise InsufficientRepeats(f"need at least {MIN_REPEATS} repeats, got {repeats}")
    out_path = Path(out_path)
    if out_path.exists():
        res, proto = _read(out_path)
        if proto == meta:
            return res  # resume: identical protocol, nothing re-run
        if not overwrite:
            raise NoiseProtocolMismatch(f"{out_path} exists for a different protocol; pass overwrite=True")
    means = [float(run_eval(s)) for s in seeds]  # all repeats or fail: nothing is written on error
    res = _result(means, seeds)
    if res.sd == 0.0:
        log.warning("all %d repeats identical: noise floor may be underestimated (suspect caching)", len(means))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.name + ".tmp")
    tmp.write_text(json.dumps({**asdict(res), "protocol": meta, "created": date.today().isoformat()}, indent=2))
    os.replace(tmp, out_path)
    return res
