"""Noise floor for the keep/revert gate (spec section 7 rev 2).

A change is kept only if the dev mean rises by more than k (2) x the standard error of the dev
mean, estimated from >= 3 repeats of the UNCHANGED agent. `run_eval(seed)` must perform one FULL
dev evaluation through the LLM shim with use_cache=False (D29); a cached run would give identical
repeats and a noise floor of zero. This module never imports the judge or the ARC runner.

`run_eval` may return a float (the dev mean match score) or a dict with exactly the keys in METRICS;
then meta must declare `"metrics": list(METRICS)` (so a float-only file with otherwise equal meta is a
different protocol and is never resumed for it), and every metric's repeat values and SE are stored (`se_by_metric`), and `.se` stays the mean_match SE.
measure() records a zero SE (with a warning); the gate refuses it through `check_valid` (InvalidNoise).
"""
import json
import logging
import math
import os
import statistics
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path
from typing import Callable, Iterable

log = logging.getLogger(__name__)
MIN_REPEATS = 3
METRICS = ("mean_match", "false_gap_rate", "specificity")


class InsufficientRepeats(ValueError):
    pass


class NoiseProtocolMismatch(RuntimeError):
    pass


class InvalidNoise(ValueError):
    """An SE that is <= 0, NaN, infinite or missing: the gate must refuse it, never pass any gain."""


@dataclass
class NoiseResult:
    se: float
    repeat_means: list[float]
    seeds: list[int]
    n: int
    sd: float
    mean: float
    se_by_metric: dict[str, float] = field(default_factory=dict)  # empty: filled as {"mean_match": se}
    repeat_values: dict[str, list[float]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.se_by_metric = self.se_by_metric or {"mean_match": self.se}
        self.repeat_values = self.repeat_values or {"mean_match": list(self.repeat_means)}

    def check_valid(self, metrics: Iterable[str]) -> None:
        for m in metrics:
            se = self.se_by_metric.get(m)
            if se is None or not math.isfinite(se) or se <= 0:
                raise InvalidNoise(f"noise SE for {m!r} is missing, zero, negative or non-finite")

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


def _result(values: dict[str, list[float]], seeds: list[int]) -> NoiseResult:
    means = values["mean_match"]
    return NoiseResult(se=dev_mean_se(means), repeat_means=list(means), seeds=list(seeds), n=len(means),
                       sd=statistics.stdev(means), mean=statistics.fmean(means),
                       se_by_metric={m: dev_mean_se(v) for m, v in values.items()}, repeat_values=values)


def _collect(outs: list, declared: list) -> dict[str, list[float]]:
    if list(declared) not in (["mean_match"], list(METRICS)):
        raise ValueError(f"protocol metrics must be ['mean_match'] or {list(METRICS)}, got {declared}")
    if all(isinstance(o, dict) for o in outs):
        if list(declared) != list(METRICS):
            raise ValueError(f"dict results need meta['metrics'] == {list(METRICS)} in the protocol")
        if any(set(o) != set(METRICS) for o in outs):
            raise ValueError(f"run_eval dict must have exactly the keys {METRICS}")
        if any(isinstance(o[m], bool) or not isinstance(o[m], (int, float)) for o in outs for m in METRICS):
            raise TypeError("run_eval metric values must be numbers (None means the metric was not computed)")
        return {m: [float(o[m]) for o in outs] for m in METRICS}
    if any(isinstance(o, dict) for o in outs):
        raise ValueError("run_eval returned a float for some repeats and a dict for others")
    if list(declared) != ["mean_match"]:
        raise ValueError("a float run_eval gives mean_match only: it cannot claim the per-metric protocol")
    return {"mean_match": [float(o) for o in outs]}


def _read(path: Path) -> tuple[NoiseResult, dict]:
    d = json.loads(path.read_text())
    fields = {k: d[k] for k in ("se", "repeat_means", "seeds", "sd", "mean")}
    extra = {k: d[k] for k in ("se_by_metric", "repeat_values") if k in d}  # absent in pre-16a files
    return NoiseResult(n=len(d["repeat_means"]), **fields, **extra), d.get("protocol", {})


def load_noise(path: Path, expected_meta: dict) -> NoiseResult:
    res, proto = _read(Path(path))
    for k, v in expected_meta.items():
        if k not in proto or proto[k] != v:
            raise NoiseProtocolMismatch(f"noise file protocol differs on {k!r}")
    return res


def measure(run_eval: Callable[[int], float | dict[str, float]], repeats: int = 3, *, seeds: list[int] | None = None,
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
    values = _collect([run_eval(s) for s in seeds], meta.get("metrics", ["mean_match"]))  # all repeats or fail: nothing is written on error
    res = _result(values, seeds)
    for m, se in res.se_by_metric.items():
        if se == 0.0:
            log.warning("all %d repeats identical for %s: noise floor may be underestimated (suspect caching)",
                        len(seeds), m)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.name + ".tmp")
    tmp.write_text(json.dumps({**asdict(res), "protocol": meta, "created": date.today().isoformat()}, indent=2))
    os.replace(tmp, out_path)
    return res
