"""Noise floor for the keep/revert gate (spec section 7 rev 2, decisions.md D44, D47, D64).

A change is kept only if the dev mean rises by more than k (2) x the noise of the dev mean, estimated from >= 3
repeats of the UNCHANGED agent. The gate compares TWO SINGLE evaluations (before and after, each a full
gate-protocol dev evaluation that averages seeds_per_evaluation seeds per topic), so the noise it needs is sd_eval:
the sample sd (ddof=1) of the dev means of independent repeats of ONE full evaluation (noise_definition
"sd_eval_v2"). It is NOT the SE of the average of the repeats (sd / sqrt(n), dev_mean_se): at n = 3 that made the
threshold 2 x SE = 1.15 sd_eval = 0.82 sigma of the before/after difference (sd sqrt(2) sd_eval), about a 21%
one-sided false-keep chance per attempt. With 2 x sd_eval the threshold is 1.41 sigma of the difference, about 8%
per attempt, compounding over up to 5 rounds; with 5 repeats the sd estimate still has about 35% relative error,
with 3 about 50%. Files written before this fix lack noise_definition and are refused (NoiseProtocolMismatch).
With an ESTIMATED sd (the real case) the per-attempt false-keep rate is about 14.7% at n=3, 11.6% at n=5 and 9.6% at
n=10 (scripts/false_keep_sim.py, decision D96; normal noise, independent evaluations). Attempts are correlated: the sd is
measured once and one `before` is reused until a keep, so the chance of at least one false keep in 5 null attempts is
about 35.0% at n=3, 30.3% at n=5 and 27.1% at n=10. The older 24% and 34% are the KNOWN-sd values (shared before,
independent attempts) and understate the estimated-sd case.
The protocol also binds the measured agent (Task 21 A1): c_yaml_sha256 and state_sha256 (start state;
deps.agent_state_meta); the gate refuses noise measured on another agent state.

Two estimators write the same file format (`estimator` recorded in the file and its protocol):
- measure ("repeats_sd"): run_eval(seed) is one FULL gate-protocol evaluation; noise = eval_sd(repeat dev means).
- measure_from_single_seed_runs ("single_seed_sd_over_sqrt_k"): one seed per full dev evaluation (default seeds
  2000-2004, never the loop's seeds range(seeds_per_evaluation)); noise = se_from_seed_means(.., k), the sd of a
  k-seed average estimated from single-seed evaluations.
Either way every evaluation must go through the LLM shim with use_cache=False (D29); a cached run would give
identical repeats and a noise floor of zero. This module never imports the judge or the ARC runner.

The JSON/field names `se` and `se_by_metric` are kept for compatibility: they hold the GATE noise (sd_eval), also
stored as `sd_eval_by_metric`, with `definition` "sd of one full gate-protocol evaluation".

`run_eval` may return a float (the dev mean match score) or a dict with exactly the keys in METRICS;
then meta must declare `"metrics": list(METRICS)` (so a float-only file with otherwise equal meta is a
different protocol and is never resumed for it), and every metric's repeat values and gate noise are stored
(`se_by_metric`), and `.se` stays the mean_match gate noise.
A zero noise is recorded (with a warning); the gate refuses it through `check_valid` (InvalidNoise).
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
NOISE_DEFINITION = "sd_eval_v2"
DEFINITION_TEXT = "sd of one full gate-protocol evaluation"
REPEATS_SD, SINGLE_SEED = "repeats_sd", "single_seed_sd_over_sqrt_k"
DEFAULT_SINGLE_SEEDS = [2000 + i for i in range(5)]  # disjoint from the loop's seeds range(seeds_per_evaluation)
METRICS = ("mean_match", "false_gap_rate", "specificity")
GUARD_METRICS = (*METRICS, "real_screen_recall")  # protocol metrics when real_label_guard is on


class InsufficientRepeats(ValueError):
    pass


class NoiseProtocolMismatch(RuntimeError):
    pass


class InvalidNoise(ValueError):
    """An SE that is <= 0, NaN, infinite or missing: the gate must refuse it, never pass any gain."""


@dataclass
class NoiseResult:
    se: float  # GATE noise of mean_match (sd_eval); the name is kept for file compatibility
    repeat_means: list[float]
    seeds: list[int]
    n: int
    sd: float
    mean: float
    se_by_metric: dict[str, float] = field(default_factory=dict)  # empty: filled as {"mean_match": se}
    repeat_values: dict[str, list[float]] = field(default_factory=dict)
    sd_eval_by_metric: dict[str, float] = field(default_factory=dict)  # == se_by_metric, named for what it is
    definition: str = DEFINITION_TEXT
    estimator: str = REPEATS_SD

    def __post_init__(self) -> None:
        self.se_by_metric = self.se_by_metric or {"mean_match": self.se}
        self.repeat_values = self.repeat_values or {"mean_match": list(self.repeat_means)}
        self.sd_eval_by_metric = self.sd_eval_by_metric or dict(self.se_by_metric)

    def check_valid(self, metrics: Iterable[str]) -> None:
        for m in metrics:
            se = self.se_by_metric.get(m)
            if se is None or not math.isfinite(se) or se <= 0:
                raise InvalidNoise(f"noise SE for {m!r} is missing, zero, negative or non-finite")

    def gate_margin(self, k: float = 2.0) -> float:
        return k * self.se  # k x sd_eval of mean_match


def _sd(values: list[float]) -> float:
    if any(not math.isfinite(v) for v in values):
        raise ValueError("non-finite repeat mean")
    if len(values) < MIN_REPEATS:
        raise InsufficientRepeats(f"need at least {MIN_REPEATS} repeats, got {len(values)}")
    return statistics.stdev(values)


def eval_sd(repeat_means: list[float]) -> float:
    """sd_eval: sample sd (ddof=1) of the dev means of >= 3 independent repeats of ONE full gate-protocol
    evaluation. This is the gate's noise."""
    return _sd(repeat_means)


def dev_mean_se(repeat_means: list[float]) -> float:
    """SE of the AVERAGE of the n repeats (sd / sqrt(n)). NOT used by the gate: the gate compares two single
    evaluations, whose noise is eval_sd."""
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


def _result(values: dict[str, list[float]], seeds: list[int], noise_fn: Callable[[list[float]], float],
            estimator: str) -> NoiseResult:
    means = values["mean_match"]
    noise = {m: noise_fn(v) for m, v in values.items()}
    return NoiseResult(se=noise["mean_match"], repeat_means=list(means), seeds=list(seeds), n=len(means),
                       sd=statistics.stdev(means), mean=statistics.fmean(means), se_by_metric=noise,
                       repeat_values=values, sd_eval_by_metric=dict(noise), estimator=estimator)


def _collect(outs: list, declared: list) -> dict[str, list[float]]:
    if list(declared) not in (["mean_match"], list(METRICS), list(GUARD_METRICS)):
        raise ValueError(f"protocol metrics must be ['mean_match'], {list(METRICS)} or {list(GUARD_METRICS)}, "
                         f"got {declared}")
    if all(isinstance(o, dict) for o in outs):
        if list(declared) == ["mean_match"]:
            raise ValueError(f"dict results need meta['metrics'] == {list(METRICS)} in the protocol")
        keys = tuple(declared)
        if any(set(o) != set(keys) for o in outs):
            raise ValueError(f"run_eval dict must have exactly the keys {keys}")
        if any(isinstance(o[m], bool) or not isinstance(o[m], (int, float)) for o in outs for m in keys):
            raise TypeError("run_eval metric values must be numbers (None means the metric was not computed)")
        return {m: [float(o[m]) for o in outs] for m in keys}
    if any(isinstance(o, dict) for o in outs):
        raise ValueError("run_eval returned a float for some repeats and a dict for others")
    if list(declared) != ["mean_match"]:
        raise ValueError("a float run_eval gives mean_match only: it cannot claim the per-metric protocol")
    return {"mean_match": [float(o) for o in outs]}


def _read(path: Path) -> tuple[NoiseResult, dict]:
    d = json.loads(path.read_text())
    fields = {k: d[k] for k in ("se", "repeat_means", "seeds", "sd", "mean")}
    extra = {k: d[k] for k in ("se_by_metric", "repeat_values", "sd_eval_by_metric", "definition", "estimator")
             if k in d}  # absent in older files (which load_noise refuses anyway: no noise_definition)
    return NoiseResult(n=len(d["repeat_means"]), **fields, **extra), d.get("protocol", {})


def load_noise(path: Path, expected_meta: dict) -> NoiseResult:
    """Refuses (NoiseProtocolMismatch) a file from another protocol, and any file whose noise_definition is not
    sd_eval_v2 (an old sd/sqrt(n) file must never reach the gate)."""
    res, proto = _read(Path(path))
    if proto.get("noise_definition") != NOISE_DEFINITION:
        raise NoiseProtocolMismatch(f"{path} was not computed as {NOISE_DEFINITION} (sd of one evaluation): "
                                    "measure the noise floor again")
    for k, v in _json_norm(expected_meta).items():
        if k == "real_label_guard":
            continue  # compared below with absent == off
        if k not in proto or proto[k] != v:
            raise NoiseProtocolMismatch(f"noise file protocol differs on {k!r}")
    if bool(proto.get("real_label_guard", False)) != bool(expected_meta.get("real_label_guard", False)):
        raise NoiseProtocolMismatch("noise file protocol differs on 'real_label_guard'")  # absent == off
    return res


def _json_norm(meta: dict | None) -> dict:
    """meta as it reads back from the file (tuples become lists, int keys strings). A non-serialisable meta raises
    TypeError here, before any paid evaluation."""
    return json.loads(json.dumps(dict(meta or {}), allow_nan=False))


def _finite_out(out, seed: int):
    """Fail fast on a NaN/inf repeat value, before the next (paid) evaluation runs."""
    vals = out.values() if isinstance(out, dict) else [out]
    if any(isinstance(v, (int, float)) and not isinstance(v, bool) and not math.isfinite(v) for v in vals):
        raise ValueError(f"run_eval returned a non-finite value for seed {seed}: {out!r}")
    return out


def stored_protocol(meta: dict | None, estimator: str) -> dict:
    """The protocol as written to the file: the caller's meta plus noise_definition and estimator."""
    meta = _json_norm(meta)
    if meta.get("noise_definition", NOISE_DEFINITION) != NOISE_DEFINITION:
        raise ValueError(f"noise_definition must be {NOISE_DEFINITION!r}")
    return {**meta, "noise_definition": NOISE_DEFINITION, "estimator": estimator}


def _check_seeds(seeds: list[int]) -> None:
    if len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be distinct")
    if len(seeds) < MIN_REPEATS:
        raise InsufficientRepeats(f"need at least {MIN_REPEATS} repeats, got {len(seeds)}")


def _measure(run, seeds: list[int], out_path: Path, proto: dict, overwrite: bool, noise_fn, estimator: str):
    out_path = Path(out_path)
    if out_path.exists() and not overwrite:
        res, old = _read(out_path)
        if old == proto and res.seeds == list(seeds):
            return res  # resume: identical protocol and seeds (so the same n), nothing re-run
        raise NoiseProtocolMismatch(f"{out_path} exists for a different protocol or seeds; pass overwrite=True")
    outs = [_finite_out(run(s), s) for s in seeds]
    values = _collect(outs, proto.get("metrics", ["mean_match"]))  # all or fail: nothing written
    res = _result(values, seeds, noise_fn, estimator)
    for m, v in res.se_by_metric.items():
        if v == 0.0:
            log.warning("all %d repeats identical for %s: noise floor may be underestimated (suspect caching)",
                        len(seeds), m)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.name + ".tmp")
    tmp.write_text(json.dumps({**asdict(res), "protocol": proto, "created": date.today().isoformat()}, indent=2))
    os.replace(tmp, out_path)
    return res


def measure(run_eval: Callable[[int], float | dict[str, float]], repeats: int = 3, *, seeds: list[int] | None = None,
            out_path: Path = Path("runs/noise.json"), meta: dict | None = None,
            overwrite: bool = False, seeds_per_evaluation: int | None = None) -> NoiseResult:
    """Estimator "repeats_sd": run_eval(seed) is one FULL gate-protocol evaluation; noise = eval_sd per metric.
    seeds_per_evaluation: the seeds each run_eval averages; when given it must equal meta['seeds_per_evaluation'].
    overwrite=True always re-measures, even for an identical protocol."""
    if seeds_per_evaluation is not None and (meta or {}).get("seeds_per_evaluation",
                                                             seeds_per_evaluation) != seeds_per_evaluation:
        raise ValueError("meta['seeds_per_evaluation'] differs from the seeds each repeat evaluates")
    proto = stored_protocol(meta, REPEATS_SD)
    seeds = list(seeds) if seeds is not None else [1000 + i for i in range(repeats)]
    if len(seeds) != repeats:
        raise ValueError("need one seed per repeat")
    _check_seeds(seeds)
    return _measure(run_eval, seeds, out_path, proto, overwrite, eval_sd, REPEATS_SD)


def measure_from_single_seed_runs(run_eval_one_seed: Callable[[int], float | dict[str, float]],
                                  seeds: list[int] | None = None, seeds_per_evaluation: int | None = None, *,
                                  out_path: Path = Path("runs/noise.json"), meta: dict | None = None,
                                  overwrite: bool = False) -> NoiseResult:
    """Estimator "single_seed_sd_over_sqrt_k": run_eval_one_seed(seed) is one full dev evaluation with ONE seed per
    topic; noise = se_from_seed_means(per-seed dev means, seeds_per_evaluation) per metric. Seeds default to
    DEFAULT_SINGLE_SEEDS and may never be one of the loop's seeds range(seeds_per_evaluation)."""
    if type(seeds_per_evaluation) is not int or seeds_per_evaluation < 1:
        raise ValueError("seeds_per_evaluation must be an int >= 1")
    if (meta or {}).get("seeds_per_evaluation", seeds_per_evaluation) != seeds_per_evaluation:
        raise ValueError("meta['seeds_per_evaluation'] differs from the k this estimate divides by")
    proto = stored_protocol(meta, SINGLE_SEED)
    seeds = list(seeds) if seeds is not None else list(DEFAULT_SINGLE_SEEDS)
    if clash := sorted(set(seeds) & set(range(seeds_per_evaluation))):
        raise ValueError(f"seeds {clash} are the loop's evaluation seeds: noise seeds must be disjoint")
    _check_seeds(seeds)
    return _measure(run_eval_one_seed, seeds, out_path, proto, overwrite,
                    lambda v: se_from_seed_means(v, seeds_per_evaluation), SINGLE_SEED)
