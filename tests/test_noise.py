import ast
import json
import logging
import math
from pathlib import Path

import pytest

from navigator.config.loader import Budgets, ModelSpec
from navigator.llm import LLM, SpendTracker
from navigator.loop import noise
from navigator.loop.noise import (InsufficientRepeats, InvalidNoise, NoiseProtocolMismatch, NoiseResult, dev_mean_se,
                                  eval_sd, load_noise, measure, se_from_seed_means)

SPEC = ModelSpec(provider="groq", model="m", training_cutoff="2024-06-01",
                 input_usd_per_mtok=1.0, output_usd_per_mtok=2.0)


def test_se_known_values():
    # mean 2, deviations -1,0,1 -> var 1, sd 1, se 1/sqrt(3)
    assert dev_mean_se([1.0, 2.0, 3.0]) == pytest.approx(1 / math.sqrt(3))
    # [0.5,0.7,0.6,0.8]: mean .65, ss = .0225+.0025+.0025+.0225=.05, var .05/3
    assert dev_mean_se([0.5, 0.7, 0.6, 0.8]) == pytest.approx(math.sqrt(0.05 / 3) / 2)


def test_fewer_than_3_repeats_raises():
    with pytest.raises(InsufficientRepeats):
        dev_mean_se([1.0, 2.0])
    with pytest.raises(InsufficientRepeats):
        measure(lambda s: 1.0, repeats=2, out_path=Path("unused.json"))


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_nan_repeat_rejected(bad):
    with pytest.raises(ValueError):
        dev_mean_se([1.0, 2.0, bad])


def test_measure_bypasses_llm_cache(tmp_path):
    """The real path (final review M11): ARC's LLM traffic reaches the host through the LLMShim, which calls
    LLM.complete with use_cache=False itself (D29). Identical requests through a shim whose LLM HAS a disk cache
    must each reach the transport, so repeated noise evaluations are never served from the cache."""
    from navigator.llm_shim import LLMShim
    from tests.test_llm_shim import MODEL, SPEC as SHIM_SPEC, Rec, body, post
    t = Rec()
    llm = LLM(SHIM_SPEC, tracker=SpendTracker(Budgets(per_run_usd=100, per_round_usd=100, total_usd=100)),
              transport=t, cache_dir=tmp_path / "cache", sleep=lambda x: None)
    shim = LLMShim(llm, {MODEL}, "127.0.0.1", 0)
    shim.start()
    vals = iter([0.5, 0.6, 0.7, 0.8])

    def run_eval(seed):
        for _ in range(2):  # identical request each time: a cache would collapse these
            assert post(shim.url, body())[0] == 200
        return next(vals)
    try:
        measure(run_eval, repeats=4, out_path=tmp_path / "noise.json")
    finally:
        shim.stop()
    assert len(t.calls) == 4 * 2


def test_measure_uses_distinct_seeds(tmp_path):
    got = []
    measure(lambda s: got.append(s) or float(len(got)), repeats=3, out_path=tmp_path / "a.json")
    assert got == [1000, 1001, 1002]
    got.clear()
    measure(lambda s: got.append(s) or float(len(got)), repeats=3, seeds=[7, 3, 9], out_path=tmp_path / "b.json")
    assert got == [7, 3, 9]
    with pytest.raises(ValueError):
        measure(lambda s: 1.0, repeats=3, seeds=[1, 1, 2], out_path=tmp_path / "c.json")
    with pytest.raises(ValueError):
        measure(lambda s: 1.0, repeats=3, seeds=[1, 2], out_path=tmp_path / "c.json")


def test_measure_writes_json_atomically_and_resumes_identical_meta(tmp_path):
    p = tmp_path / "runs" / "noise.json"
    meta = {"model": "m", "seeds_per_evaluation": 1}
    vals = iter([0.4, 0.5, 0.6])
    r = measure(lambda s: next(vals), out_path=p, meta=meta)
    d = json.loads(p.read_text())
    assert d["repeat_means"] == [0.4, 0.5, 0.6] and d["seeds"] == [1000, 1001, 1002]
    assert d["protocol"] == {**meta, "noise_definition": "sd_eval_v2", "estimator": "repeats_sd"}
    assert {"se", "sd", "mean", "created"} <= set(d)
    assert not list(p.parent.glob("*.tmp*"))
    r2 = measure(lambda s: pytest.fail("must not re-run"), out_path=p, meta=meta)
    assert r2 == r


def test_measure_refuses_overwrite_different_meta(tmp_path):
    p = tmp_path / "noise.json"
    measure(lambda s: s * 0.001, out_path=p, meta={"model": "a"})
    with pytest.raises(NoiseProtocolMismatch):
        measure(lambda s: s * 0.002, out_path=p, meta={"model": "b"})
    r = measure(lambda s: s * 0.002, out_path=p, meta={"model": "b"}, overwrite=True)
    assert json.loads(p.read_text())["protocol"] == {"model": "b", "noise_definition": "sd_eval_v2",
                                                     "estimator": "repeats_sd"} and r.n == 3


def test_load_noise_protocol_mismatch_raises(tmp_path):
    p = tmp_path / "noise.json"
    measure(lambda s: s * 0.001, out_path=p, meta={"model": "a", "topics": ["x"]})
    assert load_noise(p, {"model": "a"}).n == 3
    with pytest.raises(NoiseProtocolMismatch):
        load_noise(p, {"model": "b"})
    with pytest.raises(NoiseProtocolMismatch):
        load_noise(p, {"missing_key": 1})


def test_se_from_seed_means_known_values():
    # sd of [1,2,3] is 1; averaging 4 seeds per topic -> 1/2
    assert se_from_seed_means([1.0, 2.0, 3.0], 4) == pytest.approx(0.5)
    assert se_from_seed_means([1.0, 2.0, 3.0], 1) == pytest.approx(1.0)


def test_se_from_seed_means_requires_3_values():
    with pytest.raises(InsufficientRepeats):
        se_from_seed_means([1.0, 2.0], 2)
    with pytest.raises(ValueError):
        se_from_seed_means([1.0, 2.0, 3.0], 0)


def test_gate_margin_is_k_times_se():
    r = NoiseResult(se=0.05, repeat_means=[], seeds=[], n=3, sd=0.0, mean=0.0)
    assert r.gate_margin() == pytest.approx(0.1)
    assert r.gate_margin(3.0) == pytest.approx(0.15)


def test_noise_module_does_not_import_judge_or_runner():
    tree = ast.parse(Path(noise.__file__).read_text())
    mods = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            mods += [a.name for a in n.names]
        elif isinstance(n, ast.ImportFrom):
            mods.append(n.module or "")
            mods += [f"{n.module}.{a.name}" for a in n.names]
    assert not [m for m in mods if "judge" in m or "arc_runner" in m or "navigator.systems" in m]


def test_zero_variance_repeats_gives_zero_se_and_warning(tmp_path, caplog):
    with caplog.at_level(logging.WARNING):
        r = measure(lambda s: 0.5, out_path=tmp_path / "n.json")
    assert r.se == 0.0
    assert "noise floor" in caplog.text


METRICS3 = ("mean_match", "false_gap_rate", "specificity")


def _dict_eval(rows):
    it = iter(rows)
    return lambda s: dict(zip(METRICS3, next(it)))


def test_noise_per_metric_se_and_zero_se_invalid(tmp_path):
    p = tmp_path / "noise.json"
    meta = {"m": 1, "metrics": list(METRICS3)}
    r = measure(_dict_eval([(1.0, 0.1, 0.5), (2.0, 0.2, 0.7), (3.0, 0.3, 0.6)]), out_path=p, meta=meta)
    assert r.se == pytest.approx(1.0) and r.repeat_means == [1.0, 2.0, 3.0]  # sd_eval of [1, 2, 3] (Task 20)
    assert r.se_by_metric["mean_match"] == r.se
    assert r.se_by_metric["false_gap_rate"] == pytest.approx(eval_sd([0.1, 0.2, 0.3]))
    assert r.se_by_metric["specificity"] == pytest.approx(eval_sd([0.5, 0.7, 0.6]))
    d = json.loads(p.read_text())
    assert d["repeat_values"]["specificity"] == [0.5, 0.7, 0.6] and set(d["se_by_metric"]) == set(METRICS3)
    assert load_noise(p, meta) == r
    r.check_valid(METRICS3)
    # one flat metric (zero SE) makes the whole record invalid for the gate
    z = measure(_dict_eval([(1.0, 0.1, 0.5), (2.0, 0.1, 0.7), (3.0, 0.1, 0.6)]), out_path=tmp_path / "z.json",
                meta={"metrics": list(METRICS3)})
    assert z.se_by_metric["false_gap_rate"] == 0.0
    with pytest.raises(InvalidNoise):
        z.check_valid(METRICS3)
    z.check_valid(("mean_match",))  # only the metrics actually used are checked


@pytest.mark.parametrize("bad", [{"mean_match": 1.0}, {"mean_match": 1.0, "false_gap_rate": 0.1,
                                 "specificity": None}, {**dict.fromkeys(METRICS3, 0.1), "extra": 0.2}])
def test_noise_dict_run_eval_must_have_exactly_the_metrics(tmp_path, bad):
    with pytest.raises((ValueError, TypeError)):
        measure(lambda s: dict(bad), out_path=tmp_path / "n.json", meta={"metrics": list(METRICS3)})
    assert not (tmp_path / "n.json").exists()


def test_noise_mixed_float_and_dict_rejected(tmp_path):
    vals = iter([0.5, dict.fromkeys(METRICS3, 0.5), 0.7])
    with pytest.raises(ValueError):
        measure(lambda s: next(vals), out_path=tmp_path / "n.json", meta={"metrics": list(METRICS3)})


def test_noise_backward_compatible_with_float_run_eval(tmp_path):
    p = tmp_path / "noise.json"
    vals = iter([0.4, 0.5, 0.6])
    r = measure(lambda s: next(vals), out_path=p)
    assert r.se_by_metric == {"mean_match": r.se}
    assert r.repeat_values == {"mean_match": [0.4, 0.5, 0.6]}
    r.check_valid(("mean_match",))
    with pytest.raises(InvalidNoise):  # a float-only record cannot vouch for the secondary metrics
        r.check_valid(METRICS3)
    # a file written before per-metric records existed still loads, as mean_match only
    d = json.loads(p.read_text())
    del d["se_by_metric"], d["repeat_values"]
    p.write_text(json.dumps(d))
    old = load_noise(p, {})
    assert old.se_by_metric == {"mean_match": old.se} and old == r


@pytest.mark.parametrize("se", [0.0, -0.1, math.nan, math.inf])
def test_check_valid_rejects_bad_se(se):
    r = NoiseResult(se=se, repeat_means=[], seeds=[], n=3, sd=0.0, mean=0.0)
    with pytest.raises(InvalidNoise):
        r.check_valid(("mean_match",))


def test_noise_protocol_includes_metric_names(tmp_path):
    full = {"metrics": list(METRICS3)}
    with pytest.raises(ValueError):  # dict results need the metric names declared in the protocol
        measure(_dict_eval([(1, .1, .5), (2, .2, .7), (3, .3, .6)]), out_path=tmp_path / "a.json")
    with pytest.raises(ValueError):  # a float run_eval cannot claim the three-metric protocol
        measure(lambda s: 0.5, out_path=tmp_path / "b.json", meta=full)
    with pytest.raises(ValueError):
        measure(lambda s: 0.5, out_path=tmp_path / "b.json", meta={"metrics": ["specificity"]})
    measure(_dict_eval([(1, .1, .5), (2, .2, .7), (3, .3, .6)]), out_path=tmp_path / "c.json", meta=full)
    assert json.loads((tmp_path / "c.json").read_text())["protocol"]["metrics"] == list(METRICS3)
    assert not (tmp_path / "a.json").exists() and not (tmp_path / "b.json").exists()


def test_float_only_noise_file_not_resumed_for_dict_protocol(tmp_path):
    p = tmp_path / "noise.json"
    base = {"agent_model": "m", "topics": ["ML01"]}
    measure(lambda s: s * 0.001, out_path=p, meta=base)  # float-only, written without metric names
    with pytest.raises(NoiseProtocolMismatch):
        measure(_dict_eval([(1, .1, .5), (2, .2, .7), (3, .3, .6)]), out_path=p,
                meta={**base, "metrics": list(METRICS3)})
    with pytest.raises(NoiseProtocolMismatch):
        load_noise(p, {**base, "metrics": list(METRICS3)})


# ---------------- Task 20: the gate's noise is the sd of ONE evaluation (sd_eval_v2) ----------------

def test_eval_sd_known_values():
    from navigator.loop.noise import eval_sd
    # mean 2, deviations -1,0,1 -> var 1 -> sd 1 (NOT 1/sqrt(3): that is the SE of the average of the 3 repeats)
    assert eval_sd([1.0, 2.0, 3.0]) == pytest.approx(1.0)
    # [0.5,0.7,0.6,0.8]: mean .65, ss .05, var .05/3 -> sd sqrt(.05/3) = 0.1291
    assert eval_sd([0.5, 0.7, 0.6, 0.8]) == pytest.approx(math.sqrt(0.05 / 3))
    with pytest.raises(InsufficientRepeats):
        eval_sd([1.0, 2.0])
    for bad in (math.nan, math.inf):
        with pytest.raises(ValueError):
            eval_sd([1.0, 2.0, bad])


def test_measure_stores_sd_eval_not_se_of_mean(tmp_path):
    r = measure(_dict_eval([(1.0, 0.1, 0.5), (2.0, 0.2, 0.7), (3.0, 0.3, 0.6)]), out_path=tmp_path / "n.json",
                meta={"metrics": list(METRICS3)})
    want = {"mean_match": 1.0, "false_gap_rate": 0.1, "specificity": 0.1}  # sample sd of each column
    for m, v in want.items():
        assert r.se_by_metric[m] == pytest.approx(v) and r.sd_eval_by_metric[m] == pytest.approx(v)
    assert r.se == pytest.approx(1.0) and r.gate_margin(2.0) == pytest.approx(2.0)
    assert r.se != pytest.approx(dev_mean_se([1.0, 2.0, 3.0]))
    assert r.definition == "sd of one full gate-protocol evaluation"


def test_noise_file_records_definition_and_estimator(tmp_path):
    from navigator.loop.noise import measure_from_single_seed_runs
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    measure(_dict_eval([(1.0, 0.1, 0.5), (2.0, 0.2, 0.7), (3.0, 0.3, 0.6)]), out_path=a,
            meta={"metrics": list(METRICS3)})
    measure_from_single_seed_runs(_dict_eval([(1.0, 0.1, 0.5), (2.0, 0.2, 0.7), (3.0, 0.3, 0.6)]),
                                  seeds=[2000, 2001, 2002], seeds_per_evaluation=2, out_path=b,
                                  meta={"metrics": list(METRICS3), "seeds_per_evaluation": 2})
    da, db = json.loads(a.read_text()), json.loads(b.read_text())
    for d in (da, db):
        assert d["definition"] == "sd of one full gate-protocol evaluation"
        assert d["protocol"]["noise_definition"] == "sd_eval_v2"
        assert set(d["sd_eval_by_metric"]) == set(METRICS3) and d["sd_eval_by_metric"] == d["se_by_metric"]
    assert da["estimator"] == da["protocol"]["estimator"] == "repeats_sd"
    assert db["estimator"] == db["protocol"]["estimator"] == "single_seed_sd_over_sqrt_k"
    assert set(da) == set(db)  # same file format for both estimators


def test_single_seed_estimator_matches_sd_over_sqrt_k(tmp_path):
    from navigator.loop.noise import measure_from_single_seed_runs
    # per-seed dev means [0.2, 0.4, 0.6]: sd 0.2; the gate averages k=4 seeds -> 0.2 / 2 = 0.1
    # false gap [0.1, 0.1, 0.4]: mean .2, ss .01+.01+.04=.06, var .03, sd .17320 -> /2 = .08660
    # specificity [0.5, 0.9, 0.7]: sd 0.2 -> 0.1
    r = measure_from_single_seed_runs(_dict_eval([(0.2, 0.1, 0.5), (0.4, 0.1, 0.9), (0.6, 0.4, 0.7)]),
                                      seeds=[2000, 2001, 2002], seeds_per_evaluation=4, out_path=tmp_path / "n.json",
                                      meta={"metrics": list(METRICS3), "seeds_per_evaluation": 4})
    assert r.se_by_metric["mean_match"] == pytest.approx(0.1) and r.se == pytest.approx(0.1)
    assert r.se_by_metric["false_gap_rate"] == pytest.approx(math.sqrt(0.03) / 2)
    assert r.se_by_metric["specificity"] == pytest.approx(0.1)
    assert r.sd_eval_by_metric == r.se_by_metric and r.gate_margin(2.0) == pytest.approx(0.2)
    with pytest.raises(ValueError):  # the protocol's seeds_per_evaluation must be the k used here
        measure_from_single_seed_runs(_dict_eval([(0.2, 0.1, 0.5)] * 3), seeds=[2000, 2001, 2002],
                                      seeds_per_evaluation=4, out_path=tmp_path / "m.json",
                                      meta={"metrics": list(METRICS3), "seeds_per_evaluation": 2})


def test_single_seed_seeds_disjoint_from_loop_seeds(tmp_path):
    from navigator.loop.noise import DEFAULT_SINGLE_SEEDS, measure_from_single_seed_runs
    assert DEFAULT_SINGLE_SEEDS == [2000, 2001, 2002, 2003, 2004]
    got = []

    def one(seed):
        got.append(seed)
        return dict(zip(METRICS3, (0.1 * len(got), 0.05 * len(got), 0.2 * len(got))))

    meta = {"metrics": list(METRICS3), "seeds_per_evaluation": 2}
    r = measure_from_single_seed_runs(one, seeds_per_evaluation=2, out_path=tmp_path / "n.json", meta=meta)
    assert got == DEFAULT_SINGLE_SEEDS and r.seeds == DEFAULT_SINGLE_SEEDS and r.n == 5
    for bad in ([0, 2000, 2001], [2000, 2001, 1]):  # the loop evaluates seeds range(seeds_per_evaluation)
        with pytest.raises(ValueError):
            measure_from_single_seed_runs(one, seeds=bad, seeds_per_evaluation=2, out_path=tmp_path / "x.json",
                                          meta=meta)
    with pytest.raises(InsufficientRepeats):
        measure_from_single_seed_runs(one, seeds=[2000, 2001], seeds_per_evaluation=2,
                                      out_path=tmp_path / "x.json", meta=meta)
    assert not (tmp_path / "x.json").exists()


def test_zero_sd_any_metric_still_invalid(tmp_path):
    from navigator.loop.noise import measure_from_single_seed_runs
    flat = [(1.0, 0.1, 0.5), (2.0, 0.1, 0.7), (3.0, 0.1, 0.6)]  # false gap rate identical in every repeat
    a = measure(_dict_eval(flat), out_path=tmp_path / "a.json", meta={"metrics": list(METRICS3)})
    b = measure_from_single_seed_runs(_dict_eval(flat), seeds=[2000, 2001, 2002], seeds_per_evaluation=2,
                                      out_path=tmp_path / "b.json", meta={"metrics": list(METRICS3)})
    for r in (a, b):
        assert r.se_by_metric["false_gap_rate"] == 0.0 == r.sd_eval_by_metric["false_gap_rate"]
        with pytest.raises(InvalidNoise):
            r.check_valid(METRICS3)


# ---------------- Task 21 Group A ----------------

def test_A5_measure_checks_meta_seeds_per_evaluation(tmp_path):
    with pytest.raises(ValueError, match="seeds_per_evaluation"):
        measure(lambda s: pytest.fail("no evaluation before the check"), out_path=tmp_path / "n.json",
                meta={"seeds_per_evaluation": 3}, seeds_per_evaluation=2)
    vals = iter([0.4, 0.5, 0.6])
    assert measure(lambda s: next(vals), out_path=tmp_path / "m.json", meta={"seeds_per_evaluation": 3},
                   seeds_per_evaluation=3).n == 3


def test_A7_meta_json_normalised_tuples_and_int_keys_resume(tmp_path):
    p = tmp_path / "n.json"
    vals = iter([0.4, 0.5, 0.6])
    meta = {"topics": ("ML01", "ML02"), "by_id": {1: "x"}}
    r = measure(lambda s: next(vals), out_path=p, meta=meta)
    r2 = measure(lambda s: pytest.fail("identical meta must resume"), out_path=p, meta=meta)
    assert r2 == r
    assert load_noise(p, meta).n == 3


def test_A7_non_serialisable_meta_fails_before_any_evaluation(tmp_path):
    calls = []
    with pytest.raises(TypeError):
        measure(lambda s: calls.append(s) or 0.5, out_path=tmp_path / "n.json", meta={"x": object()})
    assert calls == []


@pytest.mark.parametrize("bad", [math.nan, math.inf, {"mean_match": 1.0, "false_gap_rate": math.nan,
                                                       "specificity": 0.5}])
def test_A7_nan_from_run_eval_fails_fast(bad, tmp_path):
    calls = []

    def run(s):
        calls.append(s)
        return bad

    meta = {"metrics": ["mean_match", "false_gap_rate", "specificity"]} if isinstance(bad, dict) else None
    with pytest.raises(ValueError, match="non-finite"):
        measure(run, out_path=tmp_path / "n.json", meta=meta)
    assert len(calls) == 1  # no second (paid) evaluation after the NaN


def test_A7_resume_compares_repeats_and_seeds(tmp_path):
    p = tmp_path / "n.json"
    measure(lambda s: s * 0.001, repeats=3, out_path=p, meta={"m": 1})
    with pytest.raises(NoiseProtocolMismatch):
        measure(lambda s: s * 0.001, repeats=4, out_path=p, meta={"m": 1})
    with pytest.raises(NoiseProtocolMismatch):
        measure(lambda s: s * 0.001, repeats=3, seeds=[5, 6, 7], out_path=p, meta={"m": 1})
    r = measure(lambda s: s * 0.001, repeats=4, out_path=p, meta={"m": 1}, overwrite=True)
    assert r.n == 4 and json.loads(p.read_text())["seeds"] == [1000, 1001, 1002, 1003]


def test_A7_overwrite_identical_meta_remeasures(tmp_path):
    p = tmp_path / "n.json"
    measure(lambda s: s * 0.001, out_path=p, meta={"m": 1})
    calls = []
    r = measure(lambda s: calls.append(s) or s * 0.002, out_path=p, meta={"m": 1}, overwrite=True)
    assert len(calls) == 3 and r.mean == pytest.approx(1001 * 0.002)
