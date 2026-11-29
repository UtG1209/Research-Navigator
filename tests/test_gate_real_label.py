"""Task 5 (rev 3): optional real-label screening recall guard in the gate."""
import json
import math

import pytest

from navigator.config.loader import LoopConfig
from navigator.loop import gate
from navigator.loop.gate import REAL_RECALL_WORSE, VOCABULARY, decide, load_gate_noise, not_computed
from navigator.loop.noise import NoiseProtocolMismatch, NoiseResult, measure
from navigator.loop.regress import SuiteResult
from navigator.types import Scores

SE = {"mean_match": 0.25, "false_gap_rate": 0.125, "specificity": 0.0625, "real_screen_recall": 0.125}
OK = SuiteResult(passed=True, failed=[], n_cases=3)
EMPTY = SuiteResult(passed=True, failed=[], n_cases=0)
M3 = ("mean_match", "false_gap_rate", "specificity")


def nz(**se):
    s = {**SE, **se}
    return NoiseResult(se=s["mean_match"], repeat_means=[], seeds=[], n=3, sd=0.0, mean=0.0, se_by_metric=s)


def nz3():
    return NoiseResult(se=0.25, repeat_means=[], seeds=[], n=3, sd=0.0, mean=0.0,
                       se_by_metric={m: SE[m] for m in M3})


def sc(mm=1.0, fgr=0.25, sp=0.5, rec=None):
    return Scores(n_gaps=10, n_failed=0, mean_match=mm, false_gap_rate=fgr, specificity=sp, real_screen_recall=rec)


def run(after=None, before=None, suite=OK, human="approve", guard=None, rec=(0.5, 0.5), nz=None, **kw):
    kw.setdefault("expected_cases", suite.n_cases)
    if guard is not None:
        kw["real_label_guard"] = guard
    b = before or sc(rec=rec[0])
    a = after or sc(mm=1.6, rec=rec[1])
    return decide(b, a, nz or globals()['nz'](), suite, human, **kw)


# Literal outputs of the pre-change decide() for these inputs (captured before the edit).
_D = {"k": 2.0, "se_by_metric": {m: SE[m] for m in M3}}
_PASS = {"false_gap_rate_worsening": 0.0, "false_gap_rate_margin": 0.25, "specificity_worsening": -0.0,
         "specificity_margin": 0.125}
OLD = [  # (kwargs, keep, reasons, checks, needs_human, gain, margin, details)
    ({}, True, ["all checks passed and human approved"],
     dict(main_gain=True, false_gap_rate=True, specificity=True, regression=True, human=True), False,
     0.6000000000000001, 0.5, {**_D, "gain": 0.6000000000000001, "margin": 0.5, **_PASS}),
    ({"human": None}, False, ["awaiting human decision"],
     dict(main_gain=True, false_gap_rate=True, specificity=True, regression=True, human=False), True,
     0.6000000000000001, 0.5, {**_D, "gain": 0.6000000000000001, "margin": 0.5, **_PASS}),
    ({"human": "veto"}, False, ["human vetoed"],
     dict(main_gain=True, false_gap_rate=True, specificity=True, regression=True, human=False), False,
     0.6000000000000001, 0.5, {**_D, "gain": 0.6000000000000001, "margin": 0.5, **_PASS}),
    ({"after": sc(mm=1.5)}, False, ["main score did not rise beyond noise"],
     dict(main_gain=False, false_gap_rate=True, specificity=True, regression=True, human=True), False,
     0.5, 0.5, {**_D, "gain": 0.5, "margin": 0.5, **_PASS}),
    ({"after": sc(mm=1.6, sp=0.0)}, False, ["specificity got worse beyond noise"],
     dict(main_gain=True, false_gap_rate=True, specificity=False, regression=True, human=True), False,
     0.6000000000000001, 0.5, {**_D, "gain": 0.6000000000000001, "margin": 0.5, **_PASS,
                               "specificity_worsening": 0.5}),
    ({"after": sc(mm=None, fgr=None, sp=None)}, False,
     ["metric not computed: mean match", "metric not computed: false gap rate", "metric not computed: specificity"],
     dict(main_gain=False, false_gap_rate=False, specificity=False, regression=True, human=True), False,
     None, None, {**_D, "gain": None, "margin": None}),
    ({"suite": EMPTY}, False, ["regression suite is empty after round one"],
     dict(main_gain=True, false_gap_rate=True, specificity=True, regression=False, human=True), False,
     0.6000000000000001, 0.5, {**_D, "gain": 0.6000000000000001, "margin": 0.5, **_PASS}),
]


@pytest.mark.parametrize("guard", [None, False])
@pytest.mark.parametrize("row", OLD, ids=range(len(OLD)))
def test_guard_off_identical_to_old_behaviour(row, guard):
    kw, keep, reasons, checks, needs, gain, margin, details = row
    kw.setdefault("nz", nz3())
    d = run(guard=guard, rec=(0.9, 0.0), **kw)  # a recall collapse is invisible with the guard off
    assert (d.keep, d.reasons, d.checks, d.needs_human, d.gain, d.margin) == (keep, reasons, checks, needs, gain,
                                                                              margin)
    assert d.details_scoring_side == details and list(d.checks) == list(checks)


def test_guard_on_recall_drop_beyond_noise_fails():
    d = run(guard=True, rec=(0.75, 0.5))  # fall 0.25 == 2 * 0.125: a tie counts as worse
    assert not d.keep and d.checks["real_screen_recall"] is False and REAL_RECALL_WORSE in d.reasons
    assert d.details_scoring_side["real_screen_recall_worsening"] == 0.25
    assert d.details_scoring_side["real_screen_recall_margin"] == 0.25
    assert run(guard=True, rec=(0.75, 0.0)).checks["real_screen_recall"] is False


def test_guard_on_drop_within_noise_or_rise_passes():
    assert run(guard=True, rec=(0.75, 0.5 + 1e-6)).keep
    assert run(guard=True, rec=(0.5, 0.9)).keep and run(guard=True, rec=(0.5, 0.5)).keep


@pytest.mark.parametrize("rec", [(None, 0.5), (0.5, None), (math.nan, 0.5), (0.5, math.inf)])
def test_guard_on_missing_or_nonfinite_fails_closed(rec):
    d = run(guard=True, rec=rec)
    assert not d.keep and d.checks["real_screen_recall"] is False
    assert not_computed("real_screen_recall") in d.reasons and REAL_RECALL_WORSE not in d.reasons


def test_vocabulary_has_new_strings_without_digits():
    assert REAL_RECALL_WORSE == "real-label screening recall got worse beyond noise"
    assert {REAL_RECALL_WORSE, not_computed("real_screen_recall")} <= VOCABULARY
    assert not any(c.isdigit() for r in VOCABULARY for c in r)
    d = run(guard=True, rec=(0.9, 0.0))
    assert all(r in VOCABULARY for r in gate.improver_safe_reasons(d))


def test_guard_on_needs_recall_noise():
    n = nz()
    del n.se_by_metric["real_screen_recall"]
    with pytest.raises(gate.InvalidNoise):
        decide(sc(rec=0.5), sc(mm=1.6, rec=0.5), n, OK, "approve", expected_cases=3, real_label_guard=True)
    decide(sc(), sc(mm=1.6), n, OK, "approve", expected_cases=3)  # guard off: not required


def test_loopconfig_default_off():
    assert LoopConfig().real_label_guard is False and LoopConfig(real_label_guard=True).real_label_guard


META = {"agent_model": "m", "seeds_per_evaluation": 3, "topics": ["ML01"], "config_hash": "c",
        "judge_prompt_sha256": "j", "metrics": list(M3), "c_yaml_sha256": "cy", "state_sha256": "s0",
        "lessons_manifest_sha256": "lm"}
GMETA = {**META, "metrics": [*M3, "real_screen_recall"], "real_label_guard": True}


def _rows(metrics):
    it = iter([(1.0, 0.1, 0.5, 0.4), (2.0, 0.2, 0.7, 0.6), (3.0, 0.3, 0.6, 0.5)])
    return lambda s: dict(zip(metrics, next(it)))


def test_noise_protocol_guard_flag_must_match(tmp_path):
    off, on = tmp_path / "off.json", tmp_path / "on.json"
    measure(_rows(M3), out_path=off, meta=META)
    measure(_rows([*M3, "real_screen_recall"]), out_path=on, meta=GMETA)
    assert load_gate_noise(off, META).n == 3 and "real_screen_recall" not in load_gate_noise(off, META).se_by_metric
    assert "real_screen_recall" in load_gate_noise(on, GMETA).se_by_metric
    assert json.loads(on.read_text())["protocol"]["real_label_guard"] is True
    with pytest.raises(NoiseProtocolMismatch):
        load_gate_noise(off, GMETA)  # guard on, file measured with the guard off
    with pytest.raises(NoiseProtocolMismatch):
        load_gate_noise(on, META)  # guard off, file measured with the guard on
    with pytest.raises(ValueError):  # the flag alone without the recall metric is an incomplete protocol
        load_gate_noise(off, {**META, "real_label_guard": True})
    assert load_gate_noise(off, {**META, "real_label_guard": False}).n == 3  # explicit False == absent
    with pytest.raises(ValueError):
        load_gate_noise(on, {**GMETA, "metrics": list(M3)})  # guard on needs recall in the protocol metrics
    with pytest.raises(ValueError):
        load_gate_noise(off, {**META, "metrics": [*M3, "real_screen_recall"]})  # and only then


def test_gate_still_free_of_reallabel_imports():
    import pathlib
    root = pathlib.Path(gate.__file__).resolve().parents[1]
    for f in ("loop/improver.py", "loop/evals.py", "loop/gate.py"):
        assert "reallabel" not in (root / f).read_text().replace("real-label", "")
