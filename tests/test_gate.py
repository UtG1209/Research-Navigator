import ast
import inspect
import io
import json
import math
import re
from pathlib import Path

import pytest
import yaml

from navigator.config.loader import Config, LoopConfig
from navigator.loop import gate
from navigator.loop.gate import (AWAITING_HUMAN, FALSE_GAP_WORSE, MAIN_GAIN_TOO_SMALL, NO_CASES_YET, SPECIFICITY_WORSE,
                                 SUITE_EMPTY, SUITE_FAILED, VETOED, VOCABULARY, InvalidNoise, ScriptedApprover,
                                 StdinApprover, count_vetoes, decide, human_summary, improver_safe_reasons,
                                 load_gate_noise, log_decision, not_computed)
from navigator.loop.noise import NoiseProtocolMismatch, NoiseResult, measure
from navigator.loop.regress import SuiteResult
from navigator.types import Scores

SE = {"mean_match": 0.25, "false_gap_rate": 0.125, "specificity": 0.0625}  # exact in binary floats
OK_SUITE = SuiteResult(passed=True, failed=[], n_cases=3)
BASE = Path(__file__).resolve().parents[1] / "navigator" / "config" / "base.yaml"


def noise(**se):
    s = {**SE, **se}
    return NoiseResult(se=s["mean_match"], repeat_means=[], seeds=[], n=3, sd=0.0, mean=0.0, se_by_metric=s)


def sc(mean_match=1.0, false_gap_rate=0.25, specificity=0.5):
    return Scores(n_gaps=10, n_failed=0, mean_match=mean_match, false_gap_rate=false_gap_rate,
                  specificity=specificity)


def run(after=None, before=None, nz=None, suite=OK_SUITE, human="approve", **kw):
    kw.setdefault("expected_cases", suite.n_cases)
    return decide(before or sc(), after or sc(mean_match=1.6), nz or noise(), suite, human, **kw)


def test_gain_equal_to_margin_dropped():
    d = run(sc(mean_match=1.5))  # gain 0.5 == 2 * 0.25
    assert not d.keep and not d.checks["main_gain"] and MAIN_GAIN_TOO_SMALL in d.reasons
    assert d.gain == 0.5 and d.margin == 0.5


def test_gain_just_above_margin_passes_check1():
    d = run(sc(mean_match=1.5 + 2e-9))  # above margin + EPS
    assert d.checks["main_gain"] and d.keep


def test_secondary_false_gap_worse_beyond_noise_dropped():
    assert run(sc(mean_match=1.6, false_gap_rate=0.5 - 2e-9)).checks["false_gap_rate"]  # below margin - EPS
    assert not run(sc(mean_match=1.6, false_gap_rate=0.5)).checks["false_gap_rate"]  # tie at margin counts as worse
    d = run(sc(mean_match=1.6, false_gap_rate=0.5 + 1e-9))
    assert not d.keep and not d.checks["false_gap_rate"] and FALSE_GAP_WORSE in d.reasons
    assert run(sc(mean_match=1.6, false_gap_rate=0.0)).keep  # falling false-gap rate is fine


def test_secondary_specificity_worse_beyond_noise_dropped():
    assert run(sc(mean_match=1.6, specificity=0.375 + 2e-9)).checks["specificity"]
    assert not run(sc(mean_match=1.6, specificity=0.375)).checks["specificity"]  # tie at margin counts as worse
    d = run(sc(mean_match=1.6, specificity=0.375 - 1e-9))
    assert not d.keep and not d.checks["specificity"] and SPECIFICITY_WORSE in d.reasons
    assert run(sc(mean_match=1.6, specificity=0.9)).keep


@pytest.mark.parametrize("value", [None, math.nan, math.inf, -math.inf])
@pytest.mark.parametrize("field", ["mean_match", "false_gap_rate", "specificity"])
@pytest.mark.parametrize("side", ["before", "after"])
def test_secondary_not_computed_fails_closed(field, side, value):
    kw = {"after": sc(mean_match=1.6), "before": sc()}
    kw[side] = kw[side].model_copy(update={field: value})
    d = run(**kw)
    key = "main_gain" if field == "mean_match" else field
    assert not d.keep and not d.checks[key] and not_computed(field) in d.reasons and not d.needs_human


def test_failed_suite_dropped():
    d = run(suite=SuiteResult(passed=False, failed=["abc"], n_cases=3))
    assert not d.keep and not d.checks["regression"] and SUITE_FAILED in d.reasons
    # a suite whose count does not match the cases on disk fails too
    d = run(expected_cases=4)
    assert not d.keep and not d.checks["regression"]
    # passed=True with failures listed is inconsistent: fail closed
    assert not run(suite=SuiteResult(passed=True, failed=["x"], n_cases=3)).checks["regression"]


def test_empty_suite_dropped_after_round_one():
    d = run(suite=SuiteResult(passed=True, failed=[], n_cases=0))
    assert not d.keep and not d.checks["regression"] and SUITE_EMPTY in d.reasons


def test_empty_suite_allowed_round_one_only_when_flag():
    d = run(suite=SuiteResult(passed=True, failed=[], n_cases=0), allow_empty_suite=True)
    assert d.keep and d.checks["regression"] and NO_CASES_YET in d.reasons
    assert NO_CASES_YET not in run().reasons  # the note appears only for an empty suite


@pytest.mark.parametrize("metric", ["mean_match", "false_gap_rate", "specificity"])
def test_zero_se_raises_invalid_noise(metric):
    with pytest.raises(InvalidNoise):
        run(sc(mean_match=100.0), nz=noise(**{metric: 0.0}))
    with pytest.raises(InvalidNoise):
        run(nz=noise(**{metric: -0.1}))


@pytest.mark.parametrize("bad", [math.nan, math.inf])
def test_nan_se_raises_invalid_noise(bad):
    with pytest.raises(InvalidNoise):
        run(nz=noise(mean_match=bad))
    with pytest.raises(InvalidNoise):
        run(nz=noise(specificity=bad))


META = {"agent_model": "m", "seeds_per_evaluation": 3, "topics": ["ML01"], "config_hash": "c",
        "judge_prompt_sha256": "j", "metrics": ["mean_match", "false_gap_rate", "specificity"],
        "c_yaml_sha256": "cy", "state_sha256": "s0", "lessons_manifest_sha256": "lm"}


def _rows():
    it = iter([(1.0, 0.1, 0.5), (2.0, 0.2, 0.7), (3.0, 0.3, 0.6)])
    return lambda s: dict(zip(("mean_match", "false_gap_rate", "specificity"), next(it)))


def test_noise_protocol_mismatch_propagates(tmp_path):
    p = tmp_path / "noise.json"
    measure(_rows(), out_path=p, meta=META)
    assert load_gate_noise(p, META).se_by_metric.keys() == SE.keys()
    with pytest.raises(NoiseProtocolMismatch):
        load_gate_noise(p, {**META, "topics": ["ML02"]})
    with pytest.raises(ValueError):  # the gate refuses to check against an incomplete protocol
        load_gate_noise(p, {"agent_model": "m"})
    with pytest.raises(ValueError):  # the gate needs all three metrics in the protocol
        load_gate_noise(p, {**META, "metrics": ["mean_match"]})
    z = tmp_path / "z.json"
    measure(lambda s: dict.fromkeys(("mean_match", "false_gap_rate", "specificity"), 0.5), out_path=z, meta=META)
    with pytest.raises(InvalidNoise):
        load_gate_noise(z, META)


def test_veto_always_wins():
    d = run(human="veto")
    assert not d.keep and VETOED in d.reasons and not d.checks["human"] and not d.needs_human
    d = run(sc(mean_match=0.0), human="veto")
    assert not d.keep and VETOED in d.reasons
    with pytest.raises(ValueError):
        run(human="yes")


def test_needs_human_when_checks_1_to_3_pass_and_no_human_yet():
    d = run(human=None)
    assert not d.keep and d.needs_human and d.reasons == [AWAITING_HUMAN]
    assert d.checks == {"main_gain": True, "false_gap_rate": True, "specificity": True, "regression": True,
                        "human": False}


def test_human_not_asked_when_check_fails():
    for d in (run(sc(mean_match=1.0), human=None), run(sc(mean_match=1.6, false_gap_rate=1.0), human=None),
              run(suite=SuiteResult(passed=False, failed=["a"], n_cases=3), human=None)):
        assert not d.keep and not d.needs_human and AWAITING_HUMAN not in d.reasons
    d = run(sc(mean_match=1.0), human="approve")  # approval cannot rescue a failed check
    assert not d.keep


def test_all_pass_and_approve_kept():
    d = run()
    assert d.keep and all(d.checks.values()) and not d.needs_human
    assert d.gain == pytest.approx(0.6) and d.margin == 0.5


def test_reasons_from_fixed_vocabulary_and_contain_no_digits():
    assert all(isinstance(r, str) and not re.search(r"\d", r) for r in VOCABULARY)
    cases = [run(), run(human=None), run(human="veto"), run(sc(mean_match=0.0, false_gap_rate=9.0, specificity=0.0)),
             run(suite=SuiteResult(passed=True, failed=[], n_cases=0)),
             run(suite=SuiteResult(passed=True, failed=[], n_cases=0), allow_empty_suite=True),
             run(sc(mean_match=None, false_gap_rate=None, specificity=None))]
    for d in cases:
        assert d.reasons and all(r in VOCABULARY for r in d.reasons)


def test_improver_safe_reasons_exclude_scoring_details():
    d = run(sc(mean_match=1.1, false_gap_rate=0.9))
    assert d.details_scoring_side and d.details_scoring_side["gain"] == pytest.approx(0.1)
    safe = improver_safe_reasons(d)
    assert safe == [r for r in d.reasons if r in VOCABULARY] and safe
    text = " ".join(safe)
    assert not re.search(r"\d", text)
    d.reasons.append("gain 0.1 below 0.5")  # a forged reason never reaches the improver
    assert improver_safe_reasons(d) == safe


def test_gate_k_below_2_rejected_by_config_validator():
    assert LoopConfig().gate_k == 2.0 and LoopConfig(gate_k=3.0).gate_k == 3.0
    for bad in (1.99, 0.0, math.nan, math.inf):
        with pytest.raises(ValueError):
            LoopConfig(gate_k=bad)
    assert Config(**yaml.safe_load(BASE.read_text())).loop.gate_k == 2.0
    with pytest.raises(ValueError):
        run(k=1.5)
    assert not run(sc(mean_match=1.6), k=3.0).keep  # stricter k: 0.6 < 0.75


def _diff(n):
    return "--- a/x\n+++ b/x\n@@ -1 +1 @@\n-old\n+new %d\n" % n


def test_log_decision_appends_and_counts_vetoes(tmp_path):
    p = tmp_path / "runs" / "vetoes.jsonl"
    assert count_vetoes(p) == 0
    log_decision(p, 1, run(), "approve", _diff(1))
    log_decision(p, 2, run(human="veto"), "veto", _diff(2))
    log_decision(p, 3, run(sc(mean_match=1.0), human=None), None, _diff(3))
    log_decision(p, 4, run(human="veto"), "veto", _diff(4))
    rows = [json.loads(line) for line in p.read_text().splitlines()]
    assert [r["round"] for r in rows] == [1, 2, 3, 4]
    assert [r["outcome"] for r in rows] == ["kept", "vetoed", "dropped", "vetoed"]
    assert rows[0]["diff_sha256"] != rows[1]["diff_sha256"] and len(rows[0]["diff_sha256"]) == 64
    assert all("timestamp" in r and r["reasons"] == [x for x in r["reasons"] if x in VOCABULARY] for r in rows)
    assert count_vetoes(p) == 2
    with pytest.raises(ValueError):  # an undecided gate result is not a decision to log
        log_decision(p, 5, run(human=None), None, _diff(5))
    with pytest.raises(ValueError):  # human choice must agree with the decision
        log_decision(p, 5, run(), "veto", _diff(5))
    assert count_vetoes(p) == 2


def test_log_decision_contains_no_scores(tmp_path):
    p = tmp_path / "vetoes.jsonl"
    d = run(sc(mean_match=1.1, false_gap_rate=0.9), human=None)  # dropped: the human is never asked
    assert d.gain is not None
    log_decision(p, 7, d, None, "+line with secret 0.123\n")
    text = p.read_text()
    row = json.loads(text)
    assert "0.123" not in text and "secret" not in text  # the diff itself is not stored
    for key in ("gain", "margin", "checks", "details_scoring_side", "se"):
        assert key not in row
    # outside round, timestamp and the hash, nothing numeric
    rest = {k: v for k, v in row.items() if k not in ("round", "timestamp", "diff_sha256")}
    assert not re.search(r"\d", json.dumps(rest))


def test_stdin_approver_accepts_only_exact_words_and_eof_is_veto():
    out = io.StringIO()
    a = StdinApprover(stdin=io.StringIO("yes\napprove it\n  APPROVE \n"), stdout=out)
    assert a.ask("summary text") == "approve"
    assert "summary text" in out.getvalue() and out.getvalue().count("approve or veto") == 3
    assert StdinApprover(stdin=io.StringIO("Veto\n"), stdout=io.StringIO()).ask("s") == "veto"
    assert StdinApprover(stdin=io.StringIO("ok\nsure\n"), stdout=io.StringIO()).ask("s") == "veto"
    assert StdinApprover(stdin=io.StringIO(""), stdout=io.StringIO()).ask("s") == "veto"
    s = ScriptedApprover(["approve", "veto"])
    assert s.ask("a") == "approve" and s.ask("b") == "veto" and s.asked == ["a", "b"]
    with pytest.raises(RuntimeError):
        s.ask("c")
    with pytest.raises(ValueError):
        ScriptedApprover(["maybe"])


def test_human_summary_has_no_scores():
    d = run(sc(mean_match=1.1, false_gap_rate=0.9))
    diff = "--- a/x\n+++ b/x\n@@ -1,2 +1,2 @@\n ctx\n-old\n+new\n"
    s = human_summary(diff, "Ask for narrower gaps.", d.checks)
    assert diff in s and "Ask for narrower gaps." in s
    assert "1 line added, 1 line removed" in s
    outside = s.replace(diff, "").replace("1 line added, 1 line removed", "")
    assert not re.search(r"\d", outside)
    assert "0.1" not in outside and "gain" not in outside.lower()
    with pytest.raises(TypeError):
        human_summary(diff, "r", {"main_gain": 0.6})


def _imports(path):
    tree = ast.parse(Path(path).read_text())
    mods = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            mods += [a.name for a in n.names]
        elif isinstance(n, ast.ImportFrom):
            base = n.module or ""
            if n.level:  # resolve relative imports against navigator.loop
                pkg = "navigator.loop".split(".")[: len("navigator.loop".split(".")) - (n.level - 1)]
                base = ".".join(pkg + ([n.module] if n.module else []))
            mods.append(base)
            mods += [f"{base}.{a.name}" for a in n.names]
    return mods


def test_gate_module_does_not_import_judge_or_runner(tmp_path):
    mods = _imports(gate.__file__)
    assert mods, "parser found no imports"
    banned = ("navigator.scoring", "navigator.systems", "judge", "arc_runner", "navigator.labeling")
    assert not [m for m in mods if any(b in m for b in banned)], mods
    # the checker itself resolves relative and package-level forms
    probe = tmp_path / "probe.py"  # resolved as if it lived in navigator/loop
    probe.write_text("from ..scoring import judge\nfrom navigator import scoring\nfrom . import x\n")
    got = _imports(probe)
    assert "navigator.scoring.judge" in got and "navigator.scoring" in got and "navigator.loop.x" in got


def test_gate_refuses_test_topic_data():
    # Scores carry no topic, so decide cannot be told which topic it scores; Task 16b must pass dev-only Scores.
    assert not [f for f in Scores.model_fields if "topic" in f]
    for fn in (decide, log_decision, human_summary):
        assert not [p for p in inspect.signature(fn).parameters if "topic" in p or "test" in p]
    with pytest.raises(TypeError, match="Scores objects only"):
        decide({"topic_id": "ML01", "mean_match": 1.0}, sc(), noise(), OK_SUITE, "approve", expected_cases=3)


# --- review fixes C-1, I-1, M-1, M-2, M-4 ---

def _keep(after, before=None):
    return run(after, before).keep


def test_after_mean_inf_not_kept():
    d = run(sc(mean_match=math.inf))
    assert not d.keep and not d.checks["main_gain"] and not_computed("mean_match") in d.reasons


def test_before_mean_neg_inf_not_kept():
    assert not _keep(sc(mean_match=1.6), sc(mean_match=-math.inf))


def test_after_mean_nan_not_kept():
    d = run(sc(mean_match=math.nan))
    assert not d.keep and not_computed("mean_match") in d.reasons


def test_after_false_gap_nan_fails_closed():
    d = run(sc(mean_match=1.6, false_gap_rate=math.nan))
    assert not d.keep and not d.checks["false_gap_rate"] and not_computed("false_gap_rate") in d.reasons


def test_after_specificity_nan_fails_closed():
    d = run(sc(mean_match=1.6, specificity=math.nan))
    assert not d.keep and not d.checks["specificity"] and not_computed("specificity") in d.reasons


def test_before_secondary_nan_fails_closed():
    for f in ("false_gap_rate", "specificity"):
        d = run(sc(mean_match=1.6), sc(**{f: math.nan}))
        assert not d.keep and not d.checks[f] and not d.needs_human


def test_human_summary_shows_failed_for_nonfinite():
    d = run(sc(mean_match=1.6, false_gap_rate=math.nan, specificity=math.inf))
    s = human_summary("+x\n", "r", d.checks)
    assert "false-gap rate not worse: FAILED" in s and "specificity not worse: FAILED" in s


def test_decimal_tie_0_18_to_0_28_with_se_0_05_dropped():
    nz = noise(mean_match=0.05)
    d = decide(sc(mean_match=0.18), sc(mean_match=0.28), nz, OK_SUITE, "approve", expected_cases=3)
    assert 0.28 - 0.18 > 2 * 0.05  # the binary rounding the gate must not be fooled by
    assert not d.keep and MAIN_GAIN_TOO_SMALL in d.reasons


def test_gain_within_eps_of_margin_dropped():
    assert gate.EPS == 1e-9
    assert not _keep(sc(mean_match=1.5 + 0.5e-9))


def test_gain_just_above_margin_plus_eps_kept():
    assert _keep(sc(mean_match=1.5 + 3e-9))


def test_secondary_decimal_tie_counts_as_worse():
    nz = noise(false_gap_rate=0.05, specificity=0.05)
    d = decide(sc(false_gap_rate=0.18), sc(mean_match=1.6, false_gap_rate=0.28), nz, OK_SUITE, "approve",
               expected_cases=3)
    assert not d.checks["false_gap_rate"] and FALSE_GAP_WORSE in d.reasons
    d = decide(sc(specificity=0.28), sc(mean_match=1.6, specificity=0.18), nz, OK_SUITE, "approve",
               expected_cases=3)
    assert not d.checks["specificity"] and SPECIFICITY_WORSE in d.reasons
    # within EPS of being worse also counts as worse
    assert not run(sc(mean_match=1.6, false_gap_rate=0.5 - 0.5e-9)).checks["false_gap_rate"]


def test_decimal_ties_never_kept_property():
    import random
    rng = random.Random(16)
    for _ in range(500):
        before, se = round(rng.uniform(1, 10), 2), round(rng.uniform(0.01, 1), 2)
        after = round(before + 2 * se, 2)
        d = decide(sc(mean_match=before), sc(mean_match=after), noise(mean_match=se), OK_SUITE, "approve",
                   expected_cases=3)
        assert not d.keep, (before, se, after)


@pytest.mark.parametrize("bad", [True, False, -1, 3.0, "3", None])
def test_expected_cases_rejects_bool_negative_and_non_int(bad):
    with pytest.raises(ValueError):
        run(expected_cases=bad)


def test_log_decision_rejects_human_on_failed_checks(tmp_path):
    p = tmp_path / "v.jsonl"
    failed = run(sc(mean_match=1.0), human="approve")
    with pytest.raises(ValueError):
        log_decision(p, 1, failed, "approve", "d")
    with pytest.raises(ValueError):
        log_decision(p, 1, run(sc(mean_match=1.0), human="veto"), "veto", "d")
    assert not p.exists()
    log_decision(p, 1, run(sc(mean_match=1.0), human=None), None, "d")
    assert count_vetoes(p) == 0


def test_decide_does_not_check_protocol_use_load_gate_noise():
    doc = decide.__doc__ or ""
    assert "does not check the noise protocol" in doc and "load_gate_noise" in doc
    assert not [n for n in inspect.signature(decide).parameters if "meta" in n or "path" in n]
    assert "load_gate_noise" in gate.__doc__


def test_log_decision_idempotent_same_key(tmp_path):
    p = tmp_path / "vetoes.jsonl"
    log_decision(p, 1, run(human="veto"), "veto", _diff(1))
    log_decision(p, 1, run(human="veto"), "veto", _diff(1))  # resume after a crash: same round, same diff
    assert len(p.read_text().splitlines()) == 1 and count_vetoes(p) == 1
    log_decision(p, 2, run(human="veto"), "veto", _diff(1))  # another round is another key
    assert len(p.read_text().splitlines()) == 2
    with pytest.raises(ValueError):  # same key, different outcome: never overwrite or add silently
        log_decision(p, 1, run(), "approve", _diff(1))
    assert len(p.read_text().splitlines()) == 2


def test_gate_refuses_old_definition_noise_file(tmp_path):
    p = tmp_path / "noise.json"
    measure(_rows(), out_path=p, meta=META)
    assert load_gate_noise(p, META).n == 3
    d = json.loads(p.read_text())
    for proto in ({k: v for k, v in d["protocol"].items() if k != "noise_definition"},  # a pre-Task-20 file
                  {**d["protocol"], "noise_definition": "se_of_mean"}):
        p.write_text(json.dumps({**d, "protocol": proto}))
        with pytest.raises(NoiseProtocolMismatch):
            load_gate_noise(p, META)


def _noise_with_sd(sd, tmp: Path):
    from navigator.loop.noise import measure as m
    rows = iter([(0.50 - sd, 0.2, 0.5), (0.50, 0.3, 0.6), (0.50 + sd, 0.4, 0.7)])  # mean_match sd == sd exactly
    out = Path(tmp) / f"n{sd}.json"
    return m(lambda s: dict(zip(("mean_match", "false_gap_rate", "specificity"), next(rows))), out_path=out,
             meta={"metrics": ["mean_match", "false_gap_rate", "specificity"]})


def test_gate_threshold_is_k_times_sd_eval(tmp_path):
    before, after = sc(mean_match=0.50), sc(mean_match=0.70)
    nz = _noise_with_sd(0.08, tmp_path)
    assert nz.se_by_metric["mean_match"] == pytest.approx(0.08)
    d = decide(before, after, nz, OK_SUITE, "approve", k=2.0, expected_cases=3)
    assert d.margin == pytest.approx(0.16) and d.gain == pytest.approx(0.20) and d.keep
    nz = _noise_with_sd(0.11, tmp_path)
    d = decide(before, after, nz, OK_SUITE, "approve", k=2.0, expected_cases=3)
    assert d.margin == pytest.approx(0.22) and not d.keep and MAIN_GAIN_TOO_SMALL in d.reasons


def test_A3_docs_state_estimated_sd_false_keep_and_correlation():
    from navigator.loop import noise as noise_mod
    for doc in (gate.__doc__, noise_mod.__doc__):
        for fig in ("14.7%", "11.6%", "35.0%", "30.3%"):  # scripts/false_keep_sim.py, D96
            assert fig in doc
        assert "estimated" in doc.lower() and "correlated" in doc.lower()
    dec = (Path(__file__).resolve().parents[1] / "decisions.md").read_text()
    assert "Task 21 A3" in dec
