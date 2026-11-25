import json

import pytest

from navigator.loop.evals import EvalInputMissing, TopicMismatch
from navigator.loop.trace import Tracer
from navigator.loop.regress import CaseOutcome, RegressionCase, add_failures, run_suite
from navigator.types import StageScores


def scores(**kw):
    return StageScores(**{"screening_recall": 0.5, "false_gap_rate": 0.5, "specific_rate": 0.5, "n_gaps": 2, **kw})


def make_run_dir(tmp_path, topic="ML01", area="Dropout regularization for neural networks"):
    r = tmp_path / "run"
    snap = r / "snap-A-ML01-0"
    (snap / "stage-04").mkdir(parents=True)
    (snap / "stage-04" / "candidates.jsonl").write_text('{"paper_id": "p1"}\n')
    (snap / "stage-07").mkdir()
    (snap / "stage-07" / "synthesis.md").write_text("synth")
    (r / "checkpoint.json").write_text(json.dumps({"snapshot": snap.name, "topic": topic}))
    write_trace(r, area)  # the area string resolves to the topic
    return r


@pytest.fixture
def run_dir(tmp_path):
    return make_run_dir(tmp_path)


def _topics():
    from navigator.topics.loader import load_split
    return ["ML01", *load_split().dry]


def write_trace(r, topic):
    (r / "trace.jsonl").unlink(missing_ok=True)
    t = Tracer(r)
    for s in (4, 5, 8):
        t.record(s, {"topic": topic}, {"files": []}, [], 0.0)


def add(run_dir, suite, **kw):
    return add_failures(kw.pop("s", scores()), run_dir, suite, topic_id=kw.pop("topic_id", "ML01"),
                        missed_keys=kw.pop("missed", ["arxiv:1001.0001"]),
                        false_gaps=kw.pop("false_gaps", [(1, "gap one", "Old Paper")]), **kw)


@pytest.mark.parametrize("topic", _topics())  # a dev topic and every dry topic (Task 21 C5)
def test_failure_becomes_case(topic, tmp_path):
    from navigator.topics.loader import allowed_topic_set, topic_area
    run_dir = make_run_dir(tmp_path, topic, topic_area(topic))
    suite = tmp_path / "suite"
    cases = add(run_dir, suite, generic_gaps=["gap two"], topic_id=topic, allowed_topics=allowed_topic_set(True))
    by = {c.check: c for c in cases}
    assert set(by) == {"key_paper_kept", "gap_not_already_addressed", "gap_specific"}
    k = by["key_paper_kept"]
    assert k.stage == 5 and k.target == "arxiv:1001.0001" and k.topic_id == topic and k.created_from_run == str(run_dir)
    assert (suite / k.stage_input_path / "stage-04" / "candidates.jsonl").read_text() == '{"paper_id": "p1"}\n'
    g = by["gap_not_already_addressed"]
    assert g.stage == 8 and g.target == "gap one"
    assert (suite / g.stage_input_path / "stage-07" / "synthesis.md").exists()
    assert len(list((suite / "cases").glob("*.json"))) == 3
    assert RegressionCase.model_validate_json((suite / "cases" / f"{k.case_id}.json").read_text()) == k


def test_cases_deduplicated(run_dir, tmp_path):
    suite = tmp_path / "suite"
    assert len(add(run_dir, suite)) == 2
    assert add(run_dir, suite) == []
    assert len(add(run_dir, suite, missed=["arxiv:1001.0001", "arxiv:1001.0002"])) == 1
    assert len(list((suite / "cases").glob("*.json"))) == 3


def test_add_failures_refuses_non_dev_topic(run_dir, tmp_path):
    for t in ["ML02", "NOPE"]:  # ML02 is a test topic
        with pytest.raises(ValueError):
            add(run_dir, tmp_path / "suite", topic_id=t)
    assert not (tmp_path / "suite").exists()


def test_add_failures_missing_stage_input_raises(run_dir, tmp_path):
    import shutil
    shutil.rmtree(run_dir / "snap-A-ML01-0" / "stage-04")
    with pytest.raises(EvalInputMissing):
        add(run_dir, tmp_path / "suite")


def test_suite_reports_failed_case(run_dir, tmp_path):
    suite = tmp_path / "suite"
    cases = add(run_dir, suite)
    seen = []

    def run_fn(c):
        seen.append(c.case_id)
        return CaseOutcome(passed=c.check != "key_paper_kept", detail="still dropped")
    r = run_suite(suite, run_fn)
    assert sorted(seen) == sorted(c.case_id for c in cases)
    bad = next(c.case_id for c in cases if c.check == "key_paper_kept")
    assert not r.passed and r.failed == [bad] and r.n_cases == 2 and r.details_scoring_side[bad] == "still dropped"


def test_suite_run_fn_exception_marks_case_failed_not_crash(run_dir, tmp_path):
    suite = tmp_path / "suite"
    cases = add(run_dir, suite)
    bad = cases[0].case_id

    def run_fn(c):
        if c.case_id == bad:
            raise TimeoutError("secret detail")
        return CaseOutcome(passed=True, detail="")
    r = run_suite(suite, run_fn)
    assert r.failed == [bad] and r.details_scoring_side[bad] == "TimeoutError" and r.n_cases == 2


def test_empty_suite_passes(tmp_path):
    r = run_suite(tmp_path / "nothing", lambda c: pytest.fail("no cases"))
    assert r.passed and r.n_cases == 0 and r.failed == []


def test_add_failures_refuses_run_from_other_topic(run_dir, tmp_path):
    write_trace(run_dir, "ML04")
    with pytest.raises(TopicMismatch):
        add(run_dir, tmp_path / "suite")
    write_trace(run_dir, "ML01")
    (run_dir / "checkpoint.json").write_text(json.dumps({"snapshot": "snap-A-ML01-0", "topic": "ML04"}))
    with pytest.raises(TopicMismatch):
        add(run_dir, tmp_path / "suite")
    assert not (tmp_path / "suite").exists()


def test_add_failures_refuses_run_without_recorded_topic(run_dir, tmp_path):
    (run_dir / "checkpoint.json").write_text(json.dumps({"snapshot": "snap-A-ML01-0"}))
    with pytest.raises(TopicMismatch):
        add(run_dir, tmp_path / "suite")
    (run_dir / "checkpoint.json").write_text(json.dumps({"snapshot": "snap-A-ML01-0", "topic": "ML01"}))
    (run_dir / "trace.jsonl").unlink()
    with pytest.raises(TopicMismatch):
        add(run_dir, tmp_path / "suite")


def test_add_failures_test_topic_run_with_dev_topic_id_refused(run_dir, tmp_path):
    write_trace(run_dir, "ML02")  # a test topic
    with pytest.raises(TopicMismatch):
        add(run_dir, tmp_path / "suite")


def test_run_suite_corrupt_case_file_counts_failed(run_dir, tmp_path):
    suite = tmp_path / "suite"
    add(run_dir, suite)
    (suite / "cases" / "broken.json").write_text("{not json")
    r = run_suite(suite, lambda c: CaseOutcome(passed=True, detail=""))
    assert not r.passed and r.failed == ["broken"] and r.n_cases == 3


# ---- Task 16b fix round: allowed topics, re-raised stops, regression semantics ----

def test_add_failures_allowed_topics_dry_but_never_test(run_dir, tmp_path):
    from navigator.topics.loader import allowed_topic_set, load_split
    sp = load_split()
    d = sp.dry[0]
    (run_dir / "checkpoint.json").write_text(json.dumps({"snapshot": "snap-A-ML01-0", "topic": d}))
    write_trace(run_dir, d)
    cases = add(run_dir, tmp_path / "suite", topic_id=d, missed=[], s=scores(screening_recall=None),
                allowed_topics=allowed_topic_set(True))
    assert [c.check for c in cases] == ["gap_not_already_addressed"]
    for bad in (frozenset({sp.test[0]}), frozenset(sp.dev) | {sp.test[0]}):
        with pytest.raises(ValueError):
            add(run_dir, tmp_path / "suite2", topic_id=d, missed=[], allowed_topics=bad)


def test_add_failures_recall_none_with_missed_keys_refused(run_dir, tmp_path):
    with pytest.raises(ValueError):
        add(run_dir, tmp_path / "suite", s=scores(screening_recall=None))


def test_add_failures_limit_takes_first_in_order(run_dir, tmp_path):
    suite = tmp_path / "suite"
    cases = add(run_dir, suite, missed=["arxiv:1001.0001", "arxiv:1001.0002"], limit=1)
    assert [c.target for c in cases] == ["arxiv:1001.0001"]
    assert add(run_dir, suite, limit=0) == []


def _stop(exc):
    def fn(case):
        raise exc
    return fn


def test_run_suite_reraises_budget_exceeded(run_dir, tmp_path):
    from navigator.llm import BudgetExceeded
    add(run_dir, tmp_path / "suite")
    with pytest.raises(BudgetExceeded):
        run_suite(tmp_path / "suite", _stop(BudgetExceeded("per_run cap hit")))


def test_run_suite_reraises_leak_risk(run_dir, tmp_path):
    from navigator.systems.arc_runner import LeakRisk
    add(run_dir, tmp_path / "suite")
    with pytest.raises(LeakRisk):
        run_suite(tmp_path / "suite", _stop(LeakRisk("x")))


def _regress(suite, accepted, copy):
    from navigator.loop.regress import run_regression
    calls = {"accepted": [], "copy": []}

    def fn(kind, table):
        def f(case):
            calls[kind].append(case.check)
            r = table[case.check]
            if isinstance(r, BaseException):
                raise r
            return CaseOutcome(passed=r, detail="d")
        return f
    return run_regression(suite, fn("accepted", accepted), fn("copy", copy)), calls


def test_case_failing_in_accepted_state_does_not_block(run_dir, tmp_path):
    add(run_dir, tmp_path / "suite")
    r, calls = _regress(tmp_path / "suite", {"key_paper_kept": False, "gap_not_already_addressed": True},
                        {"key_paper_kept": False, "gap_not_already_addressed": True})
    assert r.passed and r.failed == [] and r.unavailable == [] and r.n_cases == 2
    assert calls["copy"] == ["gap_not_already_addressed"]  # a known failure is not replayed under the copy
    k = next(c for c in r.cases if c["check"] == "key_paper_kept")
    assert k["accepted"] == "fail" and k["copy"] == "not run"


def test_case_passing_in_accepted_and_failing_in_copy_blocks(run_dir, tmp_path):
    cases = add(run_dir, tmp_path / "suite")
    r, _ = _regress(tmp_path / "suite", {"key_paper_kept": True, "gap_not_already_addressed": True},
                    {"key_paper_kept": False, "gap_not_already_addressed": True})
    bad = next(c.case_id for c in cases if c.check == "key_paper_kept")
    assert not r.passed and r.failed == [bad] and r.unavailable == []


def test_replay_error_marks_case_unavailable(run_dir, tmp_path):
    add(run_dir, tmp_path / "suite")
    for accepted, copy in (({"key_paper_kept": TimeoutError("x"), "gap_not_already_addressed": True},
                            {"key_paper_kept": True, "gap_not_already_addressed": True}),
                           ({"key_paper_kept": True, "gap_not_already_addressed": True},
                            {"key_paper_kept": True, "gap_not_already_addressed": OSError("y")})):
        r, _ = _regress(tmp_path / "suite", accepted, copy)
        assert not r.passed and len(r.unavailable) == 1 and r.failed == []
        assert any(c["error"] in ("TimeoutError", "OSError") for c in r.cases)


def test_run_regression_reraises_budget_and_leak(run_dir, tmp_path):
    from navigator.llm import BudgetExceeded
    from navigator.systems.arc_runner import LeakRisk
    add(run_dir, tmp_path / "suite")
    for e in (BudgetExceeded("total cap hit"), LeakRisk("x")):
        with pytest.raises(type(e)):
            _regress(tmp_path / "suite", {"key_paper_kept": True, "gap_not_already_addressed": True},
                     {"key_paper_kept": e, "gap_not_already_addressed": True})


def test_run_suite_reraises_search_aborted(run_dir, tmp_path):
    from navigator.systems.arc_runner import SearchAborted
    add(run_dir, tmp_path / "suite")
    with pytest.raises(SearchAborted):
        run_suite(tmp_path / "suite", _stop(SearchAborted("x")))
