import json

import pytest

from navigator.loop.evals import EvalInputMissing
from navigator.loop.regress import CaseOutcome, RegressionCase, add_failures, run_suite
from navigator.types import StageScores


def scores(**kw):
    return StageScores(**{"screening_recall": 0.5, "false_gap_rate": 0.5, "specific_rate": 0.5, "n_gaps": 2, **kw})


@pytest.fixture
def run_dir(tmp_path):
    r = tmp_path / "run"
    snap = r / "snap-A-ML01-0"
    (snap / "stage-04").mkdir(parents=True)
    (snap / "stage-04" / "candidates.jsonl").write_text('{"paper_id": "p1"}\n')
    (snap / "stage-07").mkdir()
    (snap / "stage-07" / "synthesis.md").write_text("synth")
    (r / "checkpoint.json").write_text(json.dumps({"snapshot": snap.name}))
    return r


def add(run_dir, suite, **kw):
    return add_failures(kw.pop("s", scores()), run_dir, suite, topic_id=kw.pop("topic_id", "ML01"),
                        missed_key_papers=kw.pop("missed", ["arxiv:1"]),
                        false_gaps=kw.pop("false_gaps", [(1, "gap one", "Old Paper")]), **kw)


def test_failure_becomes_case(run_dir, tmp_path):
    suite = tmp_path / "suite"
    cases = add(run_dir, suite, generic_gaps=["gap two"])
    by = {c.check: c for c in cases}
    assert set(by) == {"key_paper_kept", "gap_not_already_addressed", "gap_specific"}
    k = by["key_paper_kept"]
    assert k.stage == 5 and k.target == "arxiv:1" and k.topic_id == "ML01" and k.created_from_run == str(run_dir)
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
    assert len(add(run_dir, suite, missed=["arxiv:1", "arxiv:2"])) == 1
    assert len(list((suite / "cases").glob("*.json"))) == 3


def test_add_failures_refuses_non_dev_topic(run_dir, tmp_path):
    for t in ["ML02", "NOPE"]:  # ML02 is a test topic
        with pytest.raises(ValueError):
            add(run_dir, tmp_path / "suite", topic_id=t)
    assert not (tmp_path / "suite").exists()


def test_add_failures_missing_stage_input_raises(run_dir, tmp_path):
    (run_dir / "checkpoint.json").unlink()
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
    assert not r.passed and r.failed == [bad] and r.n_cases == 2 and r.details[bad] == "still dropped"


def test_suite_run_fn_exception_marks_case_failed_not_crash(run_dir, tmp_path):
    suite = tmp_path / "suite"
    cases = add(run_dir, suite)
    bad = cases[0].case_id

    def run_fn(c):
        if c.case_id == bad:
            raise TimeoutError("secret detail")
        return CaseOutcome(passed=True, detail="")
    r = run_suite(suite, run_fn)
    assert r.failed == [bad] and r.details[bad] == "TimeoutError" and r.n_cases == 2


def test_empty_suite_passes(tmp_path):
    r = run_suite(tmp_path / "nothing", lambda c: pytest.fail("no cases"))
    assert r.passed and r.n_cases == 0 and r.failed == []
