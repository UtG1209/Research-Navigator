"""Regression suite (Task 13): each stage-level failure on a dev run becomes a case that replays one stage.

Cases live in suite_dir/cases/<case_id>.json; the stage input needed to replay a case is copied to
suite_dir/inputs/<case_id>/stage-NN/. No judge here: run_fn (supplied by the loop) decides pass or fail.
"""
import hashlib
import json
import shutil
from pathlib import Path
from typing import Callable, Literal

from pydantic import BaseModel

from navigator.loop.evals import EvalInputMissing
from navigator.topics.loader import load_split
from navigator.types import StageScores

Check = Literal["key_paper_kept", "gap_not_already_addressed", "gap_specific"]
STAGE = {"key_paper_kept": 5, "gap_not_already_addressed": 8, "gap_specific": 8}
INPUT_STAGE = {5: 4, 8: 7}  # stage 5 screens stage-04 candidates; stage 8 builds on the stage-07 synthesis


class RegressionCase(BaseModel):
    case_id: str
    topic_id: str
    stage: int
    check: Check
    target: str
    stage_input_path: str  # relative to suite_dir
    created_from_run: str


class CaseOutcome(BaseModel):
    passed: bool
    detail: str


class SuiteResult(BaseModel):
    passed: bool
    failed: list[str]  # case ids
    n_cases: int
    details: dict[str, str] = {}  # case id -> run_fn detail, or the exception type name only


def add_failures(scores: StageScores, run_dir: Path, suite_dir: Path, *, missed_key_papers: list[str],
                 false_gaps: list[tuple[int, str, str | None]], topic_id: str,
                 generic_gaps: list[str] | None = None) -> list[RegressionCase]:
    """One case per failed check, deduplicated by (topic_id, check, target); returns only the new cases.
    generic_gaps: texts of gaps flagged not specific (gap_specific cases). Dev topics only."""
    if topic_id not in load_split().dev:
        raise ValueError(f"regression cases come from dev topics only, not {topic_id!r}")
    if (missed_key_papers and scores.screening_recall >= 1) or (false_gaps and scores.false_gap_rate == 0):
        raise ValueError("failures passed do not agree with the stage scores")
    run_dir, suite_dir = Path(run_dir), Path(suite_dir)
    ck = run_dir / "checkpoint.json"
    if not ck.exists():
        raise EvalInputMissing(f"{ck} missing: cannot find the ARC snapshot to copy stage inputs from")
    snap = run_dir / json.loads(ck.read_text())["snapshot"]
    wanted = ([("key_paper_kept", k) for k in missed_key_papers] + [("gap_not_already_addressed", t)
              for _, t, _ in false_gaps] + [("gap_specific", t) for t in generic_gaps or []])
    new = []
    for check, target in wanted:
        cid = hashlib.sha256(f"{topic_id}\0{check}\0{target}".encode()).hexdigest()[:12]
        f = suite_dir / "cases" / f"{cid}.json"
        if f.exists():
            continue
        stage = STAGE[check]
        src = snap / f"stage-{INPUT_STAGE[stage]:02d}"
        if not src.is_dir():
            raise EvalInputMissing(f"{src} missing: cannot snapshot the input of stage {stage}")
        rel = f"inputs/{cid}"
        shutil.copytree(src, suite_dir / rel / src.name, dirs_exist_ok=True)
        case = RegressionCase(case_id=cid, topic_id=topic_id, stage=stage, check=check, target=target,
                              stage_input_path=rel, created_from_run=str(run_dir))
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(case.model_dump_json(indent=2))  # written last: a crash leaves no case without its input
        new.append(case)
    return new


def run_suite(suite_dir: Path, run_fn: Callable[[RegressionCase], CaseOutcome]) -> SuiteResult:
    """Replays every case with run_fn (current prompts). A raising run_fn fails that case only."""
    files = sorted((Path(suite_dir) / "cases").glob("*.json"))
    failed, details = [], {}
    for f in files:
        case = RegressionCase.model_validate_json(f.read_text())
        try:
            out = run_fn(case)
        except Exception as e:  # type only: the message may carry text the improver must not see
            failed.append(case.case_id)
            details[case.case_id] = type(e).__name__
            continue
        if not out.passed:
            failed.append(case.case_id)
            details[case.case_id] = out.detail
    return SuiteResult(passed=not failed, failed=failed, n_cases=len(files), details=details)
