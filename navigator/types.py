from datetime import date
from pathlib import Path

from pydantic import BaseModel


class Paper(BaseModel):
    id: str
    title: str
    abstract: str
    published: date
    source: str
    doi: str | None = None


class Gap(BaseModel):
    text: str
    rank: int


class StageScores(BaseModel):
    screening_recall: float | None  # None: the topic has no key papers (dry topics only), recall not computed
    false_gap_rate: float  # 0.0 when there are no gaps; n_gaps tells the two apart
    specific_rate: float | None = None  # None: specificity flags not provided
    citations_real: float | None = None
    n_gaps: int = 0


class Scores(BaseModel):
    # None means not computed (no ok gap, topic excluded, or metric not run); never NaN
    n_gaps: int  # all gaps, failed ones included
    n_failed: int  # gaps the judge could not score (ok=False)
    mean_match: float | None = None  # over ok gaps only
    hit_rate: float | None = None  # hits / ok gaps
    failure_share: float | None = None  # n_failed / n_gaps
    # sensitivity analysis: failed gaps and gaps missing below expected_gaps scored 1; primary stays mean_match
    mean_match_penalized: float | None = None
    false_gap_rate: float | None = None
    specificity: float | None = None
    real_screen_recall: float | None = None  # real-label screening recall, higher is better; None: not computed
    excluded: bool = False
    excluded_reason: str | None = None
    n_no_candidates: int | None = None  # ok gaps with an empty shortlist (best None); None: not recorded (old files)


class Decision(BaseModel):
    keep: bool
    reasons: list[str]  # fixed vocabulary (navigator/loop/gate.py), no numbers; improver-visible via improver_safe_reasons
    checks: dict[str, bool] = {}
    needs_human: bool = False  # checks 1-3 passed and no human answer yet: the caller must ask
    # numeric gate details: SCORING-SIDE ONLY, never shown to the improver
    gain: float | None = None
    margin: float | None = None
    details_scoring_side: dict = {}


class Phase1Result(BaseModel):
    gaps: list[Gap]  # at most 10, ranks 1..n, never padded or invented
    retrieved: list[Paper]  # every paper the search proxy returned to ARC in this run, first-seen order
    n_dropped: int = 0  # empty or duplicate gaps removed by the parser
    parse_ok: bool = True  # False whenever gaps came from no parseable model output (status not ok/repaired)
    # ok | repaired (one reformat call) | parse_failed | fallback_used (ARC's canned _default_hypotheses text,
    # no repair call) | missing (no stage-08/hypotheses.md, no repair call); the last three always have gaps == []
    status: str = "ok"
    # queries ARC's search patch skipped after a source failure (arc_entry, search_skips.jsonl); any skip makes the run
    # degraded, never clean: its retrieved set can differ from a sibling system's for the same query (D-T23)
    skipped_queries: list[str] = []
    degraded_retrieval: bool = False
    # dry runs only (D-T26): the proxy sources actually used when not the default pair; such a run is never clean
    search_sources: list[str] = []
    nondefault_sources: bool = False


class FullRunResult(BaseModel):
    """Phase 2 (ARC stages 1-23) for one (system, topic, seed); see arc_runner.run_full."""
    paper_tex: Path | None  # stage-22/paper.tex; None when ARC did not reach or finish stage 22
    result_files: list[Path]  # JSON/CSV/TXT/log files under stage-12*, stage-13*, stage-14* + root experiment_summary_best.json
    references: list[dict]  # stage-22/references.bib entries (integrity.citations.parse_bibtex)
    stage_status: dict[int, str]  # every stage 1-23: done | failed | not_run
    retrieved: list[Paper]  # every paper the search proxy returned to ARC in this run
