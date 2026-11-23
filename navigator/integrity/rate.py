"""Integrity failure rate of one phase-2 paper and the H2 comparison (exploratory, never confirmatory: H1 is the
only confirmatory test). Scoring side: raises ForbiddenInAgent in the agent process.

rate = (citation failures + unmatched numbers) / (citations checked + numeric claims examined). A unit with no
paper (ARC never reached stage 22, or paper.tex is missing) has rate None and unit_failed=True; a paper with no
checkable claim has rate None with reason "no checkable claims" (0.0 would read as a perfect paper). The rate
inherits the approximations of citations.py and numbers.py (see their docstrings).

What H2 measures: ARC's stage-22 paper.tex AFTER ARC's own stage-22 fabrication sanitisation (unverified numbers
replaced, _review_publish.py:1546-1560 and the REJECT path at 2165-2300) and with ARC's own citation checks, the
same for every system. sanitised_by_arc reports, best effort, whether ARC changed this paper: True when
stage-22/sanitization_report.json says sanitized / numbers_replaced / prose_numbers_replaced, or
paper_verification.json says passed false; False when the report exists and says none of that; None when unknown.
Result files that do not exist are skipped; result_files_used lists the ones read, result_pool_empty flags a
paper checked against no result file at all (every numeric claim then fails).
"""
import json
from pathlib import Path
from typing import NamedTuple

from pydantic import BaseModel

from navigator.integrity.citations import SUPPORT_PROMPT_SHA256, CitationFailure, check_citations
from navigator.integrity.numbers import unsupported_numbers
from navigator.scoring.stats import Comparison, compare
from navigator.search.sources import ForbiddenInAgent, Source, in_agent

H2_LABEL = "H2 (exploratory): integrity failure rate, C minus A"


class IntegrityResult(BaseModel):
    rate: float | None
    n_claims: int
    n_failures: int
    citation_failures: list[CitationFailure]
    number_failures: list[str]
    unit_failed: bool
    reason: str | None = None
    n_title_only: int = 0  # cited entries with a title but no DOI / arXiv id (weaker existence evidence)
    sanitised_by_arc: bool | None = None
    result_files_used: list[Path] = []
    result_pool_empty: bool = True
    support_check: str = "off"  # "off" | "unvalidated support check"
    support_prompt_sha256: str | None = None


class H2Comparison(NamedTuple):
    label: str
    comparison: Comparison  # diff = C minus A on topic rates: positive means C fails more; excluded lists dropped topics
    confirmatory: bool = False


def _guard(name: str) -> None:
    if in_agent():
        raise ForbiddenInAgent(f"{name} is scoring-side and must never run inside the agent process")


def integrity_failure_rate(paper_tex: Path | None, result_files: list[Path], references: list[dict], source: Source,
                           *, check_support: bool = False, judge_llm=None,
                           frozen_path: Path | None = None) -> IntegrityResult:
    _guard("integrity_failure_rate")
    if paper_tex is None or not Path(paper_tex).is_file():
        return IntegrityResult(rate=None, n_claims=0, n_failures=0, citation_failures=[], number_failures=[],
                               unit_failed=True, reason="no paper: ARC did not produce stage-22 paper.tex")
    cites = check_citations(paper_tex, references, source, check_support=check_support, judge_llm=judge_llm,
                            frozen_path=frozen_path)
    used = [Path(f) for f in result_files if Path(f).is_file()]
    nums = unsupported_numbers(paper_tex, used)
    n_claims = cites.n_checked + nums.n_claims
    n_fail = len(cites.failures) + len(nums.failures)
    return IntegrityResult(rate=n_fail / n_claims if n_claims else None, n_claims=n_claims, n_failures=n_fail,
                           citation_failures=cites.failures, number_failures=nums.failures, unit_failed=False,
                           reason=None if n_claims else "no checkable claims", n_title_only=cites.n_title_only,
                           sanitised_by_arc=sanitised_by_arc(Path(paper_tex).parent), result_files_used=used,
                           result_pool_empty=not used,
                           support_check="unvalidated support check" if check_support else "off",
                           support_prompt_sha256=SUPPORT_PROMPT_SHA256 if check_support else None)


def _read_json(p: Path) -> dict | None:
    try:
        d = json.loads(p.read_text())
        return d if isinstance(d, dict) else None
    except (OSError, ValueError):
        return None


def sanitised_by_arc(stage_dir: Path) -> bool | None:
    """Best effort from ARC's stage-22 reports next to paper.tex (see the module docstring)."""
    san, ver = _read_json(stage_dir / "sanitization_report.json"), _read_json(stage_dir / "paper_verification.json")
    if san is None and ver is None:
        return None
    if san and (san.get("sanitized") or san.get("numbers_replaced") or san.get("prose_numbers_replaced")):
        return True
    if ver and ver.get("passed") is False:
        return True
    return False


def compare_h2(a_rates: dict[str, float | None], c_rates: dict[str, float | None], n_boot: int = 10000,
               seed: int = 0) -> H2Comparison:
    """Topic-level rates (seeds already averaged per topic). A topic where either side is None is excluded on both
    sides by compare and listed in comparison.excluded; None is never coerced to 0."""
    _guard("compare_h2")
    return H2Comparison(H2_LABEL, compare(c_rates, a_rates, n_boot=n_boot, seed=seed))
