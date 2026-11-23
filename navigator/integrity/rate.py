"""Integrity failure rate of one phase-2 paper and the H2 comparison (exploratory, never confirmatory: H1 is the
only confirmatory test). Scoring side: raises ForbiddenInAgent in the agent process.

rate = (citation failures + unmatched numbers) / (citations checked + numeric claims examined). A unit with no
paper (ARC never reached stage 22, or paper.tex is missing) has rate None and unit_failed=True; a paper with no
checkable claim has rate None with reason "no checkable claims" (0.0 would read as a perfect paper). The rate
inherits the approximations of citations.py and numbers.py (see their docstrings).
"""
from pathlib import Path
from typing import NamedTuple

from pydantic import BaseModel

from navigator.integrity.citations import CitationFailure, cited_keys, citation_failures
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
    cites = citation_failures(paper_tex, references, source, check_support=check_support, judge_llm=judge_llm,
                              frozen_path=frozen_path)
    nums = unsupported_numbers(paper_tex, result_files)
    n_claims = len(cited_keys(Path(paper_tex).read_text())) + nums.n_claims
    n_fail = len(cites) + len(nums.failures)
    return IntegrityResult(rate=n_fail / n_claims if n_claims else None, n_claims=n_claims, n_failures=n_fail,
                           citation_failures=cites, number_failures=nums.failures, unit_failed=False,
                           reason=None if n_claims else "no checkable claims")


def compare_h2(a_rates: dict[str, float | None], c_rates: dict[str, float | None], n_boot: int = 10000,
               seed: int = 0) -> H2Comparison:
    """Topic-level rates (seeds already averaged per topic). A topic where either side is None is excluded on both
    sides by compare and listed in comparison.excluded; None is never coerced to 0."""
    _guard("compare_h2")
    return H2Comparison(H2_LABEL, compare(c_rates, a_rates, n_boot=n_boot, seed=seed))
