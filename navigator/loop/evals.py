"""Stage evals and the improver's view of a run (Task 13).

Consumes per-gap boolean flags built on the scoring side (false gaps against pre-T papers, specificity against
other topics); this module never imports the judge or the metrics. The improver sees improver_view() text only:
stage-level failures and trace facts, never a judge score, rationale, post-T or test-topic information.
"""
import re
from collections import defaultdict

from navigator.loop.trace import StageTrace
from navigator.search.timesplit import identity
from navigator.topics.loader import load_split
from navigator.types import Gap, StageScores


class EvalInputMissing(RuntimeError):
    pass


class ViewLeak(RuntimeError):
    pass


def _strip_version(key: str) -> str:
    return re.sub(r"^(arxiv:.+?)v\d+$", r"\1", key)


def norm_key(k: str) -> str:
    """A key paper id ("doi:...", raw DOI or DOI URL, "arxiv:...", "title:...") in identity() form."""
    k = k.strip()
    if k.startswith("title:"):
        return identity("", None, k[6:])
    if k.lower().startswith("arxiv:"):
        return _strip_version("arxiv:" + k[6:])
    return _strip_version(identity("", k.removeprefix("doi:"), ""))


def _row_keys(row: dict) -> set[str]:
    pid, doi, title = str(row.get("paper_id") or row.get("id") or ""), row.get("doi") or None, row.get("title") or ""
    keys = {identity(pid, doi, ""), identity(pid, None, "")}
    if row.get("arxiv_id"):
        keys.add("arxiv:" + str(row["arxiv_id"]))
    if title.strip():
        keys.add(identity("", None, title))
    return {_strip_version(k) for k in keys} - {"title:"}


def kept_papers(trace: list[StageTrace]) -> list[dict]:
    """Papers KEPT by stage 5: the rows of stage-05/shortlist.jsonl, which arc_runner copies into the stage-5
    trace record as outputs["shortlist"] (paper_id, title, doi, arxiv_id). The last stage-5 record wins."""
    rows = [t.outputs["shortlist"] for t in trace
            if t.stage == 5 and isinstance(t.outputs, dict) and isinstance(t.outputs.get("shortlist"), list)]
    if not rows:
        raise EvalInputMissing("trace has no stage-5 shortlist: screening recall cannot be computed")
    return rows[-1]


def missed_key_papers(trace: list[StageTrace], key_papers: list[str]) -> list[str]:
    """Key papers whose identity key (DOI, arXiv id without version, or normalised title) matches no kept paper."""
    kept = set().union(*(_row_keys(r) for r in kept_papers(trace)))
    return [k for k in key_papers if norm_key(k) not in kept]


def _share(flags: list[bool], gaps: list[Gap], name: str) -> float:
    if len(flags) != len(gaps):
        raise ValueError(f"{name}: {len(flags)} flags for {len(gaps)} gaps")
    return sum(flags) / len(flags) if flags else 0.0


def eval_run(trace: list[StageTrace], gaps: list[Gap], key_papers: list[str], false_gap_flags: list[bool],
             specific_flags: list[bool] | None = None) -> StageScores:
    """screening_recall: share of key_papers kept by stage 5 (see kept_papers, missed_key_papers).
    false_gap_rate / specific_rate: share of True flags, one flag per gap in gaps order; 0.0 for no gaps
    (n_gaps = 0 tells it apart). specific_rate is None when specific_flags is not given."""
    if not key_papers:
        raise EvalInputMissing("no key papers: screening recall has no denominator")
    recall = 1 - len(missed_key_papers(trace, key_papers)) / len(key_papers)
    return StageScores(screening_recall=recall, false_gap_rate=_share(false_gap_flags, gaps, "false_gap_flags"),
                       specific_rate=None if specific_flags is None else _share(specific_flags, gaps, "specific_flags"),
                       n_gaps=len(gaps))


# Numbers allowed in the view: integers (stage numbers, counts, ranks, years in titles), USD costs and paper ids.
# Anything else that looks like a score fails closed.
_ALLOWED_NUM = re.compile(r"USD \d+\.\d+|\b(?:arxiv|doi):\S+", re.I)
_FORBIDDEN = [re.compile(r"judge", re.I), re.compile(r"score\w*\W{0,3}\d", re.I), re.compile(r"\d+\.\d+"),
              re.compile(r"\d+\s*%"), re.compile(r"\d+\s*/\s*10\b")]


def _check_view(text: str) -> None:
    stripped = _ALLOWED_NUM.sub("", text)
    for p in _FORBIDDEN:
        if m := p.search(stripped):
            raise ViewLeak(f"improver view contains a forbidden pattern {p.pattern!r}: {m.group(0)!r}")


def improver_view(stage_scores: StageScores, trace: list[StageTrace], *, topic_id: str,
                  missed_key_papers: list[str] | None = None,
                  false_gaps: list[tuple[int, str, str | None]] | None = None) -> str:
    """Plain text for the improver. false_gaps: (gap rank, gap text, title of the pre-T paper that already
    addressed it or None). Only dev topics; raises ViewLeak on any score-like content."""
    if topic_id not in load_split().dev:
        raise ViewLeak(f"topic {topic_id!r} is not a dev topic; the improver may only see dev runs")
    calls, cost = defaultdict(int), defaultdict(float)
    for t in trace:
        calls[t.stage] += len(t.tool_calls)
        cost[t.stage] += t.cost_usd
    lines = [f"Run report for topic {topic_id}", "", "Per stage:"]
    lines += [f"  stage {s}: tool calls {calls[s]}, cost USD {cost[s]:.4f}" for s in sorted(calls)]
    if missed_key_papers:
        lines += ["", f"stage 5 (screening) dropped {len(missed_key_papers)} landmark papers that should be kept:"]
        lines += [f"  - {k}" for k in missed_key_papers]
    if false_gaps:
        lines += ["", f"stage 8 proposed {len(false_gaps)} gaps that were already addressed before the cutoff:"]
        for rank, text, title in false_gaps:
            lines.append(f"  - gap {rank}: {text}" + (f" (already addressed by: {title})" if title else ""))
    if stage_scores.specific_rate is not None and stage_scores.n_gaps:
        n = round(stage_scores.n_gaps * (1 - stage_scores.specific_rate))
        if n:
            lines += ["", f"Specificity problems: {n} of {stage_scores.n_gaps} gaps are generic and would fit "
                          "other topics too; make gaps name this topic's own methods and settings."]
    text = "\n".join(lines) + "\n"
    _check_view(text)
    return text
