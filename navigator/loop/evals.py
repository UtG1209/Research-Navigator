"""Stage evals and the improver's view of a run (Task 13).

Consumes per-gap boolean flags built on the scoring side (false gaps against pre-T papers, specificity against
other topics); this module never imports the judge or the metrics. The improver sees improver_view() text only:
stage-level failures and trace facts, never a judge score, rationale, post-T or test-topic information.
"""
import re
from collections import defaultdict

from navigator.loop.trace import StageTrace
from navigator.search.timesplit import identity
from navigator.topics.loader import TopicNotAllowed, check_allowed, load_topics
from navigator.types import Gap, StageScores


class EvalInputMissing(RuntimeError):
    pass


class ViewLeak(RuntimeError):
    pass


class TopicMismatch(RuntimeError):
    pass


class ImproverView(str):
    """The text improver_view returns; propose_change accepts nothing else (a plain str is refused)."""


def topic_id_of(value) -> str | None:
    """A topic id or area name, as run data records it, resolved to the topic id; None if unknown."""
    return next((t.id for t in load_topics() if isinstance(value, str) and value in (t.id, t.area)), None)


def check_run_topic(topic_id: str, trace: list[StageTrace], *recorded) -> None:
    """Fail closed unless every trace record's inputs["topic"] (and each extra recorded value, such as the
    checkpoint topic) resolves to topic_id. An empty trace or a record without a topic raises too."""
    values = [t.inputs.get("topic") if isinstance(t.inputs, dict) else None for t in trace] + list(recorded)
    ids = {topic_id_of(v) for v in values}
    if not trace or ids != {topic_id}:
        raise TopicMismatch(f"run data topics {sorted(map(str, ids))} do not all match {topic_id!r}")


# Key paper ids accepted for display and regression targets: a real DOI or arXiv id, nothing else.
_ID = re.compile(r"doi:10\.\d{4,9}/\S+|arxiv:(?:\d{4}\.\d{4,5}|[a-z][a-z.-]*/\d{7})(?:v\d+)?")


def check_ids(keys: list[str]) -> None:
    for k in keys:
        if not isinstance(k, str) or not _ID.fullmatch(k) or re.search(r"judge|score", k, re.I):
            raise ValueError(f"not a doi:/arxiv: paper id: {k!r}")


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


def _key_paper_keys(k: str | dict) -> tuple[str, set[str]]:
    """(display key, all identity keys). A dict is a key_papers.json entry: key, doi, arxiv_id and title all count."""
    if isinstance(k, str):
        return k, {norm_key(k)}
    keys = {norm_key(k["key"])}
    if k.get("doi"):
        keys.add(norm_key(k["doi"]))
    if k.get("arxiv_id"):
        keys.add(norm_key("arxiv:" + k["arxiv_id"]))
    if (k.get("title") or "").strip():
        keys.add(identity("", None, k["title"]))
    return k["key"], keys


def missed_key_papers(trace: list[StageTrace], key_papers: list[str | dict]) -> list[str]:
    """Display keys of key papers none of whose identity keys (DOI, arXiv id without version, normalised title)
    equals any identity key of a kept paper."""
    kept = set().union(*(_row_keys(r) for r in kept_papers(trace)))
    out = []
    for k in key_papers:
        name, keys = _key_paper_keys(k)
        if not keys & kept:
            out.append(name)
    return out


def _share(flags: list[bool], gaps: list[Gap], name: str) -> float:
    if len(flags) != len(gaps):
        raise ValueError(f"{name}: {len(flags)} flags for {len(gaps)} gaps")
    return sum(flags) / len(flags) if flags else 0.0


def eval_run(trace: list[StageTrace], gaps: list[Gap], key_papers: list[str | dict], false_gap_flags: list[bool],
             specific_flags: list[bool] | None = None, *, missing_key_papers_ok: bool = False) -> StageScores:
    """screening_recall: share of key_papers kept by stage 5 (see kept_papers, missed_key_papers).
    false_gap_rate / specific_rate: share of True flags, one flag per gap in gaps order; 0.0 for no gaps
    (n_gaps = 0 tells it apart). specific_rate is None when specific_flags is not given. No key papers raises
    EvalInputMissing unless missing_key_papers_ok (a dry topic): then screening_recall is None."""
    if not key_papers and not missing_key_papers_ok:
        raise EvalInputMissing("no key papers: screening recall has no denominator")
    recall = 1 - len(missed_key_papers(trace, key_papers)) / len(key_papers) if key_papers else None
    return StageScores(screening_recall=recall, false_gap_rate=_share(false_gap_flags, gaps, "false_gap_flags"),
                       specific_rate=None if specific_flags is None else _share(specific_flags, gaps, "specific_flags"),
                       n_gaps=len(gaps))


# Caller text (gap texts, titles) is checked with these, unstripped. Integers stay allowed (ranks, years).
_FORBIDDEN = [re.compile(r"judge", re.I), re.compile(r"score\w*\W{0,3}\d", re.I), re.compile(r"\d+\.\d+"),
              re.compile(r"\d+\s*%"), re.compile(r"\d+\s*/\s*10\b")]
_COST = re.compile(r"cost USD \d+\.\d{4}$")  # the one decimal the module itself writes


def _check_strict(text: str) -> None:
    for p in _FORBIDDEN:
        if m := p.search(text):
            raise ViewLeak(f"improver view input contains a forbidden pattern {p.pattern!r}: {m.group(0)!r}")


def improver_view(stage_scores: StageScores, trace: list[StageTrace], *, topic_id: str,
                  missed_keys: list[str] | None = None,
                  false_gaps: list[tuple[int, str, str | None]] | None = None,
                  allowed_topics: frozenset[str] | None = None) -> ImproverView:
    """Plain text for the improver. missed_keys: doi:/arxiv: ids (ValueError otherwise). false_gaps: (gap rank,
    gap text, title of the pre-T paper that already addressed it or None), printed in rank order. Only dev topics
    (ViewLeak), only this topic's run (TopicMismatch); caller text with anything score-like raises ViewLeak.
    Takes no SuiteResult: regression details are scoring-side. allowed_topics (default dev only; the loop passes
    topics.allowed_topic_set(dry_run)) must lie inside dev UNION dry: a test topic can never be admitted."""
    if not isinstance(stage_scores, StageScores):
        raise TypeError(f"improver_view takes StageScores, not {type(stage_scores).__name__}")
    try:
        allowed = check_allowed(allowed_topics)
    except TopicNotAllowed as e:
        raise ViewLeak(str(e)) from None
    if topic_id not in allowed:
        raise ViewLeak(f"topic {topic_id!r} is not an allowed (dev or dry-run) topic; the improver sees only those")
    check_run_topic(topic_id, trace)
    missed_keys, false_gaps = missed_keys or [], sorted(false_gaps or [], key=lambda g: g[0])
    check_ids(missed_keys)
    for rank, text, title in false_gaps:
        if not isinstance(rank, int) or isinstance(rank, bool):
            raise ValueError(f"gap rank must be an int, not {rank!r}")
        _check_strict(text)
        _check_strict(title or "")
    calls, cost = defaultdict(int), defaultdict(float)
    for t in trace:
        calls[t.stage] += len(t.tool_calls)
        cost[t.stage] += t.cost_usd
    lines = [f"Run report for topic {topic_id}", "", "Per stage:"]
    lines += [f"  stage {s}: tool calls {calls[s]}, cost USD {cost[s]:.4f}" for s in sorted(calls)]
    for ln in lines:  # generated lines: only the cost decimal is allowed
        _check_strict(_COST.sub("", ln))
    if missed_keys:
        lines += ["", f"stage 5 (screening) dropped {len(missed_keys)} landmark papers that should be kept:"]
        lines += [f"  - {k}" for k in missed_keys]
    if false_gaps:
        lines += ["", f"stage 8 proposed {len(false_gaps)} gaps that were already addressed before the cutoff:"]
        for rank, text, title in false_gaps:
            lines.append(f"  - gap {rank}: {text}" + (f" (already addressed by: {title})" if title else ""))
    if stage_scores.specific_rate is not None and stage_scores.n_gaps:
        n = round(stage_scores.n_gaps * (1 - stage_scores.specific_rate))
        if n:
            lines += ["", f"Specificity problems: {n} of {stage_scores.n_gaps} gaps are generic and would fit "
                          "other topics too; make gaps name this topic's own methods and settings."]
    return ImproverView("\n".join(lines) + "\n")
