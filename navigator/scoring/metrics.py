"""Main score and secondary metrics. Scoring only; every entry point refuses to run in the agent.

Definitions (decisions.md D35):
- Per gap: best = max judge score over the top-20 most similar candidates (matcher).
- mean_match: mean best over ok gaps only. hit_rate: hits / ok gaps, hit = best >= threshold.
  Failed gaps (judge ok=False) are never scored 0; they are counted in n_failed and n_gaps.
- failure_share = n_failed / n_gaps. mean_match_penalized (sensitivity analysis): mean over
  max(n_gaps, expected_gaps) slots where failed gaps, ok gaps with no candidates and missing gaps
  (fewer than expected_gaps returned) score 1. The primary mean_match is unchanged.
- A topic whose future pool has fewer than 20 papers is excluded (excluded=True) with no LLM calls.
- false_gap_rate: per gap, PastSearch.search(gap text, limit=PAST_LIMIT), top 20 by matcher, judged;
  the gap is false if best >= threshold. Rate = false gaps / ok gaps.
- specificity: 1 - share of gaps that hit (best >= threshold) against the pool of at least one of up to
  3 other topics: sorted topic names, own topic and topics with pools under 20 papers skipped, first 3.
  Stops at the first hit per gap. Gaps where no comparison was ok are left out of the denominator.
- Any rate with an empty denominator is None (never NaN).
- score_system, false_gap_rate and specificity (require_frozen=True by default) use the frozen mode and threshold
  unless given and refuse to run unless navigator/scoring/frozen.json matches the judge contract: sha256 of
  judge_prompt.txt and judge.py, mode, threshold, and the llm's spec.model / spec.provider (navigator/scoring/freeze.py).
  Dev-time tests pass require_frozen=False, which then needs an explicit threshold (mode defaults to array).
"""
from navigator.scoring import freeze
from navigator.scoring.judge import PROMPT_PATH, _judge_checked, empty_gap_result, has_content
from navigator.scoring.matcher import top_k_similar
from navigator.search.sources import ForbiddenInAgent, in_agent
from navigator.types import Gap, Paper, Scores

K = 20
MIN_POOL = 20
PAST_LIMIT = 100


class JudgeIsAgentProvider(ValueError):
    """The judge LLM is from the agent's provider: the judge must stay a different provider (CLAUDE.md)."""


def _check_provider(llm, agent_provider: str | None) -> None:
    if agent_provider is None:
        from navigator.config.loader import load_config
        from navigator.systems.factory import ROOT
        agent_provider = load_config(ROOT / "navigator/config/base.yaml").agent.provider
    got = getattr(getattr(llm, "spec", None), "provider", None)
    if got is not None and str(got).casefold() == str(agent_provider).casefold():
        raise JudgeIsAgentProvider(f"the judge LLM's provider {got!r} is the agent's provider: refusing to score "
                                   "(the judge must be a different provider from the agent)")


def _guard(name: str) -> None:
    if in_agent():
        raise ForbiddenInAgent(f"{name} must never run inside the agent process")


def _best(gap, pool, llm, embedder, mode="array"):
    # has_content once per gap; an empty gap skips the matcher and the judge (ok=False, no call)
    if not has_content(gap.text):
        return empty_gap_result(gap, mode)
    return _judge_checked(gap, top_k_similar(gap, pool, K, embedder=embedder), llm, mode)


def _gate(llm, mode, threshold, require_frozen: bool) -> tuple[str, int]:
    """Mode and threshold to score with. With require_frozen (the default everywhere) they default to the frozen
    ones and the whole judge contract must match frozen.json, including the llm's model and provider (D39)."""
    if not require_frozen:
        if threshold is None:
            raise ValueError("threshold is required when the frozen judge is not used")
        return mode or "array", threshold
    rec = freeze.load_frozen()
    mode = rec["mode"] if mode is None else mode
    threshold = rec["threshold"] if threshold is None else threshold
    spec = getattr(llm, "spec", None)  # no spec: model unknown, never matches
    freeze.assert_frozen_matches(PROMPT_PATH, mode, threshold=threshold, model=getattr(spec, "model", None),
                                 provider=getattr(spec, "provider", None))
    return mode, threshold


def judge_results(gaps: list[Gap], pool: list[Paper], llm, *, embedder=None, mode: str | None = None,
                  require_frozen: bool = True) -> list:
    """One JudgeResult per gap over its top-K shortlist of pool (per-candidate scores, no threshold). With
    require_frozen the frozen mode is used and the judge contract checked; require_frozen=False uses mode (default
    array) and is allowed outside tests ONLY in navigator/devbaseline/baseline.py (decisions.md D62)."""
    _guard("judge_results")
    if require_frozen:
        mode, _ = _gate(llm, mode, None, True)
    return [_best(g, pool, llm, embedder, mode or "array") for g in gaps]


def _rate(flags: list[bool]) -> float | None:
    return sum(flags) / len(flags) if flags else None


def _penalized(results, expected_gaps: int) -> float | None:
    vals = [r.best if r.ok and r.best is not None else 1 for r in results]
    vals += [1] * (expected_gaps - len(vals))
    return sum(vals) / len(vals) if vals else None


def score_system(gaps_by_topic: dict[str, list[Gap]], pools: dict[str, list[Paper]], llm, threshold: int | None = None,
                 *, embedder=None, mode: str | None = None, expected_gaps: int = 10,
                 require_frozen: bool = True, agent_provider: str | None = None) -> dict[str, Scores]:
    """agent_provider defaults to base.yaml's agent provider; a judge llm of the same provider is refused
    (JudgeIsAgentProvider), on top of the config loader's check. n_no_candidates counts ok gaps whose shortlist was
    empty (best None): they are in neither n_failed nor mean_match."""
    _guard("score_system")
    _check_provider(llm, agent_provider)
    mode, threshold = _gate(llm, mode, threshold, require_frozen)
    out = {}
    for topic, gaps in gaps_by_topic.items():
        pool = pools.get(topic, [])
        if len(pool) < MIN_POOL:
            out[topic] = Scores(n_gaps=len(gaps), n_failed=0, excluded=True,
                                excluded_reason=f"future pool has {len(pool)} papers (< {MIN_POOL})")
            continue
        results = [_best(g, pool, llm, embedder, mode) for g in gaps]
        bests = [r.best for r in results if r.ok and r.best is not None]
        out[topic] = Scores(n_gaps=len(gaps), n_failed=sum(not r.ok for r in results),
                            mean_match=sum(bests) / len(bests) if bests else None,
                            hit_rate=_rate([b >= threshold for b in bests]),
                            failure_share=_rate([not r.ok for r in results]),
                            mean_match_penalized=_penalized(results, expected_gaps),
                            n_no_candidates=sum(r.ok and r.best is None for r in results))
    return out


def false_gap_rate(gaps: list[Gap], past_search, llm, threshold: int | None = None, *, embedder=None,
                   mode: str | None = None, require_frozen: bool = True) -> float | None:
    _guard("false_gap_rate")
    mode, threshold = _gate(llm, mode, threshold, require_frozen)
    flags = []
    for g in gaps:
        r = _best(g, past_search.search(g.text.strip(), limit=PAST_LIMIT), llm, embedder, mode)
        if r.ok:
            flags.append(r.best is not None and r.best >= threshold)
    return _rate(flags)


def specificity(gaps: list[Gap], other_pools: dict[str, list[Paper]], llm, threshold: int | None = None, *,
                own_topic: str, embedder=None, max_other_topics: int = 3, mode: str | None = None,
                require_frozen: bool = True) -> float | None:
    _guard("specificity")
    mode, threshold = _gate(llm, mode, threshold, require_frozen)
    topics = [t for t in sorted(other_pools) if t != own_topic and len(other_pools[t]) >= MIN_POOL][:max_other_topics]
    flags = []
    for g in gaps:
        hit, any_ok = False, False
        for t in topics:
            r = _best(g, other_pools[t], llm, embedder, mode)
            any_ok |= r.ok
            if r.ok and r.best is not None and r.best >= threshold:
                hit = True
                break
        if any_ok:
            flags.append(hit)
    rate = _rate(flags)
    return None if rate is None else 1 - rate
