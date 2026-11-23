"""Leak guards. Scoring-side only: every entry point raises ForbiddenInAgent when NAVIGATOR_AGENT is set."""
import json
from pathlib import Path

from navigator.config.loader import add_months
from navigator.guards.leak_quiz import check_quiz_leak
from navigator.guards.leak_search import check_search_leak
from navigator.guards.models import ControlPaper, GuardResult, KnownPaper, LeakDetected, QuizItem, check_thresholds
from navigator.search.sources import ForbiddenInAgent, in_agent

_DIR = Path(__file__).parent


def load_data() -> tuple[list[KnownPaper], list[QuizItem], list[QuizItem], list[ControlPaper]]:
    q = json.loads((_DIR / "quiz.json").read_text())
    return ([KnownPaper(**p) for p in json.loads((_DIR / "known_later.json").read_text())],
            [QuizItem(**x) for x in q["post_T"]], [QuizItem(**x) for x in q["pre_T"]],
            [ControlPaper(**x) for x in json.loads((_DIR / "search_control.json").read_text())])


def run_all_guards(search, llm, known_later, post_T_items, pre_T_items, cfg, *, search_control,
                   max_post_correct: int | None = None, min_pre_correct: int | None = None,
                   min_control_found: int | None = None) -> list[GuardResult]:
    """Thresholds default to cfg.guards; overrides that weaken them raise ValueError."""
    if in_agent():
        raise ForbiddenInAgent("leak guards must never run inside the agent process")
    g = cfg.guards
    max_post_correct = g.max_post_correct if max_post_correct is None else max_post_correct
    min_pre_correct = g.min_pre_correct if min_pre_correct is None else min_pre_correct
    min_control_found = g.min_control_found if min_control_found is None else min_control_found
    check_thresholds(max_post_correct=max_post_correct, min_pre_correct=min_pre_correct,
                     min_control_found=min_control_found)
    def where(x):
        return x.url if hasattr(x, "url") else x.source_url
    cutoff, T, sd = cfg.agent.training_cutoff, cfg.T, cfg.scoring_date
    if cutoff is None:  # undocumented cutoff (D85): quiz controls must still predate the latest cutoff the loader allows
        cutoff = add_months(T, -3)
    stale = [f"FAIL data: {where(x)} dated {x.published} is before T={T}"
             for x in [*known_later, *post_T_items] if x.published < T]
    stale += [f"FAIL data: {where(x)} dated {x.published} is on or after the scoring date {sd}"
              for x in [*known_later, *post_T_items] if x.published >= sd]
    stale += [f"FAIL data: pre-T quiz control {where(x)} dated {x.published} is not before the agent model's "
              f"training cutoff {cutoff}" for x in pre_T_items if x.published >= cutoff]
    # a search positive control only has to be findable by PastSearch: before T is enough (final review M14)
    stale += [f"FAIL data: search control {where(x)} dated {x.published} is not before T={T}"
              for x in search_control if x.published >= T]
    data = GuardResult(passed=not stale, details=stale or ["data dates: post-T items in [T, scoring date), pre-T "
                                                           "quiz controls before the agent's training cutoff, "
                                                           "search controls before T"])
    results = [data, check_search_leak(search, known_later, search_control, min_control_found),
               check_quiz_leak(llm, post_T_items, pre_T_items, max_post_correct, min_pre_correct)]
    if bad := [d for r in results if not r.passed for d in r.details]:
        raise LeakDetected("leak guard failed:\n" + "\n".join(bad))
    return results


def require_guards(search, llm, cfg, **kw) -> list[GuardResult]:
    """Call first in every test-run entry point."""
    if in_agent():
        raise ForbiddenInAgent("leak guards must never run inside the agent process")
    kl, post, pre, control = load_data()
    return run_all_guards(search, llm, kl, post, pre, cfg, search_control=control, **kw)
