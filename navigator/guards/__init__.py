"""Leak guards. Scoring-side only: every entry point raises ForbiddenInAgent when NAVIGATOR_AGENT is set."""
import json
from pathlib import Path

from navigator.guards.leak_quiz import check_quiz_leak
from navigator.guards.leak_search import check_search_leak
from navigator.guards.models import GuardResult, KnownPaper, LeakDetected, QuizItem
from navigator.search.sources import ForbiddenInAgent, in_agent

_DIR = Path(__file__).parent
MAX_POST_CORRECT, MIN_PRE_CORRECT = 2, 5  # of 20 post-T and of 10 pre-T


def load_data() -> tuple[list[KnownPaper], list[QuizItem], list[QuizItem]]:
    q = json.loads((_DIR / "quiz.json").read_text())
    return ([KnownPaper(**p) for p in json.loads((_DIR / "known_later.json").read_text())],
            [QuizItem(**x) for x in q["post_T"]], [QuizItem(**x) for x in q["pre_T"]])


def run_all_guards(search, llm, known_later, post_T_items, pre_T_items, cfg, *,
                   max_post_correct: int = MAX_POST_CORRECT, min_pre_correct: int = MIN_PRE_CORRECT
                   ) -> list[GuardResult]:
    if in_agent():
        raise ForbiddenInAgent("leak guards must never run inside the agent process")
    stale = [f"FAIL data: {x.url if hasattr(x, 'url') else x.source_url} dated {x.published} is before T={cfg.T}"
             for x in [*known_later, *post_T_items] if x.published < cfg.T]
    data = GuardResult(passed=not stale, details=stale or ["data dates all on or after T"])
    results = [data, check_search_leak(search, known_later),
               check_quiz_leak(llm, post_T_items, pre_T_items, max_post_correct, min_pre_correct)]
    if bad := [d for r in results if not r.passed for d in r.details]:
        raise LeakDetected("leak guard failed:\n" + "\n".join(bad))
    return results


def require_guards(search, llm, cfg, **kw) -> list[GuardResult]:
    """Call first in every test-run entry point."""
    if in_agent():
        raise ForbiddenInAgent("leak guards must never run inside the agent process")
    return run_all_guards(search, llm, *load_data(), cfg, **kw)
