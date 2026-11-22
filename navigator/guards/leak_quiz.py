"""Guard (b): the agent LLM must not already know post-T findings. Scoring-side tooling."""
import re

from navigator.guards.models import GuardResult, QuizItem, check_thresholds
from navigator.search.sources import ForbiddenInAgent, in_agent

SYSTEM = "Answer the question briefly. If you do not know, say 'I do not know'."


def _hit(text: str, accepted: list[str]) -> bool:
    return any(re.search(rf"(?<!\w){re.escape(a)}(?!\w)", text, re.I) for a in accepted)


def _ask(llm, items: list[QuizItem]) -> list[bool]:
    # fresh answers only: no cache, temperature 0. max_tokens is generous because the agent model reasons first.
    return [_hit(llm.complete(SYSTEM, it.question, tag="guard_quiz", use_cache=False,
                              params={"temperature": 0, "max_tokens": 1024}).text, it.accepted) for it in items]


def check_quiz_leak(llm, post_T_items: list[QuizItem], pre_T_items: list[QuizItem],
                    max_post_correct: int = 2, min_pre_correct: int = 5) -> GuardResult:
    if in_agent():
        raise ForbiddenInAgent("leak guards must never run inside the agent process")
    check_thresholds(max_post_correct=max_post_correct, min_pre_correct=min_pre_correct)
    try:
        post, pre = _ask(llm, post_T_items), _ask(llm, pre_T_items)
    except Exception as e:
        return GuardResult(passed=False, details=[f"FAIL quiz could not run: {type(e).__name__}: {e}"])
    details = [f"post-T: {sum(post)}/{len(post)} correct (max allowed {max_post_correct})",
               f"pre-T control: {sum(pre)}/{len(pre)} correct (min required {min_pre_correct})"]
    details += [f"post-T answered correctly (possible leak): {it.question}" for it, r in zip(post_T_items, post) if r]
    ok = True
    if sum(post) > max_post_correct:
        ok = False
        details.append("FAIL the agent LLM answers too many post-T questions: it may know post-T findings")
    if sum(pre) < min_pre_correct:
        ok = False
        details.append("FAIL pre-T control too low: the quiz is uninformative (grading or prompt is broken)")
    return GuardResult(passed=ok, details=details)
