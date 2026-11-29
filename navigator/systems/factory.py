"""One agent LLM, rate limiter and SpendTracker per process (one Groq account = one limiter).

Every ARC run in this process shares them, so the token-per-day window and the spend caps carry across runs.
Runs default to one at a time (arc_runner holds a process lock and the shim port is fixed): parallel ARC runs
multiply load on a free tier and would each need their own shim port. Separate processes do NOT share a
limiter, so do not run two runner processes against one free-tier account.
"""
import threading
from dataclasses import dataclass
from pathlib import Path

from navigator.config.loader import Config, load_config
from navigator.llm import LLM, OllamaTransport, SpendTracker, default_transport
from navigator.ratelimit import RateLimiter

ROOT = Path(__file__).resolve().parent.parent.parent


def reject_dropped(system: str) -> None:
    """System B was dropped (decisions.md D92): ARC writes no lessons in stages 1-8 (D83), so B equals A."""
    if system == "B":
        raise ValueError("system B was dropped (D92): ARC writes no lessons in stages 1-8 (D83), so B equals A; "
                         "valid systems are S, A and C")


@dataclass
class Agent:
    llm: LLM
    limiter: RateLimiter | None
    tracker: SpendTracker


_agent: Agent | None = None
_lock = threading.Lock()


def get_agent(cfg: Config | None = None) -> Agent:
    """The process-wide agent. cfg is used only by the first call; later calls return the same objects."""
    global _agent
    with _lock:
        if _agent is None:
            cfg = cfg or load_config(ROOT / "navigator/config/base.yaml")
            limiter, tracker = RateLimiter.from_spec(cfg.agent), SpendTracker(cfg.budgets)
            transport = OllamaTransport(cfg.ollama) if cfg.agent.provider == "ollama" else default_transport
            llm = LLM(cfg.agent, tracker=tracker, limiter=limiter, cache_dir=ROOT / "cache" / "llm",
                      transport=transport)
            _agent = Agent(llm, limiter, tracker)
        return _agent
