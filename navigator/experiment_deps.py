"""What the test-topic experiment (Task 17a) needs from the outside world: a Protocol, so run_test_experiment is
unit-tested with fakes, and RealExperimentDeps, the real wiring (ARC runner, S, future pools, frozen judge, guards).

Fairness (ruling 4): every system runs with the SAME agent (one LLM spec, one SpendTracker, one per-run cap), the
same T and the same PastSearch-through-the-proxy search; S reads A's retrieved papers of the SAME topic and seed.
B differs from A only by lessons (the snapshot copies navigator/lessons/dev_seed for B and C); C differs from B only
by the frozen state's override files and C.yaml (phase1_kwargs). The agent receives topic_area(topic_id), never the
id: the id only names host-side run dirs.
"""
import hashlib
import logging
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel

from navigator.config.loader import Config
from navigator.llm import LLM, SpendTracker
from navigator.loop.state import FrozenState
from navigator.types import Gap, Paper, Scores

log = logging.getLogger(__name__)


class SystemOutput(BaseModel):
    """One (system, topic, seed) run's phase-1 output. tokens: agent tokens of the run (None: not measurable)."""
    gaps: list[Gap]
    retrieved_ids: list[str]
    n_dropped: int | None = None  # None for S (run_S does not report dropped gaps)
    parse_ok: bool = True
    status: str = "ok"
    tokens: int | None = None


class MissingInput(FileNotFoundError):
    pass


class ExperimentDeps(Protocol):
    cfg: Config
    spend: SpendTracker
    judge_llm: LLM

    def protocol(self) -> dict: ...  # sha256 of the config, prompt, judge and lessons files the results depend on

    def judge_frozen(self) -> None: ...  # raise unless the judge contract matches frozen.json

    def guards(self) -> None: ...  # leak guards; raise on failure (they spend agent LLM calls)

    def run_system(self, system: str, topic_id: str, area: str, seed: int,
                   state: FrozenState) -> SystemOutput: ...  # state is used by C only

    def build_pool(self, topic_id: str) -> list[Paper]: ...  # after every A seed of the topic has run

    def score(self, topic_id: str, gaps: list[Gap], pools: dict[str, list[Paper]]) -> Scores: ...


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
