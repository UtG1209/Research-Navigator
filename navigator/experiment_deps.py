"""What the test-topic experiment (Task 17a) needs from the outside world: a Protocol, so run_test_experiment is
unit-tested with fakes, and RealExperimentDeps, the real wiring (ARC runner, S, future pools, frozen judge, guards).

Fairness (ruling 4): every system runs with the SAME agent (one LLM spec, one SpendTracker, one per-run cap), the
same T and the same PastSearch-through-the-proxy search; S reads A's retrieved papers of the SAME topic and seed.
System B was dropped (D92). C is A plus the loop: it starts from the frozen dev lessons store (its snapshot
copies navigator/lessons/dev_seed) while A is lessons-off (ARC wrote zero lessons in stages 1-8, D83), and adds the
frozen state's override files and C.yaml (phase1_kwargs). The agent receives topic_area(topic_id), never the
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
    skipped_queries: list[str] = []  # search queries ARC's patch skipped after a source failure (S: always [])
    degraded_retrieval: bool = False  # True: any skipped query; the report lists such units, never counts them clean
    search_sources: list[str] = []  # non-default proxy sources (dry runs only, D-T26); [] = the default pair
    nondefault_sources: bool = False  # True: the report and manifest flag the unit, never count it clean


class MissingInput(FileNotFoundError):
    pass


class ExperimentDeps(Protocol):
    cfg: Config
    spend: SpendTracker
    judge_llm: LLM

    def protocol(self) -> dict: ...  # sha256 of the config, prompt, judge and lessons files the results depend on

    def judge_frozen(self) -> None: ...  # raise unless the judge contract matches frozen.json

    def guards(self) -> list | None: ...  # leak guards (GuardResult list); raise on failure (they spend LLM calls)

    def run_system(self, system: str, topic_id: str, area: str, seed: int,
                   state: FrozenState) -> SystemOutput: ...  # state is used by C only

    def build_pool(self, topic_id: str) -> tuple[list[Paper], dict]: ...  # system-independent; (pool, how built)

    def score(self, topic_id: str, gaps: list[Gap], pools: dict[str, list[Paper]]) -> Scores: ...


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


class RealExperimentDeps:
    """Real wiring. Heavy imports happen in build and in the methods, so tests of the runner never load them.
    run_phase1 / run_S are injectable for tests (default: the real runner and S)."""

    def __init__(self, cfg: Config, runs_dir: Path, *, agent, judge_llm: LLM, past_search, future_pool,
                 embedder=None, run_phase1=None, run_S=None, image_id=None):
        self.cfg, self.runs_dir, self.out = cfg, Path(runs_dir), Path(runs_dir) / "test_eval"
        self.agent, self.judge_llm, self.past, self.future, self.embedder = (agent, judge_llm, past_search,
                                                                             future_pool, embedder)
        self.spend = agent.tracker
        if run_phase1 is None:
            from navigator.systems.arc_runner import run_phase1
        if run_S is None:
            from navigator.systems.single_prompt import run_S
        self._run_phase1, self._run_S = run_phase1, run_S
        if image_id is None:
            from navigator.isolation.container import arc_image_id as image_id
        self._image_id = image_id  # injectable for tests; the real one fails closed without docker

    @classmethod
    def build(cls, cfg: Config, runs_dir: Path) -> "RealExperimentDeps":
        from navigator.scoring.future_pool import FuturePool
        from navigator.search.cache import SearchCache
        from navigator.search.sources import ArxivSource, OpenAlexSource, SemanticScholarSource
        from navigator.search.timesplit import PastSearch
        from navigator.systems.factory import ROOT, get_agent
        agent = get_agent(cfg)
        # the judge shares the agent's SpendTracker, so the caps cover every USD the experiment spends
        judge = LLM(cfg.judge, tracker=agent.tracker, cache_dir=ROOT / "cache" / "llm")
        sources = [ArxivSource(), OpenAlexSource(), SemanticScholarSource()]
        cache = SearchCache(ROOT / "cache" / "search.sqlite")
        return cls(cfg, runs_dir, agent=agent, judge_llm=judge, past_search=PastSearch(sources, cfg.T, cache),
                   future_pool=FuturePool(sources, cfg.T, cfg.scoring_date, cache))

    # ---- protocol and preconditions ----

    def protocol(self) -> dict:
        from navigator.config.loader import scientific_config_hash
        from navigator.isolation import snapshot
        from navigator.scoring.freeze import JUDGE_PY
        from navigator.scoring.judge import PROMPT_PATH
        from navigator.systems.arc_runner import BASE_PROMPTS
        from navigator.systems.factory import ROOT
        lessons = hashlib.sha256()  # MANIFEST.json plus the verified store files only (store_files; final M2)
        man = snapshot.DEV_SEED / snapshot.MANIFEST
        for f in ([man] if man.exists() else []) + snapshot.store_files():
            lessons.update(f.name.encode() + b"\0" + f.read_bytes() + b"\0")
        return {"base_yaml_scientific_sha256": scientific_config_hash((ROOT / "navigator/config/base.yaml").read_text()),
                "a_yaml_sha256": _sha(ROOT / "navigator/config/A.yaml"),
                "c_yaml_sha256": _sha(ROOT / "navigator/config/C.yaml"),
                "judge_prompt_sha256": _sha(PROMPT_PATH), "judge_py_sha256": _sha(JUDGE_PY),
                "s_prompt_sha256": _sha(ROOT / "navigator/systems/prompts/single_prompt.txt"),
                "arc_base_prompts_sha256": _sha(BASE_PROMPTS), "lessons_sha256": lessons.hexdigest(),
                "arc_image_id": self._image_id()}  # a rebuilt ARC image is another protocol (final I2)

    def judge_frozen(self) -> None:
        from navigator.scoring.freeze import assert_frozen_matches, load_frozen
        from navigator.scoring.judge import PROMPT_PATH
        rec = load_frozen()
        assert_frozen_matches(PROMPT_PATH, rec["mode"], threshold=rec["threshold"], model=self.judge_llm.spec.model,
                              provider=self.judge_llm.spec.provider)

    def guards(self) -> list:
        from navigator.guards import require_guards
        return require_guards(self.past, self.agent.llm, self.cfg)

    # ---- systems ----

    def arc_dir(self, system: str, topic_id: str, seed: int) -> Path:
        return self.out / "arc" / system / topic_id / f"seed{seed}"

    def phase1_kwargs(self, system: str, state: FrozenState) -> dict:
        """run_phase1 keyword arguments. A: stock. C: A's plus its snapshot lessons and the frozen state's
        override files and C.yaml, read as data from the loop's states dir."""
        kw = {"cfg": self.cfg, "agent": self.agent, "allow_empty_lessons": False}
        if system == "C":
            kw.update(overrides_dir=state.overrides_dir, config_path=state.config_path,
                      states_dir=self.runs_dir / "states")
        return kw

    def _a_result(self, topic_id: str, seed: int):  # A's result, for S
        from navigator.types import Phase1Result
        f = self.arc_dir("A", topic_id, seed) / "result.json"
        if not f.exists():
            raise MissingInput(f"{f} missing: A must finish (topic, seed) before S uses it")
        return Phase1Result.model_validate_json(f.read_text())

    def run_system(self, system: str, topic_id: str, area: str, seed: int, state: FrozenState) -> SystemOutput:
        if system == "S":
            return self._run_s(topic_id, area, seed)
        from navigator.systems.factory import reject_dropped
        reject_dropped(system)
        if system not in ("A", "C"):
            raise ValueError(f"unknown system {system!r}")
        from navigator.loop.trace import load_trace
        rd = self.arc_dir(system, topic_id, seed)
        res = self._run_phase1(system, area, seed, rd, **self.phase1_kwargs(system, state))
        tokens = sum(c.get("input_tokens", 0) + c.get("output_tokens", 0) for st in load_trace(rd)
                     for c in st.tool_calls if c.get("kind") == "llm")
        return SystemOutput(gaps=res.gaps, retrieved_ids=[p.id for p in res.retrieved], n_dropped=res.n_dropped,
                            parse_ok=res.parse_ok, status=res.status, tokens=tokens,
                            skipped_queries=res.skipped_queries, degraded_retrieval=res.degraded_retrieval,
                            search_sources=res.search_sources, nondefault_sources=res.nondefault_sources)

    def _run_s(self, topic_id: str, area: str, seed: int) -> SystemOutput:
        from navigator.systems.arc_runner import GapParseError
        papers = self._a_result(topic_id, seed).retrieved  # A's retrieved papers, same topic and seed
        llm, tok = self.agent.llm, [0]
        old = llm.on_call

        def count(tag, comp, cached):
            tok[0] += 0 if cached else comp.input_tokens + comp.output_tokens
            if old:
                old(tag, comp, cached)
        llm.on_call = count
        try:
            gaps, ok, status = self._run_S(area, papers, llm, cfg=self.cfg, seed=seed), True, "ok"
        except GapParseError:
            gaps, ok, status = [], False, "parse_failed"  # record zero gaps; never invent
        finally:
            llm.on_call = old
        return SystemOutput(gaps=gaps, retrieved_ids=[p.id for p in papers], n_dropped=None, parse_ok=ok,
                            status=status, tokens=tok[0])

    # ---- scoring side ----

    def build_pool(self, topic_id: str) -> tuple[list[Paper], dict]:
        """The topic's future pool through the dev loop's own path (future_pool.topic_pool): area plus the key terms
        of PastSearch.search(area, limit=100), window T..scoring_date, cap 500. System-independent: built before
        any system runs and shared by all systems and seeds."""
        from navigator.scoring import future_pool
        from navigator.topics.loader import topic_area
        return future_pool.topic_pool(self.future, self.past, topic_area(topic_id))

    def score(self, topic_id: str, gaps: list[Gap], pools: dict[str, list[Paper]]) -> Scores:
        """score_system, false_gap_rate and specificity, all with the FROZEN judge contract, threshold and mode
        (require_frozen=True, no threshold or mode passed). Specificity compares against the other test topics."""
        from navigator.scoring import metrics
        sc = metrics.score_system({topic_id: gaps}, {topic_id: pools[topic_id]}, self.judge_llm,
                                  embedder=self.embedder, require_frozen=True)[topic_id]
        if sc.excluded:
            return sc
        fg = metrics.false_gap_rate(gaps, self.past, self.judge_llm, embedder=self.embedder, require_frozen=True)
        others = {t: p for t, p in pools.items() if t != topic_id and len(p) >= metrics.MIN_POOL}  # excluded: never
        sp = metrics.specificity(gaps, others, self.judge_llm,
                                 own_topic=topic_id, embedder=self.embedder, require_frozen=True)
        return sc.model_copy(update={"false_gap_rate": fg, "specificity": sp})
