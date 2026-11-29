"""What the loop orchestrator needs from the outside world (Task 16b): a Protocol, so run_loop is unit-tested with
fakes, and RealDeps, the real wiring (ARC runner, frozen judge, search, guards, noise file).

Rule 1 of the loop: evaluations run MAIN-branch code; an improver copy contributes only its override files and
C.yaml, read as data (run_phase1 overrides_dir / config_path). Nothing from a copy is imported or executed.
Scoring happens here, on the host, with the frozen judge; FailureBundle carries only improver-safe facts
(boolean flags turned into missed key ids, false and generic gap texts), never a score.
"""
import hashlib
import logging
import math
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel

from navigator.config.loader import Config
from navigator.llm import LLM, SpendTracker
from navigator.loop.gate import GUARD_METRICS, METRICS, RECALL, load_gate_noise
from navigator.loop.noise import NOISE_DEFINITION, NoiseProtocolMismatch, NoiseResult
from navigator.loop.regress import CaseOutcome, RegressionCase
from navigator.loop.trace import StageTrace
from navigator.types import Gap, Scores, StageScores

log = logging.getLogger(__name__)


class RunEval(BaseModel):
    """One (topic, seed) ARC run of a state, scored. metrics, flags: SCORING-SIDE ONLY."""
    topic: str
    seed: int
    run_dir: str
    n_gaps: int
    metrics: dict[str, float | None]
    gaps: list[Gap]
    false_gap_flags: list[bool]  # one per gap: already addressed before the cutoff
    specific_flags: list[bool]  # one per gap: not generic


class EvalResult(BaseModel):
    state_hash: str
    topics: list[str]
    seeds: list[int]
    runs: list[RunEval]

    def means(self) -> dict[str, float | None]:
        """Per metric: mean over seeds within each topic, then over topics (None values skipped; no value: None)."""
        out = {}
        carry = RECALL in {k for r in self.runs for k in r.metrics}  # only when a runner supplied it
        for m in (GUARD_METRICS if carry else METRICS):
            per_topic = {}
            for r in self.runs:
                v = r.metrics.get(m)
                if v is not None and math.isfinite(v):
                    per_topic.setdefault(r.topic, []).append(v)
            tm = [statistics.fmean(v) for v in per_topic.values()]
            out[m] = statistics.fmean(tm) if tm else None
            if m == RECALL and sum(map(len, per_topic.values())) < len(self.runs):
                out[m] = None  # a missing recall for any (topic, seed) fails the guard closed
        return out

    def scores(self) -> Scores:
        return Scores(n_gaps=sum(r.n_gaps for r in self.runs), n_failed=0, **self.means())


@dataclass
class RunFailures:
    """Improver-safe failures of one run: what improver_view and add_failures take."""
    topic_id: str
    run_dir: Path
    trace: list[StageTrace]
    stage_scores: StageScores
    missed_keys: list[str]
    false_gaps: list[tuple[int, str, str | None]]
    generic_gaps: list[str]


class LoopDeps(Protocol):
    cfg: Config
    spend: SpendTracker

    def guards(self) -> None: ...  # leak guards; raise on failure (they spend agent LLM calls)

    def check_inputs(self, topics: list[str]) -> None: ...  # cheap: topics allowed, key papers available

    def protocol(self) -> dict: ...  # sha256 of base/A yaml, judge prompt and frozen.json (protocol.json)

    def judge_frozen(self) -> None: ...  # raise unless the judge contract matches frozen.json

    def noise(self, agent_state: dict) -> NoiseResult: ...  # load_gate_noise for the CURRENT dev protocol and agent

    def improver_llm(self) -> LLM: ...

    def evaluate(self, overrides_dir: Path, config_path: Path, topics: list[str], seeds: list[int],
                 tag: str) -> EvalResult: ...

    def stage_failures(self, ev: EvalResult) -> list[RunFailures]: ...

    def replay_case(self, case: RegressionCase, overrides_dir: Path, config_path: Path,
                    tag: str) -> CaseOutcome: ...  # tag: "<protocol hash>/<state hash>", names the cache dir


def agent_state_meta(loop_dir: Path, repo_root: Path) -> dict:
    """The agent state the noise was measured on (Task 21 A1): the INITIAL C.yaml and the state sha256 at loop start
    (round-0 snapshot if written, else the real tree; state.start_state), and the lessons MANIFEST.json sha256
    (None when there is no manifest). A kept change does not alter these: round-0 stays the start state."""
    from navigator.isolation import snapshot
    from navigator.loop.state import start_state, state_hash
    ov, cp = start_state(loop_dir, repo_root)
    man = snapshot.DEV_SEED / "MANIFEST.json"
    return {"c_yaml_sha256": hashlib.sha256(Path(cp).read_bytes()).hexdigest(), "state_sha256": state_hash(ov, cp),
            "lessons_manifest_sha256": hashlib.sha256(man.read_bytes()).hexdigest() if man.exists() else None}


def noise_meta(cfg: Config, dev_topics: list[str], base_config: Path, judge_prompt: Path,
               agent_state: dict | None = None) -> dict:
    """The noise protocol the gate requires (gate.REQUIRED_META plus noise_definition). config_hash is scientific_config_hash(base.yaml):
    budgets and other operational keys excluded (D53). agent_state (agent_state_meta) binds the measured agent: the
    initial C.yaml, the start state and the lessons manifest; without it load_gate_noise refuses the meta."""
    from navigator.config.loader import scientific_config_hash
    return {"agent_model": cfg.agent.model, "seeds_per_evaluation": cfg.seeds, "topics": sorted(dev_topics),
            "config_hash": scientific_config_hash(Path(base_config).read_text()),
            "judge_prompt_sha256": hashlib.sha256(Path(judge_prompt).read_bytes()).hexdigest(),
            "metrics": list(METRICS), "noise_definition": NOISE_DEFINITION, **(agent_state or {}),
            **({"metrics": list(GUARD_METRICS), "real_label_guard": True} if cfg.loop.real_label_guard else {})}


def _mean(vals: list[float | None]) -> float | None:
    ok = [v for v in vals if v is not None]
    return statistics.fmean(ok) if ok else None


class RealDeps:
    """Real wiring. Built by RealDeps.build; every heavy import happens there so tests of the orchestrator never
    load the judge, the matcher or the runner."""

    def __init__(self, cfg: Config, loop_dir: Path, *, dry_run: bool, topics: list[str], agent, judge_llm,
                 past_search, future_pool, noise_path: Path, embedder=None):
        self.cfg, self.loop_dir, self.dry_run, self.topics = cfg, Path(loop_dir), dry_run, list(topics)
        self.agent, self.judge, self.past, self.future = agent, judge_llm, past_search, future_pool
        self.noise_path, self.embedder = Path(noise_path), embedder
        from navigator.topics.loader import allowed_topic_set
        self.allowed = allowed_topic_set(dry_run)
        self._check_topics(self.topics)
        self.spend = agent.tracker if agent is not None else None
        self._pools: dict[str, list] = {}

    def _check_topics(self, topics) -> None:
        from navigator.topics.loader import TopicNotAllowed
        if not set(topics) <= self.allowed:
            raise TopicNotAllowed(f"topics outside the allowed set: {sorted(set(topics) - self.allowed)}")

    def _key_papers(self, topic: str) -> list[dict] | None:
        """The topic's key papers; None for a topic absent from key_papers.json in a DRY run (warned). In a live
        run a missing entry raises KeyError (fail closed)."""
        from navigator.topics.loader import load_key_papers
        try:
            return load_key_papers(topic, allow_proposed=self.dry_run)
        except KeyError:
            if not self.dry_run:
                raise
            log.warning("dry run: %s has no key papers; its screening recall check is skipped", topic)
            return None

    def check_inputs(self, topics: list[str]) -> None:
        self._check_topics(topics)
        for t in topics:
            self._key_papers(t)

    def protocol(self) -> dict:
        from navigator.scoring.freeze import FROZEN_PATH
        from navigator.scoring.judge import PROMPT_PATH
        from navigator.systems.factory import ROOT
        files = {"base_yaml": ROOT / "navigator/config/base.yaml", "a_yaml": ROOT / "navigator/config/A.yaml",
                 "judge_prompt": PROMPT_PATH, "frozen_json": FROZEN_PATH}
        from navigator.config.loader import scientific_config_hash
        out = {f"{k}_sha256": hashlib.sha256(Path(v).read_bytes()).hexdigest() for k, v in files.items()
               if k != "base_yaml"}
        return {**out, "base_yaml_scientific_sha256": scientific_config_hash(Path(files["base_yaml"]).read_text())}

    @classmethod
    def build(cls, cfg: Config, loop_dir: Path, *, dry_run: bool, topics: list[str],
              noise_path: Path | None = None) -> "RealDeps":
        from navigator.scoring.future_pool import FuturePool
        from navigator.search.cache import SearchCache
        from navigator.search.sources import ArxivSource, OpenAlexSource, SemanticScholarSource
        from navigator.search.timesplit import PastSearch
        from navigator.systems.factory import ROOT, get_agent
        agent = get_agent(cfg)
        # the judge shares the agent's SpendTracker, so the loop's caps cover every USD the loop spends
        judge = LLM(cfg.judge, tracker=agent.tracker, cache_dir=ROOT / "cache" / "llm")
        sources = [ArxivSource(), OpenAlexSource(), SemanticScholarSource()]
        cache = SearchCache(ROOT / "cache" / "search.sqlite")
        return cls(cfg, loop_dir, dry_run=dry_run, topics=topics, agent=agent, judge_llm=judge,
                   past_search=PastSearch(sources, cfg.T, cache),
                   future_pool=FuturePool(sources, cfg.T, cfg.scoring_date, cache),
                   noise_path=noise_path or ROOT / "runs" / "loop" / "noise.json")  # noise_cli writes it

    # ---- preconditions ----

    def guards(self) -> None:
        from navigator.guards import require_guards
        require_guards(self.past, self.agent.llm, self.cfg)

    def judge_frozen(self) -> None:
        from navigator.scoring.freeze import assert_frozen_matches, load_frozen
        from navigator.scoring.judge import PROMPT_PATH
        rec = load_frozen()
        assert_frozen_matches(PROMPT_PATH, rec["mode"], threshold=rec["threshold"], model=self.judge.spec.model,
                              provider=self.judge.spec.provider)

    def noise(self, agent_state: dict) -> NoiseResult:
        from navigator.scoring.judge import PROMPT_PATH
        from navigator.systems.factory import ROOT
        from navigator.topics.loader import load_split
        if not self.noise_path.exists():
            raise NoiseProtocolMismatch(f"{self.noise_path} missing: measure the noise floor of the unchanged agent "
                                        "on the dev protocol first (python -m navigator.noise_cli --live)")
        meta = noise_meta(self.cfg, load_split().dev, ROOT / "navigator/config/base.yaml", PROMPT_PATH, agent_state)
        return load_gate_noise(self.noise_path, meta)

    def improver_llm(self) -> LLM:
        return self.agent.llm

    # ---- evaluation (scoring side) ----

    def _pool(self, topic: str) -> list:
        """Future pool of a loop topic, built once (topic area plus its 10 most frequent pre-T key terms) and
        stored under the loop dir. Only the loop's own topics ever get a pool here."""
        import json

        from navigator.scoring import future_pool
        from navigator.topics.loader import topic_area
        from navigator.types import Paper
        if topic not in self.topics:
            raise ValueError(f"{topic!r} is not a loop topic")
        if topic not in self._pools:
            f = self.loop_dir / "pools" / f"{topic}.json"
            if f.exists():
                self._pools[topic] = [Paper.model_validate(p) for p in json.loads(f.read_text())]
            else:
                pool, _ = future_pool.topic_pool(self.future, self.past, topic_area(topic))
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_text(json.dumps([p.model_dump(mode="json") for p in pool]))
                self._pools[topic] = pool
        return self._pools[topic]

    def _others(self, topic: str) -> dict:  # other LOOP topics only: never a test topic's pool
        return {t: self._pool(t) for t in self.topics if t != topic}

    def _false_flags(self, gaps: list[Gap]) -> list[float | None]:
        from navigator.scoring.metrics import false_gap_rate
        return [false_gap_rate([g], self.past, self.judge, embedder=self.embedder) for g in gaps]

    def _specific(self, gaps: list[Gap], topic: str) -> list[float | None]:
        from navigator.scoring.metrics import specificity
        return [specificity([g], self._others(topic), self.judge, own_topic=topic, embedder=self.embedder)
                for g in gaps]

    def evaluate(self, overrides_dir, config_path, topics, seeds, tag) -> EvalResult:
        from navigator.scoring.metrics import score_system
        from navigator.systems.arc_runner import run_phase1
        from navigator.topics.loader import topic_area
        self._check_topics(topics)  # before any spend
        runs = []
        for t in topics:
            for s in seeds:
                rd = self.loop_dir / "evals" / tag / t / f"seed{s}"
                res = run_phase1("C", topic_area(t), s, rd, cfg=self.cfg, agent=self.agent,
                                 overrides_dir=Path(overrides_dir), config_path=Path(config_path),
                                 allow_empty_lessons=self.dry_run, states_dir=self.loop_dir / "states")
                self.spend.new_run()  # scoring spend is not charged to the ARC run's per-run cap
                sc = score_system({t: res.gaps}, {t: self._pool(t)}, self.judge, embedder=self.embedder)[t]
                ff, sf = self._false_flags(res.gaps), self._specific(res.gaps, t)
                runs.append(RunEval(topic=t, seed=s, run_dir=str(rd), n_gaps=len(res.gaps), gaps=res.gaps,
                                    metrics={"mean_match": sc.mean_match, "false_gap_rate": _mean(ff),
                                             "specificity": _mean(sf)},
                                    # not judged (None) counts as no failure: never shown as one to the improver
                                    false_gap_flags=[v == 1.0 for v in ff], specific_flags=[v != 0.0 for v in sf]))
        return EvalResult(state_hash=tag, topics=list(topics), seeds=list(seeds), runs=runs)

    def stage_failures(self, ev: EvalResult) -> list[RunFailures]:
        from navigator.loop.evals import eval_run, missed_key_papers
        from navigator.loop.trace import load_trace
        self._check_topics({r.topic for r in ev.runs})
        out = []
        for r in ev.runs:
            trace, kp = load_trace(Path(r.run_dir)), self._key_papers(r.topic)
            scores = eval_run(trace, r.gaps, kp or [], r.false_gap_flags, r.specific_flags,
                              missing_key_papers_ok=kp is None)
            out.append(RunFailures(
                topic_id=r.topic, run_dir=Path(r.run_dir), trace=trace, stage_scores=scores,
                missed_keys=missed_key_papers(trace, kp) if kp else [],
                false_gaps=[(g.rank, g.text, None) for g, f in zip(r.gaps, r.false_gap_flags) if f],
                generic_gaps=[g.text for g, s in zip(r.gaps, r.specific_flags) if not s]))
        return out

    def _check_gaps(self, case: RegressionCase, gaps: list[Gap]) -> CaseOutcome:
        """A stage-8 case passes only if the replay produced gaps and NONE of them fails the case's check
        (fail closed; assistant call, decisions.md)."""
        if not gaps:
            return CaseOutcome(passed=False, detail="replay produced no gaps")
        if case.check == "gap_not_already_addressed":
            bad = [v == 1.0 for v in self._false_flags(gaps)]
        else:
            bad = [v == 0.0 for v in self._specific(gaps, case.topic_id)]
        return CaseOutcome(passed=not any(bad), detail=f"{sum(bad)} of {len(gaps)} replayed gaps flagged")

    def replay_case(self, case, overrides_dir, config_path, tag) -> CaseOutcome:
        from navigator.systems.arc_runner import replay_stage
        self._check_topics([case.topic_id])  # before any spend
        return replay_stage(case, Path(overrides_dir), Path(config_path), self.loop_dir / "replays" / tag / case.case_id,
                            suite_dir=self.loop_dir / "suite", check_gaps=self._check_gaps,
                            key_papers=self._key_papers(case.topic_id) or [], cfg=self.cfg, agent=self.agent,
                            states_dir=self.loop_dir / "states")
