import logging
import math
from datetime import date
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, model_validator

log = logging.getLogger(__name__)


def add_months(d: date, n: int) -> date:
    m = d.month - 1 + n
    y, m = d.year + m // 12, m % 12 + 1
    # shortcut: clamp day to 28, fine for month-start dates
    return date(y, m, min(d.day, 28))


class ModelSpec(BaseModel):
    provider: Literal["groq", "anthropic", "ollama"]
    model: str
    training_cutoff: date | None  # None only with training_cutoff_documented: false (decisions.md D85)
    training_cutoff_documented: bool = True
    input_usd_per_mtok: float = 0.0
    output_usd_per_mtok: float = 0.0
    tpm: int | None = None  # provider rate limits; None means unlimited (RateLimiter)
    tpd: int | None = None
    rpm: int | None = None

    @model_validator(mode="after")
    def _check(self) -> "ModelSpec":
        if not self.training_cutoff_documented and self.provider != "ollama":
            raise ValueError("training_cutoff_documented: false is accepted only for provider ollama (D86)")
        if self.training_cutoff_documented != (self.training_cutoff is not None):
            raise ValueError("training_cutoff must be a date, or null with training_cutoff_documented: false "
                             "when the model card states no cutoff")
        if self.provider == "ollama" and (any(x is not None for x in (self.tpm, self.tpd, self.rpm))
                                          or self.input_usd_per_mtok or self.output_usd_per_mtok):
            raise ValueError("ollama models are local: no prices and no tpm/tpd/rpm rate limits")
        return self


class OllamaConfig(BaseModel):
    # Ollama's native API (navigator/llm.py OllamaTransport); one request in flight at a time (D85)
    base_url: str = "http://127.0.0.1:11434"
    num_ctx: int = 16384
    timeout_s: float = 900.0  # a ~4800-token prompt took ~76 s on an M4; long ones take minutes
    think: bool = False

    @model_validator(mode="after")
    def _check(self) -> "OllamaConfig":
        if self.think:
            raise ValueError("ollama.think must be false: thinking mode stays off (decisions.md D85)")
        if not 2048 <= self.num_ctx <= 65536:
            raise ValueError(f"ollama.num_ctx {self.num_ctx} must be in 2048..65536")
        if self.timeout_s <= 0:
            raise ValueError("ollama.timeout_s must be positive")
        return self


class SinglePromptConfig(BaseModel):
    # condition S's prompt size (navigator/systems/single_prompt.py, D88); a local model may need smaller caps
    max_papers: int = 60
    abstract_chars: int = 1200

    @model_validator(mode="after")
    def _range(self) -> "SinglePromptConfig":
        if not 1 <= self.max_papers <= 200:
            raise ValueError("single_prompt.max_papers must be in 1..200")
        if not 200 <= self.abstract_chars <= 4000:
            raise ValueError("single_prompt.abstract_chars must be in 200..4000")
        return self


class Budgets(BaseModel):
    per_run_usd: float
    per_round_usd: float
    total_usd: float

    @model_validator(mode="after")
    def _order(self) -> "Budgets":
        if not self.per_run_usd <= self.per_round_usd <= self.total_usd:
            raise ValueError("budgets must satisfy per_run <= per_round <= total")
        return self


class ContainerLimits(BaseModel):
    cpus: float = 2.0
    memory: str = "4g"
    pids_limit: int = 256


class ShimConfig(BaseModel):
    host: str = "127.0.0.1"  # macOS (Docker Desktop); Linux needs the docker bridge gateway, e.g. 172.17.0.1
    port: int = 8765
    max_wait_s: float = 300.0  # longer rate-limit waits return 503 + Retry-After and the runner pauses


def check_thresholds(*, max_post_correct=None, min_pre_correct=None, min_control_found=None) -> None:
    """Refuse thresholds that weaken the defaults."""
    if max_post_correct is not None and max_post_correct > 5:
        raise ValueError(f"max_post_correct {max_post_correct} > 5 weakens the guard")
    if min_pre_correct is not None and min_pre_correct < 1:
        raise ValueError(f"min_pre_correct {min_pre_correct} < 1 weakens the guard")
    if min_control_found is not None and min_control_found < 5:
        raise ValueError(f"min_control_found {min_control_found} < 5 weakens the guard")


class GuardsConfig(BaseModel):
    max_post_correct: int = 2  # of 20 post-T quiz questions the agent LLM may answer
    min_pre_correct: int = 5  # of 10 pre-T control questions it must answer, else the quiz is uninformative
    min_control_found: int = 8  # of 10 pre-T control papers PastSearch must find

    @model_validator(mode="after")
    def _weak(self) -> "GuardsConfig":
        check_thresholds(max_post_correct=self.max_post_correct, min_pre_correct=self.min_pre_correct,
                         min_control_found=self.min_control_found)
        return self


class JudgeValidationConfig(BaseModel):
    # pre-registered freeze rules (decisions.md D39); validate_judge reports ok_to_freeze only if all hold
    human_positive_min: int = 7  # human score (mean of the two labelers) >= this is a positive
    min_human_kappa: float = 0.6  # quadratic-weighted Cohen's kappa between the two labelers
    min_positives: int = 10
    min_judge_spearman: float = 0.5  # judge vs mean human score

    @model_validator(mode="after")
    def _weak(self) -> "JudgeValidationConfig":
        # pre-registered floors: stricter values are allowed, weaker ones are refused (like GuardsConfig, D38)
        for name, floor in (("human_positive_min", 7), ("min_human_kappa", 0.6), ("min_positives", 10),
                            ("min_judge_spearman", 0.5)):
            if getattr(self, name) < floor:
                raise ValueError(f"{name} {getattr(self, name)} < {floor} weakens the pre-registered freeze rules")
        return self


class LoopConfig(BaseModel):
    # keep/drop gate (spec section 7, decisions.md D47): k=2 is the spec's floor; only stricter values allowed
    gate_k: float = 2.0
    max_new_cases_per_round: int = 5  # regression cases added per round, at most (decisions.md D49)
    max_suite_cases: int = 40  # regression suite size, at most
    real_label_guard: bool = False  # gate adds a real-label screening recall check (spec 10c item 4)

    @model_validator(mode="after")
    def _weak(self) -> "LoopConfig":
        if not (math.isfinite(self.gate_k) and self.gate_k >= 2.0):
            raise ValueError(f"gate_k {self.gate_k} < 2.0 (or non-finite) weakens the keep/drop gate")
        if not 1 <= self.max_new_cases_per_round <= 20:
            raise ValueError("max_new_cases_per_round must be in 1..20")
        if not 1 <= self.max_suite_cases <= 200 or self.max_suite_cases < self.max_new_cases_per_round:
            raise ValueError("max_suite_cases must be in 1..200 and >= max_new_cases_per_round")
        return self


class LessonsConfig(BaseModel):
    max_lessons: int = 50  # dev_seed store cap (navigator/devbaseline/lessons.py, decisions.md D61)

    @model_validator(mode="after")
    def _range(self) -> "LessonsConfig":
        if not 1 <= self.max_lessons <= 200:
            raise ValueError("lessons.max_lessons must be in 1..200")
        return self


class Config(BaseModel):
    T: date
    scoring_date: date
    agent: ModelSpec
    judge: ModelSpec
    budgets: Budgets
    seeds: int = 3
    container: ContainerLimits = ContainerLimits()
    shim: ShimConfig = ShimConfig()
    guards: GuardsConfig = GuardsConfig()
    judge_validation: JudgeValidationConfig = JudgeValidationConfig()
    loop: LoopConfig = LoopConfig()
    lessons: LessonsConfig = LessonsConfig()
    ollama: OllamaConfig = OllamaConfig()
    single_prompt: SinglePromptConfig = SinglePromptConfig()

    @model_validator(mode="after")
    def _check(self) -> "Config":
        if self.agent.provider == self.judge.provider:
            raise ValueError("agent and judge must use different providers")
        if self.agent.training_cutoff is None:
            # guards is never None (defaults when absent), so the leak quiz always runs (decisions.md D85)
            log.warning("AGENT TRAINING CUTOFF UNDOCUMENTED for %s: the 3-months-before-T rule cannot be checked; "
                        "the leak quiz guard is the only control (decisions.md D85)", self.agent.model)
        elif self.agent.training_cutoff > add_months(self.T, -3):
            raise ValueError("agent training cutoff must be at least 3 months before T")
        if self.scoring_date < add_months(self.T, 12):
            raise ValueError("scoring date must be at least 12 months after T")
        return self


# Purely operational settings of base.yaml: they change how much may be spent, how fast calls go or where the host
# shim listens, never what a run produces, so they are left out of the protocol and noise config hash (decisions.md
# D53; ollama.base_url and timeout_s too, D85). Raising a spend cap after a budget stop must not invalidate the
# noise file or the loop's protocol.json.
# Everything else (models, T, scoring date, seeds, guards, judge validation, loop section, container limits) counts.
OPERATIONAL_KEYS = ("budgets", "shim", "ollama.base_url", "ollama.timeout_s",
                    "agent.tpm", "agent.tpd", "agent.rpm", "judge.tpm", "judge.tpd", "judge.rpm")


def strip_operational(d: dict) -> dict:
    out = {k: (dict(v) if isinstance(v, dict) else v) for k, v in d.items()}
    for key in OPERATIONAL_KEYS:
        head, _, leaf = key.partition(".")
        if not leaf:
            out.pop(head, None)
        elif isinstance(out.get(head), dict):
            out[head].pop(leaf, None)
    return out


def scientific_config_hash(text: str) -> str:
    """sha256 of base.yaml's canonical form (parsed, OPERATIONAL_KEYS removed, sorted JSON)."""
    import hashlib
    import json
    d = strip_operational(yaml.safe_load(text))
    return hashlib.sha256(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()


def budgets_for(base: Budgets, total: float, per_run: float | None = None, per_round: float | None = None) -> Budgets:
    """One invocation's caps (loop and test-experiment CLIs, D53): overrides where given, else base.yaml's clipped to
    the total. Budgets validates the ordering (ValueError)."""
    return Budgets(per_run_usd=per_run if per_run is not None else min(base.per_run_usd, total),
                   per_round_usd=per_round if per_round is not None else min(base.per_round_usd, total),
                   total_usd=total)


def load_config(path: str | Path) -> Config:
    return Config(**yaml.safe_load(Path(path).read_text()))
