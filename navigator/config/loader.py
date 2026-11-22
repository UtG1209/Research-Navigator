from datetime import date
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, model_validator


def add_months(d: date, n: int) -> date:
    m = d.month - 1 + n
    y, m = d.year + m // 12, m % 12 + 1
    # shortcut: clamp day to 28, fine for month-start dates
    return date(y, m, min(d.day, 28))


class ModelSpec(BaseModel):
    provider: Literal["groq", "anthropic"]
    model: str
    training_cutoff: date
    input_usd_per_mtok: float = 0.0
    output_usd_per_mtok: float = 0.0
    tpm: int | None = None  # provider rate limits; None means unlimited (RateLimiter)
    tpd: int | None = None
    rpm: int | None = None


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


class Config(BaseModel):
    T: date
    scoring_date: date
    agent: ModelSpec
    judge: ModelSpec
    budgets: Budgets
    seeds: int = 3
    container: ContainerLimits = ContainerLimits()
    shim: ShimConfig = ShimConfig()

    @model_validator(mode="after")
    def _check(self) -> "Config":
        if self.agent.provider == self.judge.provider:
            raise ValueError("agent and judge must use different providers")
        if self.agent.training_cutoff > add_months(self.T, -3):
            raise ValueError("agent training cutoff must be at least 3 months before T")
        if self.scoring_date < add_months(self.T, 12):
            raise ValueError("scoring date must be at least 12 months after T")
        return self


def load_config(path: str | Path) -> Config:
    return Config(**yaml.safe_load(Path(path).read_text()))
