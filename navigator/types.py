from datetime import date

from pydantic import BaseModel


class Paper(BaseModel):
    id: str
    title: str
    abstract: str
    published: date
    source: str
    doi: str | None = None


class Gap(BaseModel):
    text: str
    rank: int


class StageScores(BaseModel):
    screening_recall: float
    false_gap_rate: float
    specific_rate: float
    citations_real: float | None = None


class Scores(BaseModel):
    mean_match: float
    hit_rate: float
    false_gap_rate: float
    specificity: float
    n_gaps: int
    n_failed: int


class Decision(BaseModel):
    keep: bool
    reasons: list[str]
