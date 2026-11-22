from datetime import date

from pydantic import BaseModel

from navigator.config.loader import check_thresholds  # noqa: F401 (re-exported)


class KnownPaper(BaseModel):
    id: str  # arXiv id, no version
    title: str
    doi: str | None = None
    published: date  # arXiv v1 submission date
    url: str
    abstract: str = ""


class ControlPaper(BaseModel):
    """A well-known pre-T paper that PastSearch must find (positive control for the search guard)."""
    id: str
    title: str
    published: date
    url: str


class QuizItem(BaseModel):
    question: str
    accepted: list[str]  # any-of keywords, matched case-insensitively on word boundaries
    source_url: str
    published: date


class GuardResult(BaseModel):
    passed: bool
    details: list[str]


class LeakDetected(RuntimeError):
    pass
