from datetime import date

from pydantic import BaseModel


class KnownPaper(BaseModel):
    id: str  # arXiv id, no version
    title: str
    doi: str | None = None
    published: date  # arXiv v1 submission date
    url: str
    abstract: str = ""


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
