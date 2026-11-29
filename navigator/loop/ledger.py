"""Direction ledger: one row per gate decision (dev data only). Scoring side: improver.py and evals.py never
import or read this (tests/test_ledger.py)."""
import json
import logging
import os
from pathlib import Path

from pydantic import BaseModel, field_validator

from navigator.loop.state import clean_direction  # noqa: F401  (re-export; the improver itself already imports loop.state and loop.noise, not this module)

log = logging.getLogger(__name__)


class LedgerRow(BaseModel):
    round: int
    direction: str
    path: str
    diff_sha256: str
    kept: bool
    reasons: list[str]
    gain: float | None

    @field_validator("direction")
    @classmethod
    def _clean(cls, v: str) -> str:
        return clean_direction(v)


def append_row(path: Path, row: LedgerRow) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(row.model_dump_json() + "\n")
        f.flush()
        os.fsync(f.fileno())


def read_rows(path: Path) -> list[LedgerRow]:
    path = Path(path)
    if not path.exists():
        return []
    lines = [x for x in path.read_text().splitlines() if x.strip()]
    rows = []
    for i, x in enumerate(lines):
        try:
            rows.append(LedgerRow(**json.loads(x)))
        except ValueError:  # json and pydantic validation errors; a torn last line is a crash mid-append
            if i != len(lines) - 1:
                raise
            log.warning("ignoring unparseable last line of %s", path)
    return rows
