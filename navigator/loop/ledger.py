"""Direction ledger: one row per gate decision (dev data only). Scoring side: improver.py and evals.py never
import or read this (tests/test_ledger.py)."""
import json
import os
from pathlib import Path

from pydantic import BaseModel

from navigator.loop.state import clean_direction  # noqa: F401  (re-export; neutral module so improver never imports this one)



class LedgerRow(BaseModel):
    round: int
    direction: str
    path: str
    diff_sha256: str
    kept: bool
    reasons: list[str]
    gain: float | None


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
    return [LedgerRow(**json.loads(x)) for x in path.read_text().splitlines() if x.strip()]
