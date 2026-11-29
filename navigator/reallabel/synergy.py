"""SYNERGY adapter: one CSV per review, columns record_id,title,abstract,label_included (0/1)."""
import csv
import random
from pathlib import Path
from typing import NamedTuple

COLUMNS = ("record_id", "title", "abstract", "label_included")


class Record(NamedTuple):
    review: str
    record_id: str
    title: str
    abstract: str
    include: bool


def load_synergy(dir: Path) -> dict[str, list[Record]]:
    out: dict[str, list[Record]] = {}
    for p in sorted(Path(dir).glob("*.csv")):
        with p.open(newline="", encoding="utf-8-sig") as f:
            rd = csv.DictReader(f)
            missing = [c for c in COLUMNS if c not in (rd.fieldnames or [])]
            if missing:
                raise ValueError(f"{p.name}: missing columns {missing}")
            rows, seen = [], set()
            for i, row in enumerate(rd, start=2):
                lab = (row["label_included"] or "").strip()
                if lab not in ("0", "1"):
                    raise ValueError(f"{p.name} line {i}: label_included must be 0 or 1, got {lab!r}")
                rid = (row["record_id"] or "").strip()
                if not rid or rid in seen:
                    raise ValueError(f"{p.name} line {i}: empty or duplicate record_id {rid!r}")
                seen.add(rid)
                rows.append(Record(p.stem, row["record_id"], row["title"], row["abstract"], lab == "1"))
        out[p.stem] = rows
    return out


def sample_review(records: list[Record], cap: int, seed: int) -> list[Record]:
    """Deterministic: all includes up to cap//2, filled with excludes, never more than cap."""
    rng = random.Random(seed)
    inc = [r for r in records if r.include]
    exc = [r for r in records if not r.include]
    inc = rng.sample(inc, min(len(inc), cap // 2))
    exc = rng.sample(exc, min(len(exc), cap - len(inc)))
    keep = {r.record_id for r in inc + exc}
    return [r for r in records if r.record_id in keep]
