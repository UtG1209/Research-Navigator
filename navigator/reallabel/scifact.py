"""SciFact adapter (report-only, scoring-side). Local JSONL only, no network.

Line schema: one JSON object per line with `id` (int), `claim` (str), `abstract` (str)
and `label` in SUPPORT, CONTRADICT, NOINFO. Blank lines are skipped; anything else raises ValueError.
"""
import json
from pathlib import Path
from typing import Callable, Literal, NamedTuple, get_args

Label = Literal["SUPPORT", "CONTRADICT", "NOINFO"]
LABELS = get_args(Label)
KEYS = ("id", "claim", "abstract", "label")


class Claim(NamedTuple):
    claim_id: int
    text: str
    abstract: str
    label: Label


class SupportMetrics(NamedTuple):
    accuracy: float | None
    support_recall: float | None
    n: int


def load_scifact(path: Path) -> list[Claim]:
    out: list[Claim] = []
    for i, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        d = json.loads(line)
        missing = [k for k in KEYS if k not in d]
        if missing:
            raise ValueError(f"{Path(path).name} line {i}: missing keys {missing}")
        if d["label"] not in LABELS:
            raise ValueError(f"{Path(path).name} line {i}: label must be one of {LABELS}, got {d['label']!r}")
        out.append(Claim(int(d["id"]), d["claim"], d["abstract"], d["label"]))
    return out


def claim_support_accuracy(
    claims: list[Claim], verify_fn: Callable[[str, str], Label]
) -> SupportMetrics:
    if not claims:
        return SupportMetrics(None, None, 0)
    preds = []
    for c in claims:
        p = verify_fn(c.text, c.abstract)
        if p not in LABELS:
            raise ValueError(f"verify_fn returned {p!r} for claim {c.claim_id}; expected one of {LABELS}")
        preds.append(p)
    acc = sum(p == c.label for p, c in zip(preds, claims)) / len(claims)
    gold = [p for p, c in zip(preds, claims) if c.label == "SUPPORT"]
    rec = sum(p == "SUPPORT" for p in gold) / len(gold) if gold else None
    return SupportMetrics(acc, rec, len(claims))
