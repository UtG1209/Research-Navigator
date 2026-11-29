"""SciFact adapter (report-only, scoring-side). Local JSONL only, no network.

Line schema: one JSON object per line with `id` (int), `claim` (str), `abstract` (str)
and `label` in SUPPORT, CONTRADICT, NOINFO. Blank lines are skipped; anything else raises ValueError
with file name and line number.

The real SciFact release (claims_*.jsonl with an evidence dict, plus a separate corpus.jsonl) differs
from this simplified schema; a human must convert it to this form before use.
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
        where = f"{Path(path).name} line {i}"
        try:
            d = json.loads(line)
        except json.JSONDecodeError as e:
            raise ValueError(f"{where}: bad JSON ({e.msg})") from e
        if not isinstance(d, dict):
            raise ValueError(f"{where}: expected a JSON object")
        missing = [k for k in KEYS if k not in d]
        if missing:
            raise ValueError(f"{where}: missing keys {missing}")
        if type(d["id"]) is not int:
            raise ValueError(f"{where}: id must be an int, got {d['id']!r}")
        for k in ("claim", "abstract"):
            if not isinstance(d[k], str):
                raise ValueError(f"{where}: {k} must be a str, got {type(d[k]).__name__}")
        if d["label"] not in LABELS:
            raise ValueError(f"{where}: label must be one of {LABELS}, got {d['label']!r}")
        out.append(Claim(d["id"], d["claim"], d["abstract"], d["label"]))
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
    preds_on_support = [p for p, c in zip(preds, claims) if c.label == "SUPPORT"]
    rec = sum(p == "SUPPORT" for p in preds_on_support) / len(preds_on_support) if preds_on_support else None
    return SupportMetrics(acc, rec, len(claims))
