"""Agreement metrics and hit-threshold fit on the hand-labeled pairs (Task 12, decisions.md D39).

- cohens_kappa(a, b, weights="none"|"quadratic"): numpy, categories = union of observed values; quadratic weights
  are (vi - vj)^2 / (max - min)^2 on the values. Returns NaN when expected disagreement is 0 (both raters used one
  and the same category: kappa is undefined).
- Human scores: functions take Label objects or plain numbers (e.g. the per-pair mean of the two labelers).
  A pair is positive when its human score >= human_positive_min (default 7, the "addresses the gap partially" anchor).
- fit_threshold: judge cut t in 1..10 (hit = judge >= t) that maximises balanced accuracy against the human binary
  label, ties to the higher t. Writes navigator/scoring/threshold.json once; refuses to overwrite.
"""
import warnings
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field
from scipy import stats as sps

from navigator.config.loader import JudgeValidationConfig
from navigator.scoring import freeze
from navigator.scoring.judge import PROMPT_PATH

THRESHOLD_PATH = Path(freeze.__file__).with_name("threshold.json")
_DEFAULTS = JudgeValidationConfig()


class Label(BaseModel):
    pair_id: str
    labeler: str
    score: int = Field(ge=1, le=10)  # a hand-edited 0 or 11 is refused on read


def _vals(labels) -> list[float]:
    return [x.score if isinstance(x, Label) else x for x in labels]


def cohens_kappa(a: list[int], b: list[int], *, weights: Literal["none", "quadratic"] = "none") -> float:
    a, b = np.asarray(_vals(a), dtype=float), np.asarray(_vals(b), dtype=float)
    if len(a) != len(b) or len(a) == 0:
        raise ValueError("kappa needs two non-empty rating lists of equal length")
    cats = np.union1d(a, b)
    ia, ib = np.searchsorted(cats, a), np.searchsorted(cats, b)
    obs = np.zeros((len(cats), len(cats)))
    np.add.at(obs, (ia, ib), 1)
    obs /= len(a)
    exp = np.outer(obs.sum(1), obs.sum(0))
    if weights == "quadratic":
        span = cats[-1] - cats[0]
        w = (cats[:, None] - cats[None, :]) ** 2 / (span ** 2 if span else 1.0)
    elif weights == "none":
        w = 1.0 - np.eye(len(cats))
    else:
        raise ValueError(f"unknown weights {weights!r}")
    de = float((w * exp).sum())
    return float("nan") if de == 0 else 1.0 - float((w * obs).sum()) / de


def binarize(scores, min_positive: int) -> list[int]:
    return [int(s >= min_positive) for s in _vals(scores)]


def count_positives(labels, human_positive_min: int = _DEFAULTS.human_positive_min) -> int:
    return sum(binarize(labels, human_positive_min))


def _balanced_accuracy(y: list[int], pred: list[int]) -> float:
    pos = [p for t, p in zip(y, pred) if t]
    neg = [p for t, p in zip(y, pred) if not t]
    return (sum(pos) / len(pos) + (len(neg) - sum(neg)) / len(neg)) / 2


def best_threshold(labels, judge_scores: list[int],
                   human_positive_min: int = _DEFAULTS.human_positive_min) -> tuple[int, float]:
    y = binarize(labels, human_positive_min)
    if len(y) != len(judge_scores) or not y:
        raise ValueError("labels and judge scores must be non-empty and aligned")
    if all(y) or not any(y):
        raise ValueError("need both human positives and negatives to fit a threshold")
    best = None
    for t in range(1, 11):  # ascending with >=, so a tie moves to the higher (more conservative) cut
        bacc = _balanced_accuracy(y, [int(s >= t) for s in judge_scores])
        if best is None or bacc >= best[1]:
            best = (t, bacc)
    return best


def threshold_record(labels, judge_scores: list[int], human_positive_min: int = _DEFAULTS.human_positive_min, *,
                     mode: str, model: str, provider: str, prompt_path: Path | str = PROMPT_PATH) -> dict:
    t, bacc = best_threshold(labels, judge_scores, human_positive_min)
    return {"threshold": t, "human_positive_min": human_positive_min, "n_pairs": len(judge_scores),
            "n_positives": count_positives(labels, human_positive_min), "balanced_accuracy": bacc,
            "prompt_version": freeze.prompt_version(prompt_path), "prompt_sha256": freeze.sha256_file(prompt_path),
            "judge_mode": mode, "judge_model": model, "judge_provider": provider, "date": date.today().isoformat()}


def fit_threshold(labels, judge_scores: list[int], human_positive_min: int = _DEFAULTS.human_positive_min, *,
                  path: Path | str | None = None, **kw) -> int:
    path = Path(path or THRESHOLD_PATH)
    if path.exists():  # checked before fitting so a refused call has no effect; write_records also refuses
        raise FileExistsError(f"{path} exists; the threshold is fit once and never changed")
    rec = threshold_record(labels, judge_scores, human_positive_min, **kw)
    freeze.write_records({path: rec})
    return rec["threshold"]


def _spearman(x, y) -> float:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", sps.ConstantInputWarning)
        return float(sps.spearmanr(x, y).statistic)  # NaN if either side is constant; callers treat NaN as fail


@dataclass
class ArrayPairReport:
    mean_abs_diff: float
    spearman_array_human: float
    spearman_pair_human: float
    recommend_pair_mode: bool


def array_vs_pair_gap(labels, array_scores: list[int], pair_scores: list[int]) -> ArrayPairReport:
    """All three lists aligned by pair. Pair mode is recommended if the modes differ by more than 1 point on
    average, or array mode ranks the pairs clearly worse against the humans (Spearman more than 0.1 lower)."""
    h = _vals(labels)
    if not (len(h) == len(array_scores) == len(pair_scores)) or not h:
        raise ValueError("labels, array and pair scores must be non-empty and aligned")
    mad = float(np.mean(np.abs(np.asarray(array_scores, float) - np.asarray(pair_scores, float))))
    sa, sp = _spearman(array_scores, h), _spearman(pair_scores, h)
    worse = not np.isnan(sa) and not np.isnan(sp) and sa < sp - 0.1
    return ArrayPairReport(mad, sa, sp, bool(mad > 1.0 or worse))


def _ok(x: float, floor: float) -> bool:
    return not np.isnan(x) and x >= floor  # NaN (undefined) never passes


def _one_labeler(labels: list[Label]) -> str:
    names = {x.labeler.strip().casefold() for x in labels}  # " Shaurya" and "shaurya" are one labeler
    if len(names) != 1:
        raise ValueError(f"a labels file must hold exactly one labeler, found {sorted(names)}")
    return names.pop()


def _missing(want: set[str], got: dict, what: str) -> None:
    if miss := sorted(want - set(got)):
        raise ValueError(f"{what} is missing {len(miss)} pair ids: {miss}")
    if extra := sorted(set(got) - want):
        raise ValueError(f"{what} has {len(extra)} unknown pair ids: {extra}")


def validate_judge(labels_a: list[Label], labels_b: list[Label], judge_scores: dict[str, int], **rules) -> dict:
    """Pairs aligned by pair_id; both labelers and the judge must cover the same pairs (missing ids are listed). The
    two lists must come from two different labelers. The human score of a pair is the mean of the two labels.
    Judge-vs-human kappa is the mean of the judge's kappa with each labeler. rules override the pre-registered
    defaults, stricter only (JudgeValidationConfig refuses weaker values)."""
    cfg = JudgeValidationConfig(**rules)
    if _one_labeler(labels_a) == _one_labeler(labels_b):
        raise ValueError("both label lists come from the same labeler; two independent labelers are required")
    a, b = {x.pair_id: x.score for x in labels_a}, {x.pair_id: x.score for x in labels_b}
    if not a or len(a) != len(labels_a) or len(b) != len(labels_b):
        raise ValueError("labels must be non-empty, each pair labeled once per labeler")
    _missing(set(a), b, "labeler B")
    _missing(set(a), judge_scores, "judge scores")
    if not all(type(v) is int and 1 <= v <= 10 for v in judge_scores.values()):
        raise ValueError("judge scores must be integers 1-10")
    ids = sorted(a)
    la, lb, js = [a[i] for i in ids], [b[i] for i in ids], [judge_scores[i] for i in ids]
    mean = [(x + y) / 2 for x, y in zip(la, lb)]
    hh_q = cohens_kappa(la, lb, weights="quadratic")
    jh_s = _spearman(js, mean)
    pos = count_positives(mean, cfg.human_positive_min)
    return {
        "n_pairs": len(ids), "n_positives": pos,
        "human_human_kappa": cohens_kappa(la, lb), "human_human_kappa_quadratic": hh_q,
        "judge_human_spearman": jh_s,
        "judge_human_kappa_quadratic": (cohens_kappa(js, la, weights="quadratic")
                                        + cohens_kappa(js, lb, weights="quadratic")) / 2,
        "ok_to_freeze": (_ok(hh_q, cfg.min_human_kappa) and pos >= cfg.min_positives
                         and _ok(jh_s, cfg.min_judge_spearman)),
        "rules": cfg.model_dump(),
    }
