from typing import Callable, NamedTuple

from navigator.reallabel.synergy import Record, sample_review


class ScreenMetrics(NamedTuple):
    recall: float | None
    precision: float | None
    work_saved: float | None
    n: int
    n_include: int


def screen_metrics(records: list[Record], included_ids: set[str]) -> ScreenMetrics:
    """work_saved is work saved over sampling at the achieved recall:
    WSS = (TN + FN)/N - (1 - recall), where TN + FN is every record the screener excluded."""
    n = len(records)
    if n == 0:
        return ScreenMetrics(None, None, None, 0, 0)
    picked = [r for r in records if r.record_id in included_ids]
    n_inc = sum(r.include for r in records)
    tp = sum(r.include for r in picked)
    recall = tp / n_inc if n_inc else 0.0
    precision = tp / len(picked) if picked else 0.0
    return ScreenMetrics(recall, precision, (n - len(picked)) / n - (1 - recall), n, n_inc)


def eval_screening(
    review_records: list[Record],
    screen_fn: Callable[[list[Record]], set[str]],
    cap: int,
    seed: int,
) -> ScreenMetrics | None:
    sample = sample_review(review_records, cap, seed)
    if not any(r.include for r in sample):
        return None  # recall undefined, not 1.0
    return screen_metrics(sample, screen_fn(sample))
