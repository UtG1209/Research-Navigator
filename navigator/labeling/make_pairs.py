"""Sample gap-paper pairs for hand labeling (Task 12, decisions.md D39). Scoring side only; refuses to run in the agent.

Inputs: system_outputs[system][topic] = list of gaps; pools[topic] = future pool; judge_scores[system][topic] = one
{paper_id: judge score} dict per gap (JudgeResult.scores, same order as the gaps).
- Dev topics only. If navigator/topics/split.json exists, every topic must be in its "dev" list (test or dry-run
  topics raise ValueError). If it does not exist yet, dev_topics must be passed and every topic must be in it.
- Systems S, A and B only. C raises ValueError: C is tuned on dev judge scores, so its pairs would bias the threshold.
- Candidates: for each gap, the matcher's top-20 shortlist of the pool (what the judge actually sees) that has a
  judge score. Strata = (system, judge score bin); bins 1-3, 4-6, 7-8, 9-10. Each stratum is shuffled with
  random.Random(seed), then strata are drawn round-robin, which gives equal quotas and hands any shortfall to the
  strata that still have candidates. The result is shuffled again so file order reveals no stratum.
- pair_id is an opaque sha256 prefix of (system, topic, gap rank, gap text, paper id).
"""
import hashlib
import json
import random
from pathlib import Path

from pydantic import BaseModel

from navigator.scoring.judge import _guard
from navigator.scoring.matcher import top_k_similar
from navigator.types import Gap, Paper

SPLIT_PATH = Path(__file__).parents[1] / "topics" / "split.json"
SYSTEMS = ("S", "A", "B")
BINS = ((1, 3), (4, 6), (7, 8), (9, 10))
K = 20


class Pair(BaseModel):
    pair_id: str
    topic: str
    system: str
    gap_text: str
    paper_id: str
    paper_title: str
    paper_abstract: str
    judge_score: int


def _check_topics(topics: set[str], dev_topics, split_path) -> None:
    split_path = Path(split_path)
    if split_path.exists():
        dev = set(json.loads(split_path.read_text())["dev"])
        if dev_topics is not None and (bad := sorted(set(dev_topics) - dev)):
            raise ValueError(f"dev_topics not in the dev split: {bad}")
    elif dev_topics is None:
        raise ValueError(f"{split_path} does not exist yet: pass dev_topics explicitly")
    else:
        dev = set(dev_topics)
    if bad := sorted(topics - dev):
        raise ValueError(f"only dev topics may be labeled; not dev: {bad}")


def _bin(score: int) -> int:
    return next(i for i, (lo, hi) in enumerate(BINS) if lo <= score <= hi)


def make_pairs(system_outputs: dict[str, dict[str, list[Gap]]], pools: dict[str, list[Paper]],
               judge_scores: dict[str, dict[str, list[dict[str, int]]]], n: int = 100, seed: int = 0, *,
               dev_topics: list[str] | None = None, split_path: Path | str = SPLIT_PATH,
               embedder=None) -> list[Pair]:
    _guard("make_pairs")
    if bad := sorted(set(system_outputs) - set(SYSTEMS)):
        raise ValueError(f"pairs come from systems S, A and B only; refused: {bad}")
    _check_topics({t for s in system_outputs.values() for t in s}, dev_topics, split_path)
    strata: dict[tuple[str, int], list[Pair]] = {}
    for system in sorted(system_outputs):
        for topic in sorted(system_outputs[system]):
            gaps, scores = system_outputs[system][topic], judge_scores[system][topic]
            if len(gaps) != len(scores):
                raise ValueError(f"{system}/{topic}: {len(gaps)} gaps but {len(scores)} judge score dicts")
            for gap, sc in zip(gaps, scores):
                for p in top_k_similar(gap, pools[topic], K, embedder=embedder):
                    if p.id not in sc:
                        continue
                    key = "\0".join([system, topic, str(gap.rank), gap.text, p.id]).encode()
                    strata.setdefault((system, _bin(sc[p.id])), []).append(Pair(
                        pair_id=hashlib.sha256(key).hexdigest()[:16], topic=topic, system=system, gap_text=gap.text,
                        paper_id=p.id, paper_title=p.title, paper_abstract=p.abstract, judge_score=sc[p.id]))
    rng = random.Random(seed)
    queues = []
    for k in sorted(strata):
        rng.shuffle(strata[k])
        queues.append(strata[k])
    rng.shuffle(queues)  # so the remainder of n / strata does not always go to the same system
    out: list[Pair] = []
    while len(out) < n and any(queues):
        for q in queues:
            if q and len(out) < n:
                out.append(q.pop())
    rng.shuffle(out)
    return out
