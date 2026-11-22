"""Hand-labeling CLI (Task 12). See docs/labeling-howto.md.

  python -m navigator.labeling.cli make-pairs --outputs O.json --pools P.json --judge-scores J.json --out pairs.json
                                              [--dev-topics t1,t2] [--n 100] [--seed 0]
  python -m navigator.labeling.cli label --labeler NAME --pairs pairs.json
  python -m navigator.labeling.cli validate --pairs pairs.json --labels-a A.jsonl --labels-b B.jsonl [--pair-scores S.json]
  python -m navigator.labeling.cli freeze --pairs pairs.json --labels-a A.jsonl --labels-b B.jsonl --mode array|pair
                                          [--pair-scores S.json]

label is blind: it shows only the gap, the paper title and abstract and the judge's rubric, never the judge score,
the system or the topic. Order is a fixed shuffle per labeler. Each label is appended to labels_<NAME>.jsonl next to
the pairs file at once (resume skips labeled pair ids). It never opens another labeler's file.
"""
import argparse
import hashlib
import json
import os
import random
import re
import sys
from datetime import date, datetime, timezone
from pathlib import Path

from navigator.labeling.agreement import Label, array_vs_pair_gap, fit_threshold, validate_judge
from navigator.labeling.make_pairs import Pair, make_pairs
from navigator.scoring.judge import PROMPT_PATH, RUBRIC, judge_gap
from navigator.types import Gap, Paper

ROOT = Path(__file__).resolve().parents[2]


def write_pairs(pairs: list[Pair], path: Path | str) -> None:
    Path(path).write_text(json.dumps([p.model_dump() for p in pairs], indent=2) + "\n")


def read_pairs(path: Path | str) -> list[Pair]:
    return [Pair(**d) for d in json.loads(Path(path).read_text())]


def labels_path(pairs_path: Path | str, labeler: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9_-]+", labeler):
        raise ValueError("labeler name: letters, digits, _ and - only")
    return Path(pairs_path).parent / f"labels_{labeler}.jsonl"


def read_labels(path: Path | str) -> list[Label]:
    return [Label(**json.loads(ln)) for ln in Path(path).read_text().splitlines() if ln.strip()]


def _ask(input_fn, print_fn) -> int | None:
    while True:
        ans = input_fn("Score 1-10 (q to stop): ").strip().lower()
        if ans == "q":
            return None
        if ans.isdigit() and 1 <= int(ans) <= 10:
            return int(ans)
        print_fn("Please enter a whole number from 1 to 10, or q.")


def label_session(pairs_path: Path | str, labeler: str, *, input_fn=input, print_fn=print) -> int:
    """Label the remaining pairs; returns how many were labeled in this session."""
    out = labels_path(pairs_path, labeler)
    done = {x.pair_id for x in read_labels(out)} if out.exists() else set()
    pairs = sorted(read_pairs(pairs_path), key=lambda p: p.pair_id)
    random.Random(hashlib.sha256(labeler.encode()).hexdigest()).shuffle(pairs)
    todo = [p for p in pairs if p.pair_id not in done]
    print_fn("Rate whether the paper works on THIS specific gap (1-10 scale):\n" + "\n".join(RUBRIC)
             + "\nUse the values in between when a paper falls between these anchors.")
    n = 0
    for p in todo:
        print_fn(f"\n--- next pair ---\nGAP:\n{p.gap_text}\n\nPAPER TITLE:\n{p.paper_title}\n\n"
                 f"PAPER ABSTRACT:\n{p.paper_abstract}\n")
        score = _ask(input_fn, print_fn)
        if score is None:
            break
        with open(out, "a") as f:  # append and sync each label so nothing is lost on a crash
            f.write(json.dumps({"pair_id": p.pair_id, "labeler": labeler, "score": score,
                                "time": datetime.now(timezone.utc).isoformat()}) + "\n")
            f.flush()
            os.fsync(f.fileno())
        n += 1
    print_fn(f"Labeled {n} this session.")
    return n


def pair_mode_scores(pairs: list[Pair], llm) -> dict[str, int]:
    """Judge score of each pair alone in pair mode, for array_vs_pair_gap (pairs that fail twice are left out)."""
    out = {}
    for p in pairs:
        paper = Paper(id=p.paper_id, title=p.paper_title, abstract=p.paper_abstract, published=date.min, source="pair")
        r = judge_gap(Gap(text=p.gap_text, rank=1), [paper], llm, mode="pair")
        if r.ok:
            out[p.pair_id] = r.best
    return out


def _mean_human(la: list[Label], lb: list[Label], ids: list[str]) -> list[float]:
    a, b = {x.pair_id: x.score for x in la}, {x.pair_id: x.score for x in lb}
    return [(a[i] + b[i]) / 2 for i in ids]


def _report(a, rules: dict) -> tuple[dict, dict[str, dict[str, int]], list[float]]:
    """Validation report for array mode (and pair mode, if pair scores are given); scores by mode; mean human."""
    la, lb = read_labels(a.labels_a), read_labels(a.labels_b)
    scores = {"array": {p.pair_id: p.judge_score for p in read_pairs(a.pairs)}}
    if a.pair_scores:
        scores["pair"] = json.loads(Path(a.pair_scores).read_text())
    rep = {mode: validate_judge(la, lb, sc, **rules) for mode, sc in scores.items()}  # raises unless ids match
    ids = sorted(scores["array"])
    mean = _mean_human(la, lb, ids)
    if "pair" in scores:
        rep["array_vs_pair"] = vars(array_vs_pair_gap(mean, *([scores[m][i] for i in ids] for m in ("array", "pair"))))
    return rep, scores, mean


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m navigator.labeling.cli")
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make-pairs")
    m.add_argument("--outputs", required=True, help="JSON: system -> topic -> [gap objects]")
    m.add_argument("--pools", required=True, help="JSON: topic -> [paper objects]")
    m.add_argument("--judge-scores", required=True, help="JSON: system -> topic -> [{paper_id: score} per gap]")
    m.add_argument("--out", required=True)
    m.add_argument("--dev-topics", help="comma-separated; required until navigator/topics/split.json exists")
    m.add_argument("--n", type=int, default=100)
    m.add_argument("--seed", type=int, default=0)
    lab = sub.add_parser("label")
    lab.add_argument("--labeler", required=True)
    lab.add_argument("--pairs", required=True)
    for name in ("validate", "freeze"):
        v = sub.add_parser(name)
        v.add_argument("--pairs", required=True)
        v.add_argument("--labels-a", required=True)
        v.add_argument("--labels-b", required=True)
        v.add_argument("--pair-scores", help="JSON: pair_id -> pair-mode judge score (pair_mode_scores)")
        if name == "freeze":
            v.add_argument("--mode", required=True, choices=["array", "pair"])
    a = ap.parse_args(argv)

    if a.cmd == "make-pairs":
        load = lambda p: json.loads(Path(p).read_text())  # noqa: E731
        outputs = {s: {t: [Gap(**g) for g in gs] for t, gs in d.items()} for s, d in load(a.outputs).items()}
        pools = {t: [Paper(**p) for p in ps] for t, ps in load(a.pools).items()}
        pairs = make_pairs(outputs, pools, load(a.judge_scores), n=a.n, seed=a.seed,
                           dev_topics=a.dev_topics.split(",") if a.dev_topics else None)
        write_pairs(pairs, a.out)
        print(f"wrote {len(pairs)} pairs to {a.out}")
        return 0
    if a.cmd == "label":
        label_session(a.pairs, a.labeler)
        return 0
    from navigator.config.loader import load_config
    cfg = load_config(ROOT / "navigator/config/base.yaml")
    rep, scores, mean = _report(a, cfg.judge_validation.model_dump())
    print(json.dumps(rep, indent=2))
    if a.cmd == "validate":
        return 0
    if a.mode not in scores:
        print("refusing to freeze pair mode without --pair-scores", file=sys.stderr)
        return 2
    if not rep[a.mode]["ok_to_freeze"]:
        print(f"refusing to freeze: the pre-registered rules fail for {a.mode} mode", file=sys.stderr)
        return 2
    from navigator.labeling import agreement
    from navigator.scoring import freeze
    if existing := [p for p in (agreement.THRESHOLD_PATH, freeze.FROZEN_PATH) if p.exists()]:
        raise FileExistsError(f"already frozen, refusing to overwrite: {existing}")  # check both before writing either
    ids = sorted(scores[a.mode])
    t = fit_threshold(mean, [scores[a.mode][i] for i in ids], cfg.judge_validation.human_positive_min,
                      mode=a.mode, model=cfg.judge.model, provider=cfg.judge.provider)
    print(json.dumps(freeze.freeze_judge(prompt_path=PROMPT_PATH, mode=a.mode, threshold=t, model=cfg.judge.model,
                                  provider=cfg.judge.provider), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
