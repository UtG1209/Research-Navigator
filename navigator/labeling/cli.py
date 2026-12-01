"""Hand-labeling CLI (Task 12). See docs/labeling-howto.md.

  make-pairs  --outputs O.json --pools P.json --judge-scores J.json --out-dir DIR [--dev-topics t1,t2] [--n] [--seed]
              or --inputs I.json (python -m navigator.devbaseline export-labeling-inputs) instead of the three files:
              refused (exit 2) if I.json was scored under another judge prompt than the current one
              writes DIR/pairs_blind.json (for labelers) and DIR/pairs_key.json (never given to labelers)
  label       --labeler NAME --pairs DIR/pairs_blind.json
  pair-scores --blind B --key K --out pair_scores.json --cap USD     (pair-mode judge scores, live LLM calls)
  validate    --blind B --key K --labels-a A.jsonl --labels-b B.jsonl [--pair-scores S.json]
  freeze      --blind B --key K --labels-a A.jsonl --labels-b B.jsonl --pair-scores S.json --mode array|pair

label is blind: it accepts only a blind pairs file and shows only the gap, the paper title and abstract (exactly as
the judge sees them) and the judge's rubric; never a pair id, judge score, system or topic. Order is a fixed shuffle
per labeler. Each label is appended to labels_<NAME>.jsonl next to the pairs file at once (resume skips labeled
pair ids). It never opens another labeler's file or the key file.
"""
import argparse
import hashlib
import json
import math
import os
import random
import re
import secrets
import sys
from datetime import date, datetime, timezone
from pathlib import Path

from navigator.labeling import agreement
from navigator.labeling.agreement import Label, array_vs_pair_gap, threshold_record, validate_judge
from navigator.labeling.make_pairs import (PromptMismatch, StaleLabelingInputs, assert_freeze_contract,
                                           assert_inputs_match_contract, load_labeling_inputs, make_pairs, read_blind,
                                           read_key, read_pair_scores, write_pair_files)
from navigator.scoring import freeze
from navigator.scoring.judge import PROMPT_PATH, PROMPT_SHA256, RUBRIC, judge_gap, judge_view
from navigator.types import Gap, Paper

ROOT = Path(__file__).resolve().parents[2]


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
    pairs = sorted(read_blind(pairs_path), key=lambda p: p["pair_id"])  # refuses a non-blind file
    done = {x.pair_id for x in read_labels(out)} if out.exists() else set()
    random.Random(hashlib.sha256(labeler.encode()).hexdigest()).shuffle(pairs)
    todo = [p for p in pairs if p["pair_id"] not in done]
    print_fn("Rate whether the paper works on THIS specific gap (1-10 scale):\n" + "\n".join(RUBRIC)
             + "\nUse the values in between when a paper falls between these anchors.")
    n = 0
    for p in todo:
        gap, title, abstract = judge_view(p["gap_text"], p["paper_title"], p["paper_abstract"])
        print_fn(f"\n--- next pair ---\nGAP:\n{gap}\n\nPAPER TITLE:\n{title}\n\nPAPER ABSTRACT:\n{abstract}\n")
        score = _ask(input_fn, print_fn)
        if score is None:
            break
        with open(out, "a") as f:  # append and sync each label so nothing is lost on a crash
            f.write(json.dumps({"pair_id": p["pair_id"], "labeler": labeler, "score": score,
                                "time": datetime.now(timezone.utc).isoformat()}) + "\n")
            f.flush()
            os.fsync(f.fileno())
        n += 1
    print_fn(f"Labeled {n} this session.")
    return n


def pair_mode_scores(blind_path: Path | str, key_path: Path | str, llm) -> dict[str, int]:
    """Judge score of each pair alone in pair mode (pairs the judge fails on twice are left out; validate then
    lists them, rerun for those)."""
    key, out = read_key(key_path), {}
    for p in read_blind(blind_path):
        paper = Paper(id=key[p["pair_id"]]["paper_id"], title=p["paper_title"], abstract=p["paper_abstract"],
                      published=date.min, source="pair")
        r = judge_gap(Gap(text=p["gap_text"], rank=1), [paper], llm, mode="pair")
        if r.ok:
            out[p["pair_id"]] = r.best
    return out


def _in_pilot_dir(p: Path) -> bool:
    """A `pilot` directory part, judged relative to the repo root when the file is inside it (so an ancestor of the
    checkout named pilot does not count); outside the repo only the immediate parent counts."""
    p = Path(p).resolve()
    try:
        parts = p.relative_to(ROOT).parts[:-1]
    except ValueError:
        parts = p.parts[-2:-1]
    return any(x.casefold() == "pilot" for x in parts)


def model_labelers(label_paths: list) -> list[str]:
    """Labeler names (file-name stem or inside the file) starting with `model-`/`model_` after strip and casefold."""
    bad = set()
    for p in label_paths:
        names = {Path(p).name.removeprefix("labels_").removesuffix(".jsonl")}
        if Path(p).exists():
            names |= {x.labeler for x in read_labels(p)}
        bad |= {n for n in names if n.strip().casefold().startswith(("model-", "model_"))}
    return sorted(bad)


def refuse_pilot(paths: list, label_paths: list, allow_model: bool = False) -> str | None:
    """Why the real validate/freeze must not read these files (D95), else None: a path under a `pilot` directory,
    a pairs key or blind file marked "pilot": true (survives copying out of pilot/), or any labeler name (file name
    or inside the file) starting with `model-` or `model_` after strip and casefold."""
    for p in filter(None, paths):
        if _in_pilot_dir(p):
            return f"{p} is under a pilot directory; pilot files are never frozen"
        try:
            d = json.loads(Path(p).read_text()) if Path(p).suffix == ".json" else None
        except (OSError, ValueError):
            d = None
        if isinstance(d, dict) and d.get("pilot"):
            return f"{p} is marked pilot: pilot pairs are never validated or frozen"
    if not allow_model:  # D98: --allow-model-labels skips only this refusal
        for p in label_paths:
            if bad := model_labelers([p]):
                return f"{p} holds labels from {bad}: model-annotated labels are never validated or frozen"
    return None


def _independent(path_a: str, path_b: str) -> None:
    a, b = Path(path_a), Path(path_b)
    if a.resolve() == b.resolve():
        raise ValueError("labels A and B are the same file; two independent labelers are required")
    if freeze.sha256_file(a) == freeze.sha256_file(b):
        raise ValueError("labels A and B have identical content; two independent labelers are required")


def _report(a, rules: dict) -> tuple[dict, dict[str, dict[str, int]], list[float], list[str]]:
    """Validation report per mode (pair mode if pair scores are given), scores by mode, mean human, pair ids."""
    _independent(a.labels_a, a.labels_b)
    la, lb = read_labels(a.labels_a), read_labels(a.labels_b)
    key = read_key(a.key)
    if sorted(key) != sorted(p["pair_id"] for p in read_blind(a.blind)):
        raise ValueError("blind and key files do not hold the same pairs")
    scores = {"array": {i: k["judge_score"] for i, k in key.items()}}
    if a.pair_scores:
        scores["pair"] = read_pair_scores(a.pair_scores)[0]
    rep = {mode: validate_judge(la, lb, sc, **rules) for mode, sc in scores.items()}  # raises unless ids match
    ids = sorted(key)
    hb, hc = {x.pair_id: x.score for x in la}, {x.pair_id: x.score for x in lb}
    mean = [(hb[i] + hc[i]) / 2 for i in ids]
    if "pair" in scores:
        rep["array_vs_pair"] = vars(array_vs_pair_gap(mean, *([scores[m][i] for i in ids] for m in ("array", "pair"))))
    return rep, scores, mean, ids


def _freeze(a, cfg, rep, scores, mean, ids) -> int:
    try:
        # prompt, judge.py and judge model frozen are the ones the scores were made with (final review I1)
        assert_freeze_contract(a.key, a.pair_scores, PROMPT_PATH, cfg.judge.provider, cfg.judge.model)
    except PromptMismatch as e:
        print(f"refusing to freeze: {e}", file=sys.stderr)
        return 2
    if rep["array_vs_pair"]["recommend_pair_mode"] and a.mode == "array":
        print("refusing to freeze array mode: the array-vs-pair check recommends pair mode", file=sys.stderr)
        return 2
    if not rep[a.mode]["ok_to_freeze"]:
        print(f"refusing to freeze: the pre-registered rules fail for {a.mode} mode", file=sys.stderr)
        return 2
    rules = cfg.judge_validation
    trec = threshold_record(mean, [scores[a.mode][i] for i in ids], rules.human_positive_min, mode=a.mode,
                            model=cfg.judge.model, provider=cfg.judge.provider)
    files = {"pairs_blind": a.blind, "pairs_key": a.key, "labels_a": a.labels_a, "labels_b": a.labels_b,
             "pair_scores": a.pair_scores}
    frec = freeze.frozen_record(prompt_path=PROMPT_PATH, mode=a.mode, threshold=trec["threshold"],
                                model=cfg.judge.model, provider=cfg.judge.provider,
                                evidence={"rules": rules.model_dump(), "validation": rep,
                                          "label_source": "model" if model_labelers([a.labels_a, a.labels_b]) else "human",
                                          "files": {k: freeze.sha256_file(v) for k, v in files.items()}})
    freeze.write_records({agreement.THRESHOLD_PATH: trec, freeze.FROZEN_PATH: frec})  # both or neither
    print(json.dumps(frec, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m navigator.labeling.cli")
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make-pairs")
    m.add_argument("--inputs", help="export-labeling-inputs JSON (replaces the three files below)")
    m.add_argument("--outputs", help="JSON: system -> topic -> [gap objects]")
    m.add_argument("--pools", help="JSON: topic -> [paper objects]")
    m.add_argument("--judge-scores", help="JSON: system -> topic -> [{paper_id: score} per gap]")
    m.add_argument("--out-dir", required=True)
    m.add_argument("--dev-topics", help="comma-separated; required until navigator/topics/split.json exists")
    m.add_argument("--n", type=int, default=100)
    m.add_argument("--seed", type=int, default=0)
    lab = sub.add_parser("label")
    lab.add_argument("--labeler", required=True)
    lab.add_argument("--pairs", required=True, help="pairs_blind.json")
    ps = sub.add_parser("pair-scores")
    for arg in ("--blind", "--key", "--out"):
        ps.add_argument(arg, required=True)
    ps.add_argument("--cap", type=float, required=True, help="hard USD spend cap for these judge calls")
    for name in ("validate", "freeze"):
        v = sub.add_parser(name)
        for arg in ("--blind", "--key", "--labels-a", "--labels-b"):
            v.add_argument(arg, required=True)
        v.add_argument("--pair-scores", required=name == "freeze", help="JSON: pair_id -> pair-mode judge score")
        v.add_argument("--allow-model-labels", action="store_true",
                       help="D98: accept model-annotated label files (pilot files are still refused)")
        if name == "freeze":
            v.add_argument("--mode", required=True, choices=["array", "pair"])
    a = ap.parse_args(argv)
    if a.cmd == "pair-scores" and not (math.isfinite(a.cap) and a.cap > 0):
        print("refusing: --cap must be a finite positive USD amount", file=sys.stderr)
        return 2

    from navigator.config.loader import Budgets, load_config
    if a.cmd == "make-pairs":
        load = lambda p: json.loads(Path(p).read_text())  # noqa: E731
        prompt_sha = contract = pilot = None  # the three-file form cannot prove its judge: freeze refuses its pairs
        if a.inputs:
            cfg = load_config(ROOT / "navigator/config/base.yaml")  # the current judge provider and model
            try:
                inputs = load(a.inputs)
                assert_inputs_match_contract(inputs, PROMPT_PATH, cfg.judge.provider, cfg.judge.model)
                prompt_sha, pilot = inputs["prompt_sha256"], bool(inputs.get("pilot"))
                contract = {k: inputs[k] for k in freeze.CONTRACT_FIELDS}
            except StaleLabelingInputs as e:
                print(f"refusing: {e}", file=sys.stderr)
                return 2
            outputs, pools, judge_scores = load_labeling_inputs(a.inputs)
        elif a.outputs and a.pools and a.judge_scores:
            outputs = {s: {t: [Gap(**g) for g in gs] for t, gs in d.items()} for s, d in load(a.outputs).items()}
            pools = {t: [Paper(**p) for p in ps] for t, ps in load(a.pools).items()}
            judge_scores = load(a.judge_scores)
        else:
            ap.error("make-pairs needs --inputs, or all of --outputs, --pools and --judge-scores")
        salt = secrets.token_hex(16)
        pairs = make_pairs(outputs, pools, judge_scores, n=a.n, seed=a.seed, salt=salt,
                           dev_topics=a.dev_topics.split(",") if a.dev_topics else None)
        blind, key = write_pair_files(pairs, salt, a.out_dir, prompt_sha256=prompt_sha, contract=contract,
                                  pilot=bool(pilot))
        print(f"wrote {len(pairs)} pairs: {blind} (give to labelers) and {key} (do not give to labelers)")
        return 0
    if a.cmd == "label":
        label_session(a.pairs, a.labeler)
        return 0
    if a.cmd in ("validate", "freeze") and (why := refuse_pilot(
            [a.blind, a.key, a.labels_a, a.labels_b, a.pair_scores], [a.labels_a, a.labels_b], a.allow_model_labels)):
        print(f"refusing: {why}", file=sys.stderr)
        return 2
    if a.cmd in ("validate", "freeze") and a.allow_model_labels and not model_labelers([a.labels_a, a.labels_b]):
        print("warning: --allow-model-labels given but no model labeler found; labels are treated as human",
              file=sys.stderr)
    elif a.cmd in ("validate", "freeze") and a.allow_model_labels:
        print("warning: labels are model-annotated; validation shows agreement with a Claude annotator, "
              "not human validity", file=sys.stderr)
    cfg = load_config(ROOT / "navigator/config/base.yaml")  # only pair-scores, validate and freeze need it
    if a.cmd == "pair-scores":
        from navigator.llm import LLM, BudgetExceeded, SpendTracker
        if Path(a.out).exists():
            raise FileExistsError(f"{a.out} exists")
        llm = LLM(cfg.judge, tracker=SpendTracker(Budgets(per_run_usd=a.cap, per_round_usd=a.cap, total_usd=a.cap)),
                  cache_dir=ROOT / "cache" / "llm")
        try:
            got = pair_mode_scores(a.blind, a.key, llm)
        except BudgetExceeded as e:  # M9
            print(f"STOPPED by the --cap of {a.cap} USD ({e}). Nothing was written to {a.out}. Rerun the same "
                  "command with a higher --cap: finished judge calls come from the LLM cache at no cost.",
                  file=sys.stderr)
            return 3
        rec = {"prompt_sha256": PROMPT_SHA256, **freeze.judge_contract(llm.spec.provider, llm.spec.model),
               "scores": got}  # what this run actually used (final review I1)
        Path(a.out).write_text(json.dumps(rec, indent=2) + "\n")
        print(f"wrote {len(got)} pair-mode scores to {a.out}")
        return 0
    rep, scores, mean, ids = _report(a, cfg.judge_validation.model_dump())
    print(json.dumps(rep, indent=2))
    return 0 if a.cmd == "validate" else _freeze(a, cfg, rep, scores, mean, ids)


if __name__ == "__main__":
    sys.exit(main())
