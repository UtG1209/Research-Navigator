"""Sample gap-paper pairs for hand labeling (Task 12, decisions.md D39). Scoring side only; refuses to run in the agent.

Inputs: system_outputs[system][topic] = list of gaps; pools[topic] = future pool; judge_scores[system][topic] = one
{paper_id: judge score} dict per gap (JudgeResult.scores, same order as the gaps).
- Dev topics only. If navigator/topics/split.json exists, every topic must be in its "dev" list (test or dry-run
  topics raise ValueError). If it does not exist yet, dev_topics must be passed and every topic must be in it.
- Systems S and A only. C raises ValueError: C is tuned on dev judge scores, so its pairs would bias the threshold.
- Candidates: for each gap, the matcher's top-20 shortlist of the pool (what the judge actually sees) that has a
  judge score, at most 2 per gap per score bin (seeded choice), so a few gaps cannot fill the sparse high bins.
  Strata = (system, judge score bin); bins 1-3, 4-6, 7-8, 9-10. Each stratum is shuffled with random.Random(seed),
  then strata are drawn round-robin, which gives equal quotas and hands any shortfall to the strata that still have
  candidates. The result is shuffled again so file order reveals no stratum.
- pair_id = sha256(salt NUL index)[:12], index = position in the output: it encodes nothing about the pair. The salt
  is a per-run random value kept only in the key file.
- write_pair_files splits the output: pairs_blind.json (pair_id, gap_text, paper_title, paper_abstract) for the
  labelers and pairs_key.json (salt; pair_id -> system, topic, paper_id, judge_score) for validation only.
"""
import hashlib
import json
import random
from pathlib import Path

from pydantic import BaseModel

from navigator.scoring.freeze import CONTRACT_FIELDS, JUDGE_PY, judge_contract
from navigator.scoring.judge import _guard
from navigator.scoring.matcher import top_k_similar
from navigator.types import Gap, Paper

SPLIT_PATH = Path(__file__).parents[1] / "topics" / "split.json"
SYSTEMS = ("S", "A")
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


class StaleLabelingInputs(ValueError):
    """The labeling inputs were scored under another judge prompt than the current one."""


def assert_inputs_match_prompt(inputs: dict, prompt_path: Path | str) -> None:
    """The export's prompt_sha256 (navigator/devbaseline/baseline.py) must equal the sha256 of prompt_path."""
    want = hashlib.sha256(Path(prompt_path).read_bytes()).hexdigest()
    if inputs.get("prompt_sha256") != want:
        raise StaleLabelingInputs(f"labeling inputs are stale: scored under judge prompt sha256 "
                                  f"{inputs.get('prompt_sha256')!r}, current {prompt_path} is {want}; rerun "
                                  "run-baseline --new-baseline and export-labeling-inputs")


class PromptMismatch(ValueError):
    """Freeze refused: the judge scores were not made with the judge prompt being frozen."""


def _check_contract(name: str, rec: dict, want: dict, fix: str, exc) -> None:
    """rec's judge.py sha256 and judge provider/model must equal want's (judge_contract); a legacy file without
    them is refused, never trusted."""
    if missing := [k for k in CONTRACT_FIELDS if rec.get(k) is None]:
        raise exc(f"{name} records no {', '.join(missing)} (a file from before the judge contract was carried): "
                  f"{fix}")
    if diff := [k for k in CONTRACT_FIELDS if rec[k] != want[k]]:
        raise exc(f"{name} was made under {', '.join(f'{k}={rec[k]!r}' for k in diff)}, but the current judge has "
                  f"{', '.join(f'{k}={want[k]!r}' for k in diff)}: {fix}")


def assert_inputs_match_contract(inputs: dict, prompt_path: Path | str, provider: str, model: str,
                                 judge_py_path: Path | str = JUDGE_PY) -> None:
    """assert_inputs_match_prompt plus judge.py sha256 and judge provider/model (final review I1)."""
    assert_inputs_match_prompt(inputs, prompt_path)
    _check_contract("labeling inputs", inputs, judge_contract(provider, model, judge_py_path),
                    "rerun run-baseline --new-baseline and export-labeling-inputs", StaleLabelingInputs)


def read_pair_scores_contract(path: Path | str) -> dict:
    d = json.loads(Path(path).read_text())
    return {k: d.get(k) for k in CONTRACT_FIELDS} if isinstance(d, dict) and "scores" in d else {}


def assert_freeze_contract(key_path: Path | str, pair_scores_path: Path | str, prompt_path: Path | str,
                           provider: str, model: str, judge_py_path: Path | str = JUDGE_PY) -> None:
    """Freeze gate (final review I1): prompt sha256 (assert_freeze_prompt), judge.py sha256 and judge provider and
    model in pairs_key.json (from the export, from the dev baseline's DONE.json) and pair_scores.json must all equal
    the current ones. A legacy file without these fields raises PromptMismatch."""
    assert_freeze_prompt(key_path, pair_scores_path, prompt_path)
    want = judge_contract(provider, model, judge_py_path)
    fix = "redo the baseline (run-baseline --new-baseline), export, make-pairs --inputs, labels and pair-scores"
    key = json.loads(Path(key_path).read_text())
    _check_contract("pairs_key", {k: key.get(k) for k in CONTRACT_FIELDS}, want, fix, PromptMismatch)
    _check_contract("pair_scores", read_pair_scores_contract(pair_scores_path), want, "rerun pair-scores",
                    PromptMismatch)


def read_pair_scores(path: Path | str) -> tuple[dict[str, int], str | None]:
    """(pair_id -> pair-mode score, prompt sha256). The old flat {pair_id: score} file has no sha (None)."""
    d = json.loads(Path(path).read_text())
    if isinstance(d, dict) and isinstance(d.get("scores"), dict):
        return d["scores"], d.get("prompt_sha256")
    return d, None


def assert_freeze_prompt(key_path: Path | str, pair_scores_path: Path | str, prompt_path: Path | str) -> None:
    """Both the pairs key (array-mode scores) and the pair-mode scores must carry the sha256 of prompt_path's bytes
    (Task 19 review I-1): a prompt edited after scoring is never certified by labels it was not validated on."""
    want = hashlib.sha256(Path(prompt_path).read_bytes()).hexdigest()
    shas = {"pairs_key": json.loads(Path(key_path).read_text()).get("prompt_sha256"),
            "pair_scores": read_pair_scores(pair_scores_path)[1]}
    for name, got in shas.items():
        if got is None:
            raise PromptMismatch(f"{name} records no judge prompt sha256: regenerate the pairs through "
                                 "`make-pairs --inputs` (export-labeling-inputs) and rerun pair-scores")
        if got != want:
            raise PromptMismatch(f"{name} was scored under judge prompt sha256 {got}, but {prompt_path} is {want}: "
                                 "the prompt changed after scoring; redo the baseline, pairs and labels")


def load_labeling_inputs(path: Path | str) -> tuple[dict, dict, dict]:
    """(system_outputs, pools, judge_scores) from an export-labeling-inputs file, as make_pairs takes them."""
    d = json.loads(Path(path).read_text())
    outputs = {s: {t: [Gap(**g) for g in gs] for t, gs in by.items()} for s, by in d["outputs"].items()}
    pools = {t: [Paper(**p) for p in ps] for t, ps in d["pools"].items()}
    return outputs, pools, d["judge_scores"]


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
               salt: str, dev_topics: list[str] | None = None, split_path: Path | str = SPLIT_PATH,
               embedder=None, per_gap_bin: int = 2) -> list[Pair]:
    _guard("make_pairs")
    if bad := sorted(set(system_outputs) - set(SYSTEMS)):
        raise ValueError(f"pairs come from systems S and A only; refused: {bad}")
    _check_topics({t for s in system_outputs.values() for t in s}, dev_topics, split_path)
    rng = random.Random(seed)
    strata: dict[tuple[str, int], list[Pair]] = {}
    for system in sorted(system_outputs):
        for topic in sorted(system_outputs[system]):
            gaps, scores = system_outputs[system][topic], judge_scores[system][topic]
            if len(gaps) != len(scores):
                raise ValueError(f"{system}/{topic}: {len(gaps)} gaps but {len(scores)} judge score dicts")
            for gap, sc in zip(gaps, scores):
                by_bin: dict[int, list[Pair]] = {}
                for p in top_k_similar(gap, pools[topic], K, embedder=embedder):
                    if p.id in sc:
                        by_bin.setdefault(_bin(sc[p.id]), []).append(Pair(
                            pair_id="", topic=topic, system=system, gap_text=gap.text, paper_id=p.id,
                            paper_title=p.title, paper_abstract=p.abstract, judge_score=sc[p.id]))
                for b, cands in sorted(by_bin.items()):
                    strata.setdefault((system, b), []).extend(rng.sample(cands, min(per_gap_bin, len(cands))))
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
    return assign_ids(out, salt)


def assign_ids(pairs: list[Pair], salt: str) -> list[Pair]:
    return [p.model_copy(update={"pair_id": hashlib.sha256(f"{salt}\0{i}".encode()).hexdigest()[:12]})
            for i, p in enumerate(pairs)]


BLIND_FIELDS = ("pair_id", "gap_text", "paper_title", "paper_abstract")
KEY_FIELDS = ("system", "topic", "paper_id", "judge_score")


def _create(path: Path, obj) -> None:
    with open(path, "x") as f:  # never overwrite pairs that may already be labeled
        f.write(json.dumps(obj, indent=2) + "\n")


def write_pair_files(pairs: list[Pair], salt: str, out_dir: Path | str, prompt_sha256: str | None = None,
                     contract: dict | None = None, pilot: bool = False) -> tuple[Path, Path]:
    """contract: judge_py_sha256, judge_provider, judge_model of the scores (from the export); None for the
    three-file form, which freeze then refuses."""
    out_dir = Path(out_dir)
    blind, key = out_dir / "pairs_blind.json", out_dir / "pairs_key.json"
    if blind.exists() or key.exists():
        raise FileExistsError(f"{blind} or {key} already exists")
    _create(key, {"salt": salt, **({"pilot": True} if pilot else {}), "prompt_sha256": prompt_sha256,
                  **{k: (contract or {}).get(k) for k in CONTRACT_FIELDS}, "pairs": {p.pair_id: {k: getattr(p, k) for k in KEY_FIELDS} for p in pairs}})
    _create(blind, [{k: getattr(p, k) for k in BLIND_FIELDS} for p in pairs])
    return blind, key


def _forbidden_keys(obj, at: str = "") -> list[str]:
    """Paths of every KEY_FIELDS key (system, topic, paper_id, judge_score) at any nesting level."""
    if isinstance(obj, dict):
        return [p for k, v in obj.items() for p in ([f"{at}{k}"] if k in KEY_FIELDS else [])
                + _forbidden_keys(v, f"{at}{k}.")]
    if isinstance(obj, list):
        return [p for i, v in enumerate(obj) for p in _forbidden_keys(v, f"{at}{i}.")]
    return []


def read_blind(path: Path | str) -> list[dict]:
    """The labelers' file. Refuses any record with a key other than BLIND_FIELDS (system, topic, judge_score...),
    a forbidden key at any nesting level, a record that is not an object and a value that is not a string."""
    rows = json.loads(Path(path).read_text())
    if not isinstance(rows, list):
        raise ValueError(f"{path} is not a blind pairs file: expected a list of records")
    for i, r in enumerate(rows):
        if not isinstance(r, dict):
            raise ValueError(f"{path} record {i} is not an object")
        if bad := _forbidden_keys(r):
            raise ValueError(f"{path} is not a blind pairs file: record {i} carries forbidden keys {bad}")
        if extra := sorted(set(r) - set(BLIND_FIELDS)):
            raise ValueError(f"{path} is not a blind pairs file: it has keys {extra}")
        if missing := sorted(set(BLIND_FIELDS) - set(r)):
            raise ValueError(f"{path} records lack {missing}")
        if nonstr := sorted(k for k in BLIND_FIELDS if not isinstance(r[k], str)):
            raise ValueError(f"{path} record {i}: {nonstr} must be strings")
    return rows


def read_key(path: Path | str) -> dict[str, dict]:
    return json.loads(Path(path).read_text())["pairs"]
