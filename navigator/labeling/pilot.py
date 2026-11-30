"""Pilot labeling tooling (decisions.md D95): model-annotated labels to rehearse labeling, agreement and the
threshold fit before the two humans label. Never freezable: labeler names start with `model-`, files live under
labeling/pilot/, and `labeling.cli validate|freeze` refuse both. Nothing here writes frozen.json or threshold.json.

  export_pilot_inputs  like devbaseline.export_labeling_inputs but on an UNFINISHED dev baseline: every
                       (system, topic, seed) unit that has both a gaps and a scores file; systems S and A only;
                       dev topics only; refuses a dry baseline. The judge contract comes from protocol.json.
                       The output is the single-file form `make-pairs --inputs` takes (plus "pilot": true and the
                       "units" used), so make-pairs still refuses a stale prompt, judge.py or judge model.
  pilot-pairs          export + `labeling.cli make-pairs --inputs` into <out-dir> (default labeling/pilot)
  pilot-report         kappa, judge-vs-annotator Spearman, positives, provisional threshold; writes nothing

  python -m navigator.labeling.pilot pilot-pairs --runs-dir runs/loop --out-dir labeling/pilot --n 100
  python -m navigator.labeling.pilot pilot-report --blind B --key K --labels-a A.jsonl --labels-b B.jsonl
"""
import argparse
import json
import sys
from pathlib import Path

from navigator.labeling.agreement import Label, threshold_record, validate_judge
from navigator.labeling.make_pairs import read_blind, read_key
from navigator.loop.state import atomic_write_text, load_unit
from navigator.scoring import freeze
from navigator.topics.loader import allowed_topic_set
from navigator.types import Gap, Paper

ROOT = Path(__file__).resolve().parents[2]
PILOT_SYSTEMS = ("S", "A")


class PilotInputError(ValueError):
    pass


def export_pilot_inputs(runs_dir: Path, out_path: Path, systems=("A",)) -> Path:
    out = Path(runs_dir) / "dev_baseline"
    if not (out / "protocol.json").exists():
        raise PilotInputError(f"{out / 'protocol.json'} missing: no dev baseline here")
    proto = json.loads((out / "protocol.json").read_text())
    if proto.get("dry_run") is not False:
        raise PilotInputError("a dry-run baseline is never exported for labeling, pilot included")
    if bad := sorted(set(systems) - set(PILOT_SYSTEMS)):
        raise PilotInputError(f"pilot systems are S and A only; refused: {bad}")
    if missing := [k for k in freeze.CONTRACT_FIELDS if proto.get(k) is None]:
        raise PilotInputError(f"protocol.json records no {missing}")
    contract = {k: proto[k] for k in freeze.CONTRACT_FIELDS}
    sha, dev = proto["judge_prompt_sha256"], allowed_topic_set(False)
    outputs, scores, units = {}, {}, []
    for s in systems:
        for gf in sorted((out / "gaps" / s).glob("*/seed*.json")) if (out / "gaps" / s).is_dir() else []:
            t, name = gf.parent.name, gf.stem
            if t not in dev:
                raise PilotInputError(f"dev topics only; refused: {t}")
            g, sc = load_unit(gf), load_unit(out / "scores" / s / t / f"{name}.json")
            if g is None or sc is None:
                continue  # unfinished unit
            if sc["prompt_sha256"] != sha or any(sc.get(c) != v for c, v in contract.items()):
                raise PilotInputError(f"{s}/{t}/{name} was scored under another judge prompt, judge.py or model")
            gaps = [Gap.model_validate(x).model_dump(mode="json") for x in g["gaps"]]
            if len(gaps) != len(sc["scores"]):
                raise PilotInputError(f"{s}/{t}/{name}: {len(gaps)} gaps but {len(sc['scores'])} score maps")
            outputs.setdefault(s, {}).setdefault(t, []).extend(gaps)
            scores.setdefault(s, {}).setdefault(t, []).extend(sc["scores"])
            units.append(f"{s}/{t}/{name}")
    if not units:
        raise PilotInputError("no finished (gaps and scores) unit found for the requested systems")
    pools = {}
    for t in sorted({t for by in outputs.values() for t in by}):
        if (rec := load_unit(out / "pools" / f"{t}.json")) is None:
            raise PilotInputError(f"pool of {t} missing")
        pools[t] = [Paper.model_validate(p).model_dump(mode="json") for p in rec["papers"]]
    data = {"format": "navigator-labeling-inputs-v1", "pilot": True, "prompt_sha256": sha, **contract,
            "prompt_version": proto["judge_prompt_version"], "judge_mode": proto["judge_mode"],
            "baseline_protocol_hash": None, "units": units, "outputs": outputs, "pools": pools,
            "judge_scores": scores}
    atomic_write_text(Path(out_path), json.dumps(data, indent=2))
    return Path(out_path)


def _labels(path) -> list[Label]:
    return [Label(**json.loads(ln)) for ln in Path(path).read_text().splitlines() if ln.strip()]


def _json_safe(o):
    """NaN (undefined kappa or Spearman) -> None so the report is valid JSON."""
    if isinstance(o, dict):
        return {k: _json_safe(v) for k, v in o.items()}
    return None if isinstance(o, float) and o != o else o


def pilot_report(blind_path, key_path, labels_a_path, labels_b_path) -> dict:
    """Pure: reads four files, writes none. Judge scores are the array-mode scores in the key."""
    from navigator.config.loader import load_config
    cfg = load_config(ROOT / "navigator/config/base.yaml")
    rules = cfg.judge_validation
    key = read_key(key_path)
    if sorted(key) != sorted(p["pair_id"] for p in read_blind(blind_path)):
        raise ValueError("blind and key files do not hold the same pairs")
    la, lb = _labels(labels_a_path), _labels(labels_b_path)
    js = {i: k["judge_score"] for i, k in key.items()}
    rep = validate_judge(la, lb, js, **rules.model_dump())
    ids = sorted(key)
    a, b = {x.pair_id: x.score for x in la}, {x.pair_id: x.score for x in lb}
    mean = [(a[i] + b[i]) / 2 for i in ids]
    try:
        thr = threshold_record(mean, [js[i] for i in ids], rules.human_positive_min, mode="array", model=cfg.judge.model,
                               provider=cfg.judge.provider)
    except ValueError as e:  # all or no positives: no fit possible
        thr = {"threshold": None, "error": str(e)}
    return _json_safe({"provisional": True, "not_for_freeze": True, "n_pairs": len(ids),
            "kappa_quadratic": rep["human_human_kappa_quadratic"],
            "judge_vs_mean_annotator_spearman": rep["judge_human_spearman"],
            "n_positives": rep["n_positives"], "human_positive_min": rules.human_positive_min,
            "provisional_threshold": thr})


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m navigator.labeling.pilot")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pilot-pairs")
    p.add_argument("--runs-dir", type=Path, default=ROOT / "runs/loop")
    p.add_argument("--out-dir", type=Path, default=ROOT / "labeling/pilot")
    p.add_argument("--systems", default="A", help="comma-separated, S and/or A")
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    r = sub.add_parser("pilot-report")
    for arg in ("--blind", "--key", "--labels-a", "--labels-b"):
        r.add_argument(arg, required=True)
    a = ap.parse_args(argv)
    if a.cmd == "pilot-report":
        print(json.dumps(pilot_report(a.blind, a.key, a.labels_a, a.labels_b), indent=2, allow_nan=False))
        return 0
    from navigator.labeling import cli
    if a.out_dir.resolve().name != "pilot":
        print("refusing: --out-dir must be a directory named 'pilot' (the real freeze refuses pilot paths)",
              file=sys.stderr)
        return 2
    a.out_dir.mkdir(parents=True, exist_ok=True)
    try:
        inputs = export_pilot_inputs(a.runs_dir, a.out_dir / "inputs.json", tuple(a.systems.split(",")))
    except PilotInputError as e:
        print(f"refusing: {e}", file=sys.stderr)
        return 2
    return cli.main(["make-pairs", "--inputs", str(inputs), "--out-dir", str(a.out_dir), "--n", str(a.n),
                     "--seed", str(a.seed)])


if __name__ == "__main__":
    sys.exit(main())
