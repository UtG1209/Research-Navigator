"""Build navigator/topics/{topics.json,split.json,split.lock} from scripts/topics_raw. Run once; refuses to overwrite."""
import hashlib
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "scripts" / "topics_raw"
OUT = ROOT / "navigator" / "topics"
SEED = 20261122
PATTERN = ["dev", "test", "dev", "test", "dry"]  # per 5 topics: 10 / 10 / 5 over 25
# Hand grouping by ML subarea (documented in docs/topics.md); each group is spread across dev/test/dry.
GROUPS = {
    "supervised-tabular": ["ML01", "ML02", "ML04", "ML08", "ML15", "ML18"],
    "optimization-and-tuning": ["ML03", "ML06", "ML09", "ML10"],
    "unsupervised-structure": ["ML05", "ML11", "ML12", "ML17"],
    "sequential-online-dynamics": ["ML16", "ML20", "ML24", "ML25"],
    "other-learning-settings": ["ML07", "ML13", "ML14", "ML19", "ML21", "ML22", "ML23"],
}


# Short generic subject areas (3-8 words), hand-written from the manifest titles: no methods list, no comparison.
AREAS = {
    "ML01": "Dropout regularization for neural networks",
    "ML02": "Ensemble methods for regression",
    "ML03": "Gradient-free numerical optimization",
    "ML04": "Feature scaling for nearest-neighbour classification",
    "ML05": "Dimensionality reduction for clustering",
    "ML06": "Learning-rate schedules for logistic regression",
    "ML07": "Text feature extraction for classification",
    "ML08": "Class imbalance in classification",
    "ML09": "Hyperparameter optimization for random forests",
    "ML10": "Cross-validation for small-sample model selection",
    "ML11": "Unsupervised outlier detection",
    "ML12": "Unsupervised clustering algorithms",
    "ML13": "Kernel selection for Gaussian process regression",
    "ML14": "Conformal prediction intervals for regression",
    "ML15": "Feature selection for classification",
    "ML16": "Multi-armed bandit algorithms",
    "ML17": "Topic modelling for text corpora",
    "ML18": "Probability calibration for classifiers",
    "ML19": "Semi-supervised learning on tabular data",
    "ML20": "Classical time series forecasting",
    "ML21": "Causal structure learning from data",
    "ML22": "Active learning for classification",
    "ML23": "Learning to rank for retrieval",
    "ML24": "Online learning under concept drift",
    "ML25": "Reservoir computing for chaotic time series",
}


def read_titles() -> dict[str, str]:
    return {p.stem: re.search(r'^title: "(.*)"$', p.read_text(), re.M).group(1) for p in sorted(RAW.glob("ML*.yaml"))}


def read_topics() -> list[dict]:
    assert sorted(read_titles()) == sorted(AREAS)  # the raw manifests still define the 25 ids
    return [{"id": i, "area": AREAS[i]} for i in sorted(AREAS)]


# Post-hoc, recorded in split.json: ML12 (clustering) and ML05 (dimensionality reduction for clustering) were
# near-duplicate subjects on opposite sides of dev/test; ML12 and ML21 swap so they sit together in test.
ADJUSTMENTS = [{"swap": ["ML12", "ML21"], "reason": "ML12 (dev) and ML05 (test) are near-duplicate clustering subjects; "
                "swapping ML12 with ML21 puts both in test and keeps counts at 10/10/5"}]


def apply_adjustments(split: dict[str, list[str]], adjustments) -> dict[str, list[str]]:
    split = {k: list(v) for k, v in split.items()}
    for adj in adjustments:
        a, b = adj["swap"]
        ka = next(k for k, v in split.items() if a in v)
        kb = next(k for k, v in split.items() if b in v)
        assert ka != kb
        split[ka][split[ka].index(a)], split[kb][split[kb].index(b)] = b, a
    return {k: sorted(v) for k, v in split.items()}


def make_split(topics: list[dict], seed: int, adjustments=()) -> dict[str, list[str]]:
    assert sorted(i for g in GROUPS.values() for i in g) == sorted(t["id"] for t in topics)
    rng = random.Random(seed)
    order = []
    for g in GROUPS:  # shuffle inside each group, then deal one pattern across the concatenation
        ids = sorted(GROUPS[g])
        rng.shuffle(ids)
        order += ids
    split = {"dev": [], "test": [], "dry": []}
    for i, tid in enumerate(order):
        split[PATTERN[i % 5]].append(tid)
    return apply_adjustments(split, adjustments)


def _write_lock(name: str) -> None:
    (OUT / f"{name}.lock").write_text(hashlib.sha256((OUT / f"{name}.json").read_bytes()).hexdigest() + "\n")


def main() -> None:
    topics = read_topics()
    if (OUT / "topics.lock").exists():
        print("topics.lock exists: topics.json is frozen, left alone")
    else:
        (OUT / "topics.json").write_text(json.dumps(topics, indent=2) + "\n")
        _write_lock("topics")
    if (OUT / "split.json").exists():
        sys.exit("split.json exists: the split is built once and frozen; refusing to overwrite")
    split = {"seed": SEED, "method": "per-group seeded shuffle, dealt dev,test,dev,test,dry", "adjustments": ADJUSTMENTS,
             **make_split(topics, SEED, ADJUSTMENTS)}
    (OUT / "split.json").write_text(json.dumps(split, indent=2) + "\n")
    _write_lock("split")


if __name__ == "__main__":
    main()
