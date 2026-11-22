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


def read_topics() -> list[dict]:
    out = []
    for p in sorted(RAW.glob("ML*.yaml")):
        title = re.search(r'^title: "(.*)"$', p.read_text(), re.M).group(1)
        out.append({"id": p.stem, "area": title})
    return out


def make_split(topics: list[dict], seed: int) -> dict[str, list[str]]:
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
    return {k: sorted(v) for k, v in split.items()}


def main() -> None:
    if (OUT / "split.json").exists():
        sys.exit("split.json exists: the split is built once and frozen; refusing to overwrite")
    topics = read_topics()
    assert len(topics) == 25
    (OUT / "topics.json").write_text(json.dumps(topics, indent=2) + "\n")
    split = {"seed": SEED, "method": "per-group seeded shuffle, dealt dev,test,dev,test,dry", **make_split(topics, SEED)}
    (OUT / "split.json").write_text(json.dumps(split, indent=2) + "\n")
    (OUT / "split.lock").write_text(hashlib.sha256((OUT / "split.json").read_bytes()).hexdigest() + "\n")


if __name__ == "__main__":
    main()
