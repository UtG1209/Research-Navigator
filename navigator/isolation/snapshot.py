"""Per-(system, topic, seed) ARC working dir. Fresh copy each call, never links to another run (rule 5)."""
import json
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import yaml

DEV_SEED = Path(__file__).resolve().parent.parent / "lessons" / "dev_seed"

# ARC's other fetchers on the stage 1-8 path (docs/arc-hooks.md section 6). Seminal-paper injection and the
# invented-candidates fallback have no config switch; they are handled by the runner (Task 6).
ARC_ISOLATION = {"web_search": {"enabled": False, "enable_scholar": False, "enable_crawling": False,
                                "enable_pdf_extraction": False}}


def snapshot_for(system: Literal["A", "B", "C"], topic: str, seed: int, run_dir: Path) -> Path:
    slug = re.sub(r"[^a-z0-9]+", "-", topic.lower()).strip("-")[:60] or "topic"
    snap = Path(run_dir) / f"{system}__{slug}__seed{seed}"
    shutil.rmtree(snap, ignore_errors=True)
    evo = snap / "evolution"
    evo.mkdir(parents=True)
    for sub in ("home", ".researchclaw_cache", "experiment_memory"):
        (snap / sub).mkdir()
    if system != "A":
        now = datetime.now(timezone.utc).isoformat()
        for f in DEV_SEED.glob("*.jsonl"):
            lines = []
            for ln in f.read_text().splitlines():
                if ln.strip():
                    rec = json.loads(ln)
                    rec["timestamp"] = now  # ARC drops lessons older than ~90 days
                    lines.append(json.dumps(rec))
            (evo / f.name).write_text("\n".join(lines) + ("\n" if lines else ""))
    (snap / "arc_isolation.yaml").write_text(yaml.safe_dump(ARC_ISOLATION))
    return snap
