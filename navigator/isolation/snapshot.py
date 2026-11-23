"""Per-(system, topic, seed) ARC working dir. Fresh copy each call, never links to another run (rule 5)."""
import hashlib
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
CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"


class SnapshotExists(FileExistsError):
    pass


ARC_ISOLATION = {"web_search": {"enabled": False, "enable_scholar": False, "enable_crawling": False,
                                "enable_pdf_extraction": False}}
# ARC's LLM traffic goes to the proxy, which forwards /llm/v1/* to the host shim; ARC holds no key (D27).
ARC_LLM = {"base_url": "http://search-proxy:8080/llm/v1", "api_key": "", "fallback_models": []}


def has_frozen_store(dev_seed: Path | None = None) -> bool:
    """A frozen lessons store: at least one *.jsonl AND its MANIFEST.json (devbaseline, noise driver)."""
    d = Path(dev_seed) if dev_seed is not None else DEV_SEED
    return bool(list(d.glob("*.jsonl"))) and (d / "MANIFEST.json").exists()


def snapshot_path(system: str, topic: str, seed: int, run_dir: Path) -> Path:
    slug = re.sub(r"[^a-z0-9]+", "-", topic.lower()).strip("-")[:40] or "topic"
    h = hashlib.sha256(topic.encode()).hexdigest()[:8]  # distinct topics never share a dir
    return Path(run_dir) / f"{system}__{slug}-{h}__seed{seed}"


def snapshot_for(system: Literal["A", "B", "C"], topic: str, seed: int, run_dir: Path) -> Path:
    snap = snapshot_path(system, topic, seed, run_dir)
    if snap.exists() or snap.is_symlink():
        raise SnapshotExists(str(snap))  # never delete a finished run; the caller decides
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
    return snap


def build_arc_config(system: str, snapshot_dir: Path, config_path: Path | None = None) -> dict:
    """Condition config (config_path if given, else B/C yaml if present, else A) plus the isolation overrides;
    written to <snap>/arc_config.yaml. config_path is read as YAML data only (the loop passes a copy's C.yaml)."""
    f = CONFIG_DIR / f"{system}.yaml"
    f = Path(config_path) if config_path is not None else f if f.exists() else CONFIG_DIR / "A.yaml"
    cfg = yaml.safe_load(f.read_text())
    cfg = {**cfg, **ARC_ISOLATION, "llm": {**cfg["llm"], **ARC_LLM}}
    (Path(snapshot_dir) / "arc_config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    return cfg
