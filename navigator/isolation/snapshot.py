"""Per-(system, topic, seed) ARC working dir. Fresh copy each call, never links to another run (rule 5)."""
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import yaml

from navigator.systems.factory import reject_dropped

DEV_SEED = Path(__file__).resolve().parent.parent / "lessons" / "dev_seed"

# ARC's other fetchers on the stage 1-8 path (docs/arc-hooks.md section 6). Seminal-paper injection and the
# invented-candidates fallback have no config switch; they are handled by the runner (Task 6).
CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"


class SnapshotExists(FileExistsError):
    pass


class LessonsStoreCorrupt(RuntimeError):
    """The dev_seed store does not match its MANIFEST.json (sha256), has no manifest, or a build never finished."""


MANIFEST, PENDING_MANIFEST = "MANIFEST.json", "MANIFEST.pending.json"


ARC_ISOLATION = {"web_search": {"enabled": False, "enable_scholar": False, "enable_crawling": False,
                                "enable_pdf_extraction": False}}
# ARC's LLM traffic goes to the proxy, which forwards /llm/v1/* to the host shim; ARC holds no real key (D27).
# api_key must be non-empty: ARC's executor treats an empty key as "no LLM" and writes canned placeholder output
# (E-L3). The shim never reads Authorization and the proxy drops it, so this value is a public placeholder.
ARC_LLM = {"base_url": "http://search-proxy:8080/llm/v1", "api_key": "placeholder-no-secret", "fallback_models": []}


def store_files(dev_seed: Path | None = None) -> list[Path]:
    """The store files MANIFEST.json names, after checking the store's sha256 against it (Task 21 B1, B2). No
    manifest and no *.jsonl: an empty store ([]). A *.jsonl without a manifest, a leftover MANIFEST.pending.json
    (unfinished build: python -m navigator.devbaseline finalize-manifest), a missing store file or a sha256
    mismatch raise LessonsStoreCorrupt. Stray *.jsonl files the manifest does not name are never returned."""
    d = Path(dev_seed) if dev_seed is not None else DEV_SEED
    if (d / PENDING_MANIFEST).exists():
        raise LessonsStoreCorrupt(f"{d / PENDING_MANIFEST} exists: the store build did not finish; run "
                                  "`python -m navigator.devbaseline finalize-manifest` (docs/runbook.md step 4)")
    man = d / MANIFEST
    if not man.exists():
        if list(d.glob("*.jsonl")):
            raise LessonsStoreCorrupt(f"{d} holds lessons but no {MANIFEST}: the store cannot be verified")
        return []
    try:
        m = json.loads(man.read_text())
        name, sha = m["lessons_file"], m["store_sha256"]
    except (ValueError, KeyError, TypeError) as e:
        raise LessonsStoreCorrupt(f"{man} is unreadable: {e}") from None
    f = d / str(name)
    if Path(str(name)).name != name or not f.is_file() or hashlib.sha256(f.read_bytes()).hexdigest() != sha:
        raise LessonsStoreCorrupt(f"{f} does not match the store_sha256 in {man}: the frozen store was changed")
    return [f]


def has_frozen_store(dev_seed: Path | None = None) -> bool:
    """A non-empty frozen lessons store whose MANIFEST.json verifies (store_files; LessonsStoreCorrupt otherwise).
    Used by devbaseline, the noise driver, the loop and the experiment before any spend."""
    return bool(store_files(dev_seed))


def snapshot_path(system: str, topic: str, seed: int, run_dir: Path) -> Path:
    slug = re.sub(r"[^a-z0-9]+", "-", topic.lower()).strip("-")[:40] or "topic"
    h = hashlib.sha256(topic.encode()).hexdigest()[:8]  # distinct topics never share a dir
    return Path(run_dir) / f"{system}__{slug}-{h}__seed{seed}"


def snapshot_for(system: Literal["A", "C"], topic: str, seed: int, run_dir: Path) -> Path:
    reject_dropped(system)
    snap = snapshot_path(system, topic, seed, run_dir)
    if snap.exists() or snap.is_symlink():
        raise SnapshotExists(str(snap))  # never delete a finished run; the caller decides
    files = store_files() if system != "A" else []  # LessonsStoreCorrupt before anything is created
    evo = snap / "evolution"
    evo.mkdir(parents=True)
    for sub in ("home", ".researchclaw_cache", "experiment_memory"):
        (snap / sub).mkdir()
    if system != "A":
        now = datetime.now(timezone.utc).isoformat()
        for f in files:  # only the manifest's files, sha256 verified (never a stray *.jsonl)
            lines = []
            for ln in f.read_text().splitlines():
                if ln.strip():
                    rec = json.loads(ln)
                    rec["timestamp"] = now  # ARC drops lessons older than ~90 days
                    lines.append(json.dumps(rec))
            (evo / f.name).write_text("\n".join(lines) + ("\n" if lines else ""))
    return snap


def arc_llm_overrides(cfg) -> dict:
    """llm keys taken from the run's base.yaml config (decisions.md D89): ARC asks the shim for the configured agent
    model (the shim allows only that one), and on ollama ARC's own LLM timeout outlasts ours, so ARC does not abandon
    and re-send a request Ollama is still working on. timeout_sec derives only from ollama.timeout_s, an
    operational key, so it never changes the scientific config hash."""
    out = {"primary_model": cfg.agent.model}
    if cfg.agent.provider == "ollama":
        out["timeout_sec"] = max(int(cfg.ollama.timeout_s) + 300, 1800)
    return out


def build_arc_config(system: str, snapshot_dir: Path, config_path: Path | None = None, cfg=None) -> dict:
    """Condition config (config_path if given, else C yaml if present, else A) plus the isolation overrides;
    written to <snap>/arc_config.yaml. config_path is read as YAML data only (the loop passes a copy's C.yaml).
    cfg (the run's Config) sets the agent model and, on ollama, ARC's LLM timeout (arc_llm_overrides); without it
    the condition YAML's primary_model stays, and the runner's launch check refuses a mismatch."""
    f = CONFIG_DIR / f"{system}.yaml"
    f = Path(config_path) if config_path is not None else f if f.exists() else CONFIG_DIR / "A.yaml"
    arc = yaml.safe_load(f.read_text())
    arc = {**arc, **ARC_ISOLATION, "llm": {**arc["llm"], **ARC_LLM, **(arc_llm_overrides(cfg) if cfg else {})}}
    (Path(snapshot_dir) / "arc_config.yaml").write_text(yaml.safe_dump(arc, sort_keys=False))
    return arc
