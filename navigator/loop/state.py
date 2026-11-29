"""Loop state snapshots, the frozen round and the resume journal (Task 16b, spec section 7 rev 2, hard rule 8).

Layout of the loop dir (runs_dir, or runs_dir/dry for a dry run; a dry run never writes states/ or frozen_round.json):
  rounds.jsonl             SCORING-SIDE journal, one JSON row per recorded step (never shown to the improver)
  evals/<state-hash>/      dev evaluation of one state: eval.json plus the ARC run dirs under it
  states/round-<n>/        overrides/*.md, C.yaml and state.json (sha256, dev metrics, topics): an accepted state
  frozen_round.json        written once: the round chosen by dev mean_match alone, before any test run
A state is the content of the override files (README.md excluded) and C.yaml; its sha256 names it.
"""
import re
import contextlib
import hashlib
import json
import logging
import math
import os
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from navigator.loop.allowlist import C_CONFIG, DEFAULT_ALLOWLIST, safe_path
from navigator.loop.noise import GUARD_METRICS
from navigator.topics.loader import load_split

log = logging.getLogger(__name__)
RULE = "argmax dev mean_match, ties to earliest round"
OVERRIDES_REL = "navigator/loop/overrides"


class StateMismatch(RuntimeError):
    pass


class FrozenStateMismatch(RuntimeError):
    pass


class LoopAlreadyFrozen(RuntimeError):
    pass


def loop_dir(runs_dir: Path, dry_run: bool) -> Path:
    return Path(runs_dir) / "dry" if dry_run else Path(runs_dir)


def _override_files(overrides_dir: Path) -> list[Path]:
    # every *.md but the README, like arc_runner.prepare_arc_config; an unknown key is part of the state (and refused
    # by the runner), so it can never hide from the hash
    return sorted(p for p in Path(overrides_dir).glob("*.md") if p.name != "README.md")


def state_hash(overrides_dir: Path, config_path: Path) -> str:
    h = hashlib.sha256()
    for p in _override_files(overrides_dir):
        h.update(b"override\0" + p.name.encode() + b"\0" + p.read_bytes() + b"\0")
    h.update(b"config\0" + Path(config_path).read_bytes())
    return h.hexdigest()


def start_state(runs_dir: Path, repo_root: Path) -> tuple[Path, Path]:
    """(overrides dir, C.yaml) of the accepted state at loop start: the round-0 snapshot (its recorded sha256
    verified) if the loop already wrote it, else the real tree."""
    s0 = _state_dir(runs_dir, 0)
    if (s0 / "state.json").exists():
        ov, cp = s0 / "overrides", s0 / "C.yaml"
        if state_hash(ov, cp) != json.loads((s0 / "state.json").read_text())["sha256"]:
            raise StateMismatch(f"{s0} does not match its recorded sha256")
        return ov, cp
    return Path(repo_root) / OVERRIDES_REL, Path(repo_root) / C_CONFIG


def _state_dir(runs_dir: Path, n: int) -> Path:
    return Path(runs_dir) / "states" / f"round-{n}"


def write_state(runs_dir: Path, round_index: int, overrides_dir: Path, config_path: Path, dev_metrics: dict,
                topics: list[str]) -> dict:
    """Snapshot one accepted state. Idempotent for the same content (resume); other content raises StateMismatch."""
    d, sha = _state_dir(runs_dir, round_index), state_hash(overrides_dir, config_path)
    if (d / "state.json").exists():
        rec = json.loads((d / "state.json").read_text())
        if rec["sha256"] != sha:
            raise StateMismatch(f"{d} already holds a different state")
        return rec
    tmp = d.with_name(d.name + ".tmp")
    for x in (tmp, d):  # leftovers of a crash before the rename
        if x.exists():
            shutil.rmtree(x)
    (tmp / "overrides").mkdir(parents=True)
    for p in _override_files(overrides_dir):
        shutil.copyfile(p, tmp / "overrides" / p.name)
    shutil.copyfile(config_path, tmp / "C.yaml")
    rec = {"round": round_index, "sha256": sha, "dev_metrics": dev_metrics, "topics": list(topics),
           "created": datetime.now(timezone.utc).isoformat()}
    (tmp / "state.json").write_text(json.dumps(rec, indent=2))
    if state_hash(tmp / "overrides", tmp / "C.yaml") != sha:
        raise StateMismatch(f"snapshot of round {round_index} changed while it was copied")
    os.replace(tmp, d)
    return rec


def load_states(runs_dir: Path) -> list[dict]:
    files = Path(runs_dir).glob("states/round-*/state.json")
    return sorted((json.loads(f.read_text()) for f in files), key=lambda r: r["round"])


def apply_state(state_dir: Path, repo_root: Path) -> None:
    """Make the real tree's allowlisted files equal the snapshot: every path re-checked with the allowlist."""
    state_dir, repo_root = Path(state_dir), Path(repo_root)
    want = {f"{OVERRIDES_REL}/{p.name}": p for p in _override_files(state_dir / "overrides")}
    want[C_CONFIG] = state_dir / "C.yaml"
    have = {f"{OVERRIDES_REL}/{p.name}" for p in _override_files(repo_root / OVERRIDES_REL)}
    for rel in sorted(have - set(want)):
        safe_path(rel, DEFAULT_ALLOWLIST, repo_root).unlink()
    for rel, src in want.items():
        shutil.copyfile(src, safe_path(rel, DEFAULT_ALLOWLIST, repo_root))
    rec = json.loads((state_dir / "state.json").read_text())
    if state_hash(repo_root / OVERRIDES_REL, repo_root / C_CONFIG) != rec["sha256"]:
        raise StateMismatch(f"real tree does not equal {state_dir} after applying it")


def _dev_mean(s: dict) -> float | None:
    v = s["dev_metrics"].get("mean_match")
    return v if isinstance(v, (int, float)) and math.isfinite(v) else None


def select_frozen_round(states: list[dict]) -> int:
    """Round with the highest dev mean_match; ties go to the earliest round. Dev data only: every state's topics
    must be dev topics and its metrics only the gate's dev metrics, else ValueError."""
    dev = set(load_split().dev)
    for s in states:
        if not set(s["topics"]) <= dev:
            raise ValueError(f"round {s['round']} carries non-dev topics; the frozen round uses dev data only")
        if not set(s["dev_metrics"]) <= set(GUARD_METRICS):
            raise ValueError(f"round {s['round']} carries an unknown metric: {sorted(set(s['dev_metrics']) - set(GUARD_METRICS))}")
    scored = [s for s in states if _dev_mean(s) is not None]
    if not scored:
        raise ValueError("no state has a dev mean_match: nothing to freeze")
    best = max(_dev_mean(s) for s in scored)
    return min(s["round"] for s in scored if _dev_mean(s) == best)


def write_frozen_round(runs_dir: Path, states: list[dict], counts: dict) -> dict:
    """Writes runs_dir/frozen_round.json once (FileExistsError if present)."""
    path = Path(runs_dir) / "frozen_round.json"
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    n = select_frozen_round(states)
    s = next(x for x in states if x["round"] == n)
    rec = {"round": n, "sha256": s["sha256"], "dev_mean_match": _dev_mean(s), "rule": RULE,
           "created": datetime.now(timezone.utc).isoformat(), "counts": counts}
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(rec, indent=2))
    os.link(tmp, path)  # fails if path appeared meanwhile: never overwrite
    tmp.unlink()
    return rec


@dataclass
class FrozenState:
    round: int
    sha256: str
    overrides_dir: Path
    config_path: Path
    dev_metrics: dict


def load_frozen_state(runs_dir: Path) -> FrozenState:
    """For Task 17: the frozen round's snapshot, verified against the stored sha256 (FrozenStateMismatch)."""
    rec = json.loads((Path(runs_dir) / "frozen_round.json").read_text())
    if select_frozen_round(load_states(runs_dir)) != rec["round"]:  # a hand edit to another valid state (M-8)
        raise FrozenStateMismatch("frozen_round.json does not name the round the selection rule picks")
    d = _state_dir(runs_dir, rec["round"])
    st = json.loads((d / "state.json").read_text())
    sha = state_hash(d / "overrides", d / "C.yaml")
    if not (sha == st["sha256"] == rec["sha256"]):
        raise FrozenStateMismatch(f"{d} does not match the sha256 recorded in frozen_round.json")
    return FrozenState(rec["round"], sha, d / "overrides", d / "C.yaml", st["dev_metrics"])


# ---------------- resume journal ----------------

def append_round(runs_dir: Path, row: dict) -> None:
    path = Path(runs_dir) / "rounds.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(row) + "\n")
        f.flush()
        os.fsync(f.fileno())


def read_rounds(runs_dir: Path) -> list[dict]:
    """Rows of rounds.jsonl; a trailing fragment from a crash mid-write is ignored (and trimmed)."""
    path = Path(runs_dir) / "rounds.jsonl"
    if not path.exists():
        return []
    data = path.read_bytes()
    if data and not data.endswith(b"\n"):
        data = data[:data.rfind(b"\n") + 1]
        path.write_bytes(data)
    return [json.loads(ln) for ln in data.decode().splitlines() if ln.strip()]


def load_eval(runs_dir: Path, sha: str) -> dict | None:
    p = Path(runs_dir) / "evals" / sha / "eval.json"
    return json.loads(p.read_text()) if p.exists() else None


def save_eval(runs_dir: Path, sha: str, data: dict) -> None:
    p = Path(runs_dir) / "evals" / sha / "eval.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name("eval.json.tmp")
    tmp.write_text(json.dumps(data))
    os.replace(tmp, p)


def load_unit(f: Path) -> dict | None:
    """A finished unit file, or None. Files are written atomically, so a parse error means an outside edit: warn
    and recompute (assistant call, like the loop's torn records). Shared by the experiment and the dev baseline."""
    f = Path(f)
    if not f.exists():
        return None
    try:
        return json.loads(f.read_text())
    except ValueError:
        logging.getLogger(__name__).warning("unreadable unit file %s: recomputing it", f)
        return None


def write_once(path: Path, rec: dict) -> None:
    """Exclusive create through a link: never overwrites (FileExistsError). The temp file is fsynced before the
    link and the directory after it."""
    path = Path(path)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("w") as f:
        f.write(json.dumps(rec, indent=2))
        f.flush()
        os.fsync(f.fileno())
    try:
        os.link(tmp, path)
    finally:
        tmp.unlink()
    fd = os.open(path.parent, os.O_RDONLY)  # the new directory entry survives a crash
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_write_text(path: Path, text: str) -> None:
    """Temp file in the same dir, fsync, os.replace: a crash leaves the old file or the new one, never a torn one."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("w") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    try:
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    _fsync_dir(path.parent)


def _fsync_dir(d: Path) -> None:
    """fsync a directory so a rename or link in it survives a crash (best effort: not every OS allows it)."""
    try:
        fd = os.open(d, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


# ---------------- protocol record, spend file and caps (shared by the loop and the test experiment) ----------------

class SpendCapMissing(ValueError):
    pass


class ProtocolChanged(RuntimeError):
    pass


class ProtocolFileCorrupt(RuntimeError):
    pass


def check_caps(budgets) -> None:
    if not all(isinstance(x, (int, float)) and math.isfinite(x) and x > 0
               for x in (budgets.per_run_usd, budgets.per_round_usd, budgets.total_usd)):
        raise SpendCapMissing("every spend cap (per run, per round, total) must be a finite positive USD amount")


def protocol_hash(proto: dict) -> str:
    return hashlib.sha256(json.dumps(proto, sort_keys=True).encode()).hexdigest()[:16]


def check_protocol(path: Path, proto: dict, *, write: bool = True) -> str:
    """Compare proto with the record at path (ProtocolChanged naming the differing keys, ProtocolFileCorrupt if it
    does not parse); write it atomically when absent and write is set. Returns the protocol hash prefix."""
    proto = json.loads(json.dumps(proto))
    p = Path(path)
    if p.exists():
        try:
            old = json.loads(p.read_text())
        except ValueError as e:
            raise ProtocolFileCorrupt(f"{p} does not parse ({e}); it was written atomically, so it was edited or the "
                                      "disk is damaged: restore it or start a new runs dir") from None
        if diff := sorted(k for k in old.keys() | proto.keys() if old.get(k) != proto.get(k)):
            raise ProtocolChanged(f"{p} differs on {diff}: start a new runs dir for a new protocol")
    elif write:
        atomic_write_text(p, json.dumps(proto, indent=2, sort_keys=True))
    return protocol_hash(proto)


def budget_scope(e: Exception) -> str:
    """'total', 'per_round' or 'per_run' from SpendTracker.check's message ('unknown' otherwise)."""
    head = str(e).split(" cap hit", 1)[0]
    return head if head in ("total", "per_round", "per_run") else "unknown"


def restore_spend(tracker, out: Path) -> None:
    p = Path(out) / "spend.json"
    if p.exists():
        tracker.total = max(tracker.total, float(json.loads(p.read_text())["total_usd"]))


def save_spend(tracker, out: Path) -> None:
    atomic_write_text(Path(out) / "spend.json", json.dumps({"total_usd": tracker.total,
                                                            "updated": datetime.now(timezone.utc).isoformat()}))


# ---------------- loop lock ----------------

class LoopLocked(RuntimeError):
    pass


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:  # exists, owned by someone else
        return True
    return True


@contextlib.contextmanager
def loop_lock(dir_: Path, break_lock: bool = False):
    """runs_dir/loop.lock (O_CREAT|O_EXCL, pid and start time) held for the whole run_loop or finish_loop, so two
    loops, or --finish during a loop, never run at once. A lock of a live pid is refused; a lock whose pid is dead
    (or that cannot be read) is stale and removed only with break_lock. Released in a finally, only if ours."""
    path = Path(dir_) / "loop.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    token = {"pid": os.getpid(), "started": datetime.now(timezone.utc).isoformat()}
    # written in full to a temp file, then linked into place (exclusive): a reader never sees an empty lock
    tmp = path.with_name(f".loop.lock.{os.getpid()}.{os.urandom(4).hex()}.tmp")
    with tmp.open("w") as f:
        f.write(json.dumps(token))
        f.flush()
        os.fsync(f.fileno())
    try:
        for attempt in (0, 1):
            try:
                try:
                    os.link(tmp, path)
                except FileExistsError:
                    raise
                except OSError as e:  # no hard links on this file system (M13): exclusive create, then write
                    log.warning("os.link unsupported for %s (%s): falling back to O_EXCL create then write; a "
                                "reader may briefly see an empty lock, which counts as stale", path, e)
                    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
                    with os.fdopen(fd, "w") as f:
                        f.write(json.dumps(token))
                        f.flush()
                        os.fsync(f.fileno())
                break
            except FileExistsError:
                try:
                    pid = int(json.loads(path.read_text())["pid"])
                except (OSError, ValueError, KeyError, TypeError):
                    pid = None
                if pid is not None and _alive(pid):
                    raise LoopLocked(f"{path} is held by running pid {pid}: another loop or --finish is active")
                if not break_lock or attempt:
                    raise LoopLocked(f"stale {path} from dead pid {pid}: check no loop is running, then pass "
                                     "--break-lock")
                log.warning("--break-lock: removing stale %s of dead pid %s", path, pid)
                path.unlink(missing_ok=True)
    finally:
        tmp.unlink(missing_ok=True)
    _fsync_dir(path.parent)
    try:
        yield path
    finally:
        try:
            if json.loads(path.read_text()) == token:
                path.unlink()
        except (OSError, ValueError):
            pass


MAX_DIRECTION = 80
_CTRL = re.compile(r"[\x00-\x1f\x7f]")


def clean_direction(text: str) -> str:
    """Strip angle brackets (to spaces) and control chars, collapse whitespace, cap at 80 chars."""
    t = _CTRL.sub(" ", text.replace("<", " ").replace(">", " "))
    return " ".join(t.split())[:MAX_DIRECTION].strip() or "unspecified"
