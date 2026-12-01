"""Read-only project health check: cost, judge-contract drift, git drift, config, dev-baseline progress, locks,
secret hygiene, model-label safety, doc drift, disk. No network beyond a 2 s local Ollama probe, no API calls, never
writes files, never starts Docker or Ollama, never prints secret values.

  uv run python scripts/health_check.py [--json] [--runs-dir runs] [--warn-usd 5] [--fail-usd 25]
Exit 0 when no FAIL, 1 on any FAIL, 2 on a usage error."""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from navigator.config.loader import load_config  # noqa: E402
from navigator.scoring import freeze  # noqa: E402

SCORING = ROOT / "navigator" / "scoring"
CONFIG = ROOT / "navigator" / "config" / "base.yaml"
SECRET_NAMES = ("OPENALEX_API_KEY", "SEMANTIC_SCHOLAR_API_KEY", "ANTHROPIC_API_KEY", "GROQ_API_KEY")
GUARDED = ("threshold.json", "frozen.json", "frozen_round.json")
# (current file, key names under which a record may hold its sha256)
CONTRACT = (("judge_prompt.txt", ("prompt_sha256", "judge_prompt_sha256")),
            ("judge.py", ("judge_py_sha256",)), ("matcher.py", ("matcher_py_sha256",)))


def res(name: str, status: str, detail: list[str], data: dict | None = None) -> dict:
    return {"name": name, "status": status, "detail": detail, "data": data or {}}


def _json(p: Path):
    try:
        return json.loads(Path(p).read_text())
    except (OSError, ValueError):
        return None


def _run(cmd: list[str], cwd: Path | None = None) -> str | None:
    try:
        r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout if r.returncode == 0 else None


# 1 -----------------------------------------------------------------------------------------------------------------
def check_cost(runs_dir: Path, warn_usd: float, fail_usd: float, caps: dict) -> dict:
    files, total, detail, over = {}, 0.0, [], []
    for p in sorted(Path(runs_dir).rglob("spend.json")):
        v = (_json(p) or {}).get("total_usd")
        ok = isinstance(v, (int, float)) and not isinstance(v, bool)
        files[str(p)] = float(v) if ok else None
        detail.append(f"{p}: " + (f"${v:.4f}" if ok else "unreadable (ignored)"))
        total += v if ok else 0.0
        if ok and any(v > c for c in caps.values()):
            over.append(str(p))
    detail.append(f"total ${total:.4f} over {len(files)} file(s); warn>{warn_usd}, fail>{fail_usd}")
    cap = caps.get("total_usd")
    if total > fail_usd:
        st = "FAIL"
    elif total > warn_usd or over or (cap is not None and total > cap):
        st = "WARN"
        detail += [f"exceeds a base.yaml budget cap {caps}: {o}" for o in over]
    else:
        st = "OK"
    return res("COST", st, detail, {"total_usd": round(total, 6), "files": files})


# 2 -----------------------------------------------------------------------------------------------------------------
def _current_hashes(scoring_dir: Path) -> dict:
    return {f: freeze.sha256_file(Path(scoring_dir) / f) for f, _ in CONTRACT if (Path(scoring_dir) / f).exists()}


def _diff(cur: dict, rec: dict) -> list[str]:
    out = []
    for f, keys in CONTRACT:
        k = next((k for k in keys if k in rec), None)
        if f in cur and k and cur[f] != rec[k]:
            out.append(f)
    return out


def check_contract_drift(scoring_dir: Path, loop_dir: Path) -> dict:
    cur, detail = _current_hashes(scoring_dir), []
    base_dir = Path(loop_dir) / "dev_baseline"
    base = _json(base_dir / "protocol.json") or _json(base_dir / "DONE.json") or {}
    base = base.get("protocol", base) if isinstance(base.get("protocol"), dict) else base
    frozen = _json(Path(scoring_dir) / "frozen.json")
    bd = _diff(cur, base) if base else []
    fd = _diff(cur, frozen) if frozen else []
    if fd:
        return res("JUDGE-CONTRACT", "FAIL", [f"frozen.json exists and these differ from it: {fd}"], {"vs_frozen": fd})
    if bd:
        msg = (f"dev baseline was scored with a different judge/matcher version ({bd}); rescore it or label afresh "
               "(must be rescored before the freeze)")
        return res("JUDGE-CONTRACT", "WARN", [msg], {"vs_baseline": bd})
    return res("JUDGE-CONTRACT", "OK", [f"{'frozen.json' if frozen else 'no freeze yet'}; "
                                        f"baseline {'matches' if base else 'absent'}; hashes of {sorted(cur)} checked"])


# 3 -----------------------------------------------------------------------------------------------------------------
def check_git(repo: Path) -> dict:
    head = (_run(["git", "rev-parse", "--short", "HEAD"], repo) or "?").strip()
    branch = (_run(["git", "branch", "--show-current"], repo) or "?").strip()
    st = _run(["git", "status", "--porcelain", "--untracked-files=no"], repo)
    if st is None:
        return res("GIT", "WARN", ["git not available or not a repository"])
    dirty = [ln[3:] for ln in st.splitlines()]
    detail = [f"HEAD {head} on {branch}; {len(dirty)} modified tracked file(s)"] + [f"  {d}" for d in dirty]
    status = "WARN" if dirty else "OK"
    if any(d.endswith("navigator/config/base.yaml") for d in dirty):
        detail.append("base.yaml is modified: local config, decide and commit it before the loop and test run "
                      "(the experiment refuses a dirty tree)")
    if bad := [d for d in dirty if Path(d).name in GUARDED]:
        status = "FAIL"
        detail.append(f"frozen records modified relative to HEAD: {bad}")
    return res("GIT", status, detail, {"head": head, "branch": branch, "dirty": dirty})


# 4 -----------------------------------------------------------------------------------------------------------------
def check_config(path: Path) -> dict:
    try:
        c = load_config(path)
    except Exception as e:  # loader raises pydantic/yaml/OS errors; any of them is a FAIL
        return res("CONFIG", "FAIL", [f"loader raised: {str(e).splitlines()[0] if str(e) else type(e).__name__}"])
    d = {"agent": f"{c.agent.provider}/{c.agent.model}", "judge": f"{c.judge.provider}/{c.judge.model}",
         "T": str(c.T), "scoring_date": str(c.scoring_date), "seeds": c.seeds,
         "budgets": c.budgets.model_dump(), "ollama_base_url": c.ollama.base_url}
    detail = [f"agent {d['agent']}, judge {d['judge']}, T {d['T']}, scoring date {d['scoring_date']}"]
    undoc = c.agent.training_cutoff is None
    if undoc:
        detail.append("agent training cutoff undocumented: the leak quiz guard is the only control")
    return res("CONFIG", "WARN" if undoc else "OK", detail, d)


# 5 -----------------------------------------------------------------------------------------------------------------
def _count(d: Path, pattern: str) -> int:
    return len(list(d.glob(pattern))) if d.is_dir() else 0


def check_progress(base_dir: Path, split_path: Path | None = None, seeds: int = 3) -> dict:
    base_dir = Path(base_dir)
    proto = _json(base_dir / "protocol.json") or _json(base_dir / "DONE.json") or {}
    topics = proto.get("topics") or (_json(split_path) if split_path else None) and _json(split_path).get("dev") or []
    sds = proto.get("seeds") or list(range(seeds))
    systems = proto.get("systems") or ["A", "S"]
    exp, data, detail = len(topics) * len(sds), {}, []
    for s in systems:
        g = sum(_count(base_dir / "gaps" / s / t, "seed*.json") for t in topics)
        sc = sum(_count(base_dir / "scores" / s / t, "seed*.json") for t in topics)
        arc = sum((base_dir / "arc" / s / t / f"seed{k}" / "result.json").exists() for t in topics for k in sds)
        data[s] = {"expected": exp, "gaps": g, "scores": sc, "arc": arc}
        detail.append(f"{s}: {sc} of {exp} scored; gaps {g}, arc results {arc}")
    done = (base_dir / "DONE.json").exists()
    data["done"] = done
    detail.append("DONE.json " + ("present" if done else "absent"))
    return res("PROGRESS", "OK" if done or not exp else "INFO", detail, data)


# 6 -----------------------------------------------------------------------------------------------------------------
def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except PermissionError:
        return True  # exists, owned by someone else
    except (OSError, OverflowError):
        return False
    return True


def docker_names() -> list[str] | None:
    try:
        out = [subprocess.run(["docker", *a, "--format", "{{.Name}}" if a[0] == "network" else "{{.Names}}"],
                              capture_output=True, text=True, timeout=2) for a in (["ps", "-a"], ["network", "ls"])]
    except (OSError, subprocess.SubprocessError):
        return None
    return None if any(o.returncode for o in out) else [n for o in out for n in o.stdout.split()]


def ollama_up(base_url: str) -> bool:
    try:
        urllib.request.urlopen(base_url.rstrip("/") + "/api/tags", timeout=2).close()
        return True
    except Exception:  # any failure means not running
        return False


def check_locks(loop_dir: Path, docker_names: list[str] | None, procs: list[str], ollama: bool | None = None) -> dict:
    status, detail = "OK", []
    lock = Path(loop_dir) / "loop.lock"
    if lock.exists():
        pid = (_json(lock) or {}).get("pid")
        if isinstance(pid, int) and not _pid_alive(pid):
            status = "WARN"
            detail.append(f"stale {lock} (pid {pid} not alive): run `python -m navigator.loop --break-lock`")
        else:
            detail.append(f"{lock} held by pid {pid} (alive)")
    else:
        detail.append("no loop.lock")
    if docker_names is None:
        detail.append("docker not answering: skipped")
    else:
        left = [n for n in docker_names if n.startswith(("nav-", "search-proxy-"))]
        if left:
            status = "WARN"
        detail.append(f"leftover docker nav-*/search-proxy-*: {left or 'none'}")
    detail.append(f"ollama: {'running' if ollama else 'not running'} (INFO)")
    detail.append(f"processes (INFO): {procs or 'none'}")
    return res("LOCKS", status, detail, {"procs": procs, "ollama": bool(ollama)})


# 7 -----------------------------------------------------------------------------------------------------------------
def _env_values(env: Path) -> dict[str, str]:
    out = {}
    for ln in (env.read_text().splitlines() if env.is_file() else []):
        k, _, v = ln.partition("=")
        v = v.strip().strip("'\"")
        if k.strip() in SECRET_NAMES and len(v) >= 8:
            out[k.strip()] = v
    return out


def check_secrets(env: Path, runs_dir: Path, tracked: bool) -> dict:
    vals, hits, detail, status = _env_values(Path(env)), [], [], "OK"
    needles = {k: v.encode() for k, v in vals.items()}
    for p in sorted(Path(runs_dir).rglob("*")) if needles and Path(runs_dir).is_dir() else []:
        try:
            if not p.is_file() or p.suffix in (".sqlite", ".db") or p.stat().st_size > 5_000_000:
                continue
            b = p.read_bytes()
        except OSError:
            continue
        if b"\0" in b[:8192]:
            continue
        hits += [f"{p} [{k}]" for k, n in needles.items() if n in b]
    if hits:
        status = "FAIL"
        detail += [f"secret value found in {h}" for h in hits]
    if Path(env).is_file() and Path(env).stat().st_mode & 0o077:
        status = max(status, "WARN", key=("OK", "WARN", "FAIL").index)
        detail.append(".env is group/world readable: chmod 600 .env")
    if tracked:
        status = max(status, "WARN", key=("OK", "WARN", "FAIL").index)
        detail.append(".env is tracked by git")
    detail.append(f"checked {len(vals)} key(s) from .env: {sorted(vals)}")
    return res("SECRETS", status, detail, {"hits": hits})


# 8 -----------------------------------------------------------------------------------------------------------------
def check_model_labels(scoring_dir: Path, labeling_dir: Path) -> dict:
    """Frozen records hold only sha256 of their evidence files, so find them by hash under labeling/."""
    wanted = {}
    for f in ("frozen.json", "threshold.json"):
        rec = _json(Path(scoring_dir) / f)
        if rec is not None:
            wanted.update({v: k for k, v in (rec.get("files") or {}).items() if isinstance(v, str)})
    if not (Path(scoring_dir) / "frozen.json").exists() and not (Path(scoring_dir) / "threshold.json").exists():
        return res("MODEL-LABELS", "OK", ["nothing frozen yet"])
    bad = []
    for p in Path(labeling_dir).rglob("*") if Path(labeling_dir).is_dir() else []:
        if not p.is_file() or p.stat().st_size > 5_000_000 or freeze.sha256_file(p) not in wanted:
            continue
        who = {str(json.loads(ln).get("labeler", "")) for ln in p.read_text().splitlines()
               if ln.startswith("{")} if p.suffix == ".jsonl" else set()
        if "pilot" in p.parts or p.name.startswith("labels_model-") or any(w.lower().startswith("model-") for w in who):
            bad.append(str(p))
    return res("MODEL-LABELS", "FAIL" if bad else "OK",
               [f"frozen evidence includes model/pilot labels: {b}" for b in bad] or ["no model or pilot labels in evidence"],
               {"bad": bad})


# 9 -----------------------------------------------------------------------------------------------------------------
def _max_num(path: Path, rx: str) -> int | None:
    nums = [int(m) for m in re.findall(rx, path.read_text(), re.M)] if path.is_file() else []
    return max(nums) if nums else None


def check_docs(repo: Path) -> dict:
    repo = Path(repo)
    n = sum(len(re.findall(r"^\s*(?:async )?def test_", p.read_text(), re.M)) for p in (repo / "tests").rglob("*.py")) \
        if (repo / "tests").is_dir() else 0
    log = (repo / "docs" / "results-log.md")
    m = re.search(r"(\d+) passed", log.read_text()) if log.is_file() else None
    d = {"tests_counted": n, "tests_logged": int(m.group(1)) if m else None,
         "last_d": _max_num(repo / "decisions.md", r"^## D(\d+)\b"), "last_el": _max_num(repo / "error.md", r"^## E-L(\d+)\b")}
    return res("DOCS", "INFO", [f"def test_ count {d['tests_counted']} vs results-log {d['tests_logged']} (parametrize "
                                f"makes them differ); highest D{d['last_d']}, highest E-L{d['last_el']}"], d)


# 10 ----------------------------------------------------------------------------------------------------------------
def check_disk(runs_dir: Path, min_free_gb: float = 10.0) -> dict:
    p = Path(runs_dir)
    while not p.exists() and p != p.parent:
        p = p.parent
    free = shutil.disk_usage(p).free / 1e9
    size = sum(f.stat().st_size for f in Path(runs_dir).rglob("*") if f.is_file()) / 1e9 if Path(runs_dir).is_dir() else 0.0
    return res("DISK", "WARN" if free < min_free_gb else "OK",
               [f"{free:.1f} GB free; runs/ is {size:.2f} GB (warn below {min_free_gb} GB free)"],
               {"free_gb": round(free, 2), "runs_gb": round(size, 3)})


# --------------------------------------------------------------------------------------------------------------------
def exit_code(checks: list[dict]) -> int:
    return 1 if any(c["status"] == "FAIL" for c in checks) else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--runs-dir", type=Path, default=ROOT / "runs")
    ap.add_argument("--warn-usd", type=float, default=5.0)
    ap.add_argument("--fail-usd", type=float, default=25.0)
    a = ap.parse_args(argv)  # argparse exits 2 on a usage error
    runs, loop = a.runs_dir, a.runs_dir / "loop"
    cfg = check_config(CONFIG)
    caps = cfg["data"].get("budgets", {})
    procs = [ln for ln in (_run(["pgrep", "-fl", "ollama|run-baseline"]) or "").splitlines()
             if not ln.startswith(str(os.getpid()))]
    tracked = _run(["git", "ls-files", "--error-unmatch", ".env"], ROOT) is not None
    checks = [check_cost(runs, a.warn_usd, a.fail_usd, caps), check_contract_drift(SCORING, loop), check_git(ROOT), cfg,
              check_progress(loop / "dev_baseline", ROOT / "navigator" / "topics" / "split.json", cfg["data"].get("seeds", 3)),
              check_locks(loop, docker_names(), procs, ollama_up(cfg["data"].get("ollama_base_url", "http://127.0.0.1:11434"))),
              check_secrets(ROOT / ".env", runs, tracked), check_model_labels(SCORING, ROOT / "labeling"),
              check_docs(ROOT), check_disk(runs)]
    fails = [c["name"] for c in checks if c["status"] == "FAIL"]
    warns = [c["name"] for c in checks if c["status"] == "WARN"]
    verdict = (f"FAIL: {', '.join(fails)}" if fails else f"PASS with {len(warns)} warning(s): {', '.join(warns)}" if warns else "PASS")
    if a.json:
        print(json.dumps({"verdict": verdict, "exit": exit_code(checks), "checks": checks}, indent=2))
    else:
        for c in checks:
            print(f"[{c['status']:<4}] {c['name']}")
            for ln in c["detail"]:
                print(f"       {ln}")
        print(f"\nVERDICT: {verdict}")
    return exit_code(checks)


if __name__ == "__main__":
    sys.exit(main())
