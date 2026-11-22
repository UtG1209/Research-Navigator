"""Results report (Task 17b, spec sections 6-8 rev 2, decisions D35, D36, D48, D58, D59).

Reads the finished test experiment (runs_dir/test_eval/ with DONE.json), the loop's records (rounds.jsonl,
vetoes.jsonl, states/, frozen_round.json), the frozen judge (frozen.json, threshold.json) and the attempts log
(<repo_root>/runs/experiment_attempts.jsonl), and prints the study's results as plain markdown. It only reads files:
no LLM, no network, no scoring. Together with experiment.py it is the only module that reads the test split.

load() fails closed (ReportBlocked) when the results cannot be trusted at all; softer problems (attempts log not
clean, git state, judge validity, missing guard record) become red flags that the report prints loudly.
"""
import hashlib
import json
import math
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from navigator.labeling import agreement
from navigator.loop.state import load_frozen_state, load_states, protocol_hash
from navigator.scoring import freeze
from navigator.scoring.judge import PROMPT_PATH
from navigator.topics import loader
from navigator.types import Scores

__all__ = ["ReportBlocked", "load", "build_report", "write_report"]
PRE_REGISTERED = {"min_human_kappa": 0.6, "min_positives": 10, "min_judge_spearman": 0.5}  # D39 floors


class ReportBlocked(RuntimeError):
    pass


@dataclass
class Data:
    runs_dir: Path
    protocol: dict
    done: dict
    frozen_round: dict
    judge: dict
    threshold: dict | None
    scores: dict  # system -> topic -> [Scores per seed]
    nulls: dict  # topic -> {"other_topic": Scores, "restate_topic": Scores}
    cost: dict  # system (or "nulls") -> USD from unit provenance
    tokens: dict  # system (or "nulls") -> int | None
    spend_total: float | None
    attempts: list  # every row of the attempts log
    loop_rows: list
    vetoes: list
    states: list
    loop_protocol: dict
    head: str | None
    shas: dict
    guards: dict = field(default_factory=dict)  # "control" / "post_T" / "pre_T" -> (n, of); "runs" -> int
    integrity: list = field(default_factory=list)  # attempts-log problems
    red_flags: list = field(default_factory=list)


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _json(p: Path, what: str) -> dict:
    try:
        return json.loads(Path(p).read_text())
    except FileNotFoundError:
        raise ReportBlocked(f"{p} missing: {what}") from None
    except ValueError as e:
        raise ReportBlocked(f"{p} does not parse ({e}): {what}") from None


def _jsonl(p: Path) -> list[dict]:
    """Rows of a JSONL file; a torn last line from a crash is ignored (never trimmed: the report only reads)."""
    if not Path(p).exists():
        return []
    lines = Path(p).read_text().split("\n")
    rows = [json.loads(x) for x in lines[:-1] if x.strip()]
    if lines[-1].strip():
        try:
            rows.append(json.loads(lines[-1]))
        except ValueError:
            pass
    return rows


# ---------------- blocking checks (ruling 1) ----------------

def _check_experiment(out: Path) -> tuple[dict, dict]:
    if not (out / "DONE.json").exists():
        raise ReportBlocked(f"{out / 'DONE.json'} missing: the test experiment has not finished")
    done = _json(out / "DONE.json", "the completion record")
    proto = _json(out / "protocol.json", "the experiment protocol")
    if protocol_hash(proto) != done.get("protocol_hash"):
        raise ReportBlocked(f"the protocol hash in DONE.json ({done.get('protocol_hash')}) does not match "
                            f"{out / 'protocol.json'} ({protocol_hash(proto)}): the protocol was edited")
    return proto, done


def _check_frozen(runs_dir: Path, proto: dict, done: dict) -> dict:
    try:
        state = load_frozen_state(runs_dir)
    except Exception as e:  # missing file, hash mismatch, wrong round, unparseable: all fail closed
        raise ReportBlocked(f"the frozen round does not verify ({type(e).__name__}: {e})") from None
    if not (state.sha256 == done.get("frozen_state_sha256") == proto.get("frozen_state_sha256")):
        raise ReportBlocked("the frozen state sha256 differs between frozen_round.json, DONE.json and protocol.json")
    return _json(runs_dir / "frozen_round.json", "the frozen round record")


def _check_judge(proto: dict) -> dict:
    try:
        rec = freeze.load_frozen()
        freeze.assert_frozen_matches(PROMPT_PATH, rec["mode"], threshold=rec["threshold"],
                                     model=proto["judge"]["model"], provider=proto["judge"]["provider"])
    except (freeze.JudgeNotFrozen, freeze.FrozenMismatch, KeyError, ValueError) as e:
        raise ReportBlocked(f"frozen.json does not verify ({type(e).__name__}: {e})") from None
    if _sha(freeze.FROZEN_PATH) != proto.get("frozen_json_sha256"):
        raise ReportBlocked("frozen.json differs from the file the test experiment scored with (sha256)")
    return rec


def _check_topics(proto: dict, done: dict) -> None:
    try:
        loader.assert_split_frozen()
        loader.assert_topics_frozen()
    except (loader.SplitChanged, loader.TopicsChanged, OSError) as e:
        raise ReportBlocked(f"split or topics lock fails ({type(e).__name__}: {e})") from None
    if _sha(loader.SPLIT_PATH) != proto.get("split_sha256"):
        raise ReportBlocked("split.json differs from the split the test experiment ran with (sha256)")
    test = list(loader.load_split().test)  # the report may read the test split (with experiment.py only)
    if done.get("topics") != test or proto.get("topics") != test:
        raise ReportBlocked("the experiment's topics are not the test split in its order")


def _units(out: Path, done: dict) -> tuple[dict, dict, dict, dict]:
    scores, cost, tokens, nulls = {}, {}, {}, {}

    def add(key, prov):
        cost[key] = cost.get(key, 0.0) + float(prov.get("cost_usd") or 0.0)
        if prov.get("tokens") is not None:
            tokens[key] = (tokens.get(key) or 0) + int(prov["tokens"])
        else:
            tokens.setdefault(key, None)
    for s in done["systems"]:
        scores[s] = {}
        for t in done["topics"]:
            scores[s][t] = []
            for k in done["seeds"]:
                g = _json(out / "gaps" / s / t / f"seed{k}.json", "a gap unit of the finished experiment")
                rec = _json(out / "scores" / s / t / f"seed{k}.json", "a score unit of the finished experiment")
                scores[s][t].append(Scores.model_validate(rec["scores"]))
                add(s, g.get("provenance", {}))
                add(s, rec.get("provenance", {}))
    for t in done["topics"]:
        rec = _json(out / "nulls" / f"{t}.json", "a null-baseline unit of the finished experiment")
        nulls[t] = {n: Scores.model_validate(rec[n]) for n in ("other_topic", "restate_topic")}
        add("nulls", rec.get("provenance", {}))
    return scores, cost, tokens, nulls


# ---------------- red flags ----------------

def _integrity(rows: list[dict], sha: str, ph: str) -> list[str]:
    """Exactly one completed run for this frozen state; every extra start explained by a budget stop; no unit
    started or finished twice; no row after completion; no attempt for any other frozen state (assistant call)."""
    if not rows:
        return ["the attempts log is missing or empty: a single clean run cannot be shown"]
    mine = [r for r in rows if r.get("frozen_state_sha256") == sha]
    out = []
    if n := len(rows) - len(mine):
        out.append(f"{n} log rows belong to another frozen state: another test experiment was attempted")
    ev = [r.get("event") for r in mine]
    if ev.count("done") != 1:
        out.append(f"{ev.count('done')} completed runs recorded for this frozen state (expected exactly 1)")
    elif ev.index("done") != len(ev) - 1:
        out.append("log rows after the completed run")
    if ev.count("start") > ev.count("budget_stop") + 1:
        out.append(f"{ev.count('start')} starts but {ev.count('budget_stop')} budget stops: a start not explained "
                   "by a budget-stop resume (crash restart or rerun)")
    for e, what in (("unit_start", "started"), ("unit_finish", "finished")):
        keys = [r.get("key") for r in mine if r.get("event") == e]
        for k in sorted({k for k in keys if keys.count(k) > 1}):
            out.append(f"unit {k} {what} {keys.count(k)} times (rerun)")
    if bad := sorted({r.get("protocol_hash") for r in mine} - {ph}):
        out.append(f"rows under another protocol hash: {bad}")
    return out


def _git(repo_root: Path, *a) -> tuple[int, str]:
    try:
        r = subprocess.run(["git", "-C", str(repo_root), *a], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError) as e:
        return 1, str(e)
    return r.returncode, r.stdout.strip()


def _git_flags(repo_root: Path, files: list[Path], recorded_head: str | None) -> tuple[str | None, list[str]]:
    rc, head = _git(repo_root, "rev-parse", "HEAD")
    if rc:
        return None, [f"git unavailable at {repo_root}: HEAD and the cleanliness of the frozen files are unverified"]
    flags = []
    if head != recorded_head:
        flags.append(f"git HEAD {head[:12]} differs from the HEAD the experiment ran at ({str(recorded_head)[:12]})")
    for p in files:
        if _git(repo_root, "ls-files", "--error-unmatch", "--", str(p))[0]:
            flags.append(f"{p.name} is not committed (untracked, ignored or outside the repo): {p}")
        elif _git(repo_root, "diff", "--quiet", "HEAD", "--", str(p))[0]:
            flags.append(f"{p.name} is modified against HEAD: {p}")
    return head, flags


def _bad(x, floor) -> bool:
    return not isinstance(x, (int, float)) or math.isnan(x) or x < floor


def _judge_flags(judge: dict, threshold: dict | None) -> list[str]:
    v = (judge.get("validation") or {}).get(judge.get("mode"))
    flags = []
    if not v:
        flags.append("judge validity: frozen.json holds no validation report for the frozen mode")
    else:
        rules = {**PRE_REGISTERED, **{k: max(PRE_REGISTERED[k], x) for k, x in (judge.get("rules") or {}).items()
                                      if k in PRE_REGISTERED}}
        for f, rule in (("human_human_kappa_quadratic", "min_human_kappa"), ("n_positives", "min_positives"),
                        ("judge_human_spearman", "min_judge_spearman")):
            if _bad(v.get(f), rules[rule]):
                flags.append(f"judge validity: {f} = {v.get(f)} does not meet the pre-registered rule >= {rules[rule]}")
    if threshold is None:
        flags.append("threshold.json missing")
    elif threshold.get("threshold") != judge.get("threshold") or threshold.get("judge_mode") != judge.get("mode"):
        flags.append("threshold.json disagrees with frozen.json on the threshold or the judge mode")
    return flags


_GUARD_LINES = {"control": r"^control: (\d+)/(\d+)", "post_T": r"^post-T: (\d+)/(\d+)",
                "pre_T": r"^pre-T control: (\d+)/(\d+)"}


def _guards(rows: list[dict]) -> dict:
    if not rows:
        return {}
    out = {"runs": len(rows)}
    for d in (d for g in rows[-1]["guards"] for d in g["details"]):
        for name, pat in _GUARD_LINES.items():
            if m := re.match(pat, d):
                out[name] = (int(m[1]), int(m[2]))
    return out


def load(runs_dir: Path, *, repo_root: Path) -> Data:
    runs_dir, repo_root = Path(runs_dir), Path(repo_root)
    out = runs_dir / "test_eval"
    proto, done = _check_experiment(out)
    fr = _check_frozen(runs_dir, proto, done)
    judge = _check_judge(proto)
    _check_topics(proto, done)
    scores, cost, tokens, nulls = _units(out, done)
    tp = Path(agreement.THRESHOLD_PATH)
    threshold = json.loads(tp.read_text()) if tp.exists() else None
    attempts = _jsonl(repo_root / "runs" / "experiment_attempts.jsonl")
    spend = json.loads((out / "spend.json").read_text())["total_usd"] if (out / "spend.json").exists() else None
    files = [Path(freeze.FROZEN_PATH), tp, runs_dir / "frozen_round.json"]
    head, git_flags = _git_flags(repo_root, files, proto.get("git_head"))
    shas = {p.name: _sha(p) if p.exists() else None
            for p in (*files, Path(loader.LOCK_PATH), Path(loader.TOPICS_LOCK_PATH))}
    sha = done["frozen_state_sha256"]
    d = Data(runs_dir, proto, done, fr, judge, threshold, scores, nulls, cost, tokens, spend, attempts,
             _jsonl(runs_dir / "rounds.jsonl"), _jsonl(runs_dir / "vetoes.jsonl"), load_states(runs_dir),
             json.loads((runs_dir / "protocol.json").read_text()) if (runs_dir / "protocol.json").exists() else {},
             head, shas)
    d.integrity = _integrity(attempts, sha, done["protocol_hash"])
    d.guards = _guards([r for r in attempts if r.get("event") == "guards" and r.get("frozen_state_sha256") == sha])
    d.red_flags = [*git_flags, *_judge_flags(judge, threshold)]
    if not d.guards:
        d.red_flags.append("guard results not recorded in the attempts log: the leak-check details are unverified")
    if d.integrity:
        d.red_flags.append("experiment integrity: NOT CLEAN (see the attempts log section)")
    return d


def build_report(runs_dir: Path, *, repo_root: Path) -> str:
    raise NotImplementedError("Task 17b commit 2")
