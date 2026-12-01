"""Results report (Task 17b, spec sections 6-8 rev 2, decisions D35, D36, D48, D58, D59, D60).

Reads the finished test experiment (runs_dir/test_eval/ with DONE.json), the loop's records (rounds.jsonl,
vetoes.jsonl, states/, frozen_round.json), the frozen judge (frozen.json, threshold.json) and the attempts log
(<repo_root>/runs/experiment_attempts.jsonl), and prints the study's results as plain markdown. It only reads files:
no LLM, no network, no scoring. Together with experiment.py it is the only module that reads the test split.

load() fails closed (ReportBlocked) when the results cannot be trusted at all; softer problems (attempts log not
clean, git state, judge validity, missing guard record) become red flags that the report prints loudly. Every number
is computed on ONE analysis set: the test topics where all systems and both null baselines have valid results.
Optional real-label results come from <runs>/reallabel.json (written by a human or a later runner), top-level keys
are system ids (A, C, S): {"A": {"synergy": {"<review>": {"recall", "precision", "work_saved": float|null, "n": int}},
"scifact": {"accuracy", "support_recall": float|null, "n": int}}}. Absent file: "real-label track not run".
Paths are printed repo-relative (or as <outside-repo>/<name>), never absolute.
"""
import hashlib
import json
import math
import os
import re
import statistics
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from navigator.config.loader import JudgeValidationConfig
from navigator.labeling import agreement
from navigator.loop import gate
from navigator.loop.ledger import read_rows
from navigator.loop.state import atomic_write_text, load_frozen_state, load_states, protocol_hash
from navigator.scoring import freeze
from navigator.scoring.judge import PROMPT_PATH
from navigator.scoring.metrics import K, MIN_POOL
from navigator.scoring.stats import Comparison, InsufficientTopics, compare, robust_h1, topic_means
from navigator.topics import loader
from navigator.types import Scores

__all__ = ["ReportBlocked", "load", "build_report", "write_report", "h1_verdict", "mde", "judge_rules"]
RULE_KEYS = ("human_positive_min", "min_human_kappa", "min_positives", "min_judge_spearman")
NULLS = ("other_topic", "restate_topic")


class ReportBlocked(RuntimeError):
    pass


@dataclass
class Data:
    runs_dir: Path
    repo_root: Path
    protocol: dict
    done: dict
    frozen_round: dict
    dev_metrics: dict  # the frozen state's dev metrics, verified by load_frozen_state
    judge: dict
    threshold: dict | None
    scores: dict  # system -> topic -> [Scores per seed]
    nulls: dict  # topic -> {"other_topic": Scores, "restate_topic": Scores}
    cost: dict  # system (or "nulls") -> USD from unit provenance
    tokens: dict  # system (or "nulls") -> int | None
    spend_total: float | None
    attempts: list  # every parseable row of the attempts log
    loop_rows: list
    vetoes: list
    states: list
    loop_protocol: dict
    head: str | None
    shas: dict
    analysis: list = field(default_factory=list)  # topics every number is computed on
    excluded: dict = field(default_factory=dict)  # topic -> reasons, for topics outside the analysis set
    guards: dict = field(default_factory=dict)  # "control" / "post_T" / "pre_T" -> (n, of); "runs", "invocations"
    integrity: list = field(default_factory=list)  # attempts-log problems: NOT CLEAN
    notes: list = field(default_factory=list)  # informational: resumes, crash restarts, HEAD moved by runs/ commits
    red_flags: list = field(default_factory=list)


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _show(p, repo_root: Path) -> str:
    """A path as printed: relative to the repo root, else <outside-repo>/<name> (never an absolute path)."""
    p = Path(p)
    if p.is_absolute():
        try:
            return p.resolve().relative_to(Path(repo_root).resolve()).as_posix() or "."
        except ValueError:
            pass
    return f"<outside-repo>/{p.name}"


def _json(p: Path, what: str) -> dict:
    try:
        return json.loads(Path(p).read_text())
    except FileNotFoundError:
        raise ReportBlocked(f"{p} missing: {what}") from None
    except ValueError as e:
        raise ReportBlocked(f"{p} does not parse ({e}): {what}") from None


def _lines(p: Path) -> tuple[list[dict], list[int]]:
    """(parsed rows, 1-based numbers of lines that do not parse, a torn last line included)."""
    if not Path(p).exists():
        return [], []
    rows, bad = [], []
    for i, x in enumerate(Path(p).read_text().splitlines(), 1):
        if x.strip():
            try:
                rows.append(json.loads(x))
            except ValueError:
                bad.append(i)
    return rows, bad


def _jsonl(p: Path) -> list[dict]:
    """Loop records: a torn LAST line from a crash is ignored (never trimmed); any other bad line blocks."""
    if not Path(p).exists():
        return []
    lines = [x for x in Path(p).read_text().splitlines() if x.strip()]
    rows = []
    for i, x in enumerate(lines):
        try:
            rows.append(json.loads(x))
        except ValueError:
            if i == len(lines) - 1:
                break
            raise ReportBlocked(f"{p} line {i + 1} does not parse") from None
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
    for k in ("systems", "topics", "seeds", "frozen_state_sha256"):
        if k not in done:
            raise ReportBlocked(f"DONE.json has no {k!r}")
    done["systems"] = [s for s in done["systems"] if s != "B"]  # an experiment run before B was dropped (D92)
    return proto, done


def _check_frozen(runs_dir: Path, proto: dict, done: dict):
    try:
        state = load_frozen_state(runs_dir)
    except Exception as e:  # missing file, hash mismatch, wrong round, unparseable: all fail closed
        raise ReportBlocked(f"the frozen round does not verify ({type(e).__name__}: {e})") from None
    if not (state.sha256 == done.get("frozen_state_sha256") == proto.get("frozen_state_sha256")):
        raise ReportBlocked("the frozen state sha256 differs between frozen_round.json, DONE.json and protocol.json")
    return _json(runs_dir / "frozen_round.json", "the frozen round record"), state


def _check_judge(proto: dict) -> dict:
    try:
        rec = freeze.load_frozen()
        freeze.assert_frozen_matches(PROMPT_PATH, rec["mode"], threshold=rec["threshold"],
                                     model=proto["judge"]["model"], provider=proto["judge"]["provider"])
    except (freeze.JudgeNotFrozen, freeze.FrozenMismatch, KeyError, TypeError, ValueError) as e:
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


def _units(out: Path, done: dict) -> tuple[dict, dict, dict, dict, list, list]:
    scores, cost, tokens, nulls = {}, {}, {}, {}
    degraded: list[str] = []  # gap units whose retrieval skipped a query (D-T23)
    nondefault: list[str] = []  # gap units run on a reduced source set (D-T26)

    def add(key, prov):
        cost[key] = cost.get(key, 0.0) + float(prov.get("cost_usd") or 0.0)
        if prov.get("tokens") is not None:
            tokens[key] = (tokens.get(key) or 0) + int(prov["tokens"])
        else:
            tokens.setdefault(key, None)

    def read(f: Path, what: str, fn):
        rec = _json(f, what)
        try:
            return fn(rec)
        except (KeyError, TypeError, ValueError, AttributeError) as e:  # pydantic errors are ValueErrors
            raise ReportBlocked(f"{f} is malformed ({type(e).__name__}: {str(e)[:200]})") from None
    for s in done["systems"]:
        scores[s] = {}
        for t in done["topics"]:
            scores[s][t] = []
            for k in done["seeds"]:
                read(out / "gaps" / s / t / f"seed{k}.json", "a gap unit of the finished experiment",
                     lambda r: (add(s, r.get("provenance", {})),
                                r.get("degraded_retrieval") and degraded.append(f"{s}/{t}/seed{k}"),
                                r.get("nondefault_sources") and nondefault.append(f"{s}/{t}/seed{k}")))
                scores[s][t].append(read(out / "scores" / s / t / f"seed{k}.json",
                                         "a score unit of the finished experiment",
                                         lambda r: (add(s, r.get("provenance", {})),
                                                    Scores.model_validate(r["scores"]))[1]))
    for t in done["topics"]:
        nulls[t] = read(out / "nulls" / f"{t}.json", "a null-baseline unit of the finished experiment",
                        lambda r: (add("nulls", r.get("provenance", {})),
                                   {n: Scores.model_validate(r[n]) for n in NULLS})[1])
    return scores, cost, tokens, nulls, degraded, nondefault


def _analysis_set(done: dict, scores: dict, nulls: dict) -> tuple[list[str], dict[str, list[str]]]:
    """One system-symmetric topic set: every system has a scored gap in every seed and both nulls are scored.
    (A failed unit cannot exist in a finished run: units fail closed, D58.)"""
    keep, why = [], {}
    for t in done["topics"]:
        pool = {s: next((sc.excluded_reason for sc in scores[s][t] if sc.excluded), None) for s in scores}
        rs = []
        if pool and all(pool.values()) and len(set(pool.values())) == 1:
            rs.append(f"all systems: {next(iter(pool.values()))}")
        else:
            for s in scores:
                if pool[s]:
                    rs.append(f"{s}: {pool[s]}")
                    continue
                miss = [k for k, sc in zip(done["seeds"], scores[s][t]) if sc.mean_match is None]
                if miss:
                    rs.append(f"{s}: seed{'s' * (len(miss) > 1)} {', '.join(map(str, miss))} "
                              f"{'have' if len(miss) > 1 else 'has'} no scored gap")
            rs += [f"null {n.replace('_', ' ')}: not scored" for n in NULLS if nulls[t][n].mean_match is None]
        if rs:
            why[t] = rs
        else:
            keep.append(t)
    return keep, why


# ---------------- red flags and notes ----------------

def _integrity(rows: list[dict], bad: list[int], sha: str, ph: str) -> tuple[list[str], list[str]]:
    """(problems: NOT CLEAN, notes). The log is split into invocations at each start row. A unit restarted after a
    budget stop is a normal resume, after a crash a note; a finished unit restarted or finished twice, a unit file
    missing, a second completed run, a torn row, another protocol hash or another frozen state is NOT CLEAN."""
    out, notes = [], []
    if bad:
        out.append(f"the attempts log does not parse at line(s) {bad} (torn or edited)")
    if not rows:
        return out + ["the attempts log is missing or empty: a single clean run cannot be shown"], notes
    mine = [r for r in rows if r.get("frozen_state_sha256") == sha]
    if n := len(rows) - len(mine):
        out.append(f"{n} log rows belong to another frozen state: another test experiment was attempted")
    invs = []
    for r in mine:
        if r.get("event") == "start":
            invs.append([r])
        elif invs:
            invs[-1].append(r)
        else:
            out.append(f"a {r.get('event')} row before the first start row")
    ev = [r.get("event") for r in mine]
    if ev.count("done") != 1:
        out.append(f"{ev.count('done')} completed runs recorded for this frozen state (expected exactly 1)")
    elif ev.index("done") != len(ev) - 1:
        out.append("log rows after the completed run")
    starts = [r.get("protocol_hash") for r in mine if r.get("event") == "start"]
    if len(set(starts)) > 1:
        out.append(f"the protocol hash changed between invocations: {starts}")
    if wrong := sorted({str(r.get("protocol_hash")) for r in mine} - {ph}):
        out.append(f"rows under a protocol hash other than DONE.json's: {wrong}")
    for r in mine:
        if r.get("event") == "unit_file_missing":
            out.append(f"unit {r.get('key')} finished earlier but its file was missing (re-roll attempt)")
    finished, open_ = set(), {}
    for i, inv in enumerate(invs):
        stopped = any(r.get("event") == "budget_stop" for r in inv)
        for r in inv:
            k = r.get("key")
            if r.get("event") == "unit_start":
                if k in finished:
                    out.append(f"unit {k} finished earlier and was started again")
                elif k in open_ and open_[k] == i:
                    out.append(f"unit {k} started twice in one invocation")
                open_[k] = i
            elif r.get("event") == "unit_finish":
                if k in finished:
                    out.append(f"unit {k} finished twice")
                finished.add(k)
                open_.pop(k, None)
        if i + 1 < len(invs):
            later = {r.get("key") for x in invs[i + 1:] for r in x if r.get("event") == "unit_start"}
            redo = sorted(k for k in {r.get("key") for r in inv if r.get("event") == "unit_start"} & later
                          if not any(r.get("event") == "unit_finish" and r.get("key") == k for r in inv))
            if stopped:
                notes.append(f"resume after a budget stop (invocation {i + 1}); units restarted: "
                             f"{', '.join(redo) or 'none'}")
            elif "done" not in [r.get("event") for r in inv]:
                notes.append(f"NOTE: crash restart: invocation {i + 1} ended with no budget stop and no completion; "
                             f"units restarted: {', '.join(redo) or 'none'}")
    return out, notes


def git_env() -> dict:
    """The environment for git subprocesses with every GIT_* variable removed: GIT_DIR / GIT_WORK_TREE (and the
    like) would point git at another repository than the cwd's (Task 21 B6)."""
    return {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}


def _git(repo_root: Path, *a) -> tuple[int, str]:
    try:
        r = subprocess.run(["git", "-C", str(repo_root), *a], capture_output=True, text=True, timeout=60,
                           cwd=repo_root, env=git_env())
    except (OSError, subprocess.SubprocessError) as e:
        return 1, str(e)
    return r.returncode, r.stdout.strip()


def _git_flags(repo_root: Path, files: list[Path], recorded: str | None) -> tuple[str | None, list[str], list[str]]:
    """(HEAD, red flags, notes). HEAD may move past the experiment's HEAD only by commits that touch runs/ (the
    recorded results, committed after the run as docs/runbook.md says); any other change is a red flag."""
    rc, head = _git(repo_root, "rev-parse", "HEAD")
    if rc:
        return None, ["git unavailable at the repo root: HEAD and the cleanliness of the frozen files are unverified"], []
    flags, notes = [], []
    if head != recorded:
        anc = recorded and not _git(repo_root, "merge-base", "--is-ancestor", str(recorded), head)[0]
        changed = _git(repo_root, "diff", "--name-only", str(recorded), head)[1].splitlines() if anc else []
        if anc and all(x.startswith("runs/") for x in changed):
            n = _git(repo_root, "rev-list", "--count", f"{recorded}..{head}")[1]
            notes.append(f"git HEAD {head[:12]} is {n} commit(s) after the experiment's HEAD {recorded[:12]}; they "
                         "touch only runs/ (the recorded results)")
        else:
            flags.append(f"git HEAD {head[:12]} differs from the HEAD the experiment ran at ({str(recorded)[:12]})"
                         + (" and later commits change files outside runs/" if anc else ""))
    for p in files:
        if _git(repo_root, "ls-files", "--error-unmatch", "--", str(p))[0]:
            flags.append(f"{p.name} is not committed (untracked, ignored or outside the repo): {_show(p, repo_root)}")
        elif _git(repo_root, "diff", "--quiet", "HEAD", "--", str(p))[0]:
            flags.append(f"{p.name} is modified against HEAD: {_show(p, repo_root)}")
    return head, flags, notes


def judge_rules(judge: dict) -> dict:
    """The pre-registered rules: the values recorded in frozen.json, never weaker than the config's floors."""
    floor = JudgeValidationConfig().model_dump()
    rec = judge.get("rules") or {}
    return {k: max(floor[k], rec.get(k, floor[k])) for k in RULE_KEYS}


def _bad(x, floor) -> bool:
    return not isinstance(x, (int, float)) or math.isnan(x) or x < floor


def _judge_flags(judge: dict, threshold: dict | None) -> list[str]:
    v = (judge.get("validation") or {}).get(judge.get("mode"))
    flags = [] if judge.get("rules") else ["judge validity: frozen.json records no rules; the config floors are used"]
    rules = judge_rules(judge)
    if not v:
        flags.append("judge validity: frozen.json holds no validation report for the frozen mode")
    else:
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


def _guards(rows: list[dict], invocations: int) -> dict:
    """Counts only, parsed from the last guards row; quiz questions and per-item details are never kept."""
    if not rows:
        return {}
    out = {"runs": len(rows), "invocations": invocations}
    for d in (d for g in rows[-1].get("guards", []) for d in g.get("details", [])):
        for name, pat in _GUARD_LINES.items():
            if m := re.match(pat, d):
                out[name] = (int(m[1]), int(m[2]))
    return out


def _display_row(r: dict, repo_root: Path) -> dict:
    """An attempts-log row as printed: absolute paths shown repo-relative; a guards row reduced to pass flags and
    a sha256 of its details (quiz questions never reach the report)."""
    out = {k: _show(v, repo_root) if isinstance(v, str) and v.startswith("/") else v for k, v in r.items()}
    if isinstance(r.get("guards"), list):
        out["guards"] = {"passed": [g.get("passed") for g in r["guards"]],
                         "details_sha256": hashlib.sha256(json.dumps(r["guards"], sort_keys=True).encode()).hexdigest()}
    return out


def load(runs_dir: Path, *, repo_root: Path) -> Data:
    runs_dir, repo_root = Path(runs_dir), Path(repo_root)
    out = runs_dir / "test_eval"
    proto, done = _check_experiment(out)
    fr, state = _check_frozen(runs_dir, proto, done)
    judge = _check_judge(proto)
    _check_topics(proto, done)
    scores, cost, tokens, nulls, degraded, nondefault = _units(out, done)
    tp = Path(agreement.THRESHOLD_PATH)
    threshold = _json(tp, "the frozen threshold") if tp.exists() else None
    attempts, bad = _lines(repo_root / "runs" / "experiment_attempts.jsonl")
    spend = _json(out / "spend.json", "the spend record").get("total_usd") if (out / "spend.json").exists() else None
    files = [Path(freeze.FROZEN_PATH), tp, runs_dir / "frozen_round.json"]
    head, git_flags, git_notes = _git_flags(repo_root, files, proto.get("git_head"))
    lp = runs_dir / "protocol.json"
    d = Data(runs_dir=runs_dir, repo_root=repo_root, protocol=proto, done=done, frozen_round=fr,
             dev_metrics=state.dev_metrics, judge=judge, threshold=threshold, scores=scores, nulls=nulls, cost=cost,
             tokens=tokens, spend_total=spend, attempts=attempts, loop_rows=_jsonl(runs_dir / "rounds.jsonl"),
             vetoes=_jsonl(runs_dir / "vetoes.jsonl"), states=load_states(runs_dir),
             loop_protocol=_json(lp, "the loop protocol") if lp.exists() else {}, head=head,
             shas={p.name: _sha(p) if p.exists() else None
                   for p in (*files, Path(loader.LOCK_PATH), Path(loader.TOPICS_LOCK_PATH))})
    d.analysis, d.excluded = _analysis_set(done, scores, nulls)
    sha = done["frozen_state_sha256"]
    d.integrity, notes = _integrity(attempts, bad, sha, done["protocol_hash"])
    d.notes = [*notes, *git_notes]
    mine = [r for r in attempts if r.get("frozen_state_sha256") == sha]
    d.guards = _guards([r for r in mine if r.get("event") == "guards"], sum(r.get("event") == "start" for r in mine))
    d.red_flags = [*git_flags, *_judge_flags(judge, threshold)]
    if degraded:
        d.red_flags.append(f"degraded retrieval (a search query was skipped after a source failure) in "
                           f"{len(degraded)} gap unit(s): {', '.join(degraded)}")
    if nondefault:
        d.red_flags.append(f"NON-DEFAULT SEARCH SOURCES (a dry-run reduction, not a production run) in "
                           f"{len(nondefault)} gap unit(s): {', '.join(nondefault)}")
    if not d.guards:
        d.red_flags.append("guard results not recorded in the attempts log: the leak-check details are unverified")
    if d.integrity:
        d.red_flags.append("experiment integrity: NOT CLEAN (see the attempts log section)")
    return d


# ---------------- numbers (every one computed from the files load() read) ----------------

def _f(x, n: int = 3) -> str:
    return "n/a" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x:.{n}f}"


def _mean(xs) -> float | None:
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def _by_seed(d: Data, s: str, m: str) -> dict[str, list]:
    """Per topic of the analysis set, the metric of every seed."""
    return {t: [getattr(sc, m) for sc in d.scores[s][t]] for t in d.analysis}


def _sys(d: Data, s: str, m: str) -> float | None:
    """Mean over the analysis set of the per-topic mean over seeds (the topic is the unit)."""
    return _mean(topic_means(_by_seed(d, s, m)).values())


def _null(d: Data, name: str, m: str = "mean_match") -> float | None:
    return _mean(getattr(d.nulls[t][name], m) for t in d.analysis)


def h1_holds(c: Comparison | None) -> bool:
    """The pre-registered rule: the lower bound of the 95% CI of C minus A is above zero (0 itself is not)."""
    return h1_verdict(c)[0] == "holds"


def h1_verdict(c: Comparison | None, why: str | None = None) -> tuple[str, str]:
    """(kind, sentence) from the 95% CI of C minus A: holds (lower > 0), lower (upper < 0: C scored lower),
    underpowered (the interval spans zero), not computable (no comparison or a non-finite interval)."""
    if c is None or not (math.isfinite(c.ci95[0]) and math.isfinite(c.ci95[1])):
        return "not computable", f"Verdict: H1 not computable: {why or 'the confidence interval is not finite'}."
    if c.ci95[0] > 0:
        return "holds", "Verdict: H1 holds."
    if c.ci95[1] < 0:
        return "lower", "Verdict: H1 not supported: C scored LOWER than A (the whole interval is below zero)."
    return "underpowered", "Verdict: H1 not supported at this sample size."


def mde(diffs: list[float]) -> float | None:
    """Rough minimum detectable effect (80% power, two-sided 5%): 2.8 * sd of the paired differences / sqrt(n)."""
    return 2.8 * statistics.stdev(diffs) / math.sqrt(len(diffs)) if len(diffs) >= 2 else None


def _cmp(d: Data, a: str, b: str, m: str = "mean_match") -> tuple[Comparison | None, list[float], str | None]:
    if missing := [s for s in (a, b) if s not in d.scores]:
        return None, [], f"system {', '.join(missing)} was not run"
    ma, mb = topic_means(_by_seed(d, a, m)), topic_means(_by_seed(d, b, m))
    try:
        c = compare(ma, mb)
    except (InsufficientTopics, ValueError) as e:
        return None, [], str(e)
    return c, [ma[t] - mb[t] for t in sorted(set(ma) & set(mb))], None


def _excluded_lines(d: Data) -> list[str]:
    return [f"  - {t}: {'; '.join(rs)}" for t, rs in d.excluded.items()]


_METHOD = {"bca": "BCa bootstrap over topics", "percentile": "percentile bootstrap over topics"}


def _block(d: Data, a: str, b: str, c: Comparison | None, why: str | None) -> list[str]:
    excl = [f"- excluded topics: {', '.join(d.excluded) or 'none'}", *_excluded_lines(d)]
    if c is None:
        return [f"- {a} minus {b}: not computable ({why})", *excl]
    perm = "exact sign flips" if c.n_topics <= 16 else "Monte Carlo sign flips"
    return [f"- difference ({a} minus {b}): {_f(c.diff)}",
            f"- 95% CI: [{_f(c.ci95[0])}, {_f(c.ci95[1])}] (method: {_METHOD.get(c.ci_method, c.ci_method)})",
            f"- permutation p (two-sided, {perm}): {_f(c.p_perm)}",
            f"- Wilcoxon signed-rank p: {_f(c.wilcoxon_p)}",
            f"- effect size dz (mean / sd of the paired differences): {_f(c.effect_size_dz)}",
            f"- n topics: {c.n_topics}", *excl]


# ---------------- sections ----------------

def _h1(d: Data) -> list[str]:
    c, diffs, why = _cmp(d, "C", "A")
    pen, _, pwhy = _cmp(d, "C", "A", "mean_match_penalized")
    kind, sentence = h1_verdict(c, why)
    out = [f"## H1 (confirmatory): C minus A on the held-out test topics (analysis set: {len(d.analysis)} of "
           f"{len(d.done['topics'])} test topics)", "",
           f"Primary metric: mean_match (per gap: best judge score over the {K} most similar post-T papers; per "
           "topic: mean over seeds; the topic is the unit). Every number in this report uses the same analysis set: "
           "the test topics where all systems and both null baselines have valid results.",
           'Decision rule (pre-registered): "H1 holds if the lower bound of the 95% CI of C minus A is above zero".',
           "", *_block(d, "C", "A", c, why), "", sentence]
    if kind == "underpowered":
        out.append(f"- minimum detectable effect (rough, 2.8 * sd of paired differences / sqrt(n)): {_f(mde(diffs))}")
    out += ["", "### Sensitivity analysis (D35): failed and missing gaps scored 1", "",
            f"- penalized difference (C minus A): {_f(pen.diff) if pen else pwhy}"]
    if pen:
        out.append(f"- penalized 95% CI: [{_f(pen.ci95[0])}, {_f(pen.ci95[1])}] "
                   f"(method: {_METHOD.get(pen.ci_method, pen.ci_method)})")
    out += [f"- robust_h1 (primary CI lower bound > 0 and penalized difference > 0): "
            f"{'yes' if robust_h1(c, pen) else 'no'}", "",
            "| system | mean_match (primary) | mean_match_penalized | failure_share |", "|---|---|---|---|"]
    out += [f"| {s} | {_f(_sys(d, s, 'mean_match'))} | {_f(_sys(d, s, 'mean_match_penalized'))} | "
            f"{_f(_sys(d, s, 'failure_share'))} |" for s in d.done["systems"]]
    return out


def _integrity_section(d: Data) -> list[str]:
    if not d.integrity:
        out = ["## Experiment integrity: clean", "",
               "The attempts log shows exactly one completed run for the frozen state."]
    else:
        out = ["## Experiment integrity: NOT CLEAN", "", *[f"- RED FLAG: {x}" for x in d.integrity], "",
               "Attempts log rows:", "```", *_rows_text(d), "```"]
    if d.notes:
        out += ["", "Resumes and notes (informational, not flags):", *[f"- {x}" for x in d.notes]]
    out += ["", "Red flags:", *([f"- RED FLAG: {x}" for x in d.red_flags] or ["- none"])]
    return out


def _h3(d: Data) -> list[str]:
    out = ["## H3 (exploratory, not confirmatory, no multiplicity correction): A vs S, C vs S", "",
           "No significance is claimed for exploratory comparisons; the p values are descriptive only.",
           "", "B omitted: ARC wrote zero lessons in stages 1-8 on 5 dry topics (D83, measured), so B equals A"]
    for a, b in (("A", "S"), ("C", "S")):
        c, _, why = _cmp(d, a, b)
        out += ["", f"### {a} minus {b} (mean_match)", "", *_block(d, a, b, c, why)]
    return out


def _n_no_cand(units) -> str:
    """Ok gaps with no candidates (reported apart from n_failed); 'not recorded' if any unit predates the field."""
    vals = [x.n_no_candidates for x in units if not x.excluded]
    return "not recorded" if any(v is None for v in vals) else str(sum(vals))


def _systems(d: Data) -> list[str]:
    no, nr = _null(d, "other_topic"), _null(d, "restate_topic")
    out = [f"## Systems (analysis set of {len(d.analysis)} test topics; per topic mean over seeds, then mean over "
           "topics)", "",
           f"Hit rate at the frozen threshold {d.judge['threshold']} (judge score >= threshold). The null baselines "
           "are scored with the same pipeline on every test topic: (a) another topic's gaps, (b) one gap restating "
           "the topic name. 'above null' is the system's mean_match minus the null's.", "",
           "| system | mean_match | SD across topics | above other-topic null | above restate null | hit rate | "
           "false-gap rate | specificity | failure_share | n_gaps | n_failed | spend USD | tokens |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in d.done["systems"]:
        tm = list(topic_means(_by_seed(d, s, "mean_match")).values())
        m = _mean(tm)
        units = [sc for t in d.analysis for sc in d.scores[s][t]]
        tok = d.tokens.get(s)
        out.append(f"| {s} | {_f(m)} | {_f(statistics.stdev(tm)) if len(tm) > 1 else 'n/a'} | "
                   f"{_f(None if m is None or no is None else m - no)} | "
                   f"{_f(None if m is None or nr is None else m - nr)} | {_f(_sys(d, s, 'hit_rate'))} | "
                   f"{_f(_sys(d, s, 'false_gap_rate'))} | {_f(_sys(d, s, 'specificity'))} | "
                   f"{_f(_sys(d, s, 'failure_share'))} | {sum(x.n_gaps for x in units)} | "
                   f"{sum(x.n_failed for x in units)} | "
                   f"{_f(d.cost.get(s, 0.0), 2)} | {'not recorded' if tok is None else tok} |")
    for name, label in (("other_topic", "null: other topic"), ("restate_topic", "null: restate topic")):
        units = [d.nulls[t][name] for t in d.analysis]
        out.append(f"| {label} | {_f(_null(d, name))} | - | - | - | {_f(_null(d, name, 'hit_rate'))} | - | - | "
                   f"{_f(_null(d, name, 'failure_share'))} | {sum(x.n_gaps for x in units)} | "
                   f"{sum(x.n_failed for x in units)} | - | - |")
    tok = d.tokens.get("nulls")
    no_cand = [f"{s} {_n_no_cand([sc for t in d.analysis for sc in d.scores[s][t]])}" for s in d.done["systems"]]
    no_cand += [f"{label} {_n_no_cand([d.nulls[t][name] for t in d.analysis])}"
                for name, label in (("other_topic", "null other topic"), ("restate_topic", "null restate topic"))]
    out += ["", "- ok gaps with no candidates (counted apart from n_failed and not in mean_match): "
            + ", ".join(no_cand),
            f"- null baselines: {_f(d.cost.get('nulls', 0.0), 2)} USD, tokens "
                f"{'not recorded' if tok is None else tok}",
            f"- total spend (spend.json): {_f(d.spend_total, 2)} USD (includes guards and pool building)",
            f"- future pool sizes: " + ", ".join(f"{t} {n}" for t, n in d.done.get("pool_sizes", {}).items()),
            "- spend and tokens are summed over every unit file, excluded topics included",
            f"- excluded topics (outside the analysis set; a pool under {MIN_POOL} papers is excluded by design):",
            *(_excluded_lines(d) or ["  - none"])]
    return out


_METRIC_REASONS = {gate.MAIN_GAIN_TOO_SMALL, gate.FALSE_GAP_WORSE, gate.SPECIFICITY_WORSE,
                   *(gate.not_computed(m) for m in gate.METRICS)}
_REGRESSION_REASONS = {gate.SUITE_FAILED, gate.SUITE_INCOMPLETE, gate.SUITE_EMPTY, gate.NO_CASES_YET,
                       "regression replay unavailable"}  # orchestrate.REPLAY_UNAVAILABLE (orchestrate not imported)


def _ledger(d: Data) -> list[str]:
    rows = read_rows(d.runs_dir / "ledger.jsonl")
    if not rows:
        return []
    return ["Directions tried (dev gain only, from ledger.jsonl):", "", "| round | direction | kept | gain |",
            "|---|---|---|---|",
            *[f"| {r.round} | {r.direction.replace('|', '/')} | {'yes' if r.kept else 'no'} | {_f(r.gain)} |"
              for r in rows], ""]


REAL_CAVEAT = ("SYNERGY is mostly medical and not time-split: it measures screening quality, not leakage-free "
               "discovery. Real-label results are report-only for SciFact; SYNERGY recall is report-only unless the optional guard is on (off by default), and never the objective.")


def _real_label(d: Data) -> list[str]:
    f = d.runs_dir / "reallabel.json"
    if not f.exists():
        return ["real-label track not run"]
    try:
        data = json.loads(f.read_text())
        syn = [f"| {s} | {rev} | {_f(m.get('recall'))} | {_f(m.get('precision'))} | {_f(m.get('work_saved'))} | "
               f"{m.get('n')} |" for s, v in data.items() for rev, m in v.get("synergy", {}).items()]
        sci = [f"| {s} | {_f(m.get('accuracy'))} | {_f(m.get('support_recall'))} | {m.get('n')} |"
               for s, v in data.items() if (m := v.get("scifact"))]
    except (OSError, ValueError, AttributeError, TypeError) as e:
        return [f"real-label file unreadable ({type(e).__name__}); section skipped.", "", REAL_CAVEAT]
    return ["SYNERGY screening (per system and review):", "", "| system | review | recall | precision | work saved | n |",
            "|---|---|---|---|---|---|", *syn, "", "SciFact claim verification:", "",
            "| system | accuracy | support recall | n |", "|---|---|---|---|", *sci, "", REAL_CAVEAT]


def _loop(d: Data) -> list[str]:
    done = [r for r in d.loop_rows if r.get("step") == "done"]
    dropped = [r for r in done if r.get("outcome") == "dropped"]
    vetoes = [r for r in d.vetoes if r.get("human") == "veto"]
    dev, test = d.dev_metrics.get("mean_match"), _sys(d, "C", "mean_match") if "C" in d.scores else None
    out = ["## The loop (dev topics only)", "",
           f"- rounds run: {len(done)}",
           f"- kept: {sum(r.get('outcome') == 'kept' for r in done)}",
           f"- dropped by metric: {sum(bool(set(r.get('reasons', [])) & _METRIC_REASONS) for r in dropped)}",
           f"- dropped by regression: {sum(bool(set(r.get('reasons', [])) & _REGRESSION_REASONS) for r in dropped)}",
           f"- of these, dropped because the regression replay was unavailable: "
           f"{sum('regression replay unavailable' in r.get('reasons', []) for r in dropped)} (if this equals the "
           "gated rounds, C never changed because ARC could not replay a stage, not because no change helped)",
           f"- rejected or skipped proposals: {sum(r.get('outcome') in ('rejected', 'skipped') for r in done)}",
           f"- vetoed: {gate.count_vetoes(d.runs_dir / 'vetoes.jsonl')} (human vetoes count as part of system C)",
           *[f"  - round {r['round']} vetoed (diff {r.get('diff_sha256', '')[:12]})" for r in vetoes],
           f"- budget stops: {sum(r.get('step') == 'stopped' for r in d.loop_rows)}",
           "- a round dropped for both a metric and a regression reason counts in both lines", "",
           *_ledger(d),
           "Dev trajectory (dev mean_match of each accepted state, from states/):", "",
           "| accepted state (round) | dev mean_match |", "|---|---|",
           *[f"| {s['round']} | {_f(s['dev_metrics'].get('mean_match'))} |" for s in d.states], "",
           f"- frozen round: {d.frozen_round['round']} (rule: {d.frozen_round.get('rule')})",
           f"- dev mean_match at the frozen round: {_f(dev)} (from the verified state snapshot)",
           f"- test mean_match of C: {_f(test)}",
           f"- difference (test minus dev): {_f(None if dev is None or test is None else test - dev)}", "",
           "No per-round test scores exist by design (D48, D50: the loop never computes test scores), so "
           "overfitting is judged only by this one gap at the frozen round. Dev and test topics differ, so part of "
           "the gap is topic difficulty, not overfitting."]
    return out


def _judge(d: Data) -> list[str]:
    j = d.judge
    v = (j.get("validation") or {}).get(j.get("mode")) or {}
    ap = (j.get("validation") or {}).get("array_vs_pair") or {}
    t, r = d.threshold or {}, judge_rules(j)
    out = ["## Judge validity (frozen.json)", "",
           f"- judge: {j.get('provider')}/{j.get('model')}, frozen mode: {j.get('mode')}, threshold: "
           f"{j.get('threshold')}, frozen on {j.get('date')}",
           *(["- judge validated against model annotators (D98): labels are from Claude annotators (Opus, Sonnet); the kappa and Spearman below measure agreement with them, not human validity; the judge is also Claude, so shared errors may inflate agreement"] if j.get("label_source") == "model" else []),
           f"- prompt version {j.get('prompt_version')}, prompt sha256 {j.get('prompt_sha256')}",
           f"- human-human weighted kappa (quadratic): {_f(v.get('human_human_kappa_quadratic'))} "
           f"(unweighted {_f(v.get('human_human_kappa'))})",
           f"- judge-human Spearman: {_f(v.get('judge_human_spearman'))}",
           f"- judge-human weighted kappa (quadratic): {_f(v.get('judge_human_kappa_quadratic'))}",
           f"- positives: {v.get('n_positives')} of {v.get('n_pairs')} labeled pairs",
           f"- array vs pair: mean absolute difference {_f(ap.get('mean_abs_diff'))}, Spearman array-human "
           f"{_f(ap.get('spearman_array_human'))}, pair-human {_f(ap.get('spearman_pair_human'))}, recommend pair "
           f"mode: {'yes' if ap.get('recommend_pair_mode') else 'no' if ap else 'n/a'}",
           f"- threshold.json: threshold {t.get('threshold')}, balanced accuracy {_f(t.get('balanced_accuracy'))}",
           f"- pre-registered rules (recorded in frozen.json): human-human weighted kappa >= {r['min_human_kappa']}, "
           f"positives >= {r['min_positives']}, judge-human Spearman >= {r['min_judge_spearman']}, positive = mean "
           f"human score >= {r['human_positive_min']}"]
    out += [f"- RED FLAG: {f}" for f in d.red_flags if f.startswith(("judge validity", "threshold.json"))]
    return out


def _limitations(d: Data) -> list[str]:
    k = d.loop_protocol.get("gate_k")
    c, no = (_sys(d, "C", "mean_match") if "C" in d.scores else None), _null(d, "other_topic")
    g = d.guards
    if g:
        def frac(name, what):
            n = g.get(name)
            return f"{what} {n[0]} of {n[1]}" if n else f"{what} not found in the record"
        leak = (f"Leak guards recorded as passed on {g['runs']} of {g['invocations']} logged invocations: "
                f"{frac('control', 'search control found')} pre-T papers; {frac('post_T', 'quiz post-T correct')}; {frac('pre_T', 'pre-T control correct')}. "
                "The quiz grades by keyword match, so a paraphrased correct answer is missed and a lucky keyword "
                "counts as correct.")
    else:
        leak = ("RED FLAG: guard results not recorded in the attempts log; the leak checks must have passed for "
                "the experiment to finish, but their details are unverified here.")
    out = ["## Limitations", "",
           f"- Pilot with {len(d.done['topics'])} test topics: wide confidence intervals; small effects cannot be "
           "detected.",
           "- The score is a lower bound: a gap later addressed by a paper outside the pool, or after the scoring "
           "date, counts as a miss.",
           "- Matching later papers rewards gaps on popular directions (popularity versus quality).",
           "- The agent model is stale (old training cutoff) and runs on free-tier models with rate limits; this "
           "lowers every system's hit rate.",
           "- Topics are small classical-ML areas; hit rates may sit near the floor. "
           f"C minus the other-topic null: {_f(None if c is None or no is None else c - no)}.",
           f"- Noise floor and gate k = {k if k is not None else 'not recorded'}: a gain of 2 SE of one dev mean is "
           "about 1.4 sigma of a before/after difference, roughly an 8% chance per attempt of keeping a change that "
           "does nothing (figures for k = 2).",
           "- Only one seed set; the judge is a single LLM (one provider, one prompt).",
           f"- {leak}",
           "- Unverified: whether ARC can replay stages (regression replay was not run against real ARC).",
           "- The score measures how well proposed gaps match later papers as judged by one LLM; it is not a measure "
           "of research quality.",
           f"- Red flags: {'; '.join(d.red_flags) if d.red_flags else 'none'}"]
    return out


def _repro(d: Data) -> list[str]:
    p = d.protocol
    out = ["## Reproducibility", "",
           f"- git HEAD now: {d.head or 'unavailable'}; at the experiment: {p.get('git_head')}",
           f"- runs dir: {_show(d.runs_dir, d.repo_root)}",
           f"- protocol hash: {d.done['protocol_hash']}",
           f"- agent model: {(p.get('agent') or {}).get('provider')}/{(p.get('agent') or {}).get('model')}; judge "
           f"model: {p['judge'].get('provider')}/{p['judge'].get('model')}",
           f"- T: {p.get('T')}; scoring date: {p.get('scoring_date')}; seeds: {', '.join(map(str, d.done['seeds']))}",
           f"- frozen round {d.frozen_round['round']}, state sha256 {d.done['frozen_state_sha256']}",
           f"- experiment started {d.done.get('started')}, finished {d.done.get('finished')}",
           "- file sha256:", *[f"  - {n}: {s or 'missing'}" for n, s in d.shas.items()],
           f"- attempts log rows ({len(d.attempts)}; guard details reduced to pass flags and a sha256):", "```",
           *_rows_text(d), "```"]
    return out


def _rows_text(d: Data) -> list[str]:
    return [json.dumps(_display_row(r, d.repo_root), sort_keys=True) for r in d.attempts]


def build_report(runs_dir: Path, *, repo_root: Path) -> str:
    d = load(runs_dir, repo_root=repo_root)
    head = ["# Research Navigator: phase-1 results (test topics)", "",
            f"Generated only from files under {_show(d.runs_dir, d.repo_root)}; red flags: {len(d.red_flags)} (listed under Experiment "
            "integrity).", ""]
    parts = [_h1(d), _integrity_section(d), _h3(d), _systems(d), _loop(d), ["## Real-label track", "", *_real_label(d)], _judge(d), _limitations(d),
             ["## H2: phase 2, not run", "", "H2: phase 2, not run (integrity failure rate, A vs C; Task 18)."],
             _repro(d)]
    return "\n".join(head + [x for p in parts for x in (*p, "")])


def write_report(runs_dir: Path, *, repo_root: Path, out: Path | None = None) -> Path:
    text = build_report(runs_dir, repo_root=repo_root)
    path = Path(out) if out else Path(runs_dir) / "report.md"
    atomic_write_text(path, text)
    return path
