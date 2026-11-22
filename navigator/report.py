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
import statistics
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from navigator.labeling import agreement
from navigator.loop import gate
from navigator.loop.state import atomic_write_text, load_frozen_state, load_states, protocol_hash
from navigator.scoring import freeze
from navigator.scoring.judge import PROMPT_PATH
from navigator.scoring.stats import Comparison, InsufficientTopics, compare, dropped_topics, robust_h1, topic_means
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




# ---------------- numbers (every one computed from the files load() read) ----------------

def _f(x, n: int = 3) -> str:
    return "n/a" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x:.{n}f}"


def _mean(xs) -> float | None:
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def _by_seed(d: Data, s: str, m: str) -> dict[str, list]:
    return {t: [getattr(sc, m) for sc in v] for t, v in d.scores[s].items()}


def _sys(d: Data, s: str, m: str) -> float | None:
    """Mean over topics of the per-topic mean over seeds (the topic is the unit)."""
    return _mean(topic_means(_by_seed(d, s, m)).values())


def _null(d: Data, name: str, m: str = "mean_match") -> float | None:
    return _mean(getattr(v[name], m) for v in d.nulls.values())


def h1_holds(c: Comparison | None) -> bool:
    """The pre-registered rule: the lower bound of the 95% CI of C minus A is above zero (0 itself is not)."""
    return c is not None and math.isfinite(c.ci95[0]) and c.ci95[0] > 0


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
        return None, [], f"not computable: {e}"
    return c, [ma[t] - mb[t] for t in sorted(set(ma) & set(mb))], None


def _pool_excluded(d: Data) -> dict[str, str]:
    out = {}
    for t in d.done["topics"]:
        units = [sc for s in d.scores for sc in d.scores[s][t]]
        if units and all(sc.excluded for sc in units):
            out[t] = units[0].excluded_reason or "excluded"
    return out


def _dropped(d: Data, s: str) -> list[str]:
    gone = set(dropped_topics(_by_seed(d, s, "mean_match")))
    return [t for t in d.done["topics"] if t in gone]


def _reasons(d: Data, topics: list[str], systems: list[str]) -> list[str]:
    pool = _pool_excluded(d)
    out = []
    for t in topics:
        if t in pool:
            out.append(f"  - {t}: {pool[t]}")
            continue
        for s in systems:
            if s in d.scores and t in _dropped(d, s):
                out.append(f"  - {t} ({s}): no seed with a scored gap (every gap failed or none was returned)")
    return out


_METHOD = {"bca": "BCa bootstrap over topics", "percentile": "percentile bootstrap over topics"}


def _block(d: Data, a: str, b: str, c: Comparison | None, why: str | None) -> list[str]:
    if c is None:
        return [f"- {a} minus {b}: {why}"]
    common = set(topic_means(_by_seed(d, a, "mean_match"))) & set(topic_means(_by_seed(d, b, "mean_match")))
    excl = [t for t in d.done["topics"] if t not in common]
    perm = "exact sign flips" if c.n_topics <= 16 else "Monte Carlo sign flips"
    return [f"- difference ({a} minus {b}): {_f(c.diff)}",
            f"- 95% CI: [{_f(c.ci95[0])}, {_f(c.ci95[1])}] (method: {_METHOD.get(c.ci_method, c.ci_method)})",
            f"- permutation p (two-sided, {perm}): {_f(c.p_perm)}",
            f"- Wilcoxon signed-rank p: {_f(c.wilcoxon_p)}",
            f"- effect size dz (mean / sd of the paired differences): {_f(c.effect_size_dz)}",
            f"- n topics: {c.n_topics}",
            f"- excluded topics: {', '.join(excl) if excl else 'none'}", *_reasons(d, excl, [a, b])]


# ---------------- sections ----------------

def _h1(d: Data) -> list[str]:
    c, diffs, why = _cmp(d, "C", "A")
    pen, _, pwhy = _cmp(d, "C", "A", "mean_match_penalized")
    holds = h1_holds(c)
    out = ["## H1 (confirmatory): C minus A on the held-out test topics", "",
           "Primary metric: mean_match (per gap: best judge score over the 20 most similar post-T papers; per "
           "topic: mean over seeds; the topic is the unit).",
           'Decision rule (pre-registered): "H1 holds if the lower bound of the 95% CI of C minus A is above zero".',
           "", *_block(d, "C", "A", c, why), "",
           "Verdict: H1 holds." if holds else "Verdict: H1 not supported at this sample size."]
    if not holds:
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
               "Attempts log rows:", "```", *[json.dumps(r, sort_keys=True) for r in d.attempts], "```"]
    out += ["", "Red flags:", *([f"- RED FLAG: {x}" for x in d.red_flags] or ["- none"])]
    return out


def _h3(d: Data) -> list[str]:
    out = ["## H3 (exploratory, not confirmatory, no multiplicity correction): C vs B, A vs S", "",
           "No significance is claimed for exploratory comparisons; the p values are descriptive only."]
    for a, b in (("C", "B"), ("A", "S")):
        c, _, why = _cmp(d, a, b)
        out += ["", f"### {a} minus {b} (mean_match)", "", *_block(d, a, b, c, why)]
    return out


def _systems(d: Data) -> list[str]:
    no, nr = _null(d, "other_topic"), _null(d, "restate_topic")
    out = ["## Systems (test topics; per topic mean over seeds, then mean over topics)", "",
           f"Hit rate at the frozen threshold {d.judge['threshold']} (judge score >= threshold). The null baselines "
           "are scored with the same pipeline on every test topic: (a) another topic's gaps, (b) one gap restating "
           "the topic name. 'above null' is the system's mean_match minus the null's.", "",
           "| system | mean_match | SD across topics | above other-topic null | above restate null | hit rate | "
           "false-gap rate | specificity | failure_share | n_gaps | n_failed | excluded topics | spend USD | tokens |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in d.done["systems"]:
        tm = list(topic_means(_by_seed(d, s, "mean_match")).values())
        m = _mean(tm)
        units = [sc for v in d.scores[s].values() for sc in v]
        tok = d.tokens.get(s)
        out.append(f"| {s} | {_f(m)} | {_f(statistics.stdev(tm)) if len(tm) > 1 else 'n/a'} | "
                   f"{_f(None if m is None or no is None else m - no)} | "
                   f"{_f(None if m is None or nr is None else m - nr)} | {_f(_sys(d, s, 'hit_rate'))} | "
                   f"{_f(_sys(d, s, 'false_gap_rate'))} | {_f(_sys(d, s, 'specificity'))} | "
                   f"{_f(_sys(d, s, 'failure_share'))} | {sum(x.n_gaps for x in units)} | "
                   f"{sum(x.n_failed for x in units)} | {', '.join(_dropped(d, s)) or 'none'} | "
                   f"{_f(d.cost.get(s, 0.0), 2)} | {'not recorded' if tok is None else tok} |")
    for name, label in (("other_topic", "null: other topic"), ("restate_topic", "null: restate topic")):
        units = [v[name] for v in d.nulls.values()]
        out.append(f"| {label} | {_f(_null(d, name))} | - | - | - | {_f(_null(d, name, 'hit_rate'))} | - | - | "
                   f"{_f(_null(d, name, 'failure_share'))} | {sum(x.n_gaps for x in units)} | "
                   f"{sum(x.n_failed for x in units)} | - | - | - |")
    pool = _pool_excluded(d)
    tok = d.tokens.get("nulls")
    out += ["", f"- null baselines: {_f(d.cost.get('nulls', 0.0), 2)} USD, tokens "
                f"{'not recorded' if tok is None else tok}",
            f"- total spend (spend.json): {_f(d.spend_total, 2)} USD (includes guards and pool building)",
            f"- future pool sizes: " + ", ".join(f"{t} {n}" for t, n in d.done.get("pool_sizes", {}).items()),
            "- excluded topics:", *(_reasons(d, d.done["topics"], d.done["systems"]) or ["  - none"])]
    if not pool:
        out.append("  (no topic had a future pool under 20 papers)")
    return out


_METRIC_REASONS = {gate.MAIN_GAIN_TOO_SMALL, gate.FALSE_GAP_WORSE, gate.SPECIFICITY_WORSE,
                   *(gate.not_computed(m) for m in gate.METRICS)}
_REGRESSION_REASONS = {gate.SUITE_FAILED, gate.SUITE_INCOMPLETE, gate.SUITE_EMPTY, gate.NO_CASES_YET,
                       "regression replay unavailable"}  # orchestrate.REPLAY_UNAVAILABLE (orchestrate not imported)


def _loop(d: Data) -> list[str]:
    done = [r for r in d.loop_rows if r.get("step") == "done"]
    dropped = [r for r in done if r.get("outcome") == "dropped"]
    vetoes = [r for r in d.vetoes if r.get("human") == "veto"]
    dev, test = d.frozen_round.get("dev_mean_match"), _sys(d, "C", "mean_match") if "C" in d.scores else None
    out = ["## The loop (dev topics only)", "",
           f"- rounds run: {len(done)}",
           f"- kept: {sum(r.get('outcome') == 'kept' for r in done)}",
           f"- dropped by metric: {sum(bool(set(r.get('reasons', [])) & _METRIC_REASONS) for r in dropped)}",
           f"- dropped by regression: {sum(bool(set(r.get('reasons', [])) & _REGRESSION_REASONS) for r in dropped)}",
           f"- rejected or skipped proposals: {sum(r.get('outcome') in ('rejected', 'skipped') for r in done)}",
           f"- vetoed: {gate.count_vetoes(d.runs_dir / 'vetoes.jsonl')} (human vetoes count as part of system C)",
           *[f"  - round {r['round']} vetoed (diff {r.get('diff_sha256', '')[:12]})" for r in vetoes],
           f"- budget stops: {sum(r.get('step') == 'stopped' for r in d.loop_rows)}",
           "- a round dropped for both a metric and a regression reason counts in both lines", "",
           "Dev trajectory (dev mean_match of each accepted state, from states/):", "",
           "| accepted state (round) | dev mean_match |", "|---|---|",
           *[f"| {s['round']} | {_f(s['dev_metrics'].get('mean_match'))} |" for s in d.states], "",
           f"- frozen round: {d.frozen_round['round']} (rule: {d.frozen_round.get('rule')})",
           f"- dev mean_match at the frozen round: {_f(dev)}",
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
    t = d.threshold or {}
    out = ["## Judge validity (frozen.json)", "",
           f"- judge: {j.get('provider')}/{j.get('model')}, frozen mode: {j.get('mode')}, threshold: "
           f"{j.get('threshold')}, frozen on {j.get('date')}",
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
           "- pre-registered rules: human-human weighted kappa >= 0.6, positives >= 10, judge-human Spearman >= 0.5"]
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
        leak = (f"Leak checks passed on every invocation ({g['runs']} recorded): {frac('control', 'search control found')}"
                f" pre-T papers; {frac('post_T', 'quiz post-T correct')}; {frac('pre_T', 'pre-T control correct')}. "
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
           f"- protocol hash: {d.done['protocol_hash']}",
           f"- agent model: {p['agent'].get('provider')}/{p['agent'].get('model')}; judge model: "
           f"{p['judge'].get('provider')}/{p['judge'].get('model')}",
           f"- T: {p.get('T')}; scoring date: {p.get('scoring_date')}; seeds: {', '.join(map(str, d.done['seeds']))}",
           f"- frozen round {d.frozen_round['round']}, state sha256 {d.done['frozen_state_sha256']}",
           f"- experiment started {d.done.get('started')}, finished {d.done.get('finished')}",
           "- file sha256:", *[f"  - {n}: {s or 'missing'}" for n, s in d.shas.items()],
           f"- attempts log rows ({len(d.attempts)}):", "```", *[json.dumps(r, sort_keys=True) for r in d.attempts],
           "```"]
    return out


def build_report(runs_dir: Path, *, repo_root: Path) -> str:
    d = load(runs_dir, repo_root=repo_root)
    head = ["# Research Navigator: phase-1 results (test topics)", "",
            f"Generated only from files under {d.runs_dir}; red flags: {len(d.red_flags)} (listed under Experiment "
            "integrity).", ""]
    parts = [_h1(d), _integrity_section(d), _h3(d), _systems(d), _loop(d), _judge(d), _limitations(d),
             ["## H2: phase 2, not run", "", "H2: phase 2, not run (integrity failure rate, A vs C; Task 18)."],
             _repro(d)]
    return "\n".join(head + [x for p in parts for x in (*p, "")])


def write_report(runs_dir: Path, *, repo_root: Path, out: Path | None = None) -> Path:
    text = build_report(runs_dir, repo_root=repo_root)
    path = Path(out) if out else Path(runs_dir) / "report.md"
    atomic_write_text(path, text)
    return path
