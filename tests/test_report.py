"""Results report (Task 17b): fake test_eval trees under tmp_path, no network, no LLM."""
import ast
import hashlib
import json
import re
import subprocess
from pathlib import Path

import pytest

import navigator.report as rp
from navigator.config.loader import load_config
from navigator.labeling import agreement
from navigator.loop.state import load_states, protocol_hash, write_frozen_round, write_state
from navigator.scoring import freeze
from navigator.scoring.judge import PROMPT_PATH
from navigator.topics import loader
from navigator.topics.loader import load_split
from navigator.types import Scores

ROOT = Path(__file__).resolve().parents[1]
CFG = load_config(ROOT / "navigator/config/base.yaml")
SPLIT = load_split()
TOPICS = list(SPLIT.test)
SYSTEMS = ["A", "S", "C"]
SEEDS = [0, 1, 2]
BASE = {"A": 4.0, "S": 3.0, "B": 4.2, "C": 4.5}  # B only in the legacy-file test
SECRET = "SECRET-GAP-TEXT-do-not-print"
GOOD_VALIDATION = {"n_pairs": 100, "n_positives": 14, "human_human_kappa": 0.55, "human_human_kappa_quadratic": 0.72,
                   "judge_human_spearman": 0.61, "judge_human_kappa_quadratic": 0.58, "ok_to_freeze": True}


def default_mm(s, ti, k):
    return BASE[s] + 0.1 * ti + 0.01 * k


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _w(p: Path, obj) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2))


def _jsonl(p: Path, rows) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))


class Tree:
    def __init__(self, repo, runs):
        self.repo, self.runs, self.out = repo, runs, runs / "test_eval"
        self.log = repo / "runs" / "experiment_attempts.jsonl"

    def load(self):
        return rp.load(self.runs, repo_root=self.repo)

    def report(self):
        return rp.build_report(self.runs, repo_root=self.repo)


@pytest.fixture
def tree(tmp_path, monkeypatch):
    n = [0]

    def make(**kw):  # a fresh repo per call
        n[0] += 1
        return build(tmp_path / f"t{n[0]}", monkeypatch, **kw)
    return make


def build(tmp_path, monkeypatch, *, mm=default_mm, pen=None, failed=None, excluded=(), no_seed=(), cost=0.25,
          null_other=2.0, null_restate=1.5, validation=None, threshold=7, attempts=None, git_head="h1",
          rounds=None, vetoes=None, spend_total=12.5, gate_k=2.0, guards=True, rules=None,
          guard_extra=(), label_source=None) -> Tree:
    repo = tmp_path / "repo"
    runs = repo / "runs"
    # judge freeze record and threshold, at their repo paths
    fj, tj = repo / "navigator/scoring/frozen.json", repo / "navigator/scoring/threshold.json"
    fj.parent.mkdir(parents=True, exist_ok=True)
    ev = {"rules": rules or {"human_positive_min": 7, "min_human_kappa": 0.6, "min_positives": 10,
                             "min_judge_spearman": 0.5},
          "validation": {"array": validation or GOOD_VALIDATION, "pair": GOOD_VALIDATION,
                         "array_vs_pair": {"mean_abs_diff": 0.4, "spearman_array_human": 0.61,
                                           "spearman_pair_human": 0.63, "recommend_pair_mode": False}}}
    if label_source:
        ev["label_source"] = label_source
    _w(fj, freeze.frozen_record(prompt_path=PROMPT_PATH, mode="array", threshold=threshold, model=CFG.judge.model,
                                provider=CFG.judge.provider, evidence=ev))
    _w(tj, {"threshold": threshold, "judge_mode": "array", "n_pairs": 100, "n_positives": 14})
    monkeypatch.setattr(freeze, "FROZEN_PATH", fj)
    monkeypatch.setattr(agreement, "THRESHOLD_PATH", tj)
    # loop: round 0 and a kept round 1 (the frozen one)
    ov, cp = tmp_path / "ov", tmp_path / "C.yaml"
    ov.mkdir(parents=True)
    (ov / "synthesis.md").write_text("Prefer specific gaps.\n")
    cp.write_text((ROOT / "navigator/config/C.yaml").read_text())
    write_state(runs, 0, ov, cp, {"mean_match": 5.0}, SPLIT.dev)
    (ov / "synthesis.md").write_text("Prefer specific, testable gaps.\n")
    write_state(runs, 1, ov, cp, {"mean_match": 5.5}, SPLIT.dev)
    write_frozen_round(runs, load_states(runs), {})
    fr = json.loads((runs / "frozen_round.json").read_text())
    _w(runs / "protocol.json", {"gate_k": gate_k})
    _jsonl(runs / "rounds.jsonl", rounds if rounds is not None else [
        {"round": 1, "step": "baseline", "state": "s0", "dev": {"mean_match": 5.0}},
        {"round": 1, "step": "done", "outcome": "kept", "reasons": ["all checks passed and human approved"]},
        {"round": 2, "step": "done", "outcome": "dropped", "reasons": ["main score did not rise beyond noise"]},
        {"round": 3, "step": "done", "outcome": "dropped", "reasons": ["regression tests failed"]},
        {"round": 4, "step": "done", "outcome": "vetoed", "reasons": ["human vetoed"]},
        {"round": 5, "step": "stopped", "reason": "budget", "scope": "total"}])
    _jsonl(runs / "vetoes.jsonl", vetoes if vetoes is not None else [
        {"round": 1, "outcome": "kept", "human": "approve", "diff_sha256": "a" * 64},
        {"round": 4, "outcome": "vetoed", "human": "veto", "diff_sha256": "b" * 64}])
    # test_eval
    out = runs / "test_eval"
    proto = {"git_head": git_head, "frozen_json_sha256": _sha(fj), "split_sha256": _sha(loader.SPLIT_PATH),
             "frozen_state_sha256": fr["sha256"], "frozen_round": fr["round"], "judge_prompt_sha256": _sha(PROMPT_PATH),
             "agent": CFG.agent.model_dump(mode="json", exclude={"tpm", "tpd", "rpm"}),
             "judge": CFG.judge.model_dump(mode="json", exclude={"tpm", "tpd", "rpm"}),
             "seeds": SEEDS, "topics": TOPICS, "systems": SYSTEMS, "T": CFG.T.isoformat(),
             "scoring_date": CFG.scoring_date.isoformat()}
    _w(out / "protocol.json", proto)
    ph = protocol_hash(proto)
    pool_sizes = {t: (12 if t in excluded else 40) for t in TOPICS}
    for s_i, s in enumerate(SYSTEMS):
        for ti, t in enumerate(TOPICS):
            for k in SEEDS:
                _w(out / "gaps" / s / t / f"seed{k}.json",
                   {"system": s, "topic": t, "seed": k, "gaps": [{"text": SECRET, "rank": 1}],
                    "provenance": {"cost_usd": cost, "tokens": 100}})
                if t in excluded:
                    sc = Scores(n_gaps=10, n_failed=0, excluded=True, excluded_reason="future pool has 12 papers (< 20)")
                elif (s, t) in no_seed or (s, t, k) in no_seed:
                    sc = Scores(n_gaps=0, n_failed=0)
                else:
                    v = mm(s, ti, k)
                    nf = failed(s, ti, k) if failed else 0
                    sc = Scores(n_gaps=10, n_failed=nf, mean_match=v, hit_rate=round(v / 10, 6), failure_share=nf / 10,
                                mean_match_penalized=pen(s, ti, k) if pen else v - 0.5,
                                false_gap_rate=0.05 * s_i, specificity=0.9 - 0.1 * s_i)
                _w(out / "scores" / s / t / f"seed{k}.json",
                   {"system": s, "topic": t, "seed": k, "scores": sc.model_dump(mode="json"),
                    "provenance": {"cost_usd": 0.05, "tokens": 10}})
    for t in TOPICS:
        def ns(v):
            if t in excluded:
                return Scores(n_gaps=1, n_failed=0, excluded=True, excluded_reason="pool").model_dump(mode="json")
            return Scores(n_gaps=1, n_failed=0, mean_match=v, hit_rate=0.0, failure_share=0.0).model_dump(mode="json")
        _w(out / "nulls" / f"{t}.json", {"topic": t, "other_topic": ns(null_other), "restate_topic": ns(null_restate),
                                         "gaps": {"other_topic": [{"text": SECRET, "rank": 1}]},
                                         "provenance": {"cost_usd": 0.01, "tokens": 5}})
    _w(out / "spend.json", {"total_usd": spend_total})
    _w(out / "DONE.json", {"protocol_hash": ph, "frozen_state_sha256": fr["sha256"], "systems": SYSTEMS,
                           "topics": TOPICS, "seeds": SEEDS, "pool_sizes": pool_sizes,
                           "excluded_topics": [t for t in TOPICS if t in excluded], "spend_total_usd": spend_total})
    base = {"frozen_state_sha256": fr["sha256"], "protocol_hash": ph, "git_head": git_head}
    g = [{"passed": True, "details": ["data dates all on or after T"]},
         {"passed": True, "details": ["control: 9/10 pre-T papers found (min required 8)", "search clean: 12 known"]},
         {"passed": True, "details": ["post-T: 1/20 correct (max allowed 2)",
                                      "pre-T control: 7/10 correct (min required 5)", *guard_extra]}]
    rows = attempts if attempts is not None else [
        {"event": "start", "runs_dir": str(runs), **base}, *([{"event": "guards", "guards": g, **base}] if guards else []),
        {"event": "unit_start", "key": "gaps/A/x/0", **base}, {"event": "unit_finish", "key": "gaps/A/x/0", **base},
        {"event": "done", **base}]
    _jsonl(repo / "runs" / "experiment_attempts.jsonl", rows)
    return Tree(repo, runs)


# ---------------- blocking checks (ruling 1) ----------------

def test_report_blocked_without_done_json(tree):
    t = tree()
    (t.out / "DONE.json").unlink()
    with pytest.raises(rp.ReportBlocked, match="DONE.json"):
        t.load()


def test_report_blocked_when_protocol_hash_mismatch(tree):
    t = tree()
    p = json.loads((t.out / "protocol.json").read_text())
    p["seeds"] = [0, 1]
    _w(t.out / "protocol.json", p)
    with pytest.raises(rp.ReportBlocked, match="protocol"):
        t.load()


@pytest.mark.parametrize("how", ["missing", "state_edited", "other_round"])
def test_report_blocked_when_frozen_round_invalid(tree, how):
    t = tree()
    fr = t.runs / "frozen_round.json"
    if how == "missing":
        fr.unlink()
    elif how == "state_edited":
        (t.runs / "states/round-1/overrides/synthesis.md").write_text("edited\n")
    else:
        rec = json.loads(fr.read_text())
        rec["round"] = 0
        fr.write_text(json.dumps(rec))
    with pytest.raises(rp.ReportBlocked, match="frozen"):
        t.load()


def test_report_blocked_when_frozen_json_missing_or_changed(tree):
    t = tree()
    freeze.FROZEN_PATH.unlink()
    with pytest.raises(rp.ReportBlocked, match="frozen.json"):
        t.load()
    t = tree()
    rec = json.loads(freeze.FROZEN_PATH.read_text())
    rec["threshold"] = 3  # contract still self-consistent, but not the file the experiment scored with
    freeze.FROZEN_PATH.write_text(json.dumps(rec))
    with pytest.raises(rp.ReportBlocked, match="frozen.json"):
        t.load()


def test_report_blocked_when_split_lock_fails(tree, monkeypatch):
    t = tree()
    lock = t.repo / "split.lock"
    lock.write_text("0" * 64)
    monkeypatch.setattr(loader, "LOCK_PATH", lock)
    with pytest.raises(rp.ReportBlocked, match="split"):
        t.load()


def test_report_blocked_when_a_score_file_is_missing(tree):
    t = tree()
    (t.out / "scores/C" / TOPICS[3] / "seed2.json").unlink()
    with pytest.raises(rp.ReportBlocked, match="seed2"):
        t.load()


def test_clean_tree_loads_with_only_git_flags(tree):
    d = tree().load()
    assert d.integrity == []
    assert all("git" in f for f in d.red_flags), d.red_flags  # tmp repo is not a git repo


def test_degraded_retrieval_unit_is_a_red_flag(tree):
    t = tree()
    f = t.out / "gaps/A" / TOPICS[0] / "seed0.json"
    f.write_text(json.dumps({**json.loads(f.read_text()), "degraded_retrieval": True, "skipped_queries": ["q"]}))
    flags = t.load().red_flags
    assert any("degraded retrieval" in x and f"A/{TOPICS[0]}/seed0" in x for x in flags), flags


# ---------------- red flags (ruling 1, 7) ----------------

def _rows(t):
    return [json.loads(x) for x in t.log.read_text().splitlines()]


@pytest.mark.parametrize("extra", ["second_done", "unit_rerun", "unit_refinished", "other_state", "file_missing"])
def test_attempts_log_red_flag_on_rerun(tree, extra):
    t = tree()
    rows = _rows(t)
    base = {k: rows[0][k] for k in ("frozen_state_sha256", "protocol_hash", "git_head")}
    add = {"second_done": [{"event": "start", **base}, {"event": "done", **base}],
           "file_missing": [{"event": "unit_file_missing", "key": "gaps/A/x/0", **base}],
           "unit_rerun": [{"event": "unit_start", "key": "gaps/A/x/0", **base}],
           "unit_refinished": [{"event": "unit_finish", "key": "gaps/A/x/0", **base}],
           "other_state": [{"event": "start", **{**base, "frozen_state_sha256": "other"}}]}[extra]
    rows = rows[:-1] + add + rows[-1:] if extra != "second_done" else rows + add
    _jsonl(t.log, rows)
    d = t.load()
    assert d.integrity, extra


def test_attempts_log_budget_stop_resume_is_clean(tree):
    t = tree()
    rows = _rows(t)
    base = {k: rows[0][k] for k in ("frozen_state_sha256", "protocol_hash", "git_head")}
    _jsonl(t.log, [rows[0], {"event": "budget_stop", "scope": "total", **base}] + rows)
    assert t.load().integrity == []


def test_attempts_log_missing_is_flagged(tree):
    t = tree()
    t.log.unlink()
    assert any("attempts log" in x for x in t.load().integrity)


def _git(repo, *a):
    subprocess.run(["git", "-C", str(repo), *a], check=True, capture_output=True,
                   env={"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@x", "GIT_COMMITTER_NAME": "t",
                        "GIT_COMMITTER_EMAIL": "t@x", "PATH": "/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin"})


def _git_tree(tree, **kw):
    t = tree(**kw)
    _git(t.repo, "init", "-q")
    _git(t.repo, "add", "-f", "navigator/scoring/frozen.json", "navigator/scoring/threshold.json",
         "runs/frozen_round.json")
    _git(t.repo, "commit", "-q", "-m", "x")
    head = subprocess.run(["git", "-C", str(t.repo), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    return t, head


def _set_head(t, head):
    """Rewrite the protocol's git_head (and DONE's hash) to the given HEAD."""
    p = json.loads((t.out / "protocol.json").read_text())
    p["git_head"] = head
    _w(t.out / "protocol.json", p)
    done = json.loads((t.out / "DONE.json").read_text())
    done["protocol_hash"] = protocol_hash(p)
    _w(t.out / "DONE.json", done)
    rows = [{**r, "protocol_hash": done["protocol_hash"]} for r in _rows(t)]
    _jsonl(t.log, rows)


def test_git_cleanliness_red_flags(tree):
    t, head = _git_tree(tree)
    _set_head(t, head)
    assert t.load().red_flags == []
    freeze.FROZEN_PATH.write_text(freeze.FROZEN_PATH.read_text() + " ")  # modified (still the same JSON)
    p = json.loads((t.out / "protocol.json").read_text())
    p["frozen_json_sha256"] = _sha(freeze.FROZEN_PATH)
    _w(t.out / "protocol.json", p)
    done = json.loads((t.out / "DONE.json").read_text())
    done["protocol_hash"] = protocol_hash(p)
    _w(t.out / "DONE.json", done)
    _jsonl(t.log, [{**r, "protocol_hash": done["protocol_hash"]} for r in _rows(t)])
    _git(t.repo, "rm", "-q", "--cached", "runs/frozen_round.json")
    _git(t.repo, "commit", "-q", "-m", "untrack")
    head2 = subprocess.run(["git", "-C", str(t.repo), "rev-parse", "HEAD"], capture_output=True,
                           text=True).stdout.strip()
    _set_head(t, head2)
    flags = t.load().red_flags
    assert any("frozen.json" in f and "modified" in f for f in flags), flags
    assert any("frozen_round.json" in f and "not committed" in f for f in flags), flags
    assert not any("threshold.json" in f for f in flags), flags


def test_head_mismatch_red_flag(tree):
    t, head = _git_tree(tree)
    _set_head(t, "0" * 40)
    flags = t.load().red_flags
    assert any("HEAD" in f and head[:12] in f for f in flags), flags


@pytest.mark.parametrize("field,value", [("human_human_kappa_quadratic", 0.5), ("n_positives", 9),
                                         ("judge_human_spearman", 0.45), ("judge_human_spearman", float("nan"))])
def test_judge_validity_red_flag_when_rule_not_met(tree, field, value):
    t = tree(validation={**GOOD_VALIDATION, field: value})
    assert any("judge validity" in f and field in f for f in t.load().red_flags)


def test_judge_validity_clean_has_no_judge_flag(tree):
    assert not any("judge validity" in f for f in tree().load().red_flags)


def test_threshold_json_mismatch_red_flag(tree):
    t = tree()
    _w(agreement.THRESHOLD_PATH, {"threshold": 6, "judge_mode": "array"})
    assert any("threshold.json" in f for f in t.load().red_flags)


def test_guards_not_recorded_red_flag(tree):
    assert any("guard" in f for f in tree(guards=False).load().red_flags)
    assert tree().load().guards["control"] == (9, 10)


# ---------------- static rules (rulings 3 of 17a, 12) ----------------

def _imports(tree_):
    out = set()
    for n in ast.walk(tree_):
        if isinstance(n, ast.Import):
            out |= {a.name for a in n.names}
        elif isinstance(n, ast.ImportFrom) and n.module:
            out |= {n.module, *(f"{n.module}.{a.name}" for a in n.names)}
    return out


def test_report_module_import_ban():
    for mod in ("report.py", "report_cli.py"):
        imps = _imports(ast.parse((ROOT / "navigator" / mod).read_text()))
        assert not any(m.startswith(("navigator.loop.orchestrate", "navigator.loop.improver",
                                     "navigator.loop.__main__")) for m in imps), mod
    code = ("import sys, navigator.report, navigator.report_cli; "
            "bad = [m for m in ('navigator.loop.orchestrate', 'navigator.loop.improver') if m in sys.modules]; "
            "sys.exit(1 if bad else 0)")
    import sys
    assert subprocess.run([sys.executable, "-c", code], cwd=ROOT).returncode == 0


def test_report_reads_test_split_only_here(tree):
    from tests.test_experiment import ALLOWED_SPLIT_READERS, _split_test_reads
    assert "report.py" in ALLOWED_SPLIT_READERS and "report_cli.py" not in ALLOWED_SPLIT_READERS
    assert len(_split_test_reads(ast.parse((ROOT / "navigator/report.py").read_text()))) == 1
    assert not _split_test_reads(ast.parse((ROOT / "navigator/report_cli.py").read_text()))
    t = tree()
    done = json.loads((t.out / "DONE.json").read_text())
    done["topics"] = TOPICS[:9] + [SPLIT.dev[0]]  # a dev topic in the test results
    _w(t.out / "DONE.json", done)
    with pytest.raises(rp.ReportBlocked, match="test split"):
        t.load()


# ---------------- rendering (rulings 2-11) ----------------

def _section(text: str, start: str) -> str:
    i = text.index(start)
    j = text.find("\n## ", i + 1)
    return text[i:] if j < 0 else text[i:j]


def _row(text: str, label: str) -> list[str]:
    line = next(x for x in text.splitlines() if x.startswith(f"| {label} |"))
    return [c.strip() for c in line.strip("|").split("|")]


def test_h1_section_first_and_labelled_confirmatory(tree):
    r = tree().report()
    heads = [x for x in r.splitlines() if x.startswith("## ")]
    assert heads[0].startswith("## H1") and "confirmatory" in heads[0] and "C minus A" in heads[0]
    h1 = _section(r, heads[0])
    assert '"H1 holds if the lower bound of the 95% CI of C minus A is above zero"' in h1
    for s in ("mean_match", "95% CI: [0.500, 0.500] (method: percentile bootstrap over topics)",
              "permutation p (two-sided, exact sign flips): 0.002", "effect size dz (mean / sd of the paired differences): n/a", "n topics: 10",
              "excluded topics: none"):
        assert s in h1, s


@pytest.mark.parametrize("lo,holds", [(0.01, True), (-0.2, False), (0.0, False), (float("nan"), False)])
def test_h1_verdict_from_ci_lower_bound(lo, holds, tree):
    from navigator.scoring.stats import Comparison
    assert rp.h1_holds(Comparison(0.3, (lo, 0.6), 0.04, 10, [], 0.05, 0.8, "bca")) is holds
    assert rp.h1_holds(None) is False


def test_h1_verdict_rendered(tree):
    assert "Verdict: H1 holds." in tree().report()
    flip = tree(mm=lambda s, ti, k: BASE["A"] + 0.1 * ti + (0.3 if ti % 2 else -0.3) * (s == "C") + 0.0 * k
                if s in ("A", "C") else default_mm(s, ti, k))
    r = flip.report()
    h1 = _section(r, "## H1")
    assert "Verdict: H1 not supported at this sample size." in h1 and "H1 holds." not in h1
    assert "minimum detectable effect" in h1 and "0.280" in h1


def test_minimum_detectable_effect_formula():
    d = [0.1, 0.4, -0.2, 0.3]
    import statistics
    assert rp.mde(d) == pytest.approx(2.8 * statistics.stdev(d) / 2)
    assert rp.mde([0.5]) is None


def test_h3_labelled_exploratory(tree):
    r = tree().report()
    head = next(x for x in r.splitlines() if x.startswith("## H3"))
    assert "(exploratory, not confirmatory, no multiplicity correction)" in head
    h3 = _section(r, head)
    assert "C minus B" not in h3 and "A minus S" in h3 and "B omitted: ARC wrote zero lessons in stages 1-8 on 5 dry topics (D83, measured), so B equals A" in h3 and "95% CI" in h3 and "effect size dz" in h3
    assert "holds" not in h3 and "significant" not in h3.replace("no significance is claimed", "")
    assert "No significance is claimed" in h3
    assert head.endswith("A vs S, C vs S") and "### A minus S (mean_match)" in h3 and "### C minus S (mean_match)" in h3


def test_robust_h1_side_by_side_with_failure_share(tree):
    # penalized: C loses to A, so the primary holds but robust_h1 is False
    t = tree(pen=lambda s, ti, k: 3.0 if s == "C" else 4.0, failed=lambda s, ti, k: 2 if s == "C" else 0)
    h1 = _section(t.report(), "## H1")
    assert "robust_h1 (primary CI lower bound > 0 and penalized difference > 0): no" in h1
    assert "penalized difference (C minus A): -1.000" in h1
    row = _row(h1, "C")
    assert row[1:] == ["4.960", "3.000", "0.200"], row
    assert _row(h1, "A")[1:] == ["4.460", "4.000", "0.000"]
    assert "robust_h1 (primary CI lower bound > 0 and penalized difference > 0): yes" in _section(tree().report(),
                                                                                                  "## H1")


def test_null_baselines_present_for_every_system(tree):
    r = tree().report()
    sy = _section(r, "## Systems")
    for s, mean in (("A", 4.46), ("S", 3.46), ("C", 4.96)):
        row = _row(sy, s)
        assert row[3] == f"{mean - 2.0:.3f}" and row[4] == f"{mean - 1.5:.3f}", row
    assert _row(sy, "null: other topic")[1] == "2.000" and _row(sy, "null: restate topic")[1] == "1.500"
    assert "frozen threshold 7" in sy


def test_systems_table_values_from_files(tree):
    sy = _section(tree(failed=lambda s, ti, k: 1 if s == "S" and k == 0 else 0).report(), "## Systems")
    a = _row(sy, "A")
    # A: topic means 4.01 + 0.1 ti -> mean 4.46, sd 0.1 * sd(0..9); hit = mean/10; 10 topics x 3 seeds x 10 gaps
    assert a == ["A", "4.460", "0.303", "2.460", "2.960", "0.446", "0.000", "0.900", "0.000", "300", "0",
                 "9.00", "3300"], a
    b = _row(sy, "S")
    assert b[8] == "0.033" and b[10] == "10", b  # one failed gap in seed 0 of every topic: share 0.1 / 3
    assert "total spend (spend.json): 12.50 USD" in sy and "null baselines: 0.10 USD" in sy


def test_excluded_topics_listed_per_system_reason(tree):
    t = tree(excluded=(TOPICS[2],), no_seed={("S", TOPICS[5]), ("C", TOPICS[6], 1)})
    r = t.report()
    for x in (f"{TOPICS[2]}: all systems: future pool has 12 papers (< 20)",
              f"{TOPICS[5]}: S: seeds 0, 1, 2 have no scored gap", f"{TOPICS[6]}: C: seed 1 has no scored gap"):
        assert x in _section(r, "## H1") and x in _section(r, "## Systems"), x
    head = next(x for x in r.splitlines() if x.startswith("## H1"))
    assert "analysis set: 7 of 10 test topics" in head
    for sec in ("## H1", "## H3"):
        assert all(f"n topics: 7" in b for b in [_section(r, sec)])


def test_all_sections_use_same_topic_set(tree):
    r = tree(no_seed={("C", TOPICS[9])}).report()
    h1, sy = _section(r, "## H1"), _section(r, "## Systems")
    diff = float(re.search(r"difference \(C minus A\): (-?[\d.]+)", h1)[1])
    table = float(_row(sy, "C")[1]) - float(_row(sy, "A")[1])
    side = float(_row(h1, "C")[1]) - float(_row(h1, "A")[1])
    assert diff == pytest.approx(table, abs=2e-3) == pytest.approx(side, abs=2e-3)
    assert "n topics: 9" in h1 and _row(sy, "A")[1] == "4.410"  # A over the same 9 topics (ti 0..8)
    assert _row(sy, "null: other topic")[1] == "2.000"
    assert f"{TOPICS[9]}: C: seeds 0, 1, 2 have no scored gap" in h1



def test_loop_section_counts_and_vetoes(tree):
    lp = _section(tree().report(), "## The loop")
    for s in ("rounds run: 4", "kept: 1", "dropped by metric: 1", "dropped by regression: 1", "vetoed: 1",
              "budget stops: 1", "human vetoes count as part of system C", "round 4 vetoed (diff bbbbbbbbbbbb)"):
        assert s in lp, s


def test_dev_vs_test_gap_only_at_frozen_round_and_states_no_per_round_test_scores(tree):
    lp = _section(tree().report(), "## The loop")
    assert "| 0 | 5.000 |" in lp and "| 1 | 5.500 |" in lp  # dev trajectory, accepted states only
    assert "frozen round: 1" in lp
    assert "dev mean_match at the frozen round: 5.500" in lp and "test mean_match of C: 4.960" in lp
    assert "difference (test minus dev): -0.540" in lp
    assert "No per-round test scores exist by design" in lp and "D48" in lp
    assert lp.count("4.960") == 1  # the test score appears once: at the frozen round only


def test_judge_section_names_model_annotators(tree):
    note = "judge validated against model annotators (D98)"
    assert "not human validity" in _section(tree(label_source="model").report(), "## Judge validity")
    assert note in _section(tree(label_source="model").report(), "## Judge validity")
    assert note not in _section(tree(label_source="human").report(), "## Judge validity")
    assert note not in _section(tree().report(), "## Judge validity")


def test_judge_validity_section(tree):
    jv = _section(tree().report(), "## Judge validity")
    for s in ("human-human weighted kappa (quadratic): 0.720", "judge-human Spearman: 0.610",
              "judge-human weighted kappa (quadratic): 0.580", "positives: 14", "frozen mode: array",
              "threshold: 7", "mean absolute difference 0.400", "recommend pair mode: no",
              freeze.load_frozen()["prompt_sha256"], freeze.load_frozen()["prompt_version"]):
        assert s in jv, s
    assert "RED FLAG" not in jv
    bad = _section(tree(validation={**GOOD_VALIDATION, "n_positives": 9}).report(), "## Judge validity")
    assert "RED FLAG" in bad and "n_positives" in bad


def test_integrity_section_rendered(tree):
    r = tree().report()
    assert "Experiment integrity: clean" in r
    t = tree()
    rows = _rows(t)
    _jsonl(t.log, rows + [{**rows[0], "event": "start"}])
    r = t.report()
    sec = _section(r, "## Experiment integrity: NOT CLEAN")
    assert "RED FLAG" in sec and '"event": "start"' in sec
    assert "red flags: " in r.split("## ", 1)[0]  # counted under the title, before H1


def test_limitations_and_guards(tree):
    lim = _section(tree().report(), "## Limitations")
    for s in ("10 test topics", "lower bound", "popularity", "free-tier", "single LLM", "one seed set",
              "search control found 9 of 10", "quiz post-T correct 1 of 20", "pre-T control correct 7 of 10",
              "Leak guards recorded as passed on 1 of 1 logged invocations",
              "keyword", "ARC can replay stages", "gate k = 2.0", "about 1.4 sigma", "8%",
              "C minus the other-topic null: 2.960", "not a measure of research quality"):
        assert s in lim, s
    assert "guard results not recorded" in _section(tree(guards=False).report(), "## Limitations")


def test_h2_placeholder(tree):
    r = tree().report()
    assert "H2: phase 2, not run" in r and "Task 18" in r


def test_reproducibility_section(tree):
    t = tree()
    rep = _section(t.report(), "## Reproducibility")
    for s in ("protocol hash", CFG.agent.model, CFG.judge.model, CFG.T.isoformat(), CFG.scoring_date.isoformat(),
              "seeds: 0, 1, 2", _sha(freeze.FROZEN_PATH), _sha(agreement.THRESHOLD_PATH),
              _sha(t.runs / "frozen_round.json"), _sha(loader.LOCK_PATH), _sha(loader.TOPICS_LOCK_PATH)):
        assert s in rep, s
    for row in _rows(t):
        assert json.dumps(rp._display_row(row, t.repo), sort_keys=True) in rep


def test_no_gap_text_or_abstract_in_report(tree):
    t = tree()
    r = t.report()
    r = r.replace(re.search(r"test_\w+", str(t.repo))[0], "")  # pytest's tmp dir name carries this test's name
    assert SECRET not in r and "abstract" not in r.lower() and "rationale" not in r.lower()


def test_every_number_traced_to_files(tree):
    r1 = tree().report()
    r2 = tree(mm=lambda s, ti, k: default_mm(s, ti, k) * 1.1, cost=0.5, null_other=2.5, null_restate=1.25,
              spend_total=20.0, gate_k=2.5).report()
    s1, s2 = _section(r1, "## Systems"), _section(r2, "## Systems")
    for label in ("A", "S", "C", "null: other topic", "null: restate topic"):
        assert _row(s1, label) != _row(s2, label), label
    assert _row(s2, "A")[1] == f"{4.46 * 1.1:.3f}" and _row(s2, "A")[11] == "16.50"
    assert "20.00 USD" in s2 and "gate k = 2.5" in r2
    assert _section(r1, "## H1") != _section(r2, "## H1")


def test_report_written_atomically(tree, monkeypatch):
    t = tree()
    seen = []
    real = rp.atomic_write_text
    monkeypatch.setattr(rp, "atomic_write_text", lambda p, text: (seen.append(p), real(p, text)))
    p = rp.write_report(t.runs, repo_root=t.repo)
    assert seen == [t.runs / "report.md"] == [p]
    assert p.read_text() == t.report()
    assert not [x for x in t.runs.iterdir() if x.name.endswith(".tmp")]


def test_report_cli_runs_without_network(tree, monkeypatch, capsys):
    import socket
    from navigator import report_cli

    def no_net(*a, **k):
        raise AssertionError("network used")
    monkeypatch.setattr(socket.socket, "connect", no_net)
    monkeypatch.setattr(socket, "create_connection", no_net)
    t = tree()
    assert report_cli.main(["--runs-dir", str(t.runs), "--repo-root", str(t.repo)]) == 0
    assert (t.runs / "report.md").exists() and str(t.runs / "report.md") in capsys.readouterr().out
    (t.out / "DONE.json").unlink()
    assert report_cli.main(["--runs-dir", str(t.runs), "--repo-root", str(t.repo)]) == 2
    assert "DONE.json" in capsys.readouterr().err


def test_report_has_no_emojis(tree):
    assert all(ord(c) < 0x2000 for c in tree().report())


# ---------------- fix report 1 (review I-1 to I-4, M-1, M-2, M-4 to M-7) ----------------

def test_h1_verdict_c_clearly_worse_says_lower_not_underpowered(tree):
    t = tree(mm=lambda s, ti, k: default_mm("A", ti, k) - 0.3 - 0.05 * (ti % 2) if s == "C" else default_mm(s, ti, k))
    h1 = _section(t.report(), "## H1")
    assert "Verdict: H1 not supported: C scored LOWER than A (the whole interval is below zero)." in h1
    assert "at this sample size" not in h1 and "minimum detectable effect" not in h1


def test_h1_noncomputable_says_not_computable(tree):
    from navigator.scoring.stats import Comparison
    t = tree(no_seed={("C", x) for x in TOPICS[1:]})  # one topic left: compare needs 2
    h1 = _section(t.report(), "## H1")
    assert "Verdict: H1 not computable: " in h1 and "minimum detectable effect" not in h1
    assert "H1 holds" not in h1.replace('"H1 holds if', "")
    nan = Comparison(0.1, (float("nan"), 0.5), 0.5, 10, [], None, None, "percentile")
    assert rp.h1_verdict(nan)[0] == "not computable" and rp.h1_verdict(None, "why")[0] == "not computable"
    assert rp.h1_verdict(nan._replace(ci95=(0.0, 0.4)))[0] == "underpowered"
    assert rp.h1_verdict(nan._replace(ci95=(-0.4, -0.1)))[0] == "lower"
    assert rp.h1_verdict(nan._replace(ci95=(0.1, 0.4)))[0] == "holds"


def _base(t):
    r = _rows(t)[0]
    return {k: r[k] for k in ("frozen_state_sha256", "protocol_hash", "git_head")}


def _log(t, *events):
    """Rows from (event, key) pairs; key None for rows without a unit."""
    b = _base(t)
    _jsonl(t.log, [{"event": e, **({"key": k} if k else {}), **b} for e, k in events])


K = "gaps/A/ML02/0"


def test_budget_stop_inside_unit_then_resume_is_not_flagged_not_clean(tree):
    t = tree()
    _log(t, ("start", None), ("unit_start", K), ("budget_stop", None), ("start", None), ("unit_start", K),
         ("unit_finish", K), ("done", None))
    d = t.load()
    assert d.integrity == [] and any("resume" in n and K in n for n in d.notes), d.notes
    r = t.report()
    assert "Experiment integrity: clean" in r and "Resumes" in r


def test_crash_restart_is_a_note_not_a_flag(tree):
    t = tree()
    _log(t, ("start", None), ("unit_start", K), ("start", None), ("unit_start", K), ("unit_finish", K),
         ("done", None))
    d = t.load()
    assert d.integrity == [] and any(n.startswith("NOTE: crash restart") for n in d.notes), d.notes
    assert "NOTE: crash restart" in t.report()


def test_finished_unit_restarted_is_not_clean(tree):
    t = tree()
    _log(t, ("start", None), ("unit_start", K), ("unit_finish", K), ("budget_stop", None), ("start", None),
         ("unit_start", K), ("done", None))
    assert any("finished" in x and K in x for x in t.load().integrity)
    assert "Experiment integrity: NOT CLEAN" in t.report()


def test_second_completed_run_is_not_clean(tree):
    t = tree()
    _log(t, ("start", None), ("done", None), ("start", None), ("done", None))
    assert any("completed" in x for x in t.load().integrity)


@pytest.mark.parametrize("where", ["middle", "last"])
def test_torn_row_is_not_clean(tree, where):
    t = tree()
    rows = [json.dumps(r) for r in _rows(t)]
    rows.insert(1 if where == "middle" else len(rows), '{"event": "unit_st')
    t.log.write_text("\n".join(rows) + ("\n" if where == "middle" else ""))
    assert any("does not parse" in x for x in t.load().integrity)


def test_protocol_hash_change_between_invocations_is_not_clean(tree):
    t = tree()
    b = _base(t)
    _jsonl(t.log, [{"event": "start", **b}, {"event": "budget_stop", **b},
                   {"event": "start", **{**b, "protocol_hash": "other"}}, {"event": "done", **b}])
    assert any("protocol hash" in x for x in t.load().integrity)


def test_report_has_no_absolute_paths_at_all(tree, tmp_path):
    t = tree(guards=True)
    r = t.report()
    assert '"runs_dir": "runs"' in r  # the logged runs dir, shown repo-relative
    for bad in (str(t.repo), str(t.repo.resolve()), str(Path.home()), "/Users/", str(tmp_path),
                str(tmp_path.resolve()), "/var/folders", "/private/"):
        assert bad not in r, bad
    t2, _ = _git_tree(tree)
    flags = "\n".join(t2.load().red_flags)
    assert "runs/frozen_round.json" not in flags or str(t2.repo) not in flags


def test_paths_outside_repo_shown_as_basename(tmp_path):
    assert rp._show(tmp_path / "elsewhere" / "frozen.json", tmp_path / "repo") == "<outside-repo>/frozen.json"
    assert rp._show(tmp_path / "repo" / "runs" / "x.json", tmp_path / "repo") == "runs/x.json"
    assert rp._show("relative/thing", tmp_path / "repo") == "<outside-repo>/thing"


def test_guards_row_printed_as_counts_only(tree):
    q = "post-T answered correctly (possible leak): Which QUIZSECRET method won in 2026?"
    t = tree(guard_extra=(q,))
    r = t.report()
    assert "QUIZSECRET" not in r and "possible leak" not in r
    assert "search control found 9 of 10" in r and "quiz post-T correct 1 of 20" in r


def test_dev_score_comes_from_verified_state(tree):
    t = tree()
    fr = json.loads((t.runs / "frozen_round.json").read_text())
    fr["dev_mean_match"] = 9.9  # not covered by the state sha256
    (t.runs / "frozen_round.json").write_text(json.dumps(fr))
    lp = _section(t.report(), "## The loop")
    assert "dev mean_match at the frozen round: 5.500" in lp and "9.900" not in lp


def test_rules_printed_come_from_frozen_json(tree):
    rules = {"human_positive_min": 8, "min_human_kappa": 0.75, "min_positives": 12, "min_judge_spearman": 0.55}
    t = tree(rules=rules)
    jv = _section(t.report(), "## Judge validity")
    assert ("pre-registered rules (recorded in frozen.json): human-human weighted kappa >= 0.75, positives >= 12, "
            "judge-human Spearman >= 0.55, positive = mean human score >= 8") in jv
    assert "RED FLAG" in jv and "human_human_kappa_quadratic" in jv  # 0.72 < the recorded 0.75
    assert "0.6," not in jv
    rec = json.loads(freeze.FROZEN_PATH.read_text())
    assert rp.judge_rules(rec) == rules
    del rec["rules"]
    assert rp.judge_rules(rec) == {"human_positive_min": 7, "min_human_kappa": 0.6, "min_positives": 10,
                                   "min_judge_spearman": 0.5}


def test_malformed_unit_file_blocks_with_reason(tree):
    t = tree()
    f = t.out / "scores/A" / TOPICS[0] / "seed0.json"
    rec = json.loads(f.read_text())
    del rec["scores"]
    _w(f, rec)
    with pytest.raises(rp.ReportBlocked, match="seed0"):
        t.load()


def test_head_moved_only_by_runs_commits_is_a_note_not_a_flag(tree):
    t, head = _git_tree(tree)
    _set_head(t, head)
    _git(t.repo, "add", "-f", "runs/experiment_attempts.jsonl")
    _git(t.repo, "commit", "-q", "-m", "results")
    d = t.load()
    assert not any("HEAD" in f for f in d.red_flags) and any("runs/" in n and "HEAD" in n for n in d.notes)
    (t.repo / "navigator" / "code.py").write_text("x = 1\n")
    _git(t.repo, "add", "navigator/code.py")
    _git(t.repo, "commit", "-q", "-m", "code")
    assert any("HEAD" in f for f in t.load().red_flags)


def test_cli_default_runs_dir_is_the_loop_dir():
    from navigator import experiment_cli, report_cli
    assert report_cli.RUNS_DIR == experiment_cli.RUNS_DIR == ROOT / "runs" / "loop"


COMMITTABLE = ["runs/experiment_attempts.jsonl", "runs/loop/frozen_round.json", "runs/loop/rounds.jsonl",
               "runs/loop/vetoes.jsonl", "runs/loop/protocol.json", "runs/loop/states/round-1/state.json",
               "runs/loop/states/round-1/C.yaml", "runs/loop/states/round-1/overrides/synthesis.md",
               "runs/loop/test_eval/protocol.json", "runs/loop/test_eval/DONE.json",
               "runs/loop/test_eval/scores/A/ML02/seed0.json", "runs/loop/test_eval/pools/ML02.json",
               "runs/loop/noise.json"]  # Task 21 A4
IGNORED = ["runs/loop/test_eval/gaps/A/ML02/seed0.json", "runs/loop/test_eval/arc/A/ML02/seed0/trace.jsonl",
           "runs/loop/test_eval/nulls/ML02.json", "runs/loop/test_eval/spend.json", "runs/loop/loop.lock",
           "runs/loop/evals/abc/eval.json", "runs/loop/dry/rounds.jsonl", "runs/loop/suite/cases/x.json",
           "runs/noise.json", "runs/loop/dry/noise.json", "runs/loop/noise.candidate.json",
           "runs/dry/20261122/result.json", "runs/loop/report.md", "cache/llm/x.json"]


def test_gitignore_allows_integrity_files_and_blocks_working_dirs(tmp_path):
    repo = tmp_path / "g"
    repo.mkdir()
    _git(repo, "init", "-q")
    (repo / ".gitignore").write_text((ROOT / ".gitignore").read_text())  # the REAL rules
    for p in COMMITTABLE + IGNORED:
        (repo / p).parent.mkdir(parents=True, exist_ok=True)
        (repo / p).write_text("x\n")
    for p in COMMITTABLE:
        r = subprocess.run(["git", "-C", str(repo), "check-ignore", "-q", p])
        assert r.returncode == 1, f"{p} is ignored but must be committable"
    for p in IGNORED:
        r = subprocess.run(["git", "-C", str(repo), "check-ignore", "-v", p], capture_output=True, text=True)
        assert r.returncode == 0 and not r.stdout.split("\t")[0].split(":")[-1].startswith("!"), f"{p} not ignored"
    st = subprocess.run(["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=all"],
                        capture_output=True, text=True).stdout
    listed = {ln[3:] for ln in st.splitlines()}
    assert set(COMMITTABLE) <= listed and not set(IGNORED) & listed


def test_A4_runbook_commits_noise_file_before_loop():
    rb = (ROOT / "docs/runbook.md").read_text()
    s7 = rb.index("## 7. Noise floor")
    s8 = rb.index("## 8. Loop dry run")
    assert "git add runs/loop/noise.json" in rb[s7:s8]
    s10 = rb.index("## 10.")
    assert "runs/loop/noise.json" in rb[s10:rb.index("## 11.")]


def test_C1_report_shows_no_candidate_gaps_apart_from_failed(tree):
    sy = _section(tree().report(), "## Systems")
    line = next(x for x in sy.splitlines() if x.startswith("- ok gaps with no candidates"))
    assert "apart from n_failed" in line and "A not recorded" in line  # fixture Scores predate the field


def test_I5_report_counts_replay_unavailable_drops(tree):
    rows = [{"round": 1, "step": "done", "outcome": "kept", "reasons": ["all checks passed and human approved"]},
            {"round": 2, "step": "done", "outcome": "dropped", "reasons": ["regression replay unavailable"]},
            {"round": 3, "step": "done", "outcome": "dropped", "reasons": ["regression replay unavailable"]},
            {"round": 4, "step": "done", "outcome": "dropped", "reasons": ["regression tests failed"]}]
    lp = _section(tree(rounds=rows).report(), "## The loop")
    assert "dropped by regression: 3" in lp
    assert "dropped because the regression replay was unavailable: 2" in lp


def test_nondefault_sources_unit_is_a_red_flag(tree):
    t = tree()
    f = t.out / "gaps/A" / TOPICS[0] / "seed0.json"
    f.write_text(json.dumps({**json.loads(f.read_text()), "nondefault_sources": True, "search_sources": ["arxiv"]}))
    assert any("NON-DEFAULT SEARCH SOURCES" in x and f"A/{TOPICS[0]}/seed0" in x for x in t.load().red_flags)


def test_legacy_experiment_with_b_still_loads_and_b_is_omitted(tree, monkeypatch):
    monkeypatch.setattr(__import__(__name__, fromlist=["x"]), "SYSTEMS", ["A", "S", "B", "C"])
    r = tree().report()
    assert "B omitted: ARC wrote zero lessons in stages 1-8 on 5 dry topics (D83, measured), so B equals A" in r
    assert not any(x.startswith("| B |") for x in r.splitlines()) and "C minus B" not in r


def test_loop_section_prints_ledger_table(tmp_path):
    from navigator.loop.ledger import LedgerRow, append_row
    from navigator.report import _ledger

    class D:
        runs_dir = tmp_path

    assert _ledger(D) == []
    append_row(tmp_path / "ledger.jsonl", LedgerRow(round=2, direction="a|b", path="p", diff_sha256="x", kept=True,
                                                    reasons=[], gain=0.25))
    assert "| 2 | a/b | yes | 0.250 |" in _ledger(D)


def test_real_label_section_absent_present_malformed(tmp_path):
    from navigator.report import _real_label

    class D:
        runs_dir = tmp_path

    assert _real_label(D) == ["real-label track not run"]
    (tmp_path / "reallabel.json").write_text(json.dumps({
        "A": {"synergy": {"Nagtegaal": {"recall": 0.9, "precision": None, "work_saved": 0.5, "n": 10}},
              "scifact": {"accuracy": 0.7, "support_recall": None, "n": 20}}}))
    txt = "\n".join(_real_label(D))
    assert "| A | Nagtegaal | 0.900 | n/a | 0.500 | 10 |" in txt and "| A | 0.700 | n/a | 20 |" in txt
    assert "SYNERGY is mostly medical and not time-split" in txt
    assert "optional guard is on (off by default)" in txt
    for bad in ("{not json", "[1]", json.dumps({"A": {"synergy": 3}})):
        (tmp_path / "reallabel.json").write_text(bad)
        assert "unreadable" in "\n".join(_real_label(D))
