import importlib.util
import json
import subprocess
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location("health_check", Path(__file__).parents[1] / "scripts" / "health_check.py")
hc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(hc)

KEY = "sk-fake-SECRET-value-123456"


def _w(p: Path, text: str) -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)
    return p


def test_cost_sums_thresholds_and_tolerates_malformed(tmp_path):
    _w(tmp_path / "a" / "spend.json", json.dumps({"total_usd": 3.0}))
    _w(tmp_path / "b" / "spend.json", json.dumps({"total_usd": 3.0}))
    _w(tmp_path / "c" / "spend.json", "{not json")
    caps = {"total_usd": 100.0}
    r = hc.check_cost(tmp_path, 5.0, 25.0, caps)
    assert r["status"] == "WARN" and r["data"]["total_usd"] == 6.0 and len(r["data"]["files"]) == 3
    assert hc.check_cost(tmp_path, 10.0, 25.0, caps)["status"] == "OK"
    assert hc.check_cost(tmp_path, 1.0, 5.0, caps)["status"] == "FAIL"
    assert hc.check_cost(tmp_path, 50.0, 90.0, {"total_usd": 2.0})["status"] == "WARN"  # over a configured cap
    _w(tmp_path / "d" / "spend.json", json.dumps({"total_usd": 5.0}))
    only = tmp_path / "d"
    assert hc.check_cost(only, 50.0, 90.0, {"per_run_usd": 1.0, "total_usd": 40.0})["status"] == "OK"


def _contract_repo(tmp_path, frozen: bool, tamper: bool = False):
    sc = tmp_path / "scoring"
    for n, t in (("judge_prompt.txt", "# judge_prompt v2\n"), ("judge.py", "j"), ("matcher.py", "m")):
        _w(sc / n, t)
    sha = hc.freeze.sha256_file
    rec = {"prompt_sha256": sha(sc / "judge_prompt.txt"), "judge_py_sha256": sha(sc / "judge.py"),
           "matcher_py_sha256": "0" * 64 if tamper else sha(sc / "matcher.py")}
    if frozen:
        _w(sc / "frozen.json", json.dumps(rec))
    return sc


def test_drift_before_and_after_freeze(tmp_path):
    sc = _contract_repo(tmp_path, frozen=False)
    loop = tmp_path / "loop"
    _w(loop / "dev_baseline" / "protocol.json", json.dumps({"judge_prompt_sha256": "x" * 64}))
    r = hc.check_contract_drift(sc, loop)
    assert r["status"] == "WARN" and "rescored" in " ".join(r["detail"])
    assert hc.check_contract_drift(sc, tmp_path / "none")["status"] == "OK"
    sc2 = _contract_repo(tmp_path / "ok", frozen=True)
    assert hc.check_contract_drift(sc2, loop)["status"] == "WARN"  # matches frozen, baseline differs
    assert hc.check_contract_drift(sc2, tmp_path / "none")["status"] == "OK"
    sc3 = _contract_repo(tmp_path / "bad", frozen=True, tamper=True)
    assert hc.check_contract_drift(sc3, tmp_path / "none")["status"] == "FAIL"


def _git(repo, *a):
    subprocess.run(["git", *a], cwd=repo, check=True, capture_output=True)


def test_git_drift(tmp_path):
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "config", "user.email", "t@t")
    _git(tmp_path, "config", "user.name", "t")
    for f in ("navigator/config/base.yaml", "navigator/scoring/threshold.json", "a.py"):
        _w(tmp_path / f, "1")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-qm", "x")
    assert hc.check_git(tmp_path)["status"] == "OK"
    (tmp_path / "navigator/config/base.yaml").write_text("2")
    r = hc.check_git(tmp_path)
    assert r["status"] == "WARN" and "base.yaml" in " ".join(r["detail"])
    (tmp_path / "navigator/scoring/threshold.json").write_text("2")
    assert hc.check_git(tmp_path)["status"] == "FAIL"


def test_config_sanity(tmp_path):
    good = _w(tmp_path / "g.yaml", "T: 2025-08-01\nscoring_date: 2026-11-01\nagent: {provider: groq, model: m, training_cutoff: 2024-06-01}\n"
              "judge: {provider: anthropic, model: j, training_cutoff: 2026-06-01}\n"
              "budgets: {per_run_usd: 1, per_round_usd: 2, total_usd: 3}\n")
    r = hc.check_config(good)
    assert r["status"] == "OK" and r["data"]["agent"] == "groq/m"
    assert hc.check_config(_w(tmp_path / "b.yaml", "T: nope"))["status"] == "FAIL"


def test_progress(tmp_path):
    base = tmp_path / "dev_baseline"
    _w(base / "protocol.json", json.dumps({"topics": ["T1", "T2"], "seeds": [0, 1], "systems": ["A", "S"]}))
    for s in ("seed0", "seed1"):
        _w(base / "gaps" / "A" / "T1" / f"{s}.json", "{}")
    _w(base / "scores" / "A" / "T1" / "seed0.json", "{}")
    _w(base / "arc" / "A" / "T1" / "seed0" / "result.json", "{}")
    r = hc.check_progress(base)
    assert r["data"]["A"] == {"expected": 4, "gaps": 2, "scores": 1, "arc": 1}
    assert "1 of 4 scored" in " ".join(r["detail"]) and r["data"]["done"] is False
    _w(base / "DONE.json", "{}")
    assert hc.check_progress(base)["data"]["done"] is True


def test_stale_lock(tmp_path):
    loop = tmp_path / "loop"
    _w(loop / "loop.lock", json.dumps({"pid": 2**30}))
    r = hc.check_locks(loop, docker_names=[], procs=[])
    assert r["status"] == "WARN" and "--break-lock" in " ".join(r["detail"])
    _w(loop / "loop.lock", json.dumps({"pid": __import__("os").getpid()}))
    assert hc.check_locks(loop, docker_names=[], procs=[])["status"] == "OK"
    _w(loop / "loop.lock", "{}")
    r = hc.check_locks(loop, docker_names=[], procs=[])
    assert r["status"] == "WARN" and "unreadable lock" in " ".join(r["detail"])
    r = hc.check_locks(tmp_path / "x", docker_names=["nav-1", "other", "search-proxy-2"], procs=[])
    assert r["status"] == "WARN" and "nav-1" in " ".join(r["detail"]) and "other" not in " ".join(r["detail"])


def test_secret_scan_hit_never_prints_value(tmp_path):
    env = _w(tmp_path / ".env", f"GROQ_API_KEY={KEY}\nANTHROPIC_API_KEY=\n")
    env.chmod(0o600)
    runs = tmp_path / "runs"
    _w(runs / "ok.log", "nothing here")
    assert hc.check_secrets(env, runs, tracked=False)["status"] == "OK"
    _w(runs / "sub" / "leak.log", f"Authorization: Bearer {KEY}")
    r = hc.check_secrets(env, runs, tracked=False)
    out = json.dumps(r)
    assert r["status"] == "FAIL" and "GROQ_API_KEY" in out and "leak.log" in out and KEY not in out
    env.chmod(0o644)
    assert hc.check_secrets(env, tmp_path / "empty", tracked=True)["status"] == "WARN"


def test_secret_scan_coverage_and_counts(tmp_path):
    env = _w(tmp_path / ".env", f"GROQ_API_KEY={KEY}\n")
    env.chmod(0o600)
    repo, runs = tmp_path / "repo", tmp_path / "repo" / "runs"
    _w(runs / "a.log", "clean")
    (runs / "c.sqlite").write_bytes(b"\0\0")
    _w(repo / "cache" / "x.txt", "clean")
    _w(repo / "sub" / "app.log", "clean")
    _w(repo / ".venv" / "skip.log", KEY)
    r = hc.check_secrets(env, runs, False, repo)
    assert r["status"] == "OK" and r["data"]["scanned"] == 3 and r["data"]["skipped"] == 1
    assert ".sqlite" in " ".join(r["detail"]) and "NOT checked" in " ".join(r["detail"])
    _w(repo / "sub" / "leak.log", KEY)
    _w(repo / "cache" / "leak.txt", KEY)
    r = hc.check_secrets(env, runs, False, repo)
    assert r["status"] == "FAIL" and len(r["data"]["hits"]) == 2 and KEY not in json.dumps(r)


def test_model_label_safety(tmp_path):
    sc = tmp_path / "scoring"
    lab = tmp_path / "labeling"
    f = _w(lab / "labels_model-x.jsonl", json.dumps({"pair_id": "p", "labeler": "model-x", "score": 5}))
    g = _w(lab / "labels_amy.jsonl", json.dumps({"pair_id": "p", "labeler": "amy", "score": 5}))
    assert hc.check_model_labels(sc, lab)["status"] == "OK"  # nothing frozen
    _w(sc / "frozen.json", json.dumps({"files": {"labels_a": hc.freeze.sha256_file(g)}}))
    assert hc.check_model_labels(sc, lab)["status"] == "OK"
    _w(sc / "frozen.json", json.dumps({"files": {"labels_a": hc.freeze.sha256_file(f)}}))
    assert hc.check_model_labels(sc, lab)["status"] == "FAIL"
    bad = lab / "labels_bad.jsonl"
    bad.write_bytes(b'{"labeler": \xff\xfe\n{oops')
    _w(sc / "frozen.json", json.dumps({"files": {"a": hc.freeze.sha256_file(bad)}}))
    r = hc.check_model_labels(sc, lab)
    assert r["status"] == "OK" and r["data"]["unreadable"] == 1
    _w(sc / "frozen.json", json.dumps({"files": {"labels_a": hc.freeze.sha256_file(f)}}))
    p = _w(lab / "pilot" / "labels_amy.jsonl", json.dumps({"pair_id": "q", "labeler": "amy", "score": 4}))
    _w(sc / "frozen.json", json.dumps({"files": {"labels_a": hc.freeze.sha256_file(p)}}))
    assert hc.check_model_labels(sc, lab)["status"] == "FAIL"


def test_docs_and_disk(tmp_path):
    _w(tmp_path / "tests" / "t.py", "def test_a(): pass\ndef test_b(): pass\n")
    _w(tmp_path / "docs" / "results-log.md", "Tests: 1476 passed, 1 skipped\n")
    _w(tmp_path / "decisions.md", "## D9. x\n## D87. y\n## D10. z\n")
    _w(tmp_path / "error.md", "## E-L9 (d): a\n## E-L13 (d): b\n")
    r = hc.check_docs(tmp_path)
    assert r["status"] == "INFO" and r["data"] == {"tests_counted": 2, "tests_logged": 1476, "last_d": 87, "last_el": 13}
    d = hc.check_disk(tmp_path, min_free_gb=10**9)
    assert d["status"] == "WARN"
    assert hc.check_disk(tmp_path, min_free_gb=0)["status"] == "OK"


def test_exit_codes_and_json(tmp_path, capsys):
    assert hc.exit_code([{"status": "OK"}, {"status": "WARN"}]) == 0
    assert hc.exit_code([{"status": "OK"}, {"status": "FAIL"}]) == 1
    with pytest.raises(SystemExit) as e:
        hc.main(["--bogus"])
    assert e.value.code == 2
    env = _w(tmp_path / "fake.env", f"GROQ_API_KEY={KEY}\n")
    env.chmod(0o600)
    _w(tmp_path / "runs" / "leak.log", KEY)
    for extra in ([], ["--json"]):
        code = hc.main([*extra, "--runs-dir", str(tmp_path / "runs"), "--env", str(env)])
        text = capsys.readouterr().out
        assert code == 1 and KEY not in text and "GROQ_API_KEY" in text
    assert {"verdict", "checks"} <= set(json.loads(text))


def test_model_labels_recorded_freeze_warns(tmp_path):
    sc, lab = tmp_path / "scoring", tmp_path / "labeling"
    f = _w(lab / "labels_model-x.jsonl", json.dumps({"pair_id": "p", "labeler": "model-x", "score": 5}))
    h = hc.freeze.sha256_file(f)
    _w(sc / "frozen.json", json.dumps({"files": {"a": h}}))
    assert hc.check_model_labels(sc, lab)["status"] == "FAIL"  # unrecorded model freeze
    _w(sc / "frozen.json", json.dumps({"files": {"a": h}, "label_source": "model"}))
    r = hc.check_model_labels(sc, lab)
    assert r["status"] == "WARN" and any("D98" in d for d in r["detail"])
    p = _w(lab / "pilot" / "labels_model-y.jsonl", json.dumps({"pair_id": "q", "labeler": "model-y", "score": 4}))
    _w(sc / "frozen.json", json.dumps({"files": {"a": hc.freeze.sha256_file(p)}, "label_source": "model"}))
    assert hc.check_model_labels(sc, lab)["status"] == "FAIL"  # pilot always fails
