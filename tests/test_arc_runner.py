"""ARC phase-1 runner, tested against a stub ARC launcher (no Docker, no network, no real LLM)."""
import json
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from tests.conftest import write_store
import yaml

from navigator.config.loader import Budgets, ShimConfig, load_config
from navigator.isolation.container import ExitInfo
from navigator.llm import LLM, SpendTracker
from navigator.loop.trace import load_trace
from navigator.systems import arc_runner, factory
from navigator.systems.arc_runner import LeakRisk, check_no_leak, parse_gaps, run_phase1

ROOT = Path(__file__).resolve().parent.parent
CFG = load_config(ROOT / "navigator/config/base.yaml")
NAMES = {n: i for i, n in arc_runner.STAGE_NAMES.items()}


def paper(i, published="2024-01-0{}"):
    return {"id": f"p{i}", "title": f"Title {i}", "abstract": "a", "published": published.format(i % 9 + 1),
            "source": "openalex", "doi": None}


def gaps_json(n, reverse=False):
    items = [{"rank": r, "text": f"gap {r}"} for r in range(1, n + 1)]
    return json.dumps(items[::-1] if reverse else items)


class Transport:
    def __init__(self, reply="ok"):
        self.calls, self.reply = [], reply

    def __call__(self, spec, system, user, seed, params):
        self.calls.append((system, user))
        return (self.reply() if callable(self.reply) else self.reply), 100, 50, "stop"


def make_agent(transport=None, budgets=None, limiter=None):
    t = transport or Transport()
    tracker = SpendTracker(budgets or CFG.budgets)
    llm = LLM(CFG.agent, tracker=tracker, transport=t, sleep=lambda s: None, limiter=limiter)
    return factory.Agent(llm=llm, limiter=limiter, tracker=tracker), t


def cfg(**shim):
    return CFG.model_copy(update={"shim": ShimConfig(host="127.0.0.1", port=0, **shim)})


def shim_post(port, content="hi"):
    body = json.dumps({"model": CFG.agent.model, "messages": [{"role": "user", "content": content}]}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, dict(r.headers)
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers)


class StubArc:
    """Fake ARC container: writes stage dirs, logs papers as the proxy would, optionally calls the shim."""

    def __init__(self, hyps=None, papers=None, novelty=None, extra_candidate=None, on_stage=None):
        self.hyps = gaps_json(3) if hyps is None else hyps
        self.papers = [paper(1), paper(2), paper(3)] if papers is None else papers
        self.novelty = novelty or []
        self.extra_candidate, self.on_stage = extra_candidate, on_stage
        self.calls: list[dict] = []
        self.killed: list[str] = []
        self.kill_event = threading.Event()

    def kill(self, tag):
        self.killed.append(tag)
        self.kill_event.set()

    def __call__(self, cmd, workdir, *, tag, proxy_log_dir, shim_port, timeout_s, run_label):
        stage = NAMES[cmd[cmd.index("--from-stage") + 1]]
        self.run_label = run_label
        evo = sorted(p.name for p in (workdir / "evolution").glob("*.jsonl"))
        lessons = [ln for p in (workdir / "evolution").glob("*.jsonl") for ln in p.read_text().splitlines() if ln]
        self.calls.append({"stage": stage, "cmd": cmd, "evo": evo, "lessons": lessons, "tag": tag})
        self.kill_event.clear()
        if self.on_stage and (r := self.on_stage(stage, self, shim_port, workdir)) is not None:
            return r
        d = workdir / f"stage-{stage:02d}"
        d.mkdir(exist_ok=True)
        log = proxy_log_dir / "proxy.jsonl"
        if stage == 4:
            with log.open("a") as f:
                f.write(json.dumps({"q": "topic", "limit": 20, "papers": self.papers}) + "\n")
            rows = [{"paper_id": p["id"], "title": p["title"]} for p in self.papers]
            if self.extra_candidate:
                rows.append(self.extra_candidate)
            (d / "candidates.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        elif stage == 5:
            (d / "shortlist.jsonl").write_text(json.dumps({"paper_id": "p2", "title": "T2", "abstract": "long",
                                                           "doi": "10.1/x", "keep_reason": "r"}) + "\n\n")
        elif stage == 8:
            (d / "hypotheses.md").write_text(self.hyps)
            if self.novelty:
                with log.open("a") as f:
                    f.write(json.dumps({"q": "novelty", "limit": 20, "papers": self.novelty}) + "\n")
        else:
            (d / "out.md").write_text("x")
        with (workdir / "evolution" / "lessons.jsonl").open("a") as f:  # ARC writes lessons after each launch
            f.write('{"text": "written by ARC"}\n')
        return ExitInfo(0, False, "", "")


class FakeDocker:
    """Records docker CLI calls; `ps` answers come from self.ps[filter] (newline-separated ids)."""

    def __init__(self, ps=None, log=None):
        self.calls, self.ps, self.log = [], ps or {}, log if log is not None else []

    def __call__(self, *args):
        self.calls.append(list(args))
        self.log.append(("docker", list(args)))
        out = ""
        if args[:2] == ("ps", "-aq"):
            out = self.ps.get(args[3], "")
        return type("R", (), {"returncode": 0, "stdout": out, "stderr": ""})()

    def removed(self):
        return [c[2:] for c in self.calls if c[:2] == ["rm", "-f"]]


def run(stub, tmp_path, system="A", agent=None, **kw):
    agent = agent or make_agent()[0]
    return run_phase1(system, "graph neural nets", 0, tmp_path / "run", cfg=kw.pop("cfg", cfg()), agent=agent,
                      launch=stub, kill=stub.kill, poll_s=kw.pop("poll_s", 0.01), docker=kw.pop("docker", FakeDocker()), **kw)


@pytest.fixture(autouse=True)
def seed_dir(tmp_path, monkeypatch):
    d = tmp_path / "dev_seed"
    d.mkdir()
    write_store(d, '{"timestamp": "2020-01-01T00:00:00+00:00", "text": "dev lesson"}\n')
    monkeypatch.setattr("navigator.isolation.snapshot.DEV_SEED", d)
    ov = tmp_path / "overrides"
    ov.mkdir()
    monkeypatch.setattr(arc_runner, "OVERRIDES_DIR", ov)
    return d


# ---- gaps ----

def test_returns_at_most_10_gaps_ranked(tmp_path):
    r = run(StubArc(hyps=gaps_json(12, reverse=True)), tmp_path)
    assert [g.rank for g in r.gaps] == list(range(1, 11))
    assert [g.text for g in r.gaps] == [f"gap {i}" for i in range(1, 11)]  # sorted by the model's rank


def test_fewer_than_10_not_padded(tmp_path):
    r = run(StubArc(hyps=gaps_json(3)), tmp_path)
    assert [g.text for g in r.gaps] == ["gap 1", "gap 2", "gap 3"]
    assert r.n_dropped == 0


def test_duplicate_and_empty_gaps_dropped_and_counted(tmp_path):
    hyps = "Here you go:\n```json\n" + json.dumps([
        {"rank": 1, "text": "Gap A"}, {"rank": 2, "text": "  gap   a "}, {"rank": 3, "text": ""},
        {"rank": 4, "text": "   "}, {"rank": 5, "text": "Gap B"}]) + "\n```\n"
    r = run(StubArc(hyps=hyps), tmp_path)
    assert [(g.rank, g.text) for g in r.gaps] == [(1, "Gap A"), (2, "Gap B")]
    assert r.n_dropped == 3


def test_parse_gaps_accepts_object_with_gaps_key():
    gaps, dropped = parse_gaps('{"gaps": [{"rank": 2, "text": "b"}, {"rank": 1, "text": "a"}]}')
    assert [g.text for g in gaps] == ["a", "b"] and dropped == 0


def test_gap_parser_retries_once_then_zero_gaps(tmp_path):
    agent, t = make_agent(Transport(reply="still not json"))
    r = run(StubArc(hyps="1. some prose gap\n2. another"), tmp_path, agent=agent)
    assert r.gaps == [] and r.parse_ok is False
    assert len(t.calls) == 1  # exactly one repair call, never a second
    assert "some prose gap" in t.calls[0][1]
    assert all(x.inputs["topic"] == "graph neural nets" for x in load_trace(tmp_path / "run"))  # repair record too


def test_gap_parser_repair_success_is_used(tmp_path):
    agent, t = make_agent(Transport(reply=gaps_json(2)))
    r = run(StubArc(hyps="prose"), tmp_path, agent=agent)
    assert [g.text for g in r.gaps] == ["gap 1", "gap 2"] and r.parse_ok and len(t.calls) == 1


# ---- stages, resume, traces ----

def test_run_phase1_stops_after_stage_8(tmp_path):
    stub = StubArc()
    run(stub, tmp_path)
    assert [c["stage"] for c in stub.calls] == list(range(1, 9))
    for c in stub.calls:
        cmd = c["cmd"]
        assert cmd[cmd.index("--to-stage") + 1] == cmd[cmd.index("--from-stage") + 1]
        assert NAMES[cmd[cmd.index("--to-stage") + 1]] <= 8


def test_resume_skips_completed_stages(tmp_path):
    def crash(stage, stub, port, wd):
        if stage == 5:
            raise RuntimeError("host crashed")
    stub = StubArc(on_stage=crash)
    with pytest.raises(RuntimeError):
        run(stub, tmp_path)
    assert [c["stage"] for c in stub.calls] == [1, 2, 3, 4, 5]
    stub2 = StubArc()
    run(stub2, tmp_path)
    assert [c["stage"] for c in stub2.calls] == [5, 6, 7, 8]
    stub3 = StubArc()
    agent, t = make_agent()
    r = run(stub3, tmp_path, agent=agent)
    assert stub3.calls == [] and t.calls == [] and len(r.gaps) == 3  # finished run: nothing relaunched or spent


def test_resume_after_crash_mid_stage_tracer_loads_cleanly(tmp_path):
    def crash(stage, stub, port, wd):
        if stage == 3:
            with (tmp_path / "run" / "trace.jsonl").open("a") as f:
                f.write('{"stage": 3, "inp')  # half-written record
            raise KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        run(StubArc(on_stage=crash), tmp_path)
    run(StubArc(), tmp_path)
    stages = [t.stage for t in load_trace(tmp_path / "run")]
    assert stages == list(range(1, 9))


def test_resume_refuses_other_identity(tmp_path):
    def crash(stage, *a):
        if stage == 2:
            raise RuntimeError
    with pytest.raises(RuntimeError):
        run(StubArc(on_stage=crash), tmp_path)
    with pytest.raises(ValueError, match="checkpoint"):
        run(StubArc(), tmp_path, system="B")


def test_stage_traces_written(tmp_path):
    def llm_at_2(stage, stub, port, wd):
        if stage == 2:
            assert shim_post(port)[0] == 200
    agent, t = make_agent()
    run(StubArc(on_stage=llm_at_2), tmp_path, agent=agent)
    tr = {x.stage: x for x in load_trace(tmp_path / "run")}
    assert sorted(tr) == list(range(1, 9))
    assert [c["kind"] for c in tr[2].tool_calls] == ["llm"] and tr[2].cost_usd > 0
    assert tr[4].tool_calls[0]["kind"] == "search" and tr[4].tool_calls[0]["ids"] == ["p1", "p2", "p3"]
    assert "candidates.jsonl" in tr[4].outputs["files"]
    assert all(x.inputs["topic"] == "graph neural nets" for x in load_trace(tmp_path / "run"))  # evals check it
    assert tr[5].outputs["shortlist"] == [{"paper_id": "p2", "title": "T2", "doi": "10.1/x", "arxiv_id": None}]
    assert len(t.calls) == 1


def test_stage_failure_raises_and_keeps_checkpoint(tmp_path):
    stub = StubArc(on_stage=lambda s, *a: ExitInfo(1, False, "", "boom") if s == 6 else None)
    with pytest.raises(arc_runner.ArcStageFailed):
        run(stub, tmp_path)
    ck = json.loads((tmp_path / "run" / "checkpoint.json").read_text())
    assert ck["completed"] == [1, 2, 3, 4, 5]


# ---- retrieved and leak guard ----

def test_retrieved_matches_proxy_log(tmp_path):
    stub = StubArc(papers=[paper(1), paper(2), paper(3)], novelty=[paper(2), paper(7)])
    r = run(stub, tmp_path)
    assert [p.id for p in r.retrieved] == ["p1", "p2", "p3", "p7"]
    log = [json.loads(ln) for ln in (tmp_path / "run" / "proxy" / "proxy.jsonl").read_text().splitlines()]
    assert {p.id for p in r.retrieved} == {p["id"] for e in log for p in e["papers"]}


def test_leak_risk_when_paper_enters_outside_proxy(tmp_path):
    stub = StubArc(extra_candidate={"id": "seminal-vaswani2017", "title": "Attention Is All You Need",
                                    "source": "seminal_library"})
    with pytest.raises(LeakRisk):
        run(stub, tmp_path)
    assert max(c["stage"] for c in stub.calls) == 4  # fails closed right after stage 4


def test_leak_risk_when_logged_id_has_other_title(tmp_path):
    stub = StubArc(extra_candidate={"paper_id": "p1", "title": "Invented title"})
    with pytest.raises(LeakRisk):
        run(stub, tmp_path)


def test_entry_patches_route_search_and_neutralise_seminal(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "vendor/AutoResearchClaw"))
    import researchclaw.data as d
    import researchclaw.literature as lit
    import researchclaw.literature.search as s
    for mod, name in ((s, "search_papers"), (s, "search_papers_multi_query"), (lit, "search_papers"),
                      (d, "load_seminal_papers")):
        monkeypatch.setattr(mod, name, getattr(mod, name))  # restored after the test
    from navigator.systems import arc_entry
    seen = []

    def fetch(q, limit):
        seen.append((q, limit))
        return [paper(1), paper(2)] if q == "a" else [paper(2)]
    arc_entry.install_patches(fetch)
    assert d.load_seminal_papers("transformer attention") == []
    out = s.search_papers_multi_query(["a", "b"], limit_per_query=5, sources=["arxiv"], year_min=2020)
    assert [p.paper_id for p in out] == ["p1", "p2"] and out[0].year == 2024
    assert seen == [("a", 5), ("b", 5)]
    assert lit.search_papers is s.search_papers


def _patched(monkeypatch, fetch, tmp_path):
    monkeypatch.syspath_prepend(str(ROOT / "vendor/AutoResearchClaw"))
    import researchclaw.data as d
    import researchclaw.literature as lit
    import researchclaw.literature.search as s
    for mod, name in ((s, "search_papers"), (s, "search_papers_multi_query"), (lit, "search_papers"),
                      (d, "load_seminal_papers")):
        monkeypatch.setattr(mod, name, getattr(mod, name))
    from navigator.systems import arc_entry
    skips = tmp_path / "search_skips.jsonl"
    arc_entry.install_patches(fetch, skip_log=skips)
    return s, skips


def _http(code):
    import urllib.error
    return urllib.error.HTTPError("http://search-proxy/search", code, "x", {}, None)


def _rows(p):
    return [json.loads(ln) for ln in p.read_text().splitlines()] if p.exists() else []


def test_entry_skips_failed_queries_records_them_and_keeps_papers(monkeypatch, tmp_path):
    # E-L2: one proxy 502 (a source error) used to discard every paper, so ARC fell back to placeholders
    calls = []

    def flaky(q, limit):
        calls.append(q)
        if q == "bad":
            raise _http(502)
        return [paper(1)]
    s, skips = _patched(monkeypatch, flaky, tmp_path)
    assert [p.paper_id for p in s.search_papers_multi_query(["a", "bad", "c"], limit_per_query=5)] == ["p1"]
    assert calls == ["a", "bad", "c"]  # a failed query does not stop the later ones
    (row,) = _rows(skips)  # durable record under the run dir, not only stderr
    assert row["q"] == "bad" and "502" in row["error"] and row["ts"]


@pytest.mark.parametrize("n,ok,raises", [(5, 3, False), (5, 2, True), (4, 2, False), (4, 1, True), (2, 1, False),
                                         (1, 0, True), (3, 2, False), (3, 1, True)])
def test_entry_needs_ceil_half_of_the_queries_to_succeed(monkeypatch, tmp_path, n, ok, raises):
    qs = [f"q{i}" for i in range(n)]
    good = set(qs[:ok])

    def fetch(q, limit):
        if q not in good:
            raise OSError("connection refused")
        return [paper(1)]
    s, skips = _patched(monkeypatch, fetch, tmp_path)
    if raises:
        with pytest.raises(OSError):
            s.search_papers_multi_query(qs, limit_per_query=5)
    else:
        assert s.search_papers_multi_query(qs, limit_per_query=5)
    assert len(_rows(skips)) == n - ok  # skips are recorded even when the call then raises


def test_entry_stops_querying_once_quorum_is_impossible_and_leaves_a_marker(monkeypatch, tmp_path):
    # E-L4: 30 queries, 11 ok then 19 x 429-502; the old patch kept issuing queries (~60 s each) after the quorum was lost
    calls = []

    def fetch(q, limit):
        calls.append(q)
        if int(q[1:]) >= 11:
            raise _http(502)
        return [paper(1)]
    s, skips = _patched(monkeypatch, fetch, tmp_path)
    with pytest.raises(OSError):
        s.search_papers_multi_query([f"q{i}" for i in range(30)], limit_per_query=5)
    assert len(calls) == 11 + 16  # 16th failure exceeds 30 - 15
    assert json.loads((tmp_path / "search_aborted.json").read_text()) == {"queries": 30, "failed": 16}


def test_host_raises_search_aborted_from_the_marker(tmp_path):
    from navigator.systems.arc_runner import SearchAborted, check_search_quorum
    check_search_quorum(tmp_path)  # no marker: fine
    (tmp_path / "search_aborted.json").write_text('{"queries": 30, "failed": 16}')
    with pytest.raises(SearchAborted, match="16 of 30"):
        check_search_quorum(tmp_path)


def test_entry_never_swallows_a_proxy_deny_or_a_non_io_error(monkeypatch, tmp_path):
    def fetch(q, limit):
        if q == "deny":
            raise _http(403)
        if q == "json":
            raise ValueError("not json")
        return [paper(1)]
    s, skips = _patched(monkeypatch, fetch, tmp_path)
    import urllib.error
    with pytest.raises(urllib.error.HTTPError):
        s.search_papers_multi_query(["a", "deny", "c"], limit_per_query=5)
    with pytest.raises(ValueError):
        s.search_papers_multi_query(["a", "json", "c"], limit_per_query=5)
    assert _rows(skips) == []


def test_entry_single_query_search_failure_still_raises(monkeypatch, tmp_path):
    def fetch(q, limit):
        raise _http(502)
    s, skips = _patched(monkeypatch, fetch, tmp_path)
    with pytest.raises(OSError):  # stage 8's novelty check calls search_papers: never a silent empty result
        s.search_papers("q", limit=3)


def test_host_reports_skipped_queries_as_degraded_retrieval(tmp_path):
    from navigator.systems.arc_runner import _finish, skipped_queries
    snap, log = tmp_path / "snap", tmp_path / "proxy.jsonl"
    snap.mkdir()
    log.write_text(json.dumps({"q": "x", "limit": 5, "error": "502", "source": "arxiv", "ts": "t"}) + "\n"
                   + json.dumps({"q": "y", "limit": 5, "papers": [paper(1)]}) + "\n")
    assert skipped_queries(snap) == []
    res = _finish(snap, log, None, None, "t")  # no stage-08 file: nothing parsed, no agent call
    assert [p.id for p in res.retrieved] == ["p1"] and res.degraded_retrieval is False  # error rows are not papers
    (snap / "search_skips.jsonl").write_text(json.dumps({"q": "bad", "error": "502", "ts": "t"}) + "\n"
                                             + json.dumps({"q": "bad", "error": "502", "ts": "t"}) + "\n")
    assert skipped_queries(snap) == ["bad"]
    res = _finish(snap, log, None, None, "t")
    assert res.degraded_retrieval is True and res.skipped_queries == ["bad"]


def test_no_leak_check_tolerates_error_rows_in_the_proxy_log(tmp_path):
    snap, log = tmp_path / "snap", tmp_path / "proxy.jsonl"
    (snap / "stage-04").mkdir(parents=True)
    log.write_text(json.dumps({"q": "x", "limit": 5, "error": "502"}) + "\n"
                   + json.dumps({"q": "y", "limit": 5, "papers": [{"id": "p1", "title": "Title 1"}]}) + "\n")
    (snap / "stage-04" / "candidates.jsonl").write_text(json.dumps({"id": "p1", "title": "Title 1"}) + "\n")
    check_no_leak(snap, log, required=True)


# ---- lessons, configs, overrides ----

def _lessons_test(tmp_path, system):
    stub = StubArc()
    run(stub, tmp_path, system=system)
    return stub


def test_A_lessons_off_B_on(tmp_path):
    a = _lessons_test(tmp_path / "a", "A")
    assert all(c["lessons"] == [] for c in a.calls)  # ARC's own end-of-launch lessons are reset each stage
    b = _lessons_test(tmp_path / "b", "B")
    for c in b.calls:
        assert len(c["lessons"]) == 1 and "dev lesson" in c["lessons"][0]


@pytest.mark.parametrize("system", ["A", "B", "C"])
def test_launch_command_uses_output_work(tmp_path, system):
    stub = _lessons_test(tmp_path, system)
    for c in stub.calls:
        cmd = c["cmd"]
        assert cmd[cmd.index("--output") + 1] == "/work"
        assert cmd[cmd.index("--config") + 1] == "/work/arc_config.yaml"
        assert "--auto-approve" in cmd and "--skip-preflight" in cmd


def _snap_cfg(tmp_path):
    snap = next(p for p in (tmp_path / "run").iterdir() if p.is_dir() and "__seed" in p.name)
    return snap, yaml.safe_load((snap / "arc_config.yaml").read_text())


def test_C_applies_overrides_A_and_B_do_not(tmp_path):
    (arc_runner.OVERRIDES_DIR / "synthesis.md").write_text("Prefer specific gaps.")
    for system in ("A", "B", "C"):
        run(StubArc(), tmp_path / system, system=system)
        snap, c = _snap_cfg(tmp_path / system)
        assert c["prompts"]["custom_file"] == "/work/prompts/base.yaml"
        assert (snap / "prompts" / "base.yaml").exists()
        assert "navigator" not in c
        if system == "C":
            assert c["prompts"]["extra_prompts"] == {"synthesis": "/work/prompts/extra/synthesis.md"}
            assert (snap / "prompts/extra/synthesis.md").read_text() == "Prefer specific gaps."
        else:
            assert c["prompts"]["extra_prompts"] == {}
            assert not (snap / "prompts" / "extra").exists()


def test_override_with_unknown_stage_key_is_refused(tmp_path):
    (arc_runner.OVERRIDES_DIR / "synthesys.md").write_text("typo")
    with pytest.raises(ValueError, match="synthesys"):
        run(StubArc(), tmp_path, system="C")


def test_base_override_targets_stage8_synthesis_and_asks_for_ranked_json():
    base = yaml.safe_load((ROOT / "navigator/systems/prompts/base.yaml").read_text())
    user = base["sub_prompts"]["hypothesis_synthesize"]["user"]
    assert "{perspectives}" in user and "10" in user and "rank" in user and "JSON" in user


def test_B_and_C_yaml_exist_and_C_lists_override_dir():
    b = yaml.safe_load((ROOT / "navigator/config/B.yaml").read_text())
    c = yaml.safe_load((ROOT / "navigator/config/C.yaml").read_text())
    a = yaml.safe_load((ROOT / "navigator/config/A.yaml").read_text())
    assert b == a
    assert c.pop("navigator") == {"prompt_overrides_dir": "navigator/loop/overrides/"} and c == a
    assert (ROOT / "navigator/loop/overrides/README.md").exists()


# ---- factory ----

def test_factory_builds_one_agent_per_process(monkeypatch):
    monkeypatch.setattr(factory, "_agent", None)
    a, b = factory.get_agent(CFG), factory.get_agent()
    assert a is b and a.llm.limiter is a.limiter and a.llm.tracker is a.tracker
    assert a.limiter is not None and a.limiter.tpm == CFG.agent.tpm


# ---- budget stop and pause/resume ----

def test_budget_stop_kills_container_and_raises(tmp_path):
    from navigator.llm import BudgetExceeded
    seen = []

    def spend_forever(stage, stub, port, wd):
        if stage != 3:
            return None
        for _ in range(100):  # ARC keeps retrying on 429 until the runner kills it (bounded so RED cannot hang)
            if stub.kill_event.wait(0.02):
                break
            seen.append(shim_post(port)[0])
        return ExitInfo(137, False, "", "killed")
    agent, t = make_agent(budgets=Budgets(per_run_usd=1e-9, per_round_usd=1.0, total_usd=1.0))
    stub = StubArc(on_stage=spend_forever)
    with pytest.raises(BudgetExceeded):
        run(stub, tmp_path, agent=agent)
    assert seen[0] == 200 and 429 in seen and len(t.calls) == 1
    assert stub.killed == [stub.calls[-1]["tag"]] and stub.calls[-1]["stage"] == 3
    ck = json.loads((tmp_path / "run" / "checkpoint.json").read_text())
    assert ck["completed"] == [1, 2] and ck["spent_usd"] > 0  # partial state kept
    assert not (tmp_path / "run" / "result.json").exists()


def test_budget_checked_between_stages_without_launch(tmp_path):
    from navigator.llm import BudgetExceeded
    agent, _ = make_agent()
    agent.tracker.charge(CFG.budgets.total_usd)
    stub = StubArc()
    with pytest.raises(BudgetExceeded):
        run(stub, tmp_path, agent=agent)
    assert stub.calls == []


def test_pause_resume_on_503_retry_after(tmp_path):
    from navigator.ratelimit import RateLimiter
    from tests.test_ratelimit import Clock
    c = Clock()
    limiter = RateLimiter(None, 1000, None, now=c.now, sleep=c.sleep)
    limiter.acquire(1000)
    limiter.record(1000)  # daily window full: the next call would wait a day
    codes = []

    def call_llm(stage, stub, port, wd):
        if stage != 3:
            return None
        code, headers = shim_post(port)
        codes.append(code)
        if code == 503:
            assert headers["Retry-After"] == "86400"
            assert stub.kill_event.wait(5)
            return ExitInfo(137, False, "", "killed")
        return None
    agent, t = make_agent(limiter=limiter)
    stub = StubArc(on_stage=call_llm)
    r = run(stub, tmp_path, agent=agent, sleep=c.sleep, cfg=cfg(max_wait_s=300))
    assert codes == [503, 200] and len(t.calls) == 1
    assert c.sleeps == [pytest.approx(86400.0)]
    assert [x["stage"] for x in stub.calls] == [1, 2, 3, 3, 4, 5, 6, 7, 8]  # stage 3 relaunched from checkpoint
    assert len(stub.killed) == 1 and len(r.gaps) == 3
    tr = [x for x in load_trace(tmp_path / "run") if x.stage == 3]
    assert len(tr) == 1 and tr[0].outputs["relaunches"] == 1



# ---- review fixes (I0-I4, empty lessons store) ----

def _proxy_module():
    import importlib.util
    spec = importlib.util.spec_from_file_location("search_proxy_t", ROOT / "docker/search_proxy.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class FakeSearch:
    def __init__(self, papers):
        self.papers, self.calls = papers, []

    def search(self, q, limit):
        self.calls.append(q)
        from navigator.types import Paper
        return [Paper.model_validate(p) for p in self.papers]


@pytest.fixture
def live_proxy(monkeypatch, tmp_path):
    """The real proxy handler on a free port, with a fake PastSearch that logs like the real one would."""
    from http.server import ThreadingHTTPServer
    m = _proxy_module()
    fake = FakeSearch([paper(9)])
    monkeypatch.setattr(m, "_get_search", lambda: fake)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), m.Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield m, fake, f"http://localhost:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()


def _probe(base):
    from navigator.isolation import container
    with urllib.request.urlopen(base + container.READY_PATH, timeout=5) as r:
        return r.status


def test_readiness_probe_does_not_log_or_trace(live_proxy, tmp_path, monkeypatch):
    m, fake, base = live_proxy
    log = tmp_path / "probe.jsonl"
    monkeypatch.setenv("NAVIGATOR_PROXY_LOG", str(log))
    assert _probe(base) == 200
    assert not log.exists() and fake.calls == []  # no upstream search, no log line
    with urllib.request.urlopen(base + "/search?q=x", timeout=5) as r:  # sanity: a real search IS logged
        assert r.status == 200
    assert log.exists() and fake.calls == ["x"]


def test_retrieved_excludes_probe_papers(live_proxy, tmp_path, monkeypatch):
    m, fake, base = live_proxy
    stub = StubArc()

    def launch(cmd, workdir, *, proxy_log_dir, **kw):
        monkeypatch.setenv("NAVIGATOR_PROXY_LOG", str(proxy_log_dir / "proxy.jsonl"))
        assert _probe(base) == 200  # what run_in_container does before every ARC start
        return stub(cmd, workdir, proxy_log_dir=proxy_log_dir, **kw)
    launch.kill = stub.kill
    r = run_phase1("A", "graph neural nets", 0, tmp_path / "run", cfg=cfg(), agent=make_agent()[0],
                   launch=launch, kill=stub.kill, poll_s=0.01, docker=FakeDocker())
    assert "p9" not in {p.id for p in r.retrieved} and fake.calls == []
    assert all(c["query"] != "x" for t in load_trace(tmp_path / "run") for c in t.tool_calls if c["kind"] == "search")


def test_arc_default_hypotheses_yield_zero_gaps_and_no_repair_call(tmp_path):
    # verbatim shape of vendor researchclaw/pipeline/_helpers.py:1591-1604 (_default_hypotheses)
    default = ("# Hypotheses\n\n## H1\nIncreasing protocol control for graph neural nets improves metric "
               "stability across random seeds.\n\n## H2\nAdding robustness-aware objectives for graph neural nets "
               "improves out-of-domain performance without major in-domain regression.\n\n## H3\nThe combined "
               "approach outperforms either component under fixed compute budget.\n\n## Generated\n2026-01-01\n")
    agent, t = make_agent(Transport(reply=gaps_json(3)))
    r = run(StubArc(hyps=default), tmp_path, agent=agent)
    assert r.gaps == [] and r.status == "fallback_used" and r.parse_ok is False
    assert t.calls == []
    assert all(x.inputs["topic"] == "graph neural nets" for x in load_trace(tmp_path / "run"))


def test_missing_hypotheses_file_makes_no_repair_call(tmp_path):
    def no_stage8_file(stage, stub, port, wd):
        if stage == 8:
            (wd / "stage-08").mkdir(exist_ok=True)
            return ExitInfo(0, False, "", "")
    agent, t = make_agent()
    r = run(StubArc(on_stage=no_stage8_file), tmp_path, agent=agent)
    assert r.gaps == [] and r.status == "missing" and t.calls == []


def test_exit_zero_after_503_is_relaunched_not_checkpointed(tmp_path):
    from navigator.ratelimit import RateLimiter
    from tests.test_ratelimit import Clock
    c = Clock()
    limiter = RateLimiter(None, 1000, None, now=c.now, sleep=c.sleep)
    limiter.acquire(1000)
    limiter.record(1000)
    codes = []

    def swallow(stage, stub, port, wd):
        if stage != 3:
            return None
        code, _ = shim_post(port)
        codes.append(code)
        if code == 503:  # ARC swallows the error, writes degraded output and exits 0 before any watchdog poll
            (wd / "stage-03").mkdir(exist_ok=True)
            (wd / "stage-03" / "degraded.md").write_text("fallback")
            return ExitInfo(0, False, "", "")
        return None
    agent, _ = make_agent(limiter=limiter)
    stub = StubArc(on_stage=swallow)
    run(stub, tmp_path, agent=agent, sleep=c.sleep, poll_s=30, cfg=cfg(max_wait_s=300))
    assert codes == [503, 200]
    assert [x["stage"] for x in stub.calls] == [1, 2, 3, 3, 4, 5, 6, 7, 8]
    snap = next(p for p in (tmp_path / "run").iterdir() if "__seed" in p.name)
    assert not (snap / "stage-03" / "degraded.md").exists()  # degraded attempt's outputs discarded
    tr3 = [x for x in load_trace(tmp_path / "run") if x.stage == 3]
    assert tr3[0].outputs["relaunches"] == 1 and "degraded.md" not in tr3[0].outputs["files"]


def _spend_then(result):
    def on_stage(stage, stub, port, wd, _r=result):
        if stage == _r[0]:
            assert shim_post(port)[0] == 200
            return _r[1](wd) if callable(_r[1]) else _r[1]
    return on_stage


def _ck(tmp_path):
    return json.loads((tmp_path / "run" / "checkpoint.json").read_text())


def test_spend_checkpointed_after_stage_failure(tmp_path):
    agent, _ = make_agent()
    with pytest.raises(arc_runner.ArcStageFailed):
        run(StubArc(on_stage=_spend_then((2, ExitInfo(1, False, "", "boom")))), tmp_path, agent=agent)
    ck = _ck(tmp_path)
    assert ck["completed"] == [1] and ck["spent_usd"] == pytest.approx(agent.tracker.run) and ck["spent_usd"] > 0


def test_spend_checkpointed_after_leak_risk(tmp_path):
    agent, _ = make_agent()
    stub = StubArc(extra_candidate={"id": "seminal-x", "title": "T"})
    orig = stub.__call__

    def launch(cmd, workdir, **kw):
        if "LITERATURE_COLLECT" in cmd:
            assert shim_post(kw["shim_port"])[0] == 200
        return orig(cmd, workdir, **kw)
    with pytest.raises(LeakRisk):
        run_phase1("A", "graph neural nets", 0, tmp_path / "run", cfg=cfg(), agent=agent, launch=launch,
                   kill=stub.kill, poll_s=0.01, docker=FakeDocker())
    ck = _ck(tmp_path)
    assert ck["completed"] == [1, 2, 3] and ck["spent_usd"] > 0


def test_resume_counts_prior_spend_toward_per_run_cap(tmp_path):
    from navigator.llm import BudgetExceeded

    def crash(wd):
        raise RuntimeError("host crashed")
    agent, _ = make_agent()
    with pytest.raises(RuntimeError):
        run(StubArc(on_stage=_spend_then((3, crash))), tmp_path, agent=agent)
    spent = _ck(tmp_path)["spent_usd"]
    assert spent > 0
    fresh, _ = make_agent(budgets=Budgets(per_run_usd=spent * 0.9, per_round_usd=1.0, total_usd=1.0))
    stub = StubArc()
    with pytest.raises(BudgetExceeded):
        run(stub, tmp_path, agent=fresh)
    assert stub.calls == []


def test_startup_removes_stale_nav_containers(tmp_path):
    order = []
    d = FakeDocker(ps={"label=nav-run": "stale1\nstale2\n"}, log=order)
    stub = StubArc(on_stage=lambda s, *a: order.append(("launch", s)) and None)
    run(stub, tmp_path, docker=d)
    first_launch = order.index(("launch", 1))
    rm = [i for i, e in enumerate(order) if e[0] == "docker" and e[1] == ["rm", "-f", "stale1", "stale2"]]
    assert rm and rm[0] < first_launch


def test_refuses_when_shim_port_in_use(tmp_path):
    import socket
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    s.listen()
    try:
        d, stub = FakeDocker(ps={"label=nav-run": "other\n"}), StubArc()
        with pytest.raises(arc_runner.ShimPortInUse):
            run(stub, tmp_path, docker=d, cfg=CFG.model_copy(update={"shim": ShimConfig(port=s.getsockname()[1])}))
        assert stub.calls == [] and d.removed() == []  # another runner may own those containers
    finally:
        s.close()


def test_cleanup_kills_own_containers_on_exception(tmp_path):
    def crash(stage, *a):
        if stage == 2:
            raise RuntimeError("boom")
    stub = StubArc(on_stage=crash)
    d = FakeDocker()
    with pytest.raises(RuntimeError):
        run(stub, tmp_path, docker=d)
    label = stub.run_label
    assert label and ["ps", "-aq", "--filter", f"label=nav-run={label}"] in d.calls
    d2 = FakeDocker(ps={f"label=nav-run={label}": "own1\n"})
    arc_runner.cleanup_run(label, d2)
    assert d2.removed() == [["own1"]]


def test_B_and_C_refuse_empty_dev_seed(tmp_path, monkeypatch):
    empty = tmp_path / "empty_seed"
    empty.mkdir()
    (empty / "README.md").write_text("doc")
    monkeypatch.setattr("navigator.isolation.snapshot.DEV_SEED", empty)
    for system in ("B", "C"):
        stub = StubArc()
        with pytest.raises(arc_runner.EmptyLessonsStore):
            run(stub, tmp_path / system, system=system)
        assert stub.calls == []


def test_allow_empty_lessons_flag_permits_dry_run(tmp_path, monkeypatch):
    empty = tmp_path / "empty_seed"
    empty.mkdir()
    monkeypatch.setattr("navigator.isolation.snapshot.DEV_SEED", empty)
    r = run(StubArc(), tmp_path, system="B", allow_empty_lessons=True)
    assert len(r.gaps) == 3


def test_A_unaffected_by_empty_dev_seed(tmp_path, monkeypatch):
    empty = tmp_path / "empty_seed"
    empty.mkdir()
    monkeypatch.setattr("navigator.isolation.snapshot.DEV_SEED", empty)
    assert len(run(StubArc(), tmp_path, system="A").gaps) == 3


def test_finished_run_dir_refuses_other_identity(tmp_path):
    run(StubArc(), tmp_path, system="A")
    with pytest.raises(ValueError, match="checkpoint"):
        run(StubArc(), tmp_path, system="B")


# ---- Task 16b: overrides_dir, config_path and replay_stage ----

def _c_yaml(tmp_path, threshold=6.0):
    c = yaml.safe_load((ROOT / "navigator/config/C.yaml").read_text())
    c["research"]["quality_threshold"] = threshold
    p = tmp_path / "states" / "round-1" / "C.yaml"  # config_path must be a loop state, a copy or the real C.yaml
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(yaml.safe_dump(c, sort_keys=False))
    return p


def test_run_phase1_overrides_dir_and_config_path_honoured(tmp_path):
    (arc_runner.OVERRIDES_DIR / "synthesis.md").write_text("main tree text")
    ov = tmp_path / "copy" / "overrides"
    ov.mkdir(parents=True)
    (ov / "topic_init.md").write_text("copy text")
    (ov / "README.md").write_text("not a stage key")
    run(StubArc(), tmp_path, system="C", overrides_dir=ov, config_path=_c_yaml(tmp_path), states_dir=tmp_path / "states")
    snap, c = _snap_cfg(tmp_path)
    assert c["prompts"]["extra_prompts"] == {"topic_init": "/work/prompts/extra/topic_init.md"}
    assert (snap / "prompts/extra/topic_init.md").read_text() == "copy text"
    assert c["research"]["quality_threshold"] == 6.0
    assert c["llm"]["base_url"] == "http://search-proxy:8080/llm/v1" and "navigator" not in c  # isolation kept


def test_run_phase1_defaults_unchanged(tmp_path):
    (arc_runner.OVERRIDES_DIR / "synthesis.md").write_text("main tree text")
    run(StubArc(), tmp_path, system="C")
    snap, c = _snap_cfg(tmp_path)
    assert c["prompts"]["extra_prompts"] == {"synthesis": "/work/prompts/extra/synthesis.md"}
    assert c["research"]["quality_threshold"] == yaml.safe_load(
        (ROOT / "navigator/config/C.yaml").read_text())["research"]["quality_threshold"]


def _case(suite, check="key_paper_kept", target="doi:10.1/x", topic="ML01"):
    from navigator.loop.regress import INPUT_STAGE, STAGE, RegressionCase
    stage = STAGE[check]
    cid = f"c{len(list((suite / 'cases').glob('*.json'))) if (suite / 'cases').exists() else 0}"
    d = suite / "inputs" / cid / f"stage-{INPUT_STAGE[stage]:02d}"
    d.mkdir(parents=True)
    (d / "candidates.jsonl").write_text(json.dumps({"paper_id": "p2", "title": "T2"}) + "\n")
    case = RegressionCase(case_id=cid, topic_id=topic, stage=stage, check=check, target=target,
                          stage_input_path=f"inputs/{cid}", created_from_run="r")
    (suite / "cases").mkdir(exist_ok=True)
    (suite / "cases" / f"{cid}.json").write_text(case.model_dump_json())
    return case


def replay(stub, tmp_path, case, name="replay", **kw):
    ov = tmp_path / "copy" / "overrides"
    ov.mkdir(parents=True, exist_ok=True)
    (ov / "literature_screen.md").write_text("keep landmark papers")
    return arc_runner.replay_stage(case, ov, _c_yaml(tmp_path), tmp_path / name, suite_dir=tmp_path / "suite",
                                   states_dir=tmp_path / "states",
                                   cfg=cfg(), agent=kw.pop("agent", make_agent()[0]), launch=stub, kill=stub.kill,
                                   poll_s=0.01, docker=FakeDocker(), **kw)


def test_replay_stage_unit(tmp_path):
    from navigator.loop.regress import CaseOutcome
    suite = tmp_path / "suite"
    kept, missed = _case(suite), _case(suite, target="doi:10.9/other")
    stub = StubArc()
    assert replay(stub, tmp_path, kept, "r1").passed is True
    assert [c["stage"] for c in stub.calls] == [5]  # one stage only
    snap = next(p for p in (tmp_path / "r1").iterdir() if "__seed" in p.name)
    c = yaml.safe_load((snap / "arc_config.yaml").read_text())
    assert c["prompts"]["extra_prompts"] == {"literature_screen": "/work/prompts/extra/literature_screen.md"}
    assert c["research"]["quality_threshold"] == 6.0
    assert (snap / "stage-04" / "candidates.jsonl").exists()  # snapshotted input copied in
    out = replay(stub, tmp_path, missed, "r2")
    assert out.passed is False and "doi:10.9/other" in out.detail
    # a finished replay is stored and never re-launched
    n = len(stub.calls)
    assert replay(stub, tmp_path, kept, "r1") == CaseOutcome(passed=True, detail=replay(stub, tmp_path, kept, "r1").detail)
    assert len(stub.calls) == n

    # stage 8: the gaps the replay produced go to the scoring-side check
    gcase = _case(suite, check="gap_not_already_addressed", target="gap 1")
    seen = []

    def check_gaps(case, gaps):
        seen.append((case.case_id, [g.text for g in gaps]))
        return CaseOutcome(passed=False, detail="flagged")
    stub8 = StubArc(hyps=gaps_json(2))
    out = replay(stub8, tmp_path, gcase, "r3", check_gaps=check_gaps)
    assert out.passed is False and seen == [(gcase.case_id, ["gap 1", "gap 2"])]
    assert [c["stage"] for c in stub8.calls] == [8]


def test_replay_stage_refuses_a_replay_that_writes_stage4_candidates(tmp_path):
    suite = tmp_path / "suite"
    case = _case(suite, check="gap_specific", target="gap 1")

    def sneak(stage, stub, port, workdir):
        (workdir / "stage-04").mkdir(exist_ok=True)
        (workdir / "stage-04" / "candidates.jsonl").write_text('{"paper_id": "evil", "title": "x"}\n')
    with pytest.raises(LeakRisk):
        replay(StubArc(on_stage=sneak), tmp_path, case, check_gaps=lambda c, g: None)


def test_replay_stage_8_needs_a_gap_check(tmp_path):
    case = _case(tmp_path / "suite", check="gap_specific", target="gap 1")
    with pytest.raises(ValueError, match="check_gaps"):
        replay(StubArc(), tmp_path, case)


def test_config_path_outside_allowed_dirs_refused(tmp_path):
    bad = tmp_path / "elsewhere" / "C.yaml"
    bad.parent.mkdir()
    bad.write_text((ROOT / "navigator/config/C.yaml").read_text())
    for p in (bad, tmp_path / "states" / "round-1" / "other.yaml"):
        with pytest.raises(ValueError, match="config_path"):
            run(StubArc(), tmp_path, system="C", config_path=p)
    assert not (tmp_path / "run").exists() or not list((tmp_path / "run").glob("*__seed*"))


def test_config_path_elsewhere_with_matching_name_refused(tmp_path):
    p = tmp_path / "elsewhere" / "states" / "round-1" / "C.yaml"
    p.parent.mkdir(parents=True)
    p.write_text((ROOT / "navigator/config/C.yaml").read_text())
    for kw in ({}, {"states_dir": tmp_path / "runs" / "states"}):  # a matching name is not enough
        with pytest.raises(ValueError, match="config_path"):
            run(StubArc(), tmp_path, system="C", config_path=p, **kw)
    with pytest.raises(ValueError, match="config_path"):  # inside states_dir but not a round-<n>/C.yaml
        q = tmp_path / "runs" / "states" / "C.yaml"
        q.parent.mkdir(parents=True)
        q.write_text(p.read_text())
        run(StubArc(), tmp_path, system="C", config_path=q, states_dir=tmp_path / "runs" / "states")


# ---- phase 2: run_full (stages 1-23) ----

FULL_NAMES = {n: i for i, n in arc_runner.FULL_STAGE_NAMES.items()}
PAPER = r"""\documentclass{article}\begin{document}
We reach 0.83 accuracy \cite{real2020}.
\bibliography{references}\end{document}"""


class FullStub(StubArc):
    """StubArc for stages 1-8; for 9-23 writes the files ARC writes where H2 reads them (stage 12 runs/, stage 14
    experiment_summary.json, stage 22 paper.tex and references.bib)."""

    def __call__(self, cmd, workdir, *, tag, proxy_log_dir, shim_port, timeout_s, run_label):
        stage = FULL_NAMES[cmd[cmd.index("--from-stage") + 1]]
        if stage <= 8:
            return super().__call__(cmd, workdir, tag=tag, proxy_log_dir=proxy_log_dir, shim_port=shim_port,
                                    timeout_s=timeout_s, run_label=run_label)
        lessons = [ln for p in (workdir / "evolution").glob("*.jsonl") for ln in p.read_text().splitlines() if ln]
        self.calls.append({"stage": stage, "cmd": cmd, "lessons": lessons, "tag": tag})
        self.kill_event.clear()
        if self.on_stage and (r := self.on_stage(stage, self, shim_port, workdir)) is not None:
            return r
        d = workdir / f"stage-{stage:02d}"
        d.mkdir(exist_ok=True)
        if stage == 12:
            (d / "runs").mkdir()
            (d / "runs" / "run-1.json").write_text(json.dumps({"metrics": {"acc": 0.8312}}))
        elif stage == 14:
            (d / "experiment_summary.json").write_text(json.dumps({"acc_mean": 0.83}))
            (d / "analysis.md").write_text("LLM prose 0.99")
        elif stage == 22:
            (d / "paper.tex").write_text(PAPER)
            (d / "references.bib").write_text("@article{real2020,\n  title = {Graph Networks},\n  doi = {10.1/x}\n}\n")
        else:
            (d / "out.md").write_text("x")
        with (workdir / "evolution" / "lessons.jsonl").open("a") as f:
            f.write('{"text": "written by ARC"}\n')
        return ExitInfo(0, False, "", "")


def run_full_(stub, tmp_path, system="B", agent=None, **kw):
    agent = agent or make_agent()[0]
    return arc_runner.run_full(system, "graph neural nets", 0, tmp_path / "full", cfg=cfg(), agent=agent,
                               launch=stub, kill=stub.kill, poll_s=0.01, docker=FakeDocker(), **kw)


def test_run_full_runs_23_stages_with_same_isolation(tmp_path):
    import inspect
    stub = FullStub()
    r = run_full_(stub, tmp_path)
    assert [c["stage"] for c in stub.calls] == list(range(1, 24))
    for c in stub.calls:  # one launch per stage, through the same container launcher (no network argument exists)
        cmd = c["cmd"]
        assert cmd[cmd.index("--to-stage") + 1] == cmd[cmd.index("--from-stage") + 1]
        assert "--output" in cmd and cmd[cmd.index("--output") + 1] == "/work"
        assert len(c["lessons"]) == 1 and "dev lesson" in c["lessons"][0]  # lessons reset before every launch
    assert inspect.signature(arc_runner.run_full).parameters["launch"].default is arc_runner.docker_launch
    assert r.stage_status == {s: "done" for s in range(1, 24)}
    snap = tmp_path / "full" / json.loads((tmp_path / "full" / "checkpoint.json").read_text())["snapshot"]
    assert r.paper_tex == snap / "stage-22" / "paper.tex"
    assert [x["key"] for x in r.references] == ["real2020"] and r.references[0]["doi"] == "10.1/x"
    assert r.result_files == [snap / "stage-12" / "runs" / "run-1.json", snap / "stage-14" / "experiment_summary.json"]
    assert [p.id for p in r.retrieved] == ["p1", "p2", "p3"]
    assert sorted({t.stage for t in load_trace(tmp_path / "full")}) == list(range(1, 24))
    again = FullStub()
    assert run_full_(again, tmp_path) == r and again.calls == []  # finished: nothing relaunched
    with pytest.raises(ValueError):
        run_full_(FullStub(), tmp_path / "s", system="S")


def test_run_full_stops_on_budget_resumable(tmp_path):
    from navigator.llm import BudgetExceeded

    def spend_forever(stage, stub, port, wd):
        if stage != 15:
            return None
        for _ in range(100):
            if stub.kill_event.wait(0.02):
                break
            shim_post(port)
        return ExitInfo(137, False, "", "killed")
    agent, _ = make_agent(budgets=Budgets(per_run_usd=1e-9, per_round_usd=1.0, total_usd=1.0))
    stub = FullStub(on_stage=spend_forever)
    with pytest.raises(BudgetExceeded):
        run_full_(stub, tmp_path, agent=agent)
    assert stub.calls[-1]["stage"] == 15 and stub.killed == [stub.calls[-1]["tag"]]
    ck = json.loads((tmp_path / "full" / "checkpoint.json").read_text())
    assert ck["completed"] == list(range(1, 15)) and ck["spent_usd"] > 0 and "failed" not in ck
    assert not (tmp_path / "full" / "result.json").exists()
    stub2 = FullStub()
    r = run_full_(stub2, tmp_path, agent=make_agent(budgets=Budgets(per_run_usd=1.0, per_round_usd=1.0,
                                                                      total_usd=1.0))[0])
    assert [c["stage"] for c in stub2.calls] == list(range(15, 24)) and r.stage_status[23] == "done"


def test_run_full_records_experiment_stage_failure_no_network(tmp_path):
    err = "urllib.error.URLError: <urlopen error [Errno -3] Temporary failure in name resolution>"
    stub = FullStub(on_stage=lambda s, *a: ExitInfo(1, False, "", err) if s == 12 else None)
    r = run_full_(stub, tmp_path)
    assert [c["stage"] for c in stub.calls] == list(range(1, 13))  # no retry, nothing after the failed stage
    assert r.stage_status == {**{s: "done" for s in range(1, 12)}, 12: "failed",
                              **{s: "not_run" for s in range(13, 24)}}
    assert r.paper_tex is None and r.result_files == [] and r.references == []
    ck = json.loads((tmp_path / "full" / "checkpoint.json").read_text())
    assert ck["completed"] == list(range(1, 12)) and "name resolution" in ck["failed"]["12"]
    again = FullStub()
    assert run_full_(again, tmp_path) == r and again.calls == []  # recorded honestly, never relaunched


def test_run_full_paper_none_when_stage_22_not_reached(tmp_path):
    from navigator.integrity.rate import integrity_failure_rate
    stub = FullStub(on_stage=lambda s, *a: ExitInfo(1, False, "", "quality gate") if s == 20 else None)
    r = run_full_(stub, tmp_path)
    assert r.stage_status[20] == "failed" and r.stage_status[22] == "not_run" and r.paper_tex is None
    assert r.result_files  # experiments ran; only the paper is missing
    res = integrity_failure_rate(r.paper_tex, r.result_files, r.references, source=None)
    assert res.rate is None and res.unit_failed is True


def test_run_phase1_unchanged_by_refactor(tmp_path):
    stub = StubArc()
    r = run(stub, tmp_path)
    assert [c["stage"] for c in stub.calls] == list(range(1, 9)) and len(r.gaps) == 3
    ck = json.loads((tmp_path / "run" / "checkpoint.json").read_text())
    assert set(ck) == {"system", "topic", "seed", "snapshot", "completed", "spent_usd",
                       "snapshot_created"}  # no phase-2 keys (snapshot_created: Task 21 B4)
    assert arc_runner.STAGE_NAMES == {i: arc_runner.FULL_STAGE_NAMES[i] for i in range(1, 9)}
    with pytest.raises(ValueError, match="checkpoint"):  # a phase-1 run dir is never resumed as a full run
        arc_runner.run_full("A", "graph neural nets", 0, tmp_path / "run", cfg=cfg(), agent=make_agent()[0],
                            launch=FullStub(), kill=stub.kill, poll_s=0.01, docker=FakeDocker())
    run_full_(FullStub(), tmp_path, system="A")
    with pytest.raises(ValueError, match="checkpoint"):  # and a full run dir never as phase 1
        run_phase1("A", "graph neural nets", 0, tmp_path / "full", cfg=cfg(), agent=make_agent()[0],
                   launch=StubArc(), kill=stub.kill, poll_s=0.01, docker=FakeDocker())


def test_versioned_stage_dirs_read(tmp_path):
    def versions(stage, stub, port, wd):
        if stage == 14:
            (wd / "stage-14_v2").mkdir()
            (wd / "stage-14_v2" / "experiment_summary.json").write_text("{}")
            (wd / "stage-13_v1").mkdir()
            (wd / "stage-13_v1" / "refinement_log.json").write_text("{}")
    r = run_full_(FullStub(on_stage=versions), tmp_path)
    snap = r.paper_tex.parent.parent
    assert r.result_files == [snap / "stage-12" / "runs" / "run-1.json", snap / "stage-13_v1" / "refinement_log.json",
                              snap / "stage-14" / "experiment_summary.json",
                              snap / "stage-14_v2" / "experiment_summary.json"]


def test_root_experiment_summary_best_read(tmp_path):
    def best(stage, stub, port, wd):
        if stage == 15:
            (wd / "experiment_summary_best.json").write_text(json.dumps({"acc": 0.8312}))
    r = run_full_(FullStub(on_stage=best), tmp_path)
    assert r.result_files[-1] == r.paper_tex.parent.parent / "experiment_summary_best.json"


def test_missing_result_dirs_give_empty_pool_and_flag(tmp_path):
    from navigator.integrity.rate import integrity_failure_rate

    def no_results(stage, stub, port, wd):
        if stage in (12, 13, 14):
            return ExitInfo(0, False, "", "")  # the stage "ran" but wrote nothing
    r = run_full_(FullStub(on_stage=no_results), tmp_path)
    assert r.paper_tex is not None and r.result_files == []
    from tests.test_integrity import FakeSource
    res = integrity_failure_rate(r.paper_tex, r.result_files, r.references, FakeSource())
    assert res.result_pool_empty is True and res.result_files_used == [] and res.number_failures == ["0.83"]


def test_run_full_rate_limited_no_failed_marker_no_result(tmp_path, monkeypatch):
    real = arc_runner._run_stage

    def limited(stage, *a, **k):
        if stage == 12:
            raise arc_runner.RateLimited("stage 12: still rate limited after 20 pauses")
        return real(stage, *a, **k)
    monkeypatch.setattr(arc_runner, "_run_stage", limited)
    with pytest.raises(arc_runner.RateLimited):
        run_full_(FullStub(), tmp_path)
    ck = json.loads((tmp_path / "full" / "checkpoint.json").read_text())
    assert "failed" not in ck and ck["completed"] == list(range(1, 12))
    assert not (tmp_path / "full" / "result.json").exists()
    monkeypatch.setattr(arc_runner, "_run_stage", real)
    stub = FullStub()
    assert run_full_(stub, tmp_path).stage_status[12] == "done" and stub.calls[0]["stage"] == 12  # resumable


def test_run_full_failed_stage_not_relaunched_on_resume(tmp_path):
    stub = FullStub(on_stage=lambda s, *a: ExitInfo(1, False, "", "no network") if s == 12 else None)
    r = run_full_(stub, tmp_path)
    (tmp_path / "full" / "result.json").unlink()  # as if the host died between the checkpoint and result.json
    again = FullStub()
    assert run_full_(again, tmp_path) == r and again.calls == []


# ---------------- Task 21 Group B ----------------

def test_B1_run_phase1_refuses_store_that_mismatches_manifest(tmp_path, seed_dir):
    from navigator.isolation.snapshot import LessonsStoreCorrupt
    (seed_dir / "lessons.jsonl").write_text('{"text": "edited after the freeze"}\n')
    for system in ("B", "C"):
        stub = StubArc()
        with pytest.raises(LessonsStoreCorrupt):
            run(stub, tmp_path / system, system=system)
        assert stub.calls == [] and not (tmp_path / system / "run" / "checkpoint.json").exists()
    assert len(run(StubArc(), tmp_path / "A", system="A").gaps) == 3  # A never reads the store


def _crash_at_2(stage, *a):
    if stage == 2:
        raise RuntimeError


@pytest.mark.parametrize("system,refused", [("B", True), ("C", True), ("A", False)])
def test_B4_resume_refuses_B_C_snapshot_older_than_60_days(system, refused, tmp_path, monkeypatch):
    from datetime import datetime, timedelta, timezone
    with pytest.raises(RuntimeError):
        run(StubArc(on_stage=_crash_at_2), tmp_path, system=system)
    ck = json.loads((tmp_path / "run" / "checkpoint.json").read_text())
    assert datetime.fromisoformat(ck["snapshot_created"]) <= datetime.now(timezone.utc)
    later = datetime.now(timezone.utc) + timedelta(days=61)
    monkeypatch.setattr(arc_runner, "_utcnow", lambda: later)
    stub = StubArc()
    if refused:
        with pytest.raises(arc_runner.SnapshotTooOld, match="90 days"):
            run(stub, tmp_path, system=system)
        assert stub.calls == []
    else:
        assert len(run(stub, tmp_path, system=system).gaps) == 3
    monkeypatch.setattr(arc_runner, "_utcnow", lambda: datetime.now(timezone.utc) + timedelta(days=59))
    if refused:
        assert len(run(StubArc(), tmp_path, system=system).gaps) == 3  # 59 days: resumes


# ---- Task 22: ollama agent gets the pydantic gap-list check on stage 8

def test_ollama_stage8_short_gaps_fail_validation_and_go_to_repair(tmp_path):
    from navigator.config.loader import ModelSpec
    spec = ModelSpec(provider="ollama", model="qwen3:8b", training_cutoff=None, training_cutoff_documented=False)
    long = [{"rank": 1, "text": "a gap stated in enough words"}]
    t = Transport(reply=json.dumps(long))
    tracker = SpendTracker(CFG.budgets)
    agent = factory.Agent(llm=LLM(spec, tracker=tracker, transport=t, sleep=lambda s: None), limiter=None,
                          tracker=tracker)
    r = run(StubArc(hyps=gaps_json(2)), tmp_path, agent=agent)  # "gap 1": parses, but under 8 characters
    assert len(t.calls) == 1 and r.status == "repaired" and [g.text for g in r.gaps] == [long[0]["text"]]


def test_groq_stage8_short_gaps_need_no_repair(tmp_path):
    agent, t = make_agent(Transport(reply="unused"))
    r = run(StubArc(hyps=gaps_json(2)), tmp_path, agent=agent)
    assert t.calls == [] and [g.text for g in r.gaps] == ["gap 1", "gap 2"]


def test_ollama_context_overflow_in_a_stage_fails_the_stage(tmp_path):
    from navigator.config.loader import ModelSpec
    from navigator.llm import PromptTooLong
    spec = ModelSpec(provider="ollama", model=CFG.agent.model, training_cutoff=None, training_cutoff_documented=False)

    def too_long(*a):
        raise PromptTooLong("prompt too long for num_ctx 16384")
    tracker = SpendTracker(CFG.budgets)
    agent = factory.Agent(llm=LLM(spec, tracker=tracker, transport=too_long, sleep=lambda s: None), limiter=None,
                          tracker=tracker)
    codes = []

    def at_5(stage, stub, port, workdir):
        if stage == 5:
            codes.append(shim_post(port)[0])
        return None  # ARC carries on and exits 0, as it may after one failed call
    with pytest.raises(arc_runner.ArcStageFailed, match="num_ctx"):
        run(StubArc(on_stage=at_5), tmp_path, agent=agent)
    assert codes == [400]
    rec = [r for r in load_trace(tmp_path / "run") if r.stage == 5]
    assert rec and rec[-1].outputs["status"] == "context_overflow"
    assert any(c.get("failed") == "context_overflow" for c in rec[-1].tool_calls)


# ---- Task 22 review I1: the ARC config model must be one the shim allows

def test_launch_refuses_model_mismatch(tmp_path):
    stub = StubArc(on_stage=lambda s, *a: ExitInfo(1, False, "", "boom") if s == 3 else None)
    with pytest.raises(arc_runner.ArcStageFailed):
        run(stub, tmp_path)  # checkpoint made with primary_model = CFG.agent.model
    other = cfg().model_copy(update={"agent": CFG.agent.model_copy(update={"model": "another/model"})})
    stub2 = StubArc()
    with pytest.raises(arc_runner.ConfigModelMismatch, match="another/model"):
        run(stub2, tmp_path, cfg=other)  # a resume under a different agent model
    assert stub2.calls == []  # refused before any launch


def test_fresh_run_writes_the_agent_model_into_arc_config(tmp_path):
    other = cfg().model_copy(update={"agent": CFG.agent.model_copy(update={"model": "another/model"})})
    run(StubArc(), tmp_path, cfg=other)
    snap = next((tmp_path / "run").glob("A__*"))
    assert yaml.safe_load((snap / "arc_config.yaml").read_text())["llm"]["primary_model"] == "another/model"


# ---- Task 22 review I3: Ollama failures inside ARC fail the stage

def _ollama_agent_raising(exc, max_retries=5):
    from navigator.config.loader import ModelSpec
    spec = ModelSpec(provider="ollama", model=CFG.agent.model, training_cutoff=None, training_cutoff_documented=False)
    calls = []

    def boom(*a):
        calls.append(1)
        raise exc
    tracker = SpendTracker(CFG.budgets)
    llm = LLM(spec, tracker=tracker, transport=boom, sleep=lambda s: None, max_retries=max_retries)
    return factory.Agent(llm=llm, limiter=None, tracker=tracker), calls


def _call_at(stage_no, codes):
    def at(stage, stub, port, workdir):
        if stage == stage_no:
            codes.append(shim_post(port)[0])
        return None  # ARC carries on and exits 0 (stage 8 then writes its output as usual)
    return at


def _upstream_case(tmp_path, exc, **kw):
    agent, calls = _ollama_agent_raising(exc, **kw)
    codes = []
    hyps = "# Hypotheses\n\n## H1\nIncreasing protocol control for x"  # ARC's canned fallback text
    with pytest.raises(arc_runner.ArcStageFailed, match="upstream_error") as ei:
        run(StubArc(hyps=hyps, on_stage=_call_at(8, codes)), tmp_path, agent=agent)
    rec = [r for r in load_trace(tmp_path / "run") if r.stage == 8]
    return ei.value, codes, calls, rec


def test_ollama_unavailable_flags_stage_failed_not_fallback(tmp_path):
    from navigator.llm import OllamaUnavailable
    err, codes, _, rec = _upstream_case(tmp_path, OllamaUnavailable("down"))
    assert codes == [502] and rec[-1].outputs == {"status": "upstream_error", "error": "OllamaUnavailable"}
    assert not (tmp_path / "run" / "result.json").exists()  # never a fallback_used result with zero gaps


def test_empty_completion_flags_stage_failed(tmp_path):
    from navigator.llm import EmptyCompletion
    _, codes, _, rec = _upstream_case(tmp_path, EmptyCompletion("empty"))
    assert codes == [502] and rec[-1].outputs["error"] == "EmptyCompletion"


def test_exhausted_server_error_flags_stage_failed(tmp_path):
    from navigator.llm import OllamaServerError
    _, codes, calls, rec = _upstream_case(tmp_path, OllamaServerError("Ollama HTTP 500"), max_retries=2)
    assert codes == [502] and len(calls) == 3 and rec[-1].outputs["error"] == "OllamaServerError"


def test_upstream_error_recorded_without_provider_text(tmp_path):
    from navigator.llm import OllamaModelMissing
    err, _, _, rec = _upstream_case(tmp_path, OllamaModelMissing("provider-secret-text 404 body"))
    assert "provider-secret-text" not in (tmp_path / "run" / "trace.jsonl").read_text()
    assert "provider-secret-text" not in str(err) and "OllamaModelMissing" in str(err)


ALL_LLM = frozenset({1, 2, 3, 5, 6, 7, 8})


def _calls_in(stages, skip=()):
    """on_stage hook for a fake that counts: one shim call in each of `stages` except `skip`."""
    def hook(stage, stub, port, wd):
        if stage in stages and stage not in skip:
            assert shim_post(port)[0] == 200
    return hook


@pytest.mark.llm_check
def test_llm_stages_pinned():
    assert arc_runner.LLM_STAGES == ALL_LLM and 4 not in arc_runner.LLM_STAGES


@pytest.mark.llm_check
def test_check_is_per_stage_not_per_run(tmp_path):
    """Stages 1-2 call the shim, stage 3 does not: the run fails at 3 although earlier stages made calls."""
    stub = StubArc(on_stage=_calls_in(ALL_LLM, skip={3}))
    with pytest.raises(arc_runner.ArcNoLLM, match="stage 3 "):
        run(stub, tmp_path)
    assert [c["stage"] for c in stub.calls] == [1, 2, 3]


@pytest.mark.llm_check
def test_phase1_with_a_counting_fake_passes_with_check_on(tmp_path):
    run(StubArc(on_stage=_calls_in(ALL_LLM)), tmp_path)


@pytest.mark.llm_check
def test_run_full_with_check_on_fails_without_calls_and_passes_with(tmp_path):
    r = run_full_(FullStub(on_stage=_calls_in(ALL_LLM)), tmp_path / "ok")
    assert r is not None
    with pytest.raises(arc_runner.ArcNoLLM):
        run_full_(FullStub(), tmp_path / "bad")


@pytest.mark.llm_check
def test_stage_without_any_llm_call_fails_closed(tmp_path):
    """E-L3: ARC with no usable key runs its offline fallback; zero shim calls in an LLM stage must raise."""
    stub = StubArc()
    with pytest.raises(arc_runner.ArcNoLLM, match="stage 1 .*zero LLM calls"):
        run(stub, tmp_path)
    assert [c["stage"] for c in stub.calls] == [1]


@pytest.mark.llm_check
def test_stage_with_an_llm_call_passes_the_check(tmp_path):
    agent, t = make_agent()
    stub = StubArc(on_stage=lambda st, s, port, wd: shim_post(port) and None)
    run(stub, tmp_path, agent=agent)
    assert len(t.calls) >= 7  # at least one per LLM stage


# ---- E-L4 fix round 1: the abort marker ----

def test_search_aborted_is_not_a_leak():
    from navigator.systems.arc_runner import SearchAborted
    assert not issubclass(SearchAborted, LeakRisk)


def test_stale_marker_is_cleared_before_each_launch_so_a_healthy_rerun_passes(tmp_path):
    import types
    from navigator.systems.arc_runner import _launch_watched, check_search_quorum
    marker = tmp_path / "search_aborted.json"
    marker.write_text('{"queries": 30, "failed": 16}')  # left by an earlier rate-limited attempt
    seen = []
    shim = types.SimpleNamespace(budget_hit=threading.Event(), retry_after=None)

    def launch(**kw):
        seen.append(marker.exists())  # the container starts with no marker; a healthy run never writes one
        return ExitInfo(0, False, "", "")
    _launch_watched(launch, lambda tag: None, shim, 0.01, workdir=tmp_path)
    assert seen == [False]
    check_search_quorum(tmp_path)  # must not raise


@pytest.mark.parametrize("text", ["", "{", "[]", '{"queries": 3}'])
def test_unreadable_marker_still_counts_as_aborted(tmp_path, text):
    from navigator.systems.arc_runner import SearchAborted, check_search_quorum
    (tmp_path / "search_aborted.json").write_text(text)
    with pytest.raises(SearchAborted, match="search aborted"):
        check_search_quorum(tmp_path)


def test_marker_is_written_atomically(monkeypatch, tmp_path):
    def fetch(q, limit):
        raise _http(502)
    s, skips = _patched(monkeypatch, fetch, tmp_path)
    with pytest.raises(OSError):
        s.search_papers_multi_query(["a", "b", "c"], limit_per_query=5)
    assert (tmp_path / "search_aborted.json").exists() and not list(tmp_path.glob("*.tmp"))
