"""D-T26: dry runs may narrow the proxy's search sources; every other path keeps the default and is never marked."""
import importlib.util
import json
import subprocess
from datetime import date
from pathlib import Path

import pytest

from navigator.search.cache import SearchCache
from navigator.search.sources import DEFAULT_SOURCES, parse_sources
from tests.test_arc_runner import FakeDocker, StubArc, cfg, make_agent, run
from tests.test_report import TOPICS, tree  # noqa: F401
from tests.test_dry_run_script import dry_run

ROOT = Path(__file__).resolve().parent.parent


def _proxy():
    spec = importlib.util.spec_from_file_location("search_proxy", ROOT / "docker/search_proxy.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_parse_default_and_valid():
    assert parse_sources(None) == DEFAULT_SOURCES == ("openalex", "arxiv")
    assert parse_sources("arxiv") == ("arxiv",)
    assert parse_sources(" ArXiv , openalex,arxiv") == ("arxiv", "openalex")


@pytest.mark.parametrize("bad", ["", "  ", "semanticscholar", "arxiv,", "arxiv,s2", ","])
def test_parse_refuses_bad_values(bad):
    with pytest.raises(ValueError):
        parse_sources(bad)


def _built_sources(monkeypatch, tmp_path, env):
    p = _proxy()
    if env is None:
        monkeypatch.delenv("NAVIGATOR_SEARCH_SOURCES", raising=False)
    else:
        monkeypatch.setenv("NAVIGATOR_SEARCH_SOURCES", env)
    monkeypatch.setenv("NAVIGATOR_T", "2024-01-01")
    monkeypatch.setenv("NAVIGATOR_CACHE", str(tmp_path / "c.sqlite"))
    return [s.name for s in p._get_search().sources]


def test_proxy_default_is_exactly_openalex_then_arxiv_and_cache_key_shape(monkeypatch, tmp_path):
    from navigator.search.sources import ArxivSource, OpenAlexSource
    assert _built_sources(monkeypatch, tmp_path, None) == ["openalex", "arxiv"]
    srcs = _proxy()._get_search().sources
    assert [type(x) for x in srcs] == [OpenAlexSource, ArxivSource]
    import sqlite3
    cols = [r[1] for r in sqlite3.connect(tmp_path / "c.sqlite").execute("PRAGMA table_info(search)")]
    pk = [r[1] for r in sqlite3.connect(tmp_path / "c.sqlite").execute("PRAGMA table_info(search)") if r[5]]
    assert cols[:3] == ["source", "query", "window"] and set(pk) == {"source", "query", "window"}


def test_proxy_reduced_and_fail_closed(monkeypatch, tmp_path):
    assert _built_sources(monkeypatch, tmp_path, "arxiv") == ["arxiv"]
    for bad in ("", "bing", "arxiv,"):
        with pytest.raises(ValueError):
            _built_sources(monkeypatch, tmp_path, bad)


def test_cache_is_keyed_per_source_so_a_reduced_run_cannot_poison_the_default(tmp_path):
    c = SearchCache(tmp_path / "c.sqlite")
    c.put("arxiv", "q", "w", 5, [{"id": "a"}])  # what a reduced run writes
    assert c.get("openalex", "q", "w", 5) is None  # the default run still fetches OpenAlex itself
    assert c.get("arxiv", "q", "w", 5) == [{"id": "a"}]


class SpyLaunch(StubArc):
    def __call__(self, cmd, workdir, *, search_sources="unset", **kw):
        self.seen = getattr(self, "seen", []) + [search_sources]
        return super().__call__(cmd, workdir, **kw)


def test_default_run_passes_no_sources_and_is_unmarked(tmp_path):
    stub = StubArc()
    r = run(stub, tmp_path)
    assert r.nondefault_sources is False and r.search_sources == list(DEFAULT_SOURCES)


def test_reduced_run_is_marked_and_launch_gets_the_sources(tmp_path):
    stub = SpyLaunch()
    r = run(stub, tmp_path, search_sources=("arxiv",))
    assert stub.seen and set(stub.seen) == {("arxiv",)}
    assert r.search_sources == ["arxiv"] and r.nondefault_sources is True
    full = run(SpyLaunch(), tmp_path / "x", search_sources=("openalex", "arxiv"))
    assert full.nondefault_sources is False  # explicit default pair is not a reduction


def test_dry_run_script_refuses_a_bad_sources_value(capsys, monkeypatch):
    monkeypatch.setattr("sys.argv", ["dry_run.py", "--cap", "1", "--sources", "bing"])
    assert dry_run.main() == 2
    assert "bad search sources" in capsys.readouterr().err


def test_devbaseline_manifest_and_report_flag_nondefault_units(tmp_path):
    from navigator.devbaseline.baseline import _degraded_units
    d = tmp_path / "gaps" / "A" / "t1"
    d.mkdir(parents=True)
    (d / "seed0.json").write_text(json.dumps({"nondefault_sources": True, "search_sources": ["arxiv"]}))
    assert _degraded_units(tmp_path, ["A"], ["t1"], [0], "nondefault_sources") == ["A/t1/seed0"]
    assert _degraded_units(tmp_path, ["A"], ["t1"], [0]) == []


def _proxy_run_args(monkeypatch, tmp_path, **kw):
    """The `docker run` argv of the proxy container, with docker faked (no daemon, no network)."""
    from navigator.isolation import container as c
    calls = []

    def fake(*args, **k):
        calls.append(args)
        if args[:1] == ("run",):
            raise RuntimeError("stop after the proxy run")
        return type("R", (), {"returncode": 0, "stdout": "", "stderr": ""})()
    monkeypatch.setattr(c, "_docker", fake)
    with pytest.raises(RuntimeError):
        c.run_in_container(["x"], tmp_path / "w", {}, 5, T=date(2024, 1, 1), **kw)
    return next(a for a in calls if a[:1] == ("run",))


def test_proxy_run_args_carry_sources_only_when_set(monkeypatch, tmp_path):
    none = _proxy_run_args(monkeypatch, tmp_path)
    assert not any("NAVIGATOR_SEARCH_SOURCES" in a for a in none)
    red = _proxy_run_args(monkeypatch, tmp_path, search_sources=("arxiv",))
    i = red.index("NAVIGATOR_SEARCH_SOURCES=arxiv")
    assert red[i - 1] == "-e" and i < red.index("python")  # an env of the proxy container, before the command


def test_bad_sources_refuse_before_any_docker_call(monkeypatch, tmp_path):
    from navigator.isolation import container as c
    monkeypatch.setattr(c, "_docker", lambda *a, **k: pytest.fail("docker called"))
    with pytest.raises(ValueError):
        c.run_in_container(["x"], tmp_path / "w", {}, 5, T=date(2024, 1, 1), search_sources=("bing",))


def test_real_callers_never_pass_search_sources(monkeypatch, tmp_path):
    """Behavioural: the experiment, dev-baseline and default launch paths hand run_phase1 / run_in_container no sources."""
    from navigator.devbaseline.cli import RealDevDeps
    from navigator.experiment_deps import RealExperimentDeps
    from navigator.systems import arc_runner
    for cls in (RealExperimentDeps, RealDevDeps):
        d = object.__new__(cls)
        d.dry_run, d.runs_dir = False, tmp_path
        for system in ("A", "B", "C"):
            st = type("S", (), {"overrides_dir": tmp_path, "config_path": tmp_path})()
            d.cfg = d.agent = None
            assert "search_sources" not in d.phase1_kwargs(system, st)
    seen = []
    d = object.__new__(RealDevDeps)
    d.cfg = d.agent = None
    d._run_phase1 = lambda *a, **k: seen.append(k)
    d.run_a_harvest("t", "area", 0, tmp_path, tmp_path)
    assert seen and "search_sources" not in seen[0]
    got = []
    monkeypatch.setattr(arc_runner, "run_in_container", lambda *a, **k: got.append(k) or "ok")
    arc_runner.docker_launch(["c"], tmp_path, tag="t", proxy_log_dir=None, shim_port=1, timeout_s=1, run_label="l")
    assert got == [{"tag": "t", "proxy_log_dir": None, "shim_port": 1, "label": "l", "search_sources": None}]
    assert not (tmp_path / arc_runner.SOURCES_FILE).exists()


def test_sources_are_recorded_and_bind_a_resume(tmp_path):
    stub = SpyLaunch()
    run(stub, tmp_path, search_sources=("arxiv",))
    rd = tmp_path / "run"
    assert json.loads((rd / "sources.json").read_text()) == {"search_sources": ["arxiv"]}
    again = run(SpyLaunch(), tmp_path)  # resume without --sources keeps the record and the marker
    assert again.search_sources == ["arxiv"] and again.nondefault_sources is True
    from navigator.systems.arc_runner import SourcesMismatch
    with pytest.raises(SourcesMismatch):
        run(SpyLaunch(), tmp_path, search_sources=("openalex", "arxiv"))


def test_default_run_records_the_default_pair(tmp_path):
    run(StubArc(), tmp_path)
    assert json.loads((tmp_path / "run" / "sources.json").read_text()) == {"search_sources": ["openalex", "arxiv"]}


@pytest.mark.parametrize("again", [None, ("arxiv",), ("openalex", "arxiv")])
def test_resume_without_a_record_is_refused_with_or_without_sources(tmp_path, again):
    from navigator.systems.arc_runner import SourcesMismatch
    run(StubArc(), tmp_path)
    (tmp_path / "run" / "sources.json").unlink()  # a legacy run, or a lost record
    (tmp_path / "run" / "result.json").unlink()
    with pytest.raises(SourcesMismatch, match="no sources.json"):
        run(StubArc(), tmp_path, **({} if again is None else {"search_sources": again}))


@pytest.mark.parametrize("body", ["not json", "{}", '{"search_sources": ["bing"]}', '{"search_sources": 5}'])
def test_malformed_record_is_refused(tmp_path, body):
    from navigator.systems.arc_runner import SourcesMismatch
    run(StubArc(), tmp_path)
    (tmp_path / "run" / "sources.json").write_text(body)
    with pytest.raises(SourcesMismatch, match="malformed"):
        run(StubArc(), tmp_path)


def test_dry_run_exits_2_on_a_sources_mismatch(monkeypatch, capsys):
    from navigator.systems import arc_runner
    monkeypatch.setattr("sys.argv", ["dry_run.py", "--cap", "1", "--sources", "arxiv"])
    monkeypatch.setattr(dry_run, "load_env", lambda p: None)
    monkeypatch.setattr(arc_runner, "run_phase1", lambda *a, **k: (_ for _ in ()).throw(arc_runner.SourcesMismatch("x")))
    class Cfg:
        agent = type("A", (), {"provider": "ollama"})()
        def model_copy(self, **k): return self
    monkeypatch.setattr("navigator.config.loader.load_config", lambda p: Cfg())
    monkeypatch.setattr("navigator.systems.factory.get_agent", lambda c: type("G", (), {"tracker": type("T", (), {"total": 0})()})())
    assert dry_run.main() == 2


def test_real_run_flag_reaches_unit_json_and_report(tmp_path, tree):
    """run_phase1 (reduced) -> run_system -> the unit JSON -> the report red flag, no hand-written flag."""
    from navigator.experiment_deps import RealExperimentDeps
    from navigator.systems.arc_runner import run_phase1
    d = object.__new__(RealExperimentDeps)
    d.arc_dir = lambda system, t, k: tmp_path / "arc"
    d.phase1_kwargs = lambda system, st: {}
    d._run_phase1 = lambda system, area, seed, rd, **kw: run_phase1(
        system, area, seed, rd, cfg=cfg(), agent=make_agent()[0], launch=SpyLaunch(), kill=lambda t: None,
        poll_s=0.01, docker=FakeDocker(), search_sources=("arxiv",))
    o = d.run_system("A", "t1", "graph neural nets", 0, None)
    unit = o.model_dump(mode="json", exclude={"tokens"})
    assert unit["nondefault_sources"] is True and unit["search_sources"] == ["arxiv"]
    t = tree()
    f = t.out / "gaps/A" / TOPICS[0] / "seed0.json"
    f.write_text(json.dumps({**json.loads(f.read_text()), **unit}))
    assert any("NON-DEFAULT SEARCH SOURCES" in x for x in t.load().red_flags)
