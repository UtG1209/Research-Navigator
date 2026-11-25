"""D-T26: dry runs may narrow the proxy's search sources; every other path keeps the default and is never marked."""
import importlib.util
import json
import subprocess
from datetime import date
from pathlib import Path

import pytest

from navigator.search.cache import SearchCache
from navigator.search.sources import DEFAULT_SOURCES, parse_sources
from tests.test_arc_runner import StubArc, run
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


def test_proxy_default_is_openalex_and_arxiv(monkeypatch, tmp_path):
    assert _built_sources(monkeypatch, tmp_path, None) == ["openalex", "arxiv"]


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
    assert r.nondefault_sources is False and r.search_sources == []


def test_reduced_run_is_marked_and_launch_gets_the_sources(tmp_path):
    stub = SpyLaunch()
    r = run(stub, tmp_path, search_sources=("arxiv",))
    assert stub.seen and set(stub.seen) == {("arxiv",)}
    assert r.search_sources == ["arxiv"] and r.nondefault_sources is True
    full = run(SpyLaunch(), tmp_path / "x", search_sources=("openalex", "arxiv"))
    assert full.nondefault_sources is False  # explicit default pair is not a reduction


def test_run_in_container_puts_the_env_on_the_proxy_only_when_asked(tmp_path, monkeypatch):
    from navigator.isolation import container as c
    calls = []

    def fake(*args, **kw):
        calls.append(args)
        raise RuntimeError("stop")  # first network create: enough to prove parsing happened first
    monkeypatch.setattr(c, "_docker", fake)
    with pytest.raises(ValueError):
        c.run_in_container(["x"], tmp_path / "w", {}, 5, T=date(2024, 1, 1), search_sources=("bing",))
    assert not calls  # refused before any docker call
    with pytest.raises(RuntimeError):
        c.run_in_container(["x"], tmp_path / "w", {}, 5, T=date(2024, 1, 1), search_sources=("arxiv",))


def test_only_dry_run_exposes_sources():
    for rel in ("navigator/devbaseline/__main__.py", "navigator/devbaseline/cli.py", "navigator/experiment_cli.py",
                "navigator/loop_cli.py", "navigator/noise_cli.py"):
        f = ROOT / rel
        if f.exists():
            assert "--sources" not in f.read_text() and "search_sources" not in f.read_text(), rel
    out = subprocess.run(["grep", "-rlE", "search_sources|NAVIGATOR_SEARCH_SOURCES", "navigator", "scripts", "docker"],
                         cwd=ROOT, capture_output=True, text=True).stdout.split()
    allowed = {"navigator/search/sources.py", "navigator/isolation/container.py", "navigator/systems/arc_runner.py",
               "navigator/types.py", "navigator/experiment_deps.py", "navigator/devbaseline/baseline.py",
               "navigator/report.py", "scripts/dry_run.py", "docker/search_proxy.py"}
    assert {o for o in out if not o.endswith(".pyc")} <= allowed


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
