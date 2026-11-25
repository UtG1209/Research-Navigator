"""Task 27: an OpenAlex key is used when set, and its value never reaches a log, error, cache, proxy log or ARC."""
import importlib.util
import json
import logging
import os
import sqlite3
from datetime import date
from pathlib import Path

import httpx
import pytest

from navigator.isolation import container
from navigator.search import sources
from navigator.search.cache import SearchCache
from navigator.search.sources import OpenAlexSource, Window, _get, RateLimiter

S = "TESTKEY-SENTINEL-123"
ROOT = Path(__file__).resolve().parent.parent
WIN = Window(lt=date(2025, 8, 1))


def _resp(status, url, body=None):
    return httpx.Response(status, json=body or {"results": []}, request=httpx.Request("GET", url))


def fake_get(status, calls):
    def g(url, params=None, **kw):
        calls.append(dict(params or {}))
        full = str(httpx.URL(url, params=params))
        logging.getLogger("httpx").info("HTTP Request: GET %s", full)  # what real httpx does
        return _resp(status, full)
    return g


def test_keyless_is_unchanged_and_key_goes_in_params(monkeypatch):
    monkeypatch.delenv("OPENALEX_API_KEY", raising=False)
    assert OpenAlexSource().key is None
    monkeypatch.setenv("OPENALEX_API_KEY", "")
    assert OpenAlexSource().key is None
    monkeypatch.setenv("OPENALEX_API_KEY", S)
    assert OpenAlexSource().key == S
    assert OpenAlexSource(api_key="explicit").key == "explicit"; assert "explicit" not in sources._REGISTERED  # explicit argument wins


def test_search_sends_key_only_when_set(monkeypatch):
    calls = []
    monkeypatch.setattr(sources, "_get", lambda url, params, lim, h=None: calls.append(params) or _resp(200, url))
    monkeypatch.delenv("OPENALEX_API_KEY", raising=False)
    OpenAlexSource().search("q", 5, WIN)
    OpenAlexSource(api_key=S).search("q", 5, WIN)
    assert "api_key" not in calls[0] and calls[1].pop("api_key") == S
    assert calls[0] == calls[1]  # identical request otherwise


@pytest.mark.parametrize("status", [200, 429, 500])
def test_sentinel_never_in_logs_or_exceptions(monkeypatch, caplog, status):
    monkeypatch.setenv("OPENALEX_API_KEY", S)
    calls = []
    caplog.set_level(logging.DEBUG)
    try:
        _get("https://api.openalex.org/works", {"api_key": S, "search": "x"}, RateLimiter(0),
             sleep=lambda s: None, http_get=fake_get(status, calls))
        err = ""
    except httpx.HTTPStatusError as e:
        err = str(e) + repr(e) + "".join(map(str, e.args))
        assert e.response.status_code == status
    assert (status == 200) == (err == "")
    assert calls and S not in err
    assert S not in caplog.text and "HTTP Request" in caplog.text  # the httpx line is kept, key redacted


def test_transport_error_message_is_redacted(monkeypatch):
    def boom(url, params=None, **kw):
        raise httpx.ConnectError(f"cannot reach {httpx.URL(url, params=params)}")
    with pytest.raises(httpx.ConnectError) as ei:
        _get("https://api.openalex.org/works", {"api_key": S}, RateLimiter(0), http_get=boom)
    assert S not in str(ei.value) and "REDACTED" in str(ei.value)


def test_cache_is_shared_between_keyed_and_keyless(tmp_path):
    c = SearchCache(tmp_path / "c.sqlite")
    c.put("openalex", "q", WIN.key(), 5, [{"id": "a"}])  # written by any run: the key is not a cache input
    assert c.get("openalex", "q", WIN.key(), 5) == [{"id": "a"}]
    blob = b"".join(bytes(str(r), "utf8") for r in sqlite3.connect(tmp_path / "c.sqlite").execute("select * from search"))
    assert S.encode() not in blob


def _proxy():
    spec = importlib.util.spec_from_file_location("search_proxy", ROOT / "docker/search_proxy.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_proxy_log_and_502_body_hold_no_sentinel(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENALEX_API_KEY", S)
    log = tmp_path / "proxy.jsonl"
    monkeypatch.setenv("NAVIGATOR_PROXY_LOG", str(log))
    try:
        _get("https://api.openalex.org/works", {"api_key": S}, RateLimiter(0), sleep=lambda s: None,
             http_get=fake_get(429, []))
    except Exception as e:
        _proxy().log_search_error("q", 5, e)
        body = json.dumps({"error": str(e)})
    assert S not in log.read_text() and S not in body and "openalex" in log.read_text()


class Rec:
    def __init__(self):
        self.calls, self.kw = [], []

    def __call__(self, *a, **kw):
        self.calls.append(list(a))
        self.kw.append(kw)
        out = "{}" if a[:1] == ("run",) else ""
        return type("R", (), {"returncode": 1 if a[:1] == ("run",) else 0, "stdout": out, "stderr": "stop"})()


@pytest.mark.parametrize("keyed", [True, False])
def test_key_reaches_proxy_by_name_only(monkeypatch, tmp_path, keyed):
    if keyed:
        monkeypatch.setenv("OPENALEX_API_KEY", S)
    else:
        monkeypatch.delenv("OPENALEX_API_KEY", raising=False)
    rec = Rec()
    monkeypatch.setattr(container, "_docker", rec)
    with pytest.raises(RuntimeError):
        container.run_in_container(["true"], tmp_path / "w", {}, 5, tag="t27")
    proxy_run = next(c for c, kw in zip(rec.calls, rec.kw) if c[:1] == ["run"])
    assert S not in " ".join(" ".join(c) for c in rec.calls)  # never in any docker argv
    assert ("OPENALEX_API_KEY" in proxy_run) is keyed
    if keyed:
        assert proxy_run[proxy_run.index("OPENALEX_API_KEY") - 1] == "-e"
        assert any(kw.get("pass_env") == ("OPENALEX_API_KEY",) for kw in rec.kw)


def test_arc_side_never_gets_the_key(monkeypatch):
    monkeypatch.setenv("OPENALEX_API_KEY", S)
    assert S not in json.dumps(container.arc_env("http://p:8080", {}))
    with pytest.raises(ValueError):
        container.run_in_container(["true"], Path("/tmp/w27"), {"OPENALEX_API_KEY": S}, 5)
    argv = container.arc_run_argv(name="n", envfile=Path("/e"), network="x", workdir=Path("/w"), cpus=1, memory="1g",
                                  pids=10, uid=1000, gid=1000, cmd=["true"])
    assert S not in " ".join(argv)


def test_docker_cli_env_gets_key_only_when_asked(monkeypatch):
    seen = []
    monkeypatch.setattr(container.subprocess, "run", lambda *a, **kw: seen.append(kw["env"]))
    monkeypatch.setenv("OPENALEX_API_KEY", S)
    container._docker("ps")
    container._docker("run", pass_env=("OPENALEX_API_KEY",))
    assert "OPENALEX_API_KEY" not in seen[0] and seen[1]["OPENALEX_API_KEY"] == S


def test_child_logger_record_is_redacted(monkeypatch, caplog):
    monkeypatch.setenv("OPENALEX_API_KEY", S)
    caplog.set_level(logging.DEBUG)
    logging.getLogger("httpcore.http11").debug("send GET https://api.openalex.org/works?api_key=%s&x=1", S)
    logging.getLogger("httpcore.connection").debug("raw %s", S)
    assert S not in caplog.text and "api_key=REDACTED" in caplog.text


def test_argument_only_key_is_redacted_and_repr_is_clean(monkeypatch, caplog):
    monkeypatch.delenv("OPENALEX_API_KEY", raising=False)
    arg = "ARGKEY-SENTINEL-456"
    src = OpenAlexSource(api_key=arg)
    assert arg not in repr(src) and arg not in str(src)
    caplog.set_level(logging.DEBUG)
    logging.getLogger("anything").info("params %s", {"api_key": arg})
    assert arg not in caplog.text
    with pytest.raises(httpx.ConnectError) as ei:
        _get("https://api.openalex.org/works", {"x": 1}, RateLimiter(0),
             http_get=lambda *a, **k: (_ for _ in ()).throw(httpx.ConnectError(f"bad {{'k': '{arg}'}}")))
    assert arg not in str(ei.value)


def test_real_search_path_keyed_failure_leaves_no_sentinel(monkeypatch, tmp_path, caplog):
    """Real OpenAlexSource.search -> _get -> PastSearch + SearchCache; then the proxy 502 body and the skips file."""
    from navigator.search.timesplit import PastSearch
    from navigator.systems import arc_entry
    monkeypatch.setenv("OPENALEX_API_KEY", S)
    caplog.set_level(logging.DEBUG)
    calls = []
    monkeypatch.setattr(sources.httpx, "get", fake_get(500, calls))
    monkeypatch.setattr(sources, "_get", lambda *a, _g=sources._get, **k: _g(*a, sleep=lambda s: None, http_get=fake_get(500, calls), **k))
    db = tmp_path / "c.sqlite"
    ps = PastSearch([OpenAlexSource()], date(2025, 8, 1), SearchCache(db))
    with pytest.raises(Exception) as ei:
        ps.search("q", 5)
    assert calls and calls[0].get("api_key") == S  # the keyed path really ran
    skips = tmp_path / "search_skips.jsonl"
    arc_entry._record_skip(skips, "q", ei.value)
    body = json.dumps({"error": str(ei.value)})
    log = tmp_path / "proxy.jsonl"
    monkeypatch.setenv("NAVIGATOR_PROXY_LOG", str(log))
    _proxy().log_search_error("q", 5, ei.value)
    for text in (skips.read_text(), body, log.read_text(), caplog.text, str(ei.value) + repr(ei.value)):
        assert S not in text
    # the success path stores papers only (the key is never a cache input), so a cache-DB scan would prove nothing


def _scan(caplog, capsys):
    return caplog.text + capsys.readouterr().err


def test_malformed_calls_do_not_raise_and_emit_no_sentinel(monkeypatch, capsys):
    monkeypatch.setenv("OPENALEX_API_KEY", S)
    assert logging.raiseExceptions  # handleError output (with the args repr) must be exercised
    seen = []
    lg = logging.getLogger("t27.bad")  # own handlers: pytest's caplog handler re-raises formatting errors
    lg.propagate, lg.level = False, logging.DEBUG
    sh = logging.StreamHandler()  # stderr as captured by capsys; handleError prints there
    mem = logging.Handler()
    mem.emit = lambda r: seen.append((r.msg, r.args))
    lg.handlers = [sh, mem]
    url = httpx.URL("https://a.b/c?api_key=" + S)
    lg.warning("%s %s api_key=" + S, 1)  # too few args
    lg.warning("GET %s", ["api_key=" + S, 2], 3)  # too many args, list arg
    lg.warning("%s %s", url)  # too few, URL arg
    lg.warning("%d", {"k": S})  # wrong type
    out = capsys.readouterr().err
    assert S not in out and "Logging error" in out  # logging still reported the malformed calls
    assert len(seen) == 4 and all(S not in repr(x) for x in seen)  # nothing raw left on any record


def test_non_str_messages_with_key_are_redacted(monkeypatch, caplog, capsys):
    monkeypatch.setenv("OPENALEX_API_KEY", S)
    caplog.set_level(logging.INFO)
    lg = logging.getLogger("t27.nonstr")
    lg.info(ValueError("bad api_key=" + S))
    lg.info(ValueError("bare " + S))
    lg.info(httpx.URL("https://a.b/c?api_key=" + S))
    lg.info("u=%s t=%s", httpx.URL("https://a.b/c?api_key=" + S), ("x", [S]))
    out = _scan(caplog, capsys)
    assert S not in out and "REDACTED" in out


def test_non_str_msg_and_lazy_args_still_render(caplog):
    caplog.set_level(logging.INFO)
    logging.getLogger("t27.ok").info("n=%d u=%s", 5, httpx.URL("https://a.b/c?api_key=" + S))
    logging.getLogger("t27.ok").info(ValueError("boom"))
    assert "n=5" in caplog.text and "boom" in caplog.text and S not in caplog.text
