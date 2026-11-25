import json
import re
import sys
import importlib.util
import shutil
import subprocess
from pathlib import Path

import pytest

from tests.conftest import write_store
import yaml

from navigator.isolation.snapshot import SnapshotExists, build_arc_config, snapshot_for

ROOT = Path(__file__).resolve().parent.parent
ARC_EXAMPLE = ROOT / "vendor/AutoResearchClaw/config.researchclaw.example.yaml"


def _proxy():
    spec = importlib.util.spec_from_file_location("search_proxy", ROOT / "docker/search_proxy.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture
def seed_dir(tmp_path, monkeypatch):
    d = tmp_path / "dev_seed"
    d.mkdir()
    write_store(d, '{"timestamp": "2020-01-01T00:00:00+00:00", "text": "x"}\n')
    (d / "README.md").write_text("doc")
    monkeypatch.setattr("navigator.isolation.snapshot.DEV_SEED", d)
    return d


def test_snapshot_A_has_no_lessons(tmp_path, seed_dir):
    p = snapshot_for("A", "topic one", 0, tmp_path / "runs")
    assert not list((p / "evolution").glob("*.jsonl"))
    assert not (p / "arc_isolation.yaml").exists()


def test_build_arc_config_disables_web_search(tmp_path, seed_dir):
    p = snapshot_for("A", "t", 0, tmp_path / "runs")
    cfg = build_arc_config("A", p)
    assert cfg["web_search"]["enabled"] is False
    assert yaml.safe_load((p / "arc_config.yaml").read_text()) == cfg
    assert cfg["llm"]["api_key_env"] == "GROQ_API_KEY"
    assert cfg["experiment"] == yaml.safe_load(ARC_EXAMPLE.read_text())["experiment"]


def test_two_topics_with_same_slug_get_different_dirs(tmp_path, seed_dir):
    a = snapshot_for("A", "C++ compilers", 0, tmp_path / "runs")
    b = snapshot_for("A", "C compilers", 0, tmp_path / "runs")
    assert a != b and a.exists() and b.exists()


def test_snapshot_refuses_existing_dir(tmp_path, seed_dir):
    p = snapshot_for("A", "t", 0, tmp_path / "runs")
    (p / "output.txt").write_text("finished run")
    with pytest.raises(SnapshotExists):
        snapshot_for("A", "t", 0, tmp_path / "runs")
    assert (p / "output.txt").read_text() == "finished run"


def test_snapshot_B_copies_dev_seed_not_other_runs(tmp_path, seed_dir):
    runs = tmp_path / "runs"
    a = snapshot_for("B", "t", 0, runs)
    (a / "evolution" / "lessons.jsonl").write_text("polluted-by-run-0\n")  # a run writes lessons
    b = snapshot_for("B", "t", 1, runs)
    text = (b / "evolution" / "lessons.jsonl").read_text()
    assert "polluted" not in text and '"text": "x"' in text
    assert "2020-01-01" not in text  # re-stamped so ARC's 90-day decay does not drop it
    assert not (b / "evolution" / "README.md").exists()
    assert str(a) not in text


def test_two_snapshots_do_not_share_files(tmp_path, seed_dir):
    runs = tmp_path / "runs"
    a, b = snapshot_for("C", "t", 0, runs), snapshot_for("C", "t", 1, runs)
    assert a != b
    files = [p for p in list(a.rglob("*")) + list(b.rglob("*")) if p.is_file()]
    assert files and not any(p.is_symlink() for p in files)
    assert not any(p.stat().st_nlink > 1 for p in files)
    (a / "evolution" / "lessons.jsonl").write_text("changed")
    assert (b / "evolution" / "lessons.jsonl").read_text() != "changed"


def test_dev_seed_is_not_modified(tmp_path, seed_dir):
    before = (seed_dir / "lessons.jsonl").read_text()
    snapshot_for("B", "t", 0, tmp_path / "runs")
    assert (seed_dir / "lessons.jsonl").read_text() == before


ALLOWED_DIFF = {"llm", "literature_search"}  # merged config adds web_search (isolation), see build_arc_config


def _diff_keys(a: dict, d: dict) -> set:
    return {k for k in a.keys() | d.keys() if a.get(k, "<missing>") != d.get(k, "<missing>")}


def _a_and_defaults():
    return (yaml.safe_load((ROOT / "navigator/config/A.yaml").read_text()),
            yaml.safe_load(ARC_EXAMPLE.read_text()))


def test_A_config_diff_allows_only_named_keys():
    a, d = _a_and_defaults()
    assert _diff_keys(a, d) == ALLOWED_DIFF


def test_A_config_diff_fails_on_any_other_key():
    a, d = _a_and_defaults()
    others = [k for k in d if k not in ALLOWED_DIFF]
    assert others
    for k in others:
        mutated = dict(a)
        mutated[k] = "changed"
        assert not _diff_keys(mutated, d) <= ALLOWED_DIFF, k
    extra = dict(a, new_section={"x": 1})
    assert not _diff_keys(extra, d) <= ALLOWED_DIFF


def test_condition_A_config_equals_ARC_defaults_except_llm_and_search():
    a, d = _a_and_defaults()
    for k in ALLOWED_DIFF:
        assert a[k] != d[k]
        a.pop(k), d.pop(k)
    assert a == d


@pytest.mark.parametrize("host", ["api.groq.com", "api.anthropic.com"])
def test_is_allowed_denies_llm_hosts_connect_now(host):
    assert _proxy().is_allowed(host, "") is False  # LLM traffic goes through the host shim only


def test_proxy_allows_own_search_path_only():
    p = _proxy()
    assert p.is_allowed("search-proxy", "/search") is True
    assert p.is_allowed("search-proxy", "/llm/v1/chat/completions") is True
    assert p.is_allowed("search-proxy", "/llm/v2/x") is False
    assert p.is_allowed("search-proxy", "/admin") is False


def test_merged_arc_config_points_llm_at_proxy_shim_path(tmp_path, seed_dir):
    cfg = build_arc_config("A", snapshot_for("A", "t", 0, tmp_path / "runs"))
    assert cfg["llm"]["base_url"] == "http://search-proxy:8080/llm/v1"
    # non-empty placeholder: ARC treats an empty key as "no LLM" (E-L3); it is not a secret
    assert cfg["llm"]["api_key"] == "placeholder-no-secret" and cfg["llm"]["fallback_models"] == []
    assert cfg["llm"]["primary_model"] == "openai/gpt-oss-120b"


def test_arc_container_env_has_no_keys(monkeypatch):
    from navigator.isolation.container import arc_env, run_in_container
    monkeypatch.setenv("GROQ_API_KEY", "gsk-host-secret")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-host-secret")
    env = arc_env("http://search-proxy:8080", {"X": "1"})
    assert not [k for k in env if "KEY" in k or "TOKEN" in k or "SECRET" in k]
    assert "secret" not in "".join(env.values())
    assert env["X"] == "1" and env["HTTP_PROXY"] == "http://search-proxy:8080"
    with pytest.raises(TypeError):  # the escape hatch is gone now the shim holds the keys
        run_in_container(["true"], Path("/tmp/w"), {}, 5, allow_secrets=True)


def test_proxy_forwards_llm_path_to_shim_without_auth(monkeypatch):
    import json
    import threading
    import urllib.request
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    seen = []

    class Up(BaseHTTPRequestHandler):
        def do_POST(self):
            seen.append((self.path, self.headers.get("Authorization"), self.rfile.read(int(self.headers["Content-Length"]))))
            out = b'{"ok": true}'
            self.send_response(201)
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def log_message(self, *a):
            pass

    p = _proxy()
    up, px = ThreadingHTTPServer(("127.0.0.1", 0), Up), ThreadingHTTPServer(("127.0.0.1", 0), p.Handler)
    for s in (up, px):
        threading.Thread(target=s.serve_forever, daemon=True).start()
    monkeypatch.setenv("NAVIGATOR_SHIM_URL", f"http://127.0.0.1:{up.server_address[1]}")
    try:
        req = urllib.request.Request(f"http://127.0.0.1:{px.server_address[1]}/llm/v1/chat/completions",
                                     data=b'{"model": "m"}', headers={"Host": "search-proxy:8080",
                                                                      "Authorization": "Bearer leak"})
        with urllib.request.urlopen(req, timeout=10) as r:
            assert r.status == 201 and json.loads(r.read()) == {"ok": True}
    finally:
        up.shutdown(), px.shutdown()
    assert seen == [("/v1/chat/completions", None, b'{"model": "m"}')]


@pytest.mark.parametrize("host,path", [
    ("example.com", "/"), ("evil.com", "/search"),
    ("api.openalex.org", "/works"), ("export.arxiv.org", "/api/query"), ("api.semanticscholar.org", "/graph/v1/paper/search"),
    ("8.8.8.8", ""), ("127.0.0.1", "/search"), ("[::1]", ""), ("2130706433", ""), ("api.groq.com.evil.com", ""),
])
def test_proxy_denies_everything_else(host, path):
    assert _proxy().is_allowed(host, path) is False


def _argv(**kw):
    from navigator.isolation.container import arc_run_argv
    args = dict(name="nav-arc-x", envfile=Path("/tmp/e"), network="nav-int-x", workdir=Path("/tmp/w"),
                cpus=2.0, memory="4g", pids=256, uid=501, gid=20, cmd=["python", "-c", "1"])
    return arc_run_argv(**{**args, **kw})


def test_docker_argv_has_hardening_flags():
    argv = _argv()
    def val(flag):
        return argv[argv.index(flag) + 1]
    assert val("--network") == "nav-int-x"
    assert val("--cap-drop") == "ALL"
    assert val("--security-opt") == "no-new-privileges"
    assert "--read-only" in argv
    assert val("--pids-limit") == "256" and val("--memory") == "4g" and val("--cpus") == "2.0"
    assert val("--dns") == "127.0.0.1"
    assert val("--dns-search") == "."
    assert val("--user") == "501:20"  # host uid, non-root (Q2)
    assert argv[-3:] == ["python", "-c", "1"]


def test_docker_argv_has_no_dangerous_flags():
    argv = _argv()
    assert "--privileged" not in argv and "host" not in argv
    assert not any("docker.sock" in a for a in argv)
    assert argv.count("-v") == 1
    assert argv[argv.index("-v") + 1] .endswith("/tmp/w:/work")
    assert not any(a.startswith("--user") and a.endswith("0:0") for a in argv)


def test_docker_argv_refuses_root_uid():
    with pytest.raises(ValueError):
        _argv(uid=0)


def test_run_in_container_rejects_secret_env_by_default(tmp_path):
    from navigator.isolation.container import run_in_container
    for k in ("GROQ_API_KEY", "github_token"):
        with pytest.raises(ValueError, match="secret"):
            run_in_container(["true"], tmp_path, {k: "x"}, 5)


def test_dockerignore_excludes_env_and_dev_seed():
    lines = {ln.strip() for ln in (ROOT / ".dockerignore").read_text().splitlines()}
    for need in (".env", ".env.*", "runs/", "cache/", ".git", "navigator/lessons/dev_seed/", "vendor/AutoResearchClaw/docs/"):
        assert need in lines, need


def _docker_up() -> bool:
    if not shutil.which("docker"):
        return False
    return subprocess.run(["docker", "info"], capture_output=True).returncode == 0


PROBE = r"""
import json, socket, urllib.request
r = {}
try:
    socket.create_connection(("1.1.1.1", 443), timeout=5); r["direct_ip"] = "connected"
except OSError as e:
    r["direct_ip"] = "failed"
try:
    socket.getaddrinfo("example.com", 443); r["dns"] = "resolved"
except OSError:
    r["dns"] = "failed"
try:
    with urllib.request.urlopen("http://search-proxy:8080/search?q=transformer&limit=3",
                                timeout=60) as x:
        r["search_status"] = x.status; r["search_is_list"] = isinstance(json.loads(x.read()), list)
except Exception as e:
    r["search_status"] = "error: %r" % e
try:
    s = socket.create_connection(("search-proxy", 8080), timeout=10)
    s.sendall(b"CONNECT example.com:443 HTTP/1.1\r\nHost: example.com:443\r\n\r\n")
    r["connect_example"] = s.recv(200).split(b"\r\n")[0].decode()
except OSError as e:
    r["connect_example"] = "error: %r" % e
print("PROBE" + json.dumps(r))
"""


@pytest.mark.skipif(not _docker_up(), reason="docker daemon not running; container path unverified")
def test_container_blocks_arbitrary_host(tmp_path):
    import json
    from navigator.isolation.container import build_image, run_in_container
    build_image()
    info = run_in_container(["python", "-c", PROBE], tmp_path / "work", {}, 180)
    line = next((ln for ln in info.stdout.splitlines() if ln.startswith("PROBE")), None)
    assert line, f"probe did not run: {info}"
    r = json.loads(line[5:])
    assert r["direct_ip"] == "failed"            # --internal network
    assert r["dns"] == "failed"                   # --dns 127.0.0.1
    assert r["search_status"] == 200 and r["search_is_list"]   # proxy reachable and serving (not a mere connection error)
    assert " 403 " in r["connect_example"]        # reached the proxy, and it refused (an error string fails here)


def test_proxy_logs_each_search_with_papers(tmp_path, monkeypatch):
    p = _proxy()
    log = tmp_path / "proxy.jsonl"
    monkeypatch.setenv("NAVIGATOR_PROXY_LOG", str(log))
    p.log_search("q1", 5, [{"id": "a", "title": "A"}])
    p.log_search("q2", 5, [])
    rows = [json.loads(ln) for ln in log.read_text().splitlines()]
    assert rows == [{"q": "q1", "limit": 5, "papers": [{"id": "a", "title": "A"}]}, {"q": "q2", "limit": 5, "papers": []}]


def test_proxy_logs_failed_search_with_source_and_status(tmp_path, monkeypatch):
    # E-L2 evidence: a failed query leaves a durable row (no "papers" key), never a silent 502
    import threading
    import urllib.error
    import urllib.request
    from http.server import ThreadingHTTPServer
    p = _proxy()
    log = tmp_path / "proxy.jsonl"
    monkeypatch.setenv("NAVIGATOR_PROXY_LOG", str(log))

    class Boom:
        def search(self, q, limit):
            raise RuntimeError("Server error '429' for url 'https://export.arxiv.org/api/query'")
    monkeypatch.setattr(p, "_search", Boom())
    px = ThreadingHTTPServer(("127.0.0.1", 0), p.Handler)
    threading.Thread(target=px.serve_forever, daemon=True).start()
    try:
        req = urllib.request.Request(f"http://127.0.0.1:{px.server_address[1]}/search?q=lang&limit=7",
                                     headers={"Host": "search-proxy:8080"})
        with pytest.raises(urllib.error.HTTPError) as ei:
            urllib.request.urlopen(req, timeout=10)
    finally:
        px.shutdown()
    assert ei.value.code == 502
    (row,) = [json.loads(ln) for ln in log.read_text().splitlines()]
    assert row["q"] == "lang" and row["limit"] == 7 and "papers" not in row
    assert row["source"] == "arxiv" and "429" in row["error"] and row["ts"]


# ---------------- Task 21 Group B ----------------

def test_B1_snapshot_refuses_store_that_mismatches_manifest(tmp_path, seed_dir):
    from navigator.isolation.snapshot import LessonsStoreCorrupt
    (seed_dir / "lessons.jsonl").write_text('{"text": "tampered"}\n')
    for system in ("B", "C"):
        with pytest.raises(LessonsStoreCorrupt):
            snapshot_for(system, "t", 0, tmp_path / "runs")
    assert not (tmp_path / "runs").exists() or not list((tmp_path / "runs").iterdir())  # nothing half-created
    snapshot_for("A", "t", 0, tmp_path / "runs")  # A never reads the store


@pytest.mark.parametrize("case", ["no manifest", "pending manifest", "unreadable manifest"])
def test_B1_snapshot_refuses_unverifiable_store(case, tmp_path, seed_dir):
    from navigator.isolation.snapshot import LessonsStoreCorrupt
    if case == "no manifest":
        (seed_dir / "MANIFEST.json").unlink()
    elif case == "pending manifest":
        (seed_dir / "MANIFEST.json").rename(seed_dir / "MANIFEST.pending.json")
    else:
        (seed_dir / "MANIFEST.json").write_text("{}")
    with pytest.raises(LessonsStoreCorrupt):
        snapshot_for("B", "t", 0, tmp_path / "runs")


def test_B2_snapshot_copies_only_manifest_files(tmp_path, seed_dir):
    (seed_dir / "stray.jsonl").write_text('{"text": "not in the manifest"}\n')
    p = snapshot_for("B", "t", 0, tmp_path / "runs")
    assert sorted(f.name for f in (p / "evolution").iterdir()) == ["lessons.jsonl"]
    assert "not in the manifest" not in (p / "evolution" / "lessons.jsonl").read_text()


def test_B4_snapshot_restamps_2020_lesson_so_it_is_visible(tmp_path, seed_dir):
    from datetime import datetime, timedelta, timezone
    p = snapshot_for("B", "t", 0, tmp_path / "runs")
    rec = json.loads((p / "evolution" / "lessons.jsonl").read_text())
    ts = datetime.fromisoformat(rec["timestamp"])
    assert rec["text"] == "x" and datetime.now(timezone.utc) - ts < timedelta(minutes=5)  # inside ARC's 90 days


# ---------------- final review I6: the ARC image carries only what the container runs ----------------

def _dockerignore_rules():
    out = []
    for ln in (ROOT / ".dockerignore").read_text().splitlines():
        ln = ln.strip()
        if ln and not ln.startswith("#"):
            neg = ln.startswith("!")
            pat = ln[1:] if neg else ln
            rx = "".join(".*" if t == "**" else "[^/]*" if t == "*" else "[^/]" if t == "?" else re.escape(t)
                         for t in re.findall(r"\*\*|\*|\?|[^*?]+", pat.strip("/")))
            out.append((neg, re.compile(rx + r"\Z")))
    return out


def _in_context(rel: str, rules) -> bool:
    """Docker's .dockerignore semantics (pure Python): a rule matches a path or any of its parent directories, the
    last matching rule wins, `!` re-includes. Cannot prove what a real `docker build` sends; it checks the rules."""
    parts = rel.split("/")
    prefixes = ["/".join(parts[:i]) for i in range(1, len(parts) + 1)]
    keep = True
    for neg, rx in rules:
        if any(rx.match(p) for p in prefixes):
            keep = neg
    return keep


def _copy_sources():
    out = []
    for ln in (ROOT / "docker/arc.Dockerfile").read_text().splitlines():
        if ln.strip().upper().startswith("COPY "):
            out += ln.split()[1:-1]
    return out


def _image_files():
    """Repo files a build would put in the image: under a COPY source and kept by .dockerignore."""
    files = subprocess.run(["git", "-C", str(ROOT), "ls-files"], capture_output=True, text=True).stdout.split()
    rules, srcs = _dockerignore_rules(), _copy_sources()
    return {f for f in files if _in_context(f, rules) and any(f == s or f.startswith(s.rstrip("/") + "/")
                                                              for s in srcs)}


FORBIDDEN_IN_IMAGE = ["navigator/guards/known_later.json", "navigator/guards/quiz.json",
                      "navigator/guards/search_control.json", "navigator/topics/split.json",
                      "navigator/topics/key_papers.json", "navigator/topics/topics.json",
                      "navigator/scoring/judge_prompt.txt", "navigator/scoring/judge.py",
                      "navigator/labeling/cli.py", "navigator/loop/gate.py", "navigator/devbaseline/lessons.py",
                      "navigator/integrity/rate.py", "navigator/experiment.py", "tests/test_guards.py",
                      "docs/runbook.md", "scripts/build_guard_data.py"]
NEEDED_IN_IMAGE = ["navigator/__init__.py", "navigator/types.py", "navigator/llm.py", "navigator/config/__init__.py",
                   "navigator/config/loader.py", "navigator/loop/__init__.py", "navigator/loop/trace.py",
                   "navigator/search/__init__.py", "navigator/search/cache.py", "navigator/search/sources.py",
                   "navigator/search/timesplit.py", "navigator/systems/__init__.py", "navigator/systems/arc_entry.py",
                   "docker/search_proxy.py", "pyproject.toml"]


def test_I6_image_has_no_post_T_guard_data_split_or_judge():
    files = _image_files()
    rules = _dockerignore_rules()
    for f in FORBIDDEN_IN_IMAGE:
        assert f not in files, f"{f} would be in the ARC image"
        assert not _in_context(f, rules), f"{f} is in the docker build context (.dockerignore)"
    assert not any(f.startswith(("navigator/guards/", "navigator/topics/", "navigator/scoring/", "navigator/labeling/",
                                 "navigator/devbaseline/", "navigator/integrity/", "tests/", "docs/", "scripts/"))
                   for f in files)
    assert "COPY navigator /app/navigator" not in (ROOT / "docker/arc.Dockerfile").read_text()


def test_I6_image_has_every_module_the_container_imports():
    files = _image_files()
    assert all(f in files for f in NEEDED_IN_IMAGE), sorted(set(NEEDED_IN_IMAGE) - files)
    # the container's imports: arc_entry (python -m navigator.systems.arc_entry) and search_proxy's PastSearch
    code = ("import sys; import navigator.systems.arc_entry, navigator.search.timesplit, navigator.search.cache, "
            "navigator.search.sources; print(' '.join(sorted(m for m in sys.modules if m.startswith('navigator'))))")
    mods = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT).stdout.split()
    for m in mods:
        path = m.replace(".", "/")
        assert f"{path}.py" in files or f"{path}/__init__.py" in files, f"{m} is imported in the container but missing"


def test_I6_dockerignore_matcher_semantics():
    rules = [(False, re.compile(r"a/[^/]*\Z")), (True, re.compile(r"a/b\Z"))]
    assert not _in_context("a/c/x.py", rules) and _in_context("a/b/x.py", rules) and _in_context("z.py", rules)


# ---- Task 22 review I1, I2: the merged ARC config follows the agent spec

def _cfg_for(provider, model, **ollama):
    from navigator.config.loader import ModelSpec, OllamaConfig, load_config
    base = load_config(ROOT / "navigator/config/base.yaml")
    spec = (ModelSpec(provider="ollama", model=model, training_cutoff=None, training_cutoff_documented=False)
            if provider == "ollama" else base.agent.model_copy(update={"model": model}))
    return base.model_copy(update={"agent": spec, "ollama": OllamaConfig(**ollama)})


@pytest.mark.parametrize("provider,model", [("groq", "some/other-groq-model"), ("ollama", "qwen3:8b")])
def test_build_arc_config_sets_primary_model_from_agent_spec(tmp_path, seed_dir, provider, model):
    cfg = build_arc_config("A", snapshot_for("A", "t", 0, tmp_path / "runs"), cfg=_cfg_for(provider, model))
    assert cfg["llm"]["primary_model"] == model and cfg["llm"]["fallback_models"] == []
    on_disk = yaml.safe_load((tmp_path / "runs").glob("A__*").__next__().joinpath("arc_config.yaml").read_text())
    assert on_disk["llm"]["primary_model"] == model


def test_arc_timeout_exceeds_ollama_timeout(tmp_path, seed_dir):
    runs = tmp_path / "runs"
    c = build_arc_config("A", snapshot_for("A", "t", 0, runs), cfg=_cfg_for("ollama", "qwen3:8b"))
    assert c["llm"]["timeout_sec"] == 1800  # max(900 + 300, 1800)
    c = build_arc_config("A", snapshot_for("A", "t", 1, runs), cfg=_cfg_for("ollama", "qwen3:8b", timeout_s=2000))
    assert c["llm"]["timeout_sec"] == 2300 > 2000
    c = build_arc_config("A", snapshot_for("A", "t", 2, runs), cfg=_cfg_for("groq", "openai/gpt-oss-120b"))
    assert "timeout_sec" not in c["llm"]  # other providers keep ARC's own default (600 s)


def test_timeout_key_excluded_from_protocol_hash(tmp_path, seed_dir):
    from navigator.config.loader import scientific_config_hash
    d = yaml.safe_load((ROOT / "navigator/config/base.yaml").read_text())
    h = scientific_config_hash(yaml.safe_dump(d))
    d["ollama"]["timeout_s"] = 3000  # the only input of ARC's timeout_sec
    assert scientific_config_hash(yaml.safe_dump(d)) == h
    runs = tmp_path / "runs"
    a = build_arc_config("A", snapshot_for("A", "t", 0, runs), cfg=_cfg_for("ollama", "m", timeout_s=900))
    b = build_arc_config("A", snapshot_for("A", "t", 1, runs), cfg=_cfg_for("ollama", "m", timeout_s=3000))
    assert a["llm"]["timeout_sec"] != b["llm"]["timeout_sec"]
    assert {k: v for k, v in a["llm"].items() if k != "timeout_sec"} == \
        {k: v for k, v in b["llm"].items() if k != "timeout_sec"}
    assert "timeout_sec" not in yaml.safe_load((ROOT / "navigator/config/A.yaml").read_text())["llm"]


MERGED_LLM_KEYS = {"base_url", "api_key", "fallback_models", "primary_model", "timeout_sec"}


def test_A_config_diff_allows_only_named_keys_including_model_keys(tmp_path, seed_dir):
    a = yaml.safe_load((ROOT / "navigator/config/A.yaml").read_text())
    merged = build_arc_config("A", snapshot_for("A", "t", 0, tmp_path / "runs"), cfg=_cfg_for("ollama", "qwen3:8b"))
    assert _diff_keys(merged, a) <= {"llm", "web_search"}
    llm_diff = _diff_keys(merged["llm"], a["llm"])
    assert llm_diff == {"base_url", "api_key", "primary_model", "timeout_sec"} and llm_diff <= MERGED_LLM_KEYS
    for k in set(a["llm"]) - MERGED_LLM_KEYS:  # any other llm key changed would show up
        assert k in _diff_keys(dict(merged["llm"], **{k: "changed"}), a["llm"])
