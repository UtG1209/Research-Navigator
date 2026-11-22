import importlib.util
import shutil
import subprocess
from pathlib import Path

import pytest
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
    (d / "lessons.jsonl").write_text('{"timestamp": "2020-01-01T00:00:00+00:00", "text": "x"}\n')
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
def test_proxy_allows_llm_hosts(host):
    assert _proxy().is_allowed(host, "") is True


def test_proxy_allows_own_search_path_only():
    p = _proxy()
    assert p.is_allowed("search-proxy", "/search") is True
    assert p.is_allowed("search-proxy", "/admin") is False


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
