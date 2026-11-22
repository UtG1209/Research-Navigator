import importlib.util
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

from navigator.isolation.snapshot import snapshot_for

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
    assert yaml.safe_load((p / "arc_isolation.yaml").read_text())["web_search"]["enabled"] is False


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
    # re-snapshotting the same key gives a fresh copy
    again = snapshot_for("C", "t", 0, runs)
    assert (again / "evolution" / "lessons.jsonl").read_text() != "changed"


def test_dev_seed_is_not_modified(tmp_path, seed_dir):
    before = (seed_dir / "lessons.jsonl").read_text()
    snapshot_for("B", "t", 0, tmp_path / "runs")
    assert (seed_dir / "lessons.jsonl").read_text() == before


def test_condition_A_config_equals_ARC_defaults_except_llm_and_search():
    a = yaml.safe_load((ROOT / "navigator/config/A.yaml").read_text())
    d = yaml.safe_load(ARC_EXAMPLE.read_text())
    assert a["llm"] != d["llm"] and a["literature_search"] != d["literature_search"]
    for k in ("llm", "literature_search"):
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


def _docker_up() -> bool:
    if not shutil.which("docker"):
        return False
    return subprocess.run(["docker", "info"], capture_output=True).returncode == 0


@pytest.mark.skipif(not _docker_up(), reason="docker daemon not running; container path unverified")
def test_container_blocks_arbitrary_host(tmp_path):
    from navigator.isolation.container import build_image, run_in_container
    build_image()
    code = ("import urllib.request,sys\n"
            "try:\n urllib.request.urlopen('https://example.com', timeout=10)\n print('REACHED')\n"
            "except Exception as e:\n print('BLOCKED', e)\n")
    info = run_in_container(["python", "-c", code], tmp_path, {}, 120)
    assert "BLOCKED" in info.stdout and "REACHED" not in info.stdout
