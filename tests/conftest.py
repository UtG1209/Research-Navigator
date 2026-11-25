import pytest

from navigator.search import sources


@pytest.fixture(autouse=True)
def _fresh_agent_state(monkeypatch):
    monkeypatch.delenv("NAVIGATOR_AGENT", raising=False)
    sources._reset_cutoff_for_tests()
    yield
    sources._reset_cutoff_for_tests()


def pytest_configure(config):
    config.addinivalue_line("markers", "llm_check: keep the ARC zero-LLM-call check (E-L3) on for this test")


@pytest.fixture(autouse=True)
def _no_llm_check(request, monkeypatch):
    """Most ARC fakes make no shim call; they run with the check off. Mark a test llm_check to keep it on."""
    if "llm_check" not in request.keywords:
        from navigator.systems import arc_runner
        monkeypatch.setattr(arc_runner, "LLM_STAGES", frozenset())


def write_store(d, text: str, name: str = "lessons.jsonl"):
    """A frozen dev_seed store as build_dev_seed leaves it: the store file plus a MANIFEST.json with its sha256."""
    import hashlib
    import json
    from pathlib import Path
    d = Path(d)
    (d / name).write_text(text)
    (d / "MANIFEST.json").write_text(json.dumps({"lessons_file": name, "store_sha256":
                                                 hashlib.sha256((d / name).read_bytes()).hexdigest()}))
