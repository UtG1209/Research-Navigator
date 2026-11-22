import pytest

from navigator.search import sources


@pytest.fixture(autouse=True)
def _fresh_agent_state(monkeypatch):
    monkeypatch.delenv("NAVIGATOR_AGENT", raising=False)
    sources._reset_cutoff_for_tests()
    yield
    sources._reset_cutoff_for_tests()
