"""Topics and the frozen dev/test/dry split. The agent receives topic_area(id) only: a short area name."""
import hashlib
import json
from pathlib import Path

from pydantic import BaseModel

HERE = Path(__file__).parent
TOPICS_PATH = HERE / "topics.json"
SPLIT_PATH = HERE / "split.json"
LOCK_PATH = HERE / "split.lock"
TOPICS_LOCK_PATH = HERE / "topics.lock"
KEY_PAPERS_PATH = HERE / "key_papers.json"


class SplitChanged(Exception):
    pass


class TopicsChanged(Exception):
    pass


class KeyPapersNotReviewed(Exception):
    pass


class TopicNotAllowed(ValueError):
    pass


class Topic(BaseModel):
    id: str
    area: str


class Split(BaseModel):
    dev: list[str]
    test: list[str]
    dry: list[str]


def load_topics() -> list[Topic]:
    return [Topic(**t) for t in json.loads(TOPICS_PATH.read_text())]


def load_split() -> Split:
    d = json.loads(SPLIT_PATH.read_text())
    return Split(dev=d["dev"], test=d["test"], dry=d["dry"])


def allowed_topic_set(dry_run: bool) -> frozenset[str]:
    """Topics the loop (and the improver's view of it) may touch: dev, plus dry in a dry run. Never a test topic."""
    sp = load_split()
    out = frozenset(sp.dev) | (frozenset(sp.dry) if dry_run else frozenset())
    if out & set(sp.test):
        raise TopicNotAllowed(f"test topics in the allowed set: {sorted(out & set(sp.test))}")
    return out


def check_allowed(allowed: frozenset[str] | None) -> frozenset[str]:
    """The allowed set a caller passed (default: dev only); it must lie inside dev UNION dry, so no test or unknown
    id can be added through any argument."""
    if allowed is None:
        return frozenset(load_split().dev)
    if not frozenset(allowed) <= allowed_topic_set(True):
        raise TopicNotAllowed(f"allowed topics outside dev and dry: {sorted(set(allowed) - allowed_topic_set(True))}")
    return frozenset(allowed)


def topic_area(topic_id: str) -> str:
    for t in load_topics():
        if t.id == topic_id:
            return t.area
    raise KeyError(topic_id)


def assert_split_frozen() -> None:
    if hashlib.sha256(SPLIT_PATH.read_bytes()).hexdigest() != LOCK_PATH.read_text().strip():
        raise SplitChanged(f"{SPLIT_PATH} differs from the sha256 in {LOCK_PATH}")


def assert_topics_frozen() -> None:
    if hashlib.sha256(TOPICS_PATH.read_bytes()).hexdigest() != TOPICS_LOCK_PATH.read_text().strip():
        raise TopicsChanged(f"{TOPICS_PATH} differs from the sha256 in {TOPICS_LOCK_PATH}")


def load_key_papers(topic_id: str, allow_proposed: bool = False, path: Path = KEY_PAPERS_PATH) -> list[dict]:
    """Entries (key, doi, arxiv_id, title, ...) of a dev topic's landmark pre-T papers; a paper counts as kept
    if any of its ids matches (navigator.loop.evals.missed_key_papers).
    Refuses an unreviewed (script-proposed) list unless allow_proposed (tests, dev dry runs)."""
    d = json.loads(path.read_text())
    if d.get("status") != "reviewed" and not allow_proposed:
        raise KeyPapersNotReviewed(f"{path} has status {d.get('status')!r}; the team must review it first")
    return d["topics"][topic_id]["papers"]
