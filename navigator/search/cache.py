"""SQLite search cache keyed by (source, query, window). Stores raw results; callers re-check dates."""
import json
import sqlite3
from pathlib import Path


class SearchCache:
    def __init__(self, path: str | Path):
        self.path = str(path)
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        with self._db() as db:
            db.execute("CREATE TABLE IF NOT EXISTS search (source TEXT, query TEXT, window TEXT, "
                       "lim INTEGER, payload TEXT, PRIMARY KEY (source, query, window))")

    def _db(self):
        return sqlite3.connect(self.path, timeout=30)  # per-call connection: safe across threads

    def get(self, source: str, query: str, window: str, limit: int) -> list[dict] | None:
        with self._db() as db:
            row = db.execute("SELECT lim, payload FROM search WHERE source=? AND query=? AND window=?",
                             (source, query, window)).fetchone()
        # a stored result fetched with a smaller limit cannot serve a larger request
        return json.loads(row[1]) if row and row[0] >= limit else None

    def put(self, source: str, query: str, window: str, limit: int, items: list[dict]) -> None:
        with self._db() as db:
            db.execute("INSERT OR REPLACE INTO search VALUES (?,?,?,?,?)",
                       (source, query, window, limit, json.dumps(items)))
