"""Gap-to-paper matcher: the k most similar future papers by embedding cosine. Scoring only; refuses to run in the agent."""
import logging
import os
import sqlite3
from pathlib import Path
from typing import Protocol

import numpy as np

from navigator.search.sources import ForbiddenInAgent, in_agent
from navigator.types import Gap, Paper

log = logging.getLogger(__name__)

# SPECTER2 needs the `adapters` package, which is not installed; the sentence-transformers port of SPECTER v1 is used (decisions.md).
MODEL_ID = "sentence-transformers/allenai-specter"
MODEL_REVISION = "2c68eeca61259b2dd70c3f2628219f925df7031a"
MODEL_KEY = f"{MODEL_ID}@{MODEL_REVISION}"
# Exact embedded string for a paper: f"{title} [SEP] {abstract}" (the literal tokenises to the BERT separator token).
TEXT_FORMAT = "{title} [SEP] {abstract}"
DEFAULT_CACHE = Path(os.environ.get("NAVIGATOR_EMBED_CACHE", "runs/embed_cache.sqlite"))


class Embedder(Protocol):
    model_key: str

    def embed(self, texts: list[str]) -> np.ndarray: ...  # one L2-normalised row per text


class Specter2Embedder:
    model_key = MODEL_KEY

    def __init__(self):
        self._model = None

    def embed(self, texts: list[str]) -> np.ndarray:
        if in_agent():
            raise ForbiddenInAgent("the matcher embedder must never load inside the agent process")
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(MODEL_ID, revision=MODEL_REVISION)
        return np.asarray(self._model.encode(texts, normalize_embeddings=True), dtype=np.float32)


def paper_text(p: Paper) -> str:
    return TEXT_FORMAT.format(title=p.title.strip(), abstract=p.abstract.strip())


def _cached_embed(emb: Embedder, papers: list[Paper], path: Path) -> dict[str, np.ndarray]:
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    try:
        db.execute("CREATE TABLE IF NOT EXISTS emb (id TEXT, model TEXT, vec BLOB, PRIMARY KEY (id, model))")
        out = {}
        for p in papers:
            r = db.execute("SELECT vec FROM emb WHERE id=? AND model=?", (p.id, emb.model_key)).fetchone()
            if r:
                out[p.id] = np.frombuffer(r[0], dtype=np.float32)
        todo = [p for p in papers if p.id not in out]
        if todo:
            vecs = np.asarray(emb.embed([paper_text(p) for p in todo]), dtype=np.float32)
            for p, v in zip(todo, vecs):
                out[p.id] = v
                db.execute("INSERT OR REPLACE INTO emb VALUES (?,?,?)", (p.id, emb.model_key, v.tobytes()))
            db.commit()
        return out
    finally:
        db.close()


def top_k_similar(gap: Gap, pool: list[Paper], k: int = 20, *, embedder: Embedder | None = None,
                  cache_path: Path | str | None = None) -> list[Paper]:
    if in_agent():
        raise ForbiddenInAgent("top_k_similar must never run inside the agent process")
    if not gap.text.strip():
        raise ValueError("gap text is empty")
    usable = []
    for p in pool:
        if p.title.strip() or p.abstract.strip():
            usable.append(p)
        else:
            log.warning("matcher: skipping paper %s with empty title and abstract", p.id)
    if not usable:
        return []
    emb = embedder or Specter2Embedder()
    vecs = _cached_embed(emb, usable, Path(cache_path or DEFAULT_CACHE))
    g = np.asarray(emb.embed([gap.text.strip()]), dtype=np.float32)[0]
    scored = sorted(usable, key=lambda p: (-float(vecs[p.id] @ g), p.id))
    return scored[:k]
