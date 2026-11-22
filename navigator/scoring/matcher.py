"""Gap-to-paper matcher: the k most similar future papers by embedding cosine. Scoring only; refuses to run in the agent."""
import hashlib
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


class SpecterEmbedder:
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


def _unit(v: np.ndarray) -> np.ndarray | None:
    """L2-normalise; None for a zero-norm or non-finite vector. Done here so custom embedders need not normalise."""
    v = np.asarray(v, dtype=np.float32)
    n = float(np.linalg.norm(v))
    return v / n if np.isfinite(v).all() and np.isfinite(n) and n > 0 else None


def _cached_embed(emb: Embedder, papers: list[Paper], path: Path) -> dict[str, np.ndarray]:
    """Cache key: (paper id, model key, sha256 of the embedded text), so edited text or another model re-embeds."""
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    try:
        db.execute("CREATE TABLE IF NOT EXISTS emb2 (id TEXT, model TEXT, h TEXT, vec BLOB, PRIMARY KEY (id, model, h))")
        out, todo = {}, []
        for p in papers:
            h = hashlib.sha256(paper_text(p).encode()).hexdigest()
            r = db.execute("SELECT vec FROM emb2 WHERE id=? AND model=? AND h=?", (p.id, emb.model_key, h)).fetchone()
            if r:
                out[p.id] = np.frombuffer(r[0], dtype=np.float32)
            else:
                todo.append((p, h))
        if todo:
            vecs = emb.embed([paper_text(p) for p, _ in todo])
            for (p, h), v in zip(todo, vecs):
                u = _unit(v)
                if u is None:
                    log.warning("matcher: skipping paper %s with a zero or non-finite embedding", p.id)
                    continue
                out[p.id] = u
                db.execute("INSERT OR REPLACE INTO emb2 VALUES (?,?,?,?)", (p.id, emb.model_key, h, u.tobytes()))
            db.commit()
        return out
    finally:
        db.close()


def top_k_similar(gap: Gap, pool: list[Paper], k: int = 20, *, embedder: Embedder | None = None,
                  cache_path: Path | str | None = None) -> list[Paper]:
    if in_agent():
        raise ForbiddenInAgent("top_k_similar must never run inside the agent process")
    if k < 1:
        raise ValueError("k must be >= 1")
    if not gap.text.strip():
        raise ValueError("gap text is empty")
    usable, seen = [], set()
    for p in pool:
        if not (p.title.strip() or p.abstract.strip()):
            log.warning("matcher: skipping paper %s with empty title and abstract", p.id)
        elif p.id in seen:
            log.warning("matcher: dropping duplicate paper id %s (first kept)", p.id)
        else:
            seen.add(p.id)
            usable.append(p)
    if not usable:
        return []
    emb = embedder or SpecterEmbedder()
    g = _unit(emb.embed([gap.text.strip()])[0])
    if g is None:
        raise ValueError("gap embedding is zero or non-finite")
    vecs = _cached_embed(emb, usable, Path(cache_path or DEFAULT_CACHE))
    scored = sorted((p for p in usable if p.id in vecs), key=lambda p: (-float(vecs[p.id] @ g), p.id))
    return scored[:k]
