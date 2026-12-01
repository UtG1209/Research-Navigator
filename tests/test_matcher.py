import json
import os
from datetime import date
from pathlib import Path

import numpy as np
import pytest

from navigator.scoring.matcher import SpecterEmbedder, paper_text, top_k_similar
from navigator.search.sources import ForbiddenInAgent
from navigator.types import Gap, Paper


class Fake:
    model_key = "fake@1"

    def __init__(self, vecs: dict[str, list[float]]):
        self.vecs, self.calls = vecs, []

    def embed(self, texts):
        self.calls.extend(texts)
        v = np.array([self.vecs[t] for t in texts], dtype=float)
        return v / np.linalg.norm(v, axis=1, keepdims=True)


def P(id, title="t", abstract="a"):
    return Paper(id=id, title=title, abstract=abstract, published=date(2025, 1, 1), source="x")


G = Gap(text="gap", rank=1)


def fake_for(papers_vecs):
    vecs = {"gap": [1, 0]}
    for p, v in papers_vecs:
        vecs[paper_text(p)] = v
    return Fake(vecs)


def run(pool, vecs, tmp_path, k=20, gap=G):
    return top_k_similar(gap, pool, k, embedder=fake_for(zip(pool, vecs)), cache_path=tmp_path / "c.sqlite")


def test_returns_k_most_similar_in_order(tmp_path):
    pool = [P("a", "ta"), P("b", "tb"), P("c", "tc"), P("d", "td")]
    out = run(pool, [[0, 1], [1, 1], [1, 0], [2, 1]], tmp_path, k=3)
    assert [p.id for p in out] == ["c", "d", "b"]


def test_small_pool_returns_all(tmp_path):
    pool = [P("a", "ta"), P("b", "tb")]
    assert [p.id for p in run(pool, [[0, 1], [1, 0]], tmp_path)] == ["b", "a"]


def test_empty_pool_returns_empty(tmp_path):
    assert run([], [], tmp_path) == []


def test_ties_broken_by_id(tmp_path):
    pool = [P("z", "tz"), P("a", "ta"), P("m", "tm")]
    assert [p.id for p in run(pool, [[1, 0]] * 3, tmp_path)] == ["a", "m", "z"]


def test_embedding_cached_per_paper_id(tmp_path):
    pool = [P("a", "ta")]
    emb = fake_for([(pool[0], [1, 1])])
    for _ in range(2):
        top_k_similar(G, pool, embedder=emb, cache_path=tmp_path / "c.sqlite")
    assert emb.calls.count(paper_text(pool[0])) == 1


def test_empty_gap_text_raises(tmp_path):
    with pytest.raises(ValueError):
        run([P("a")], [[1, 0]], tmp_path, gap=Gap(text="  ", rank=1))


def test_blank_paper_skipped(tmp_path, caplog):
    pool = [P("blank", "", ""), P("a", "ta")]
    emb = fake_for([(pool[1], [1, 0])])
    out = top_k_similar(G, pool, embedder=emb, cache_path=tmp_path / "c.sqlite")
    assert [p.id for p in out] == ["a"] and "blank" in caplog.text


def test_forbidden_in_agent(tmp_path, monkeypatch):
    monkeypatch.setenv("NAVIGATOR_AGENT", "1")
    with pytest.raises(ForbiddenInAgent):
        run([P("a")], [[1, 0]], tmp_path)
    with pytest.raises(ForbiddenInAgent):
        SpecterEmbedder().embed(["x"])


def test_changed_text_same_id_reembeds(tmp_path):
    a1, a2 = P("a", "old"), P("a", "new")
    emb = fake_for([(a1, [1, 0]), (a2, [1, 1])])
    for p in (a1, a2):
        top_k_similar(G, [p], embedder=emb, cache_path=tmp_path / "c.sqlite")
    assert len(emb.calls) - emb.calls.count("gap") == 2


def test_cross_model_key_does_not_share_cache(tmp_path):
    p = P("a", "ta")
    e1, e2 = fake_for([(p, [1, 0])]), fake_for([(p, [1, 0])])
    e2.model_key = "fake@2"
    for e in (e1, e2):
        top_k_similar(G, [p], embedder=e, cache_path=tmp_path / "c.sqlite")
    assert paper_text(p) in e1.calls and paper_text(p) in e2.calls


def test_unnormalised_embedder_output_gives_cosine_ranking(tmp_path):
    pool = [P("a", "ta"), P("b", "tb")]
    emb = fake_for([(pool[0], [10, 10]), (pool[1], [1, 0.2])])
    emb.embed = lambda texts, f=emb.vecs: np.array([f[t] for t in texts], dtype=float)  # raw, not normalised
    out = top_k_similar(G, pool, embedder=emb, cache_path=tmp_path / "c.sqlite")
    assert [p.id for p in out] == ["b", "a"]


@pytest.mark.parametrize("bad", [[0, 0], [float("nan"), 1]])
def test_bad_vector_paper_skipped(tmp_path, bad, caplog):
    pool = [P("bad", "tb"), P("a", "ta")]
    out = run(pool, [bad, [1, 0]], tmp_path)
    assert [p.id for p in out] == ["a"] and "bad" in caplog.text


@pytest.mark.parametrize("bad", [[0, 0], [float("nan"), 1]])
def test_bad_vector_gap_raises(tmp_path, bad):
    emb = Fake({"gap": bad, paper_text(P("a")): [1, 0]})
    emb.embed = lambda texts, f=emb.vecs: np.array([f[t] for t in texts], dtype=float)
    with pytest.raises(ValueError):
        top_k_similar(G, [P("a")], embedder=emb, cache_path=tmp_path / "c.sqlite")


def test_k_must_be_positive(tmp_path):
    with pytest.raises(ValueError):
        run([P("a")], [[1, 0]], tmp_path, k=0)


def test_duplicate_ids_deduped_and_embedded_once(tmp_path):
    p = P("a", "ta")
    emb = fake_for([(p, [1, 0])])
    out = top_k_similar(G, [p, p.model_copy()], embedder=emb, cache_path=tmp_path / "c.sqlite")
    assert [x.id for x in out] == ["a"] and emb.calls.count(paper_text(p)) == 1


@pytest.mark.slow
@pytest.mark.skipif(os.environ.get("RUN_SLOW") != "1", reason="set RUN_SLOW=1 to download the real model")
def test_real_model_matches_pinned_fixture(tmp_path):
    fx = json.loads((Path(__file__).parent / "fixtures" / "specter_pinned.json").read_text())
    pool = [Paper(published=date(2025, 1, 1), source="x", **p) for p in fx["papers"]]
    out = top_k_similar(Gap(text=fx["gap"], rank=1), pool, 3, cache_path=tmp_path / "c.sqlite")
    assert [p.id for p in out] == fx["expected_ranking"]


class FakeModel:
    """Stands in for SentenceTransformer; `fail` maps a 1-based encode call number to the exception it raises."""

    def __init__(self, fail=None):
        self.fail, self.batches, self.to_calls = fail or {}, [], []

    def encode(self, texts, normalize_embeddings=True, batch_size=32):
        self.batches.append(list(texts))
        if len(self.batches) in self.fail:
            raise self.fail[len(self.batches)]
        return np.array([[float(len(t)), 1.0] for t in texts]) / 1.0

    def to(self, dev):
        self.to_calls.append(dev)
        return self


def _embedder(model):
    e = SpecterEmbedder()
    e._model = model
    return e


TEXTS = [f"t{'x' * i}" for i in range(20)]


def test_embed_encodes_in_batches_of_8_and_keeps_order():
    m = FakeModel()
    out = _embedder(m).embed(TEXTS)
    assert [len(b) for b in m.batches] == [8, 8, 4]
    assert out.shape == (20, 2) and out.dtype == np.float32
    assert [r[0] for r in out] == [float(len(t)) for t in TEXTS]
    assert m.to_calls == []


def test_embed_retries_batch_once_after_oom(caplog):
    import torch
    m = FakeModel({2: torch.OutOfMemoryError("MPS out of memory")})
    out = _embedder(m).embed(TEXTS)
    assert len(m.batches) == 4 and m.batches[1] == m.batches[2]
    assert m.to_calls == [] and out.shape == (20, 2)


def test_embed_falls_back_to_cpu_after_second_oom(caplog):
    err = RuntimeError("MPS command buffer execution failed: Insufficient Memory")
    m = FakeModel({1: err, 2: err})
    with caplog.at_level("WARNING"):
        out = _embedder(m).embed(TEXTS)
    assert m.to_calls == ["cpu"]
    assert len(m.batches) == 5 and m.batches[0] == m.batches[1] == m.batches[2]
    assert out.shape == (20, 2) and out.dtype == np.float32
    assert sum("cpu" in r.message.lower() for r in caplog.records) == 1


def test_embed_does_not_swallow_other_errors():
    m = FakeModel({1: RuntimeError("shape mismatch")})
    with pytest.raises(RuntimeError, match="shape"):
        _embedder(m).embed(TEXTS)
    assert len(m.batches) == 1


def test_default_embedder_loads_model_once_across_gaps(tmp_path, monkeypatch):
    import sys
    import types
    from navigator.scoring import matcher
    built = []

    class FakeST:
        def __init__(self, *a, **k):
            built.append(1)

        def encode(self, texts, **k):
            return np.array([[1.0, float(len(t) % 5 + 1)] for t in texts], dtype=np.float32)

    monkeypatch.setitem(sys.modules, "sentence_transformers", types.SimpleNamespace(SentenceTransformer=FakeST))
    monkeypatch.setattr(matcher, "_default", None)
    assert not built  # lazy
    pool = [P("a"), P("b"), P("c")]
    first = None
    for i in range(5):
        out = top_k_similar(Gap(text=f"gap {i}", rank=1), pool, 2, cache_path=tmp_path / "c.sqlite")
        first = first or out
    assert len(built) == 1
    top_k_similar(Gap(text="another", rank=1), pool, 2, cache_path=tmp_path / "c.sqlite")
    assert len(built) == 1
