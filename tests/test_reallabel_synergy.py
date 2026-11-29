import shutil
from pathlib import Path

import pytest

from navigator.reallabel.metrics import eval_screening, screen_metrics
from navigator.reallabel.synergy import Record, load_synergy, sample_review

FIX = Path(__file__).parent / "fixtures" / "synergy_mini.csv"


def recs(n_inc, n_exc):
    return [Record("rev", f"i{k}", "t", "a", True) for k in range(n_inc)] + [
        Record("rev", f"e{k}", "t", "a", False) for k in range(n_exc)
    ]


def test_load_fixture(tmp_path):
    shutil.copy(FIX, tmp_path / "mini.csv")
    out = load_synergy(tmp_path)
    assert list(out) == ["mini"]
    rows = out["mini"]
    assert [r.record_id for r in rows] == ["r1", "r2", "r3", "r4", "r5", "r6"]
    assert [r.include for r in rows] == [True] * 3 + [False] * 3
    assert rows[0].abstract == "Abstract, with comma" and rows[0].review == "mini"


def test_load_rejects_bad_files(tmp_path):
    (tmp_path / "a.csv").write_text("record_id,title,label_included\nx,t,1\n")
    with pytest.raises(ValueError, match="abstract"):
        load_synergy(tmp_path)
    (tmp_path / "a.csv").write_text("record_id,title,abstract,label_included\nx,t,a,2\n")
    with pytest.raises(ValueError, match="label"):
        load_synergy(tmp_path)


def test_sample_deterministic_and_capped():
    rs = recs(10, 50)
    a, b = sample_review(rs, 8, 3), sample_review(rs, 8, 3)
    assert a == b and len(a) == 8
    assert sum(r.include for r in a) == 4
    assert sample_review(rs, 8, 4) != a
    small = sample_review(recs(2, 1), 8, 0)
    assert len(small) == 3
    assert len(sample_review(recs(10, 2), 8, 0)) <= 8


def test_metrics_hand_computed():
    rs = load_rows()
    m = screen_metrics(rs, {"r1", "r2", "r4"})
    # TP=2 FN=1 FP=1 TN=2, N=6: recall 2/3, precision 2/3, WSS = 3/6 - 1/3 = 1/6
    assert (m.n, m.n_include) == (6, 3)
    assert m.recall == pytest.approx(2 / 3) and m.precision == pytest.approx(2 / 3)
    assert m.work_saved == pytest.approx(1 / 6)
    z = screen_metrics(rs, set())
    assert z.recall == 0 and z.precision == 0 and z.work_saved == pytest.approx(0.0)


def load_rows():
    return [Record("m", f"r{k}", "t", "a", k <= 3) for k in range(1, 7)]


def test_eval_screening_calls_once_with_sample():
    calls = []

    def fake(rs):
        calls.append(list(rs))
        return {r.record_id for r in rs if r.include}

    m = eval_screening(recs(10, 50), fake, 8, 1)
    assert len(calls) == 1 and calls[0] == sample_review(recs(10, 50), 8, 1)
    assert m.recall == 1.0 and m.precision == 1.0 and m.n == 8


def test_eval_screening_zero_includes_none():
    calls = []
    assert eval_screening(recs(0, 5), lambda rs: calls.append(rs) or set(), 8, 1) is None
    assert len(calls) == 0


def test_load_rejects_duplicate_or_empty_id(tmp_path):
    h = "record_id,title,abstract,label_included\n"
    (tmp_path / "a.csv").write_text(h + "x,t,a,1\nx,t,a,0\n")
    with pytest.raises(ValueError, match="duplicate"):
        load_synergy(tmp_path)
    (tmp_path / "a.csv").write_text(h + ",t,a,1\n")
    with pytest.raises(ValueError, match="empty"):
        load_synergy(tmp_path)


def test_load_bom(tmp_path):
    (tmp_path / "a.csv").write_bytes(
        b"\xef\xbb\xbfrecord_id,title,abstract,label_included\nx,t,a,1\n"
    )
    assert load_synergy(tmp_path)["a"][0].record_id == "x"


def test_metrics_empty_records():
    m = screen_metrics([], set())
    assert m == (None, None, None, 0, 0)


def test_sample_edge_cases():
    assert len(sample_review(recs(3, 3), 100, 0)) == 6
    assert len(sample_review(recs(5, 0), 8, 0)) == 4
    assert len(sample_review(recs(5, 5), 1, 0)) == 1


def test_foreign_ids_do_not_inflate():
    m = screen_metrics(load_rows(), {"r1", "zz1", "zz2"})
    assert m.recall == pytest.approx(1 / 3) and m.precision == 1.0


def test_load_strips_record_id(tmp_path):
    (tmp_path / "a.csv").write_text("record_id,title,abstract,label_included\n x ,t,a,1\n")
    assert load_synergy(tmp_path)["a"][0].record_id == "x"
