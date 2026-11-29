from pathlib import Path

import pytest

from navigator.loop.gate import ScriptedApprover
from navigator.loop.ledger import LedgerRow, append_row, clean_direction, read_rows
from tests.test_orchestrate import BASE, FakeDeps, SLIGHT, go
from tests.test_orchestrate import ready, repo  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]


def test_clean_direction():
    assert clean_direction("<b>name\nmethods</b>\x00\t x") == "b name methods /b x"
    assert len(clean_direction("a" * 200)) == 80
    assert clean_direction("") == "unspecified" and clean_direction(" <>\n ") == "unspecified"


def test_append_read_round_trip_and_two_rows(tmp_path):
    p = tmp_path / "sub" / "ledger.jsonl"
    r1 = LedgerRow(round=1, direction="d1", path="a.md", diff_sha256="x", kept=True, reasons=[], gain=0.5)
    r2 = LedgerRow(round=2, direction="d2", path="b.md", diff_sha256="y", kept=False, reasons=["r"], gain=None)
    append_row(p, r1)
    assert read_rows(p) == [r1]
    append_row(p, r2)
    assert read_rows(p) == [r1, r2]
    assert read_rows(tmp_path / "none.jsonl") == []


def test_orchestrate_writes_one_row_per_decision(tmp_path, repo):
    go(FakeDeps(tmp_path), repo, tmp_path, approver=ScriptedApprover(["approve"]))
    (row,) = read_rows(tmp_path / "runs/ledger.jsonl")
    assert row.kept and row.round == 1 and row.direction == "unspecified" and row.gain == pytest.approx(1.0)
    assert row.path.endswith("synthesis.md")


def test_orchestrate_ledger_dropped_and_vetoed(tmp_path, repo):
    go(FakeDeps(tmp_path, metrics={None: BASE, "Prefer specific gaps.\n": SLIGHT}), repo, tmp_path)
    (row,) = read_rows(tmp_path / "runs/ledger.jsonl")
    assert not row.kept and row.reasons
    t2 = tmp_path / "v"
    t2.mkdir()
    go(FakeDeps(t2), repo, t2, approver=ScriptedApprover(["veto"]))
    (row,) = read_rows(t2 / "runs/ledger.jsonl")
    assert not row.kept and row.gain == pytest.approx(1.0)


def test_improver_and_evals_never_reference_ledger():
    for m in ("improver", "evals"):
        assert "ledger" not in (ROOT / f"navigator/loop/{m}.py").read_text().lower()


def test_read_rows_torn_last_line_skipped_but_middle_raises(tmp_path, caplog):
    p = tmp_path / "l.jsonl"
    r = LedgerRow(round=1, direction="d", path="a", diff_sha256="x", kept=True, reasons=[], gain=None)
    append_row(p, r)
    with p.open("a") as f:
        f.write('{"round": 2, "dir')
    assert read_rows(p) == [r] and "unparseable" in caplog.text
    with p.open("a") as f:
        f.write("\n")
    append_row(p, r)
    with pytest.raises(ValueError):
        read_rows(p)


def test_ledger_row_cleans_direction_on_load():
    r = LedgerRow(round=1, direction="<x>\n y", path="a", diff_sha256="x", kept=True, reasons=[], gain=None)
    assert r.direction == "x y"
