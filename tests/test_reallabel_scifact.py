import json
from pathlib import Path

import pytest

from navigator.reallabel.scifact import Claim, SupportMetrics, claim_support_accuracy, load_scifact

FIX = Path(__file__).parent / "fixtures" / "scifact_mini.jsonl"


def test_load_fixture():
    cs = load_scifact(FIX)
    assert [c.claim_id for c in cs] == [1, 2, 3, 4]
    assert [c.label for c in cs] == ["SUPPORT", "CONTRADICT", "NOINFO", "SUPPORT"]
    assert cs[0].text.startswith("Drug X") and cs[0].abstract


@pytest.mark.parametrize("row", [{"id": 1, "claim": "c", "abstract": "a"},
                                 {"id": 1, "claim": "c", "abstract": "a", "label": "MAYBE"}])
def test_load_rejects_bad_rows(tmp_path, row):
    p = tmp_path / "x.jsonl"
    p.write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError):
        load_scifact(p)


def test_accuracy_and_call_count():
    cs = load_scifact(FIX)
    calls = []
    preds = iter(["SUPPORT", "SUPPORT", "NOINFO", "NOINFO"])

    def fake(claim, abstract):
        calls.append((claim, abstract))
        return next(preds)

    m = claim_support_accuracy(cs, fake)
    assert len(calls) == len(cs) == 4
    assert calls[0] == (cs[0].text, cs[0].abstract)
    assert m == SupportMetrics(0.5, 0.5, 4)


def test_empty_and_no_gold_support():
    def never(c, a):
        raise AssertionError("must not be called")

    assert claim_support_accuracy([], never) == SupportMetrics(None, None, 0)
    m = claim_support_accuracy([Claim(1, "c", "a", "NOINFO")], lambda c, a: "NOINFO")
    assert m == SupportMetrics(1.0, None, 1)


def test_bad_verifier_output_raises():
    with pytest.raises(ValueError):
        claim_support_accuracy([Claim(1, "c", "a", "SUPPORT")], lambda c, a: "YES")


GOOD = {"id": 1, "claim": "c", "abstract": "a", "label": "SUPPORT"}


@pytest.mark.parametrize("patch", [
    {"abstract": ["s1", "s2"]}, {"claim": 5}, {"id": "1"}, {"id": 1.0}, {"id": True},
])
def test_type_checks_with_line_context(tmp_path, patch):
    p = tmp_path / "x.jsonl"
    p.write_text(json.dumps(GOOD) + "\n" + json.dumps({**GOOD, **patch}) + "\n")
    with pytest.raises(ValueError, match=r"x\.jsonl line 2"):
        load_scifact(p)


@pytest.mark.parametrize("line", ["{not json", "[1, 2]", "42"])
def test_bad_json_and_non_object(tmp_path, line):
    p = tmp_path / "x.jsonl"
    p.write_text(json.dumps(GOOD) + "\n" + line + "\n")
    with pytest.raises(ValueError, match=r"x\.jsonl line 2"):
        load_scifact(p)


def test_blank_lines_skipped(tmp_path):
    p = tmp_path / "x.jsonl"
    p.write_text("\n" + json.dumps(GOOD) + "\n  \n" + json.dumps({**GOOD, "id": 2}) + "\n\n")
    assert [c.claim_id for c in load_scifact(p)] == [1, 2]
