import json
import pathlib
from datetime import date

import pytest

from navigator.labeling import cli, pilot
from navigator.scoring import judge, matcher
from navigator.scoring.freeze import judge_contract
from navigator.types import Paper
from tests.test_metrics import HashEmb

ROOT = pathlib.Path(cli.ROOT)
DEV = json.loads((ROOT / "navigator/topics/split.json").read_text())["dev"]


@pytest.fixture(autouse=True)
def _env(tmp_path, monkeypatch):
    monkeypatch.setattr(matcher, "DEFAULT_CACHE", tmp_path / "emb.sqlite")
    monkeypatch.setattr(matcher, "SpecterEmbedder", HashEmb)


def _baseline(tmp_path, dry=False, done=False):
    """Unfinished dev baseline: A/DEV[0] seeds 0 (gaps+scores) and 1 (gaps only), S/DEV[0] seed 0 complete."""
    from navigator.config.loader import load_config
    cfg = load_config(ROOT / "navigator/config/base.yaml")
    con = judge_contract(cfg.judge.provider, cfg.judge.model)
    runs = tmp_path / "runs"
    out = runs / "dev_baseline"
    t = DEV[0]
    pool = [Paper(id=f"f{i}", title=f"future {i}", abstract="abs", published=date(2025, 9, 1), source="x")
            for i in range(25)]
    w = lambda p, o: (p.parent.mkdir(parents=True, exist_ok=True), p.write_text(json.dumps(o)))  # noqa: E731
    w(out / "protocol.json", {"dry_run": dry, "judge_prompt_sha256": judge.PROMPT_SHA256, **con,
                              "judge_prompt_version": "v2", "judge_mode": "array"})
    w(out / "pools" / f"{t}.json", {"papers": [p.model_dump(mode="json") for p in pool]})
    for s, k, scored in (("A", 0, True), ("A", 1, False), ("S", 0, True)):
        w(out / "gaps" / s / t / f"seed{k}.json", {"gaps": [{"text": f"gap {s}{k}", "rank": 1}]})
        if scored:
            w(out / "scores" / s / t / f"seed{k}.json",
              {"scores": [{p.id: i % 10 + 1 for i, p in enumerate(pool)}], "prompt_sha256": judge.PROMPT_SHA256,
               **con})
    if done:
        w(out / "DONE.json", {})
    return runs


def test_export_uses_only_finished_units_and_makes_pairs(tmp_path, capsys):
    runs = _baseline(tmp_path)
    p = pilot.export_pilot_inputs(runs, tmp_path / "i.json", systems=("A", "S"))
    d = json.loads(p.read_text())
    assert d["pilot"] is True and sorted(d["units"]) == [f"A/{DEV[0]}/seed0", f"S/{DEV[0]}/seed0"]
    assert len(d["outputs"]["A"][DEV[0]]) == 1  # the gaps-only seed1 unit is skipped
    assert d["prompt_sha256"] == judge.PROMPT_SHA256
    out = tmp_path / "pilot"
    assert pilot.main(["pilot-pairs", "--runs-dir", str(runs), "--out-dir", str(out), "--systems", "A,S",
                       "--n", "6"]) == 0
    assert len(json.loads((out / "pairs_blind.json").read_text())) == 6
    assert not {"frozen.json", "threshold.json"} & {f.name for f in out.iterdir()}


def test_export_refuses_dry_C_and_empty(tmp_path):
    with pytest.raises(pilot.PilotInputError, match="dry"):
        pilot.export_pilot_inputs(_baseline(tmp_path, dry=True), tmp_path / "i.json")
    runs = _baseline(tmp_path / "x")
    with pytest.raises(pilot.PilotInputError, match="S and A"):
        pilot.export_pilot_inputs(runs, tmp_path / "i.json", systems=("C",))
    with pytest.raises(pilot.PilotInputError, match="no finished"):
        (runs / "dev_baseline" / "scores" / "A" / DEV[0] / "seed0.json").unlink()
        pilot.export_pilot_inputs(runs, tmp_path / "i.json")


def test_pilot_pairs_refuses_out_dir_not_pilot(tmp_path, capsys):
    assert pilot.main(["pilot-pairs", "--runs-dir", str(_baseline(tmp_path)), "--out-dir", str(tmp_path / "lab")]) == 2


# --- freeze refusal ---

def _pair_files(tmp_path, who_a, who_b, sub=""):
    d = tmp_path / sub if sub else tmp_path
    d.mkdir(exist_ok=True)
    scores = [2, 3, 4, 5, 6, 7, 8, 9, 10, 7, 8, 9]
    blind = [{"pair_id": f"p{i}", "gap_text": "g", "paper_title": "t", "paper_abstract": "a"} for i in range(12)]
    (d / "pairs_blind.json").write_text(json.dumps(blind))
    (d / "pairs_key.json").write_text(json.dumps({"pairs": {f"p{i}": {"system": "S", "topic": "t", "paper_id": "x",
                                                                       "judge_score": s}
                                                             for i, s in enumerate(scores)}}))
    for who, shift in ((who_a, 0), (who_b, 1)):
        (d / f"labels_{who}.jsonl").write_text("".join(
            json.dumps({"pair_id": f"p{i}", "labeler": who, "score": min(10, s + shift * (i % 2))}) + "\n"
            for i, s in enumerate(scores)))
    return d


def _args(d, a, b):
    return ["--blind", str(d / "pairs_blind.json"), "--key", str(d / "pairs_key.json"),
            "--labels-a", str(d / f"labels_{a}.jsonl"), "--labels-b", str(d / f"labels_{b}.jsonl"),
            "--pair-scores", str(d / "ps.json")]


@pytest.mark.parametrize("cmd", ["validate", "freeze"])
def test_real_cli_refuses_model_labelers_and_pilot_dirs(tmp_path, capsys, cmd):
    extra = ["--mode", "array"] if cmd == "freeze" else []
    d = _pair_files(tmp_path, "model-opus", "model-haiku")
    assert cli.main([cmd, *_args(d, "model-opus", "model-haiku"), *extra]) == 2
    assert "model-" in capsys.readouterr().err
    d = _pair_files(tmp_path, "ann1", "ann2", sub="pilot")
    assert cli.main([cmd, *_args(d, "ann1", "ann2"), *extra]) == 2
    assert "pilot" in capsys.readouterr().err
    assert not (tmp_path / "frozen.json").exists()


def test_allow_model_labels_validate_runs_and_warns(tmp_path, capsys):
    d = _pair_files(tmp_path, "model-opus", "model-sonnet")
    assert cli.main(["validate", *_args(d, "model-opus", "model-sonnet")[:8], "--allow-model-labels"]) == 0
    assert "model-annotated" in capsys.readouterr().err


@pytest.mark.parametrize("cmd", ["validate", "freeze"])
def test_allow_model_labels_still_refuses_pilot(tmp_path, capsys, cmd):
    extra = ["--mode", "array"] if cmd == "freeze" else []
    d = _pair_files(tmp_path, "model-opus", "model-sonnet", sub="pilot")
    assert cli.main([cmd, *_args(d, "model-opus", "model-sonnet"), *extra, "--allow-model-labels"]) == 2
    assert "pilot" in capsys.readouterr().err
    d = _pair_files(tmp_path, "model-opus", "model-sonnet", sub="copied")
    k = d / "pairs_key.json"
    k.write_text(json.dumps({**json.loads(k.read_text()), "pilot": True}))
    assert cli.main([cmd, *_args(d, "model-opus", "model-sonnet"), *extra, "--allow-model-labels"]) == 2


@pytest.mark.parametrize("flag", [True, False])
@pytest.mark.parametrize("names,want", [(("ann1", "ann2"), "human"), (("model-opus", "model-sonnet"), "model")])
def test_freeze_evidence_label_source_from_names(tmp_path, monkeypatch, capsys, flag, names, want):
    import types
    from navigator.config.loader import load_config
    cfg = load_config(cli.ROOT / "navigator/config/base.yaml")
    written = []
    monkeypatch.setattr(cli, "assert_freeze_contract", lambda *x: None)
    monkeypatch.setattr(cli.freeze, "write_records", lambda recs: written.append(recs))
    d = _pair_files(tmp_path, *names)
    a = types.SimpleNamespace(blind=str(d / "pairs_blind.json"), key=str(d / "pairs_key.json"),
                              labels_a=str(d / f"labels_{names[0]}.jsonl"), labels_b=str(d / f"labels_{names[1]}.jsonl"),
                              pair_scores=str(d / "pairs_key.json"), mode="array", allow_model_labels=flag)
    rep = {"array_vs_pair": {"recommend_pair_mode": False}, "array": {"ok_to_freeze": True}}
    ids = [f"p{i}" for i in range(12)]
    mean = [2.0, 3, 4, 5, 6, 7, 8, 9, 10, 7, 8, 9]
    scores = {"array": dict(zip(ids, mean))}
    assert cli._freeze(a, cfg, rep, scores, mean, ids) == 0
    assert written[0][cli.freeze.FROZEN_PATH]["label_source"] == want


def test_flag_with_human_labels_warns_and_identical_files_refused(tmp_path, capsys):
    d = _pair_files(tmp_path, "ann1", "ann2")
    assert cli.main(["validate", *_args(d, "ann1", "ann2")[:8], "--allow-model-labels"]) == 0
    assert "no model labeler found" in capsys.readouterr().err
    (d / "labels_ann2.jsonl").write_text((d / "labels_ann1.jsonl").read_text())
    with pytest.raises(ValueError, match="independent"):
        cli.main(["validate", *_args(d, "ann1", "ann2")[:8], "--allow-model-labels"])


def test_labeler_name_inside_file_is_checked(tmp_path, capsys):
    d = _pair_files(tmp_path, "ann1", "ann2")
    f = d / "labels_ann2.jsonl"
    f.write_text(f.read_text().replace('"ann2"', '"model-x"'))
    assert cli.main(["validate", *_args(d, "ann1", "ann2")]) == 2


def test_normal_labelers_not_refused(tmp_path):
    d = _pair_files(tmp_path, "ann1", "ann2")
    assert cli.refuse_pilot([d / "pairs_blind.json"], [d / "labels_ann1.jsonl", d / "labels_ann2.jsonl"]) is None


# --- report ---

def test_pilot_report_values_and_no_writes(tmp_path):
    d = _pair_files(tmp_path, "model-a", "model-b", sub="pilot")
    before = sorted(p.name for p in d.iterdir())
    r = pilot.pilot_report(d / "pairs_blind.json", d / "pairs_key.json", d / "labels_model-a.jsonl",
                           d / "labels_model-b.jsonl")
    assert r["provisional"] is True and r["not_for_freeze"] is True and r["n_pairs"] == 12
    assert r["n_positives"] >= 1
    assert 0.9 < r["kappa_quadratic"] <= 1 and r["judge_vs_mean_annotator_spearman"] > 0.9
    assert r["provisional_threshold"]["threshold"] in range(1, 11)
    assert sorted(p.name for p in d.iterdir()) == before and not (ROOT / "labeling/frozen.json").exists()


# --- review fixes ---

def test_copied_out_pilot_key_with_renamed_labeler_is_refused(tmp_path, capsys):
    runs = _baseline(tmp_path)
    out = tmp_path / "pilot"
    assert pilot.main(["pilot-pairs", "--runs-dir", str(runs), "--out-dir", str(out), "--n", "6"]) == 0
    assert json.loads((out / "pairs_key.json").read_text())["pilot"] is True
    blind_ids = [p["pair_id"] for p in json.loads((out / "pairs_blind.json").read_text())]
    d = tmp_path / "copied"
    d.mkdir()
    for n in ("pairs_blind.json", "pairs_key.json"):
        (d / n).write_text((out / n).read_text())
    for who in ("ann1", "ann2"):
        (d / f"labels_{who}.jsonl").write_text("".join(
            json.dumps({"pair_id": i, "labeler": who, "score": 5}) + "\n" for i in blind_ids))
    for cmd in ("validate", "freeze"):
        assert cli.main([cmd, *_args(d, "ann1", "ann2"), *(["--mode", "array"] if cmd == "freeze" else [])]) == 2
        assert "pilot" in capsys.readouterr().err


def test_non_pilot_key_and_ancestor_pilot_dir_not_refused(tmp_path):
    d = _pair_files(tmp_path / "pilot" / "work", "ann1", "ann2") if (tmp_path / "pilot" / "work").mkdir(parents=True) is None else None
    assert cli.refuse_pilot([d / "pairs_key.json", d / "pairs_blind.json"], [d / "labels_ann1.jsonl"]) is None


@pytest.mark.parametrize("name", ["Model-x", " model-x", "model_x", "MODEL_x"])
def test_model_name_variants_refused(tmp_path, name):
    f = tmp_path / "labels_ann1.jsonl"
    f.write_text(json.dumps({"pair_id": "p0", "labeler": name, "score": 5}) + "\n")
    assert cli.refuse_pilot([], [f])


@pytest.mark.parametrize("a,b", [([8] * 12, [9] * 12), ([2] * 12, [3] * 12)])
def test_report_all_positive_or_negative_is_valid_json(tmp_path, a, b):
    d = _pair_files(tmp_path, "model-a", "model-b", sub="pilot")
    for who, sc in (("model-a", a), ("model-b", b)):
        (d / f"labels_{who}.jsonl").write_text("".join(
            json.dumps({"pair_id": f"p{i}", "labeler": who, "score": s}) + "\n" for i, s in enumerate(sc)))
    r = pilot.pilot_report(d / "pairs_blind.json", d / "pairs_key.json", d / "labels_model-a.jsonl",
                           d / "labels_model-b.jsonl")
    json.dumps(r, allow_nan=False)
    assert r["provisional_threshold"]["threshold"] is None and r["judge_vs_mean_annotator_spearman"] is None


def test_export_refuses_non_dev_topic(tmp_path):
    runs = _baseline(tmp_path)
    test_t = json.loads((ROOT / "navigator/topics/split.json").read_text())["test"][0]
    g = runs / "dev_baseline" / "gaps" / "A"
    (g / test_t).mkdir()
    (g / test_t / "seed0.json").write_text(json.dumps({"gaps": []}))
    with pytest.raises(pilot.PilotInputError, match="dev topics only"):
        pilot.export_pilot_inputs(runs, tmp_path / "i.json")
