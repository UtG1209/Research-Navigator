"""System B was dropped (decisions.md D92): valid system ids are S, A and C."""
import json
from pathlib import Path

import pytest

import navigator.experiment as ex
from navigator.config.loader import load_config
from navigator.devbaseline import baseline as bl
from navigator.devbaseline import cli as blcli
from navigator.experiment_deps import RealExperimentDeps as ExperimentDeps
from navigator.isolation.snapshot import snapshot_for
from navigator.labeling import make_pairs as mp
from navigator.systems import arc_runner

ROOT = Path(__file__).resolve().parents[1]
CFG = load_config(ROOT / "navigator/config/base.yaml")


def test_b_yaml_gone():
    assert not (ROOT / "navigator/config/B.yaml").exists()


def test_default_system_lists():
    assert bl.SYSTEMS == ("A", "S")
    assert ex.SYSTEMS == ("A", "S", "C")
    assert mp.SYSTEMS == ("S", "A")


@pytest.mark.parametrize("fn", [
    lambda: bl._order(("A", "B", "S")),
    lambda: ex._order(("A", "B", "C"), CFG.seeds, CFG),
])
def test_order_rejects_b_clearly(fn):
    with pytest.raises(ValueError, match="system B was dropped"):
        fn()


def test_snapshot_and_runners_reject_b(tmp_path):
    with pytest.raises(ValueError, match="system B was dropped"):
        snapshot_for("B", "t", 0, tmp_path)
    with pytest.raises(ValueError, match="system B was dropped"):
        arc_runner.run_full("B", "t", 0, tmp_path)
    with pytest.raises(ValueError, match="system B was dropped"):
        arc_runner.run_phase1("B", "t", 0, tmp_path)


def test_experiment_deps_rejects_b():
    with pytest.raises(ValueError, match="system B was dropped"):
        ExperimentDeps.run_system(object(), "B", "t", "area", 0, None)


def test_cli_rejects_b_systems_with_d92_text(capsys):
    assert blcli.main(["run-baseline", "--systems", "A,B,S", "--total-cap", "5"]) == 2
    assert "system B was dropped (D92)" in capsys.readouterr().err


def test_protocol_has_no_b_yaml():
    from navigator.loop.deps import LoopDeps  # noqa: F401
    src = (ROOT / "navigator/loop/deps.py").read_text() + (ROOT / "navigator/experiment_deps.py").read_text()
    assert "B.yaml" not in src
