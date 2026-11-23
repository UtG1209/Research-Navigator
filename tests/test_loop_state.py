"""Loop state snapshots, the frozen round and the resume journal (Task 16b). No network, no LLM."""
import json

import pytest

from navigator.loop import state
from navigator.loop.state import (FrozenStateMismatch, StateMismatch, append_round, apply_state, load_eval,
                                  load_frozen_state, load_states, read_rounds, save_eval, select_frozen_round,
                                  state_hash, write_frozen_round, write_state)
from navigator.topics.loader import load_split

DEV = load_split().dev


def tree(tmp_path, name="repo", synthesis="Be specific.\n", c_yaml="research:\n  quality_threshold: 4.0\n"):
    r = tmp_path / name
    ov = r / "navigator/loop/overrides"
    ov.mkdir(parents=True)
    (ov / "README.md").write_text("readme\n")
    if synthesis is not None:
        (ov / "synthesis.md").write_text(synthesis)
    (r / "navigator/config").mkdir(parents=True)
    (r / "navigator/config/C.yaml").write_text(c_yaml)
    return r, ov, r / "navigator/config/C.yaml"


def st(n, mean, topics=None):
    return {"round": n, "sha256": f"h{n}", "topics": topics or DEV[:2],
            "dev_metrics": {"mean_match": mean, "false_gap_rate": 0.1, "specificity": 0.9}}


def test_state_hash_covers_overrides_and_config_but_not_readme(tmp_path):
    _, ov, c = tree(tmp_path)
    h = state_hash(ov, c)
    (ov / "README.md").write_text("changed readme\n")
    assert state_hash(ov, c) == h
    (ov / "synthesis.md").write_text("Other.\n")
    assert state_hash(ov, c) != h
    _, ov2, c2 = tree(tmp_path, "b")
    c2.write_text("research:\n  quality_threshold: 5.0\n")
    assert state_hash(ov2, c2) != h


def test_write_state_snapshot_roundtrip_and_apply(tmp_path):
    _, ov, c = tree(tmp_path)
    runs = tmp_path / "runs"
    rec = write_state(runs, 0, ov, c, {"mean_match": 5.0, "false_gap_rate": 0.1, "specificity": 0.9}, DEV[:2])
    d = runs / "states" / "round-0"
    assert json.loads((d / "state.json").read_text())["sha256"] == rec["sha256"] == state_hash(ov, c)
    assert (d / "overrides" / "synthesis.md").read_text() == "Be specific.\n" and (d / "C.yaml").exists()
    assert not (d / "overrides" / "README.md").exists()
    assert write_state(runs, 0, ov, c, rec["dev_metrics"], DEV[:2]) == rec  # idempotent on resume
    (ov / "synthesis.md").write_text("drifted\n")
    with pytest.raises(StateMismatch):
        write_state(runs, 0, ov, c, rec["dev_metrics"], DEV[:2])
    assert [s["round"] for s in load_states(runs)] == [0]
    # apply_state puts the snapshot back into a real tree (only allowlisted files)
    root, ov2, c2 = tree(tmp_path, "real", synthesis=None, c_yaml="research:\n  quality_threshold: 9.0\n")
    (ov2 / "topic_init.md").write_text("stale\n")
    apply_state(d, root)
    assert state_hash(ov2, c2) == rec["sha256"]
    assert not (ov2 / "topic_init.md").exists() and (ov2 / "README.md").exists()


def test_select_frozen_round_argmax_dev_ties_earliest():
    assert select_frozen_round([st(0, 5.0), st(1, 6.0), st(2, 5.5)]) == 1
    assert select_frozen_round([st(0, 5.0), st(1, 6.0), st(2, 6.0)]) == 1  # tie: the earliest (simplest) state
    assert select_frozen_round([st(0, 6.0), st(1, 6.0)]) == 0
    assert select_frozen_round([st(0, None), st(1, 4.0)]) == 1  # not computed never wins
    with pytest.raises(ValueError):
        select_frozen_round([st(0, None)])
    with pytest.raises(ValueError):
        select_frozen_round([])


def test_select_frozen_round_refuses_non_dev_data():
    held_out = load_split().test[0]
    with pytest.raises(ValueError, match="dev"):
        select_frozen_round([st(0, 5.0), st(1, 9.0, topics=[held_out])])
    bad = st(0, 5.0)
    bad["dev_metrics"]["held_out_mean"] = 9.0
    with pytest.raises(ValueError, match="metric"):
        select_frozen_round([bad])


def test_frozen_round_written_once_and_refuses_overwrite(tmp_path):
    _, ov, c = tree(tmp_path)
    runs = tmp_path / "runs"
    write_state(runs, 0, ov, c, {"mean_match": 5.0, "false_gap_rate": 0.1, "specificity": 0.9}, DEV[:2])
    (ov / "synthesis.md").write_text("Better.\n")
    write_state(runs, 2, ov, c, {"mean_match": 6.0, "false_gap_rate": 0.1, "specificity": 0.9}, DEV[:2])
    counts = {"rounds_run": 2, "kept": 1, "dropped_by_reason": {"main score did not rise beyond noise": 1},
              "vetoed": 0}
    rec = write_frozen_round(runs, load_states(runs), counts)
    on_disk = json.loads((runs / "frozen_round.json").read_text())
    assert on_disk == rec and rec["round"] == 2 and rec["sha256"] == state_hash(ov, c)
    assert rec["dev_mean_match"] == 6.0 and rec["rule"] == "argmax dev mean_match, ties to earliest round"
    assert rec["counts"] == counts and rec["created"]
    with pytest.raises(FileExistsError):
        write_frozen_round(runs, load_states(runs), counts)
    fs = load_frozen_state(runs)
    assert fs.round == 2 and fs.sha256 == rec["sha256"] and fs.overrides_dir.is_dir() and fs.config_path.is_file()


def test_frozen_state_hash_mismatch_raises(tmp_path):
    _, ov, c = tree(tmp_path)
    runs = tmp_path / "runs"
    write_state(runs, 0, ov, c, {"mean_match": 5.0, "false_gap_rate": 0.1, "specificity": 0.9}, DEV[:2])
    write_frozen_round(runs, load_states(runs), {})
    (runs / "states/round-0/overrides/synthesis.md").write_text("tampered\n")
    with pytest.raises(FrozenStateMismatch):
        load_frozen_state(runs)


def test_round_journal_and_eval_cache(tmp_path):
    runs = tmp_path / "runs"
    assert read_rounds(runs) == [] and load_eval(runs, "abc") is None
    append_round(runs, {"round": 1, "step": "baseline"})
    append_round(runs, {"round": 1, "step": "done", "outcome": "dropped"})
    with (runs / "rounds.jsonl").open("a") as f:
        f.write('{"round": 2, "st')  # a crash mid-write
    assert [r["step"] for r in read_rounds(runs)] == ["baseline", "done"]
    save_eval(runs, "abc", {"x": 1})
    assert load_eval(runs, "abc") == {"x": 1}
    assert (runs / "evals" / "abc" / "eval.json").exists()


def test_loop_dir_dry_is_separate(tmp_path):
    assert state.loop_dir(tmp_path, dry_run=True) == tmp_path / "dry"
    assert state.loop_dir(tmp_path, dry_run=False) == tmp_path


def test_frozen_round_hand_edit_to_other_valid_state_detected(tmp_path):
    _, ov, c = tree(tmp_path)
    runs = tmp_path / "runs"
    write_state(runs, 0, ov, c, {"mean_match": 5.0, "false_gap_rate": 0.1, "specificity": 0.9}, DEV[:2])
    (ov / "synthesis.md").write_text("Better.\n")
    s1 = write_state(runs, 1, ov, c, {"mean_match": 6.0, "false_gap_rate": 0.1, "specificity": 0.9}, DEV[:2])
    write_frozen_round(runs, load_states(runs), {})
    rec = json.loads((runs / "frozen_round.json").read_text())
    s0 = load_states(runs)[0]
    rec.update(round=0, sha256=s0["sha256"])  # points at another valid, untampered state
    (runs / "frozen_round.json").write_text(json.dumps(rec))
    with pytest.raises(FrozenStateMismatch):
        load_frozen_state(runs)
    assert s1["round"] == 1


# ---------------- Task 21 Group D ----------------

def _dead_pid():
    import subprocess
    import sys
    p = subprocess.Popen([sys.executable, "-c", "pass"])
    p.wait()
    return p.pid


def test_D2_break_lock_logs_stale_pid(tmp_path, caplog):
    import logging
    pid = _dead_pid()
    (tmp_path / "loop.lock").write_text(json.dumps({"pid": pid, "started": "x"}))
    with pytest.raises(state.LoopLocked):
        with state.loop_lock(tmp_path):
            pass
    with caplog.at_level(logging.WARNING, logger="navigator.loop.state"):
        with state.loop_lock(tmp_path, break_lock=True):
            pass
    assert any(str(pid) in r.getMessage() and "break-lock" in r.getMessage() for r in caplog.records)


def test_D2_lock_file_is_never_empty_when_it_appears(tmp_path, monkeypatch):
    import os
    seen = []
    real_link = os.link

    def link(src, dst, *a, **k):  # the lock appears by link: its content is already complete
        seen.append(json.loads(open(src).read()))
        return real_link(src, dst, *a, **k)
    monkeypatch.setattr(os, "link", link)
    with state.loop_lock(tmp_path) as p:
        assert json.loads(p.read_text())["pid"] == os.getpid()
    assert seen and seen[0]["pid"] == os.getpid()
    assert not list(tmp_path.glob(".loop.lock*"))  # no temp file left behind
    with state.loop_lock(tmp_path):  # a held lock refuses a second holder (same process pid is alive)
        with pytest.raises(state.LoopLocked):
            with state.loop_lock(tmp_path):
                pass


def test_D2_atomic_write_text_fsyncs_directory(tmp_path, monkeypatch):
    import os
    import stat as st
    dirs = []
    real = os.fsync

    def fsync(fd):
        if st.S_ISDIR(os.fstat(fd).st_mode):
            dirs.append(fd)
        return real(fd)
    monkeypatch.setattr(os, "fsync", fsync)
    state.atomic_write_text(tmp_path / "x.json", "{}")
    assert dirs and (tmp_path / "x.json").read_text() == "{}"


def test_M13_lock_falls_back_when_hard_links_unsupported(tmp_path, monkeypatch, caplog):
    import errno
    import logging
    import os

    def no_link(src, dst, *a, **k):
        raise OSError(errno.EPERM, "Operation not permitted")
    monkeypatch.setattr(os, "link", no_link)
    with caplog.at_level(logging.WARNING, logger="navigator.loop.state"):
        with state.loop_lock(tmp_path) as p:
            assert json.loads(p.read_text())["pid"] == os.getpid()
            with pytest.raises(state.LoopLocked):  # still exclusive
                with state.loop_lock(tmp_path):
                    pass
    assert not (tmp_path / "loop.lock").exists() and any("O_EXCL" in r.getMessage() for r in caplog.records)
