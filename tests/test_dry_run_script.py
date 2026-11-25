import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("dry_run", ROOT / "scripts" / "dry_run.py")
dry_run = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dry_run)


def test_resume_accepts_only_an_existing_dir_directly_under_runs_dry(tmp_path, monkeypatch):
    monkeypatch.setattr(dry_run, "ROOT", tmp_path / "repo")
    base = dry_run.ROOT / "runs" / "dry"
    made = base / "zz_test_resume"
    made.mkdir(parents=True)
    try:
        assert dry_run.resolve_resume(str(made)) == made.resolve()
        assert dry_run.resolve_resume(str(base / "zz_missing")) is None  # does not exist
        assert dry_run.resolve_resume(str(tmp_path)) is None  # outside runs/dry
        assert dry_run.resolve_resume(str(made / ".." / ".." / "..")) is None  # .. resolved
        assert dry_run.resolve_resume(str(base)) is None  # runs/dry itself
    finally:
        made.rmdir()


def test_resume_outside_runs_dry_refuses_with_exit_2(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["dry_run.py", "--cap", "1", "--resume", str(tmp_path)])
    assert dry_run.main() == 2
    assert "runs/dry" in capsys.readouterr().err
