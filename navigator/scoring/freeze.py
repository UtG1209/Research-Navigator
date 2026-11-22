"""Judge freeze gate (Task 12, decisions.md D39). Once the team has validated the judge on the hand labels,
freeze_judge writes navigator/scoring/frozen.json once (never overwritten). assert_frozen_matches refuses to
score with a judge whose prompt file (sha256), mode or hit threshold differ from the frozen record."""
import hashlib
import json
from datetime import date
from pathlib import Path

FROZEN_PATH = Path(__file__).with_name("frozen.json")


class JudgeNotFrozen(RuntimeError):
    pass


class FrozenMismatch(RuntimeError):
    pass


def prompt_sha256(prompt_path: Path | str) -> str:
    return hashlib.sha256(Path(prompt_path).read_bytes()).hexdigest()


def prompt_version(prompt_path: Path | str) -> str:
    return Path(prompt_path).read_text().partition("\n")[0].split()[-1]  # header line: "# judge_prompt v2"


def write_once(path: Path | str, record: dict) -> None:
    """Exclusive create: raises FileExistsError if the file is already there."""
    with open(path, "x") as f:
        json.dump(record, f, indent=2)
        f.write("\n")


def freeze_judge(*, prompt_path: Path | str, mode: str, threshold: int, model: str, provider: str,
                 path: Path | str | None = None) -> dict:
    if mode not in ("array", "pair"):
        raise ValueError(f"unknown judge mode {mode!r}")
    rec = {"prompt_version": prompt_version(prompt_path), "prompt_sha256": prompt_sha256(prompt_path), "mode": mode,
           "threshold": threshold, "model": model, "provider": provider, "date": date.today().isoformat()}
    write_once(path or FROZEN_PATH, rec)
    return rec


def assert_frozen_matches(judge_prompt_path: Path | str, mode: str, *, threshold: int | None = None,
                          path: Path | str | None = None) -> dict:
    p = Path(path or FROZEN_PATH)
    if not p.exists():
        raise JudgeNotFrozen(f"{p} not found: validate and freeze the judge first (docs/labeling-howto.md)")
    rec = json.loads(p.read_text())
    if prompt_sha256(judge_prompt_path) != rec["prompt_sha256"]:
        raise FrozenMismatch("judge prompt file changed since the judge was frozen")
    if mode != rec["mode"]:
        raise FrozenMismatch(f"judge mode {mode!r} differs from frozen mode {rec['mode']!r}")
    if threshold is not None and threshold != rec["threshold"]:
        raise FrozenMismatch(f"hit threshold {threshold} differs from frozen threshold {rec['threshold']}")
    return rec
