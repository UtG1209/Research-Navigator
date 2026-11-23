"""Judge freeze gate (Task 12, decisions.md D39). Once the team has validated the judge on the hand labels,
navigator/scoring/frozen.json is written once (never overwritten). It records the judge contract: sha256 of
judge_prompt.txt and of judge.py (template, clip limits, retry line live there), mode, hit threshold, judge model
and provider, plus the validation evidence. assert_frozen_matches refuses scoring when any part of the contract
differs. Files are written via temp files and os.replace; a multi-file write rolls back on failure."""
import hashlib
import json
import os
from datetime import date
from pathlib import Path

FROZEN_PATH = Path(__file__).with_name("frozen.json")
JUDGE_PY = Path(__file__).with_name("judge.py")
MATCHER_PY = Path(__file__).with_name("matcher.py")  # the top-K shortlist the judge sees (recorded, Task 21 I1)
CONTRACT_FIELDS = ("judge_py_sha256", "judge_provider", "judge_model")  # carried with prompt_sha256 (final I1)


def judge_contract(provider: str, model: str, judge_py_path: Path | str = JUDGE_PY) -> dict:
    """The judge contract fields every labeling file carries besides prompt_sha256: judge.py sha256 and the judge
    provider and model that made the scores. Freeze refuses unless they equal the current ones."""
    return {"judge_py_sha256": sha256_file(judge_py_path), "judge_provider": provider, "judge_model": model}


class JudgeNotFrozen(RuntimeError):
    pass


class FrozenMismatch(RuntimeError):
    pass


def sha256_file(path: Path | str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


prompt_sha256 = sha256_file


def prompt_version(prompt_path: Path | str) -> str:
    return Path(prompt_path).read_text().partition("\n")[0].split()[-1]  # header line: "# judge_prompt v2"


def write_records(records: dict[Path, dict]) -> None:
    """Write every record or none. Refuses (FileExistsError) if any target exists."""
    records = {Path(p): r for p, r in records.items()}
    if existing := [str(p) for p in records if p.exists()]:
        raise FileExistsError(f"refusing to overwrite: {existing}")
    try:  # NaN or inf anywhere refuses the write before any file is touched
        texts = {p: json.dumps(r, indent=2, allow_nan=False) + "\n" for p, r in records.items()}
    except ValueError as e:
        raise ValueError(f"refusing to write a frozen record with a NaN or infinite value: {e}") from None
    tmps, done = {}, []
    try:
        for p, r in records.items():
            tmps[p] = p.with_name(p.name + ".tmp")
            tmps[p].write_text(texts[p])
        for p in records:
            os.replace(tmps[p], p)
            done.append(p)
    except BaseException:
        for p in done:
            p.unlink(missing_ok=True)
        for t in tmps.values():
            t.unlink(missing_ok=True)
        raise


def frozen_record(*, prompt_path: Path | str, mode: str, threshold: int, model: str, provider: str,
                  judge_py_path: Path | str = JUDGE_PY, evidence: dict | None = None) -> dict:
    if mode not in ("array", "pair"):
        raise ValueError(f"unknown judge mode {mode!r}")
    return {"prompt_version": prompt_version(prompt_path), "prompt_sha256": sha256_file(prompt_path),
            "judge_py_sha256": sha256_file(judge_py_path), "matcher_py_sha256": sha256_file(MATCHER_PY),
            "mode": mode, "threshold": threshold, "model": model,
            "provider": provider, "date": date.today().isoformat(), **(evidence or {})}


def freeze_judge(*, path: Path | str | None = None, **kw) -> dict:
    rec = frozen_record(**kw)
    write_records({Path(path or FROZEN_PATH): rec})
    return rec


def load_frozen(path: Path | str | None = None) -> dict:
    p = Path(path or FROZEN_PATH)
    if not p.exists():
        raise JudgeNotFrozen(f"{p} not found: validate and freeze the judge first (docs/labeling-howto.md)")
    return json.loads(p.read_text())


def assert_frozen_matches(judge_prompt_path: Path | str, mode: str, *, threshold: int | None = None,
                          model: str | None = None, provider: str | None = None,
                          judge_py_path: Path | str = JUDGE_PY, path: Path | str | None = None) -> dict:
    """Model and provider must equal the frozen ones (None never matches). threshold is checked when given."""
    rec = load_frozen(path)
    if sha256_file(judge_prompt_path) != rec["prompt_sha256"]:
        raise FrozenMismatch("judge prompt file changed since the judge was frozen")
    if sha256_file(judge_py_path) != rec["judge_py_sha256"]:
        raise FrozenMismatch("navigator/scoring/judge.py changed since the judge was frozen")
    if mode != rec["mode"]:
        raise FrozenMismatch(f"judge mode {mode!r} differs from frozen mode {rec['mode']!r}")
    if threshold is not None and threshold != rec["threshold"]:
        raise FrozenMismatch(f"hit threshold {threshold} differs from frozen threshold {rec['threshold']}")
    if (model, provider) != (rec["model"], rec["provider"]):
        raise FrozenMismatch(f"judge {provider}/{model} differs from frozen {rec['provider']}/{rec['model']}")
    return rec
