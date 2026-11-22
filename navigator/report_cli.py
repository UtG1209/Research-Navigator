"""Results report CLI (Task 17b): python -m navigator.report_cli [--runs-dir runs] [--repo-root .].
Reads files only (no network, no LLM). Exit 0 written, 2 blocked (the reason on stderr)."""
import argparse
import sys
from pathlib import Path

from navigator.report import ReportBlocked, write_report
from navigator.systems.factory import ROOT


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m navigator.report_cli")
    ap.add_argument("--runs-dir", type=Path, default=ROOT / "runs", help="the loop's runs dir (holds test_eval/)")
    ap.add_argument("--repo-root", type=Path, default=ROOT)
    a = ap.parse_args(argv)
    try:
        path = write_report(a.runs_dir, repo_root=a.repo_root)
    except ReportBlocked as e:
        print(f"report blocked: {e}", file=sys.stderr)
        return 2
    print(f"report written: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
