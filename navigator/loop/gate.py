"""Keep/drop gate (spec section 7 rev 2, decisions.md D47). Pure decision logic plus the decision log.

A change is kept only if ALL FOUR hold (a fifth check is added when real_label_guard is on, see below):
1. gain = after.mean_match - before.mean_match is STRICTLY greater than k * sd_eval(mean_match);
2. false_gap_rate does not rise, and specificity does not fall, by more than k * that metric's own sd_eval;
3. the regression suite passed and ran every case on disk (an empty suite fails unless allow_empty_suite);
4. a human approved. A veto always wins. The human is asked only once checks 1-3 pass (needs_human).
Optional fifth check (spec section 10c item 4), only with decide(real_label_guard=True): real_screen_recall (real-label
screening recall, higher is better) must not fall by k * its own sd_eval or more; None or non-finite on either side
fails closed. It is checked with the metric checks (before the human is asked), and the noise protocol must then list
real_screen_recall and carry real_label_guard=true (load_gate_noise refuses a file measured with the other setting;
a file or meta without the key counts as guard off). A zero noise sd for real_screen_recall (check_valid) fails
closed by design: every round would be refused. With the guard off the Decision is exactly the four-check one.
sd_eval is the sd of ONE full gate-protocol evaluation's dev mean (noise.py, noise_definition sd_eval_v2); the
noise file keeps the field name se_by_metric for it. A metric that is None, NaN or infinite (not computed) on either
side fails its check closed. A noise value that is missing, <= 0, NaN or infinite raises InvalidNoise. decide() does
not check the noise protocol: load_gate_noise is the single entry point 16b uses to read noise (protocol must match
and noise_definition be sd_eval_v2, else NoiseProtocolMismatch).

Ties: comparisons use EPS = 1e-9 (scores live on a 1-10 scale) in the fail-closed direction. A gain within
EPS of the margin is a tie and is DROPPED (gain must exceed margin + EPS); a secondary metric within EPS of
being worse beyond k * SE counts as worse. This stops binary rounding (0.28 - 0.18 > 2 * 0.05 in floats)
from keeping a change that ties the margin in decimal terms.

k = 2.0 is the spec's rule and the floor (config loop.gate_k may only be stricter). Statistical caveat
(D47 as amended by D64): 2 x sd_eval is 1.41 sigma of a before/after difference of two independent evaluations
(sd sqrt(2) x sd_eval), about an 8% one-sided chance per attempt of keeping a change that does nothing,
compounding over up to 5 rounds. The sd estimate has about 35% relative error with 5 repeats, 50% with 3. Use more
noise repeats if the budget allows.
With an ESTIMATED sd (the real case) the per-attempt false-keep rate is about 14.7% at n=3, 11.6% at n=5 and 9.6% at n=10
(scripts/false_keep_sim.py; normal noise, before and after independent evaluations, sd ddof=1 from n repeats).
Attempts are correlated: the loop measures the sd once and reuses one `before` evaluation (cached per state) until a
keep. So the chance of at least one false keep in 5 null attempts is about 35.0% at n=3, 30.3% at n=5 and 27.1% at n=10.
The figures "about 24%" (shared before) and "about 34%" (independent attempts) quoted earlier were both KNOWN-sd
numbers (24.2% and 33.6%) and understate the estimated-sd case; see the script for every variant.

Reasons come from a fixed vocabulary with no numbers, so they can be fed to the improver as prior_rejected;
numbers live in Decision.gain, .margin and .details_scoring_side, which are scoring-side only. Decisions take
Scores only, and Scores carry no topic: Task 16b must pass dev-topic Scores only. This module never imports
the judge, scoring or the systems.
"""
import hashlib
import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Protocol, TextIO

from navigator.loop.noise import GUARD_METRICS, InvalidNoise, NoiseResult, load_noise
from navigator.loop.regress import SuiteResult
from navigator.types import Decision, Scores

__all__ = ["InvalidNoise", "decide", "improver_safe_reasons", "load_gate_noise", "log_decision", "count_vetoes",
           "human_summary", "HumanApprover", "StdinApprover", "ScriptedApprover"]

K_FLOOR = 2.0
EPS = 1e-9  # tie tolerance at every margin, applied in the fail-closed direction
SECONDARY = ("false_gap_rate", "specificity")
METRICS = ("mean_match", *SECONDARY)
RECALL = "real_screen_recall"
REQUIRED_META = ("agent_model", "seeds_per_evaluation", "topics", "config_hash", "judge_prompt_sha256", "metrics",
                 "c_yaml_sha256", "state_sha256")  # the last two: the measured agent

MAIN_GAIN_TOO_SMALL = "main score did not rise beyond noise"
FALSE_GAP_WORSE = "false-gap rate got worse beyond noise"
REAL_RECALL_WORSE = "real-label screening recall got worse beyond noise"
SPECIFICITY_WORSE = "specificity got worse beyond noise"
SUITE_FAILED = "regression tests failed"
SUITE_INCOMPLETE = "regression suite did not run every case"
SUITE_EMPTY = "regression suite is empty after round one"
NO_CASES_YET = "no regression cases yet"
AWAITING_HUMAN = "awaiting human decision"
VETOED = "human vetoed"
KEPT = "all checks passed and human approved"
_NOT_COMPUTED = {m: f"metric not computed: {m.replace('_', ' ')}" for m in GUARD_METRICS}
VOCABULARY = frozenset({MAIN_GAIN_TOO_SMALL, FALSE_GAP_WORSE, SPECIFICITY_WORSE, SUITE_FAILED, SUITE_INCOMPLETE,
                        SUITE_EMPTY, NO_CASES_YET, REAL_RECALL_WORSE, AWAITING_HUMAN, VETOED, KEPT, *_NOT_COMPUTED.values()})
_WORSE = {"false_gap_rate": FALSE_GAP_WORSE, "specificity": SPECIFICITY_WORSE, RECALL: REAL_RECALL_WORSE}
_SIGN = {"false_gap_rate": 1.0, "specificity": -1.0, RECALL: -1.0}  # +1: a rise is worse; -1: a fall is worse


def not_computed(metric: str) -> str:
    return _NOT_COMPUTED[metric]


def _finite(x: float | None) -> float | None:
    return x if x is not None and math.isfinite(x) else None  # None, NaN, inf all mean "not computed"


def check_k(k: float) -> float:
    if not (math.isfinite(k) and k >= K_FLOOR):
        raise ValueError(f"gate k {k} < {K_FLOOR} (or non-finite) weakens the keep/drop gate")
    return k


def load_gate_noise(path: Path, expected_meta: dict) -> NoiseResult:
    """Loads a noise file for the gate: protocol must match (NoiseProtocolMismatch) and every SE be valid."""
    missing = [k for k in REQUIRED_META if k not in expected_meta]
    if missing:
        raise ValueError(f"expected_meta lacks {missing}: the gate cannot verify the noise protocol")
    need = GUARD_METRICS if expected_meta.get("real_label_guard", False) else METRICS
    if list(expected_meta["metrics"]) != list(need):
        raise ValueError(f"the gate needs noise for {list(need)}, not {expected_meta['metrics']}")
    res = load_noise(Path(path), expected_meta)
    res.check_valid(need)
    return res


def decide(before: Scores, after: Scores, noise: NoiseResult, suite: SuiteResult,
           human: Literal["approve", "veto"] | None, *, k: float = 2.0, expected_cases: int,
           allow_empty_suite: bool = False, real_label_guard: bool = False) -> Decision:
    """expected_cases: number of case files the caller found in the suite dir. allow_empty_suite: round 1 only.
    decide() does not check the noise protocol: read noise with load_gate_noise first.
    real_label_guard: add the real_screen_recall check (needs its noise)."""
    if type(expected_cases) is not int or expected_cases < 0:
        raise ValueError("expected_cases must be a non-negative int")
    if not (isinstance(before, Scores) and isinstance(after, Scores)):
        raise TypeError("decide takes Scores objects only")
    if human not in ("approve", "veto", None):
        raise ValueError("human must be 'approve', 'veto' or None")
    check_k(k)
    metrics = (*SECONDARY, RECALL) if real_label_guard else SECONDARY
    noise.check_valid(GUARD_METRICS if real_label_guard else METRICS)
    se = noise.se_by_metric
    checks, reasons, details = {}, [], {"k": k, "se_by_metric": dict(se)}

    gain = margin = None
    b, a = _finite(before.mean_match), _finite(after.mean_match)
    if b is None or a is None:
        checks["main_gain"] = False
        reasons.append(_NOT_COMPUTED["mean_match"])
    else:
        gain, margin = a - b, k * se["mean_match"]
        checks["main_gain"] = gain > margin + EPS
        if not checks["main_gain"]:
            reasons.append(MAIN_GAIN_TOO_SMALL)
    details.update(gain=gain, margin=margin)

    for m in metrics:
        b, a = _finite(getattr(before, m)), _finite(getattr(after, m))
        if b is None or a is None:
            checks[m] = False
            reasons.append(_NOT_COMPUTED[m])
            continue
        worsening = _SIGN[m] * (a - b)
        details[f"{m}_worsening"], details[f"{m}_margin"] = worsening, k * se[m]
        checks[m] = worsening < k * se[m] - EPS
        if not checks[m]:
            reasons.append(_WORSE[m])

    consistent = suite.passed == (not suite.failed)
    if not suite.passed or not consistent:
        checks["regression"] = False
        reasons.append(SUITE_FAILED)
    elif suite.n_cases != expected_cases:
        checks["regression"] = False
        reasons.append(SUITE_INCOMPLETE)
    elif suite.n_cases == 0 and not allow_empty_suite:
        checks["regression"] = False
        reasons.append(SUITE_EMPTY)
    else:
        checks["regression"] = True
        if suite.n_cases == 0:
            reasons.append(NO_CASES_YET)

    checks["human"] = human == "approve"
    metric_ok = all(v for c, v in checks.items() if c != "human")
    needs_human = metric_ok and human is None
    if human == "veto":
        reasons.append(VETOED)
    elif needs_human:
        reasons.append(AWAITING_HUMAN)
    keep = metric_ok and human == "approve"
    if keep:
        reasons.append(KEPT)
    return Decision(keep=keep, reasons=reasons, checks=checks, needs_human=needs_human, gain=gain, margin=margin,
                    details_scoring_side=details)


def improver_safe_reasons(decision: Decision) -> list[str]:
    return [r for r in decision.reasons if r in VOCABULARY]


def log_decision(path: Path, round_index: int, decision: Decision, human: str | None, change_summary: str) -> None:
    """Appends one line per final decision to runs/vetoes.jsonl. change_summary (the diff) is stored only as
    its sha256; no scores, SEs or checks are written (those go to the scoring-side runs/rounds.jsonl, 16b)."""
    if decision.needs_human:
        raise ValueError("decision awaits the human: ask first, then log the final decision")
    if human is not None and not all(v for c, v in decision.checks.items() if c != "human"):
        raise ValueError("a human choice on a decision that failed checks 1-3: the human is never asked then")
    if human not in ("approve", "veto", None) or (human == "veto") != (VETOED in decision.reasons) \
            or (decision.keep and human != "approve"):
        raise ValueError("human choice does not agree with the decision")
    outcome = "kept" if decision.keep else "vetoed" if human == "veto" else "dropped"
    row = {"round": int(round_index), "outcome": outcome, "keep": decision.keep,
           "reasons": improver_safe_reasons(decision), "human": human,
           "diff_sha256": hashlib.sha256(change_summary.encode()).hexdigest(),
           "timestamp": datetime.now(timezone.utc).isoformat()}
    path = Path(path)
    # idempotent per (round, diff sha256): a resumed round never logs its decision twice; a conflicting one raises
    same = [r for r in _rows(path) if (r["round"], r["diff_sha256"]) == (row["round"], row["diff_sha256"])]
    if same:
        if any((r["outcome"], r["human"]) != (outcome, human) for r in same):
            raise ValueError(f"round {round_index} already logged with another outcome for the same diff")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(row) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _rows(path: Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def count_vetoes(path: Path) -> int:
    return sum(r["human"] == "veto" for r in _rows(path))


_CHECK_LABELS = {"main_gain": "main score rose beyond noise", "false_gap_rate": "false-gap rate not worse",
                 "specificity": "specificity not worse",
                 RECALL: "real-label screening recall not worse", "regression": "regression tests passed"}


def human_summary(diff: str, rationale: str, checks: dict[str, bool]) -> str:
    """What the human sees: line counts, rationale, pass/fail per check, the diff. No scores or SEs."""
    if any(not isinstance(v, bool) for v in checks.values()):
        raise TypeError("checks must be booleans")
    lines = diff.splitlines()
    added = sum(1 for x in lines if x.startswith("+") and not x.startswith("+++"))
    removed = sum(1 for x in lines if x.startswith("-") and not x.startswith("---"))
    counts = f"{added} line{'s' * (added != 1)} added, {removed} line{'s' * (removed != 1)} removed"
    shown = [f"  {_CHECK_LABELS[c]}: {'passed' if v else 'FAILED'}" for c, v in checks.items() if c in _CHECK_LABELS]
    return "\n".join(["Proposed change (dev topics only): " + counts, "", "Rationale:", rationale, "",
                      "Checks:", *shown, "", "Diff:", diff])


class HumanApprover(Protocol):
    def ask(self, summary: str) -> Literal["approve", "veto"]: ...


class StdinApprover:
    """Prompts until the answer is exactly approve or veto (case-insensitive, surrounding spaces ignored);
    end of input means veto."""

    def __init__(self, stdin: TextIO | None = None, stdout: TextIO | None = None):
        self.stdin, self.stdout = stdin or sys.stdin, stdout or sys.stdout

    def ask(self, summary: str) -> Literal["approve", "veto"]:
        self.stdout.write(summary + "\n")
        while True:
            self.stdout.write("Type approve or veto: ")
            self.stdout.flush()
            line = self.stdin.readline()
            if not line:
                return "veto"
            word = line.strip().lower()
            if word in ("approve", "veto"):
                return word  # type: ignore[return-value]


class ScriptedApprover:
    """Test fake: returns the scripted answers in order and records every summary it was shown."""

    def __init__(self, answers: list[str]):
        if any(a not in ("approve", "veto") for a in answers):
            raise ValueError("scripted answers must be approve or veto")
        self.answers, self.asked = list(answers), []

    def ask(self, summary: str) -> Literal["approve", "veto"]:
        if not self.answers:
            raise RuntimeError("ScriptedApprover ran out of answers")
        self.asked.append(summary)
        return self.answers.pop(0)  # type: ignore[return-value]
