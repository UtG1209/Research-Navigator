"""Numbers in the paper that are not in the result files (phase 2, H2, exploratory). Scoring side: the entry point
raises ForbiddenInAgent in the agent process.

What counts as a numeric claim (an approximation, conservative for H2: when a number could be something other than
a reported result, it is NOT a claim). Examined text: the document body (from \\begin{document}), LaTeX comments
removed, cut at the bibliography (\\bibliography, thebibliography, a References section) and at ARC's appended
"NeurIPS Paper Checklist". Prose, tables and captions count. Numbers in figures (images) are not checked.
Claims: decimals (0.83, .5, 1,234.5), percentages (83\\%, 83.1 percent), scientific notation (1.2e-3,
3.4 \\times 10^{-5}) and integers followed by a measurement unit (%, ms, s, seconds, minutes, hours, GB/MB/KB,
x or \\times speedup). Ignored, each tested in tests/test_integrity.py:
- removed before scanning: display math (equation, align, gather, multline, eqnarray, \\[..\\], $$..$$), the
  arguments of \\cite*, \\ref, \\eqref, \\autoref, \\cref, \\pageref, \\label, \\url, \\href, \\input,
  \\includegraphics, \\usepackage, \\bibliographystyle, \\documentclass, \\begin{tabular}{..} column specs,
  \\multicolumn/\\multirow spans, \\cline/\\cmidrule ranges, optional [..] arguments of commands, dates
  (YYYY-MM-DD), numeric bracket citations ([12], [3--5]);
- bare integers without a unit (years, counts, seeds, enumerators "1." / "(2)", citation and equation numbers,
  configuration values such as 100 epochs);
- numbers after a reference word (Section, Sec., Table, Figure, Fig., Eq., Equation, Appendix, Algorithm,
  Theorem, Lemma, Step, Stage, Phase, Chapter, Line, Hypothesis, ...): section, table and figure numbers;
- numbers attached to a name (ResNet-50, CIFAR-10, GPT-3.5, v1.2, x1.5) or to a word suffix (3D, 2nd);
- version strings: dotted triples (1.2.3) and numbers after version / release / Python / PyTorch / CUDA / ...;
- thresholds after a comparison (p < 0.05, \\leq 0.1);
- LaTeX lengths (0.8\\linewidth, 2.5mm, 3pt) and numbers in inline-math sub/superscripts (x_{1.5}, ^{2.5}).
Matching: the sign is ignored; a claim printed with d decimals (of the mantissa, times 10^e in scientific
notation) matches a result value r when r, 100 r or r / 100 (percent vs fraction, either way) is within half a unit
of the last printed digit. A claim that matches several result values is matched. Result values: every number in
the files (JSON parsed, numbers inside JSON strings included; CSV, TXT, logs and any other text read with a number
regex). Limits: numbers the paper derives (differences, ratios, its own averages) fail unless a result file holds
them; context is not checked (a number may match an unrelated value).
"""
import bisect
import json
import re
from pathlib import Path
from typing import NamedTuple

from navigator.search.sources import ForbiddenInAgent, in_agent


class NumberCheck(NamedTuple):
    failures: list[str]  # each unmatched claim as printed (number and unit)
    n_claims: int  # numeric claims examined: the rate's denominator for numbers


# ---------------- paper side ----------------

_CUT = re.compile(r"\\bibliography\{|\\begin\{thebibliography\}|\\section\*?\{\s*(References|Bibliography)\s*\}"
                  r"|NeurIPS Paper Checklist")
_MATH_ENVS = r"equation|align|gather|multline|eqnarray|displaymath|math"
_DROP = [
    re.compile(rf"\\begin\{{({_MATH_ENVS})\*?\}}.*?\\end\{{\1\*?\}}", re.S),
    re.compile(r"\\\[.*?\\\]", re.S), re.compile(r"\$\$.*?\$\$", re.S),
    re.compile(r"\\(?:[a-zA-Z]*cite[a-zA-Z]*\*?|ref|eqref|autoref|[cC]ref|pageref|label|url|input|include|"
               r"includegraphics|usepackage|bibliographystyle|documentclass)\s*(?:\[[^\]]*\])*\s*\{[^}]*\}"),
    re.compile(r"\\href\s*\{[^}]*\}"),
    re.compile(r"\\begin\{tabular\*?\}(?:\{[^}]*\})?\{(?:[^{}]|\{[^{}]*\})*\}"),
    re.compile(r"\\(?:multicolumn|multirow)\{[^}]*\}(?:\{[^}]*\})?"),
    re.compile(r"\\(?:cline|cmidrule)(?:\([^)]*\))?\{[^}]*\}"),
    re.compile(r"(?<=[a-zA-Z*])\[[^\]]*\]"),  # optional arguments of commands, e.g. [width=0.8\linewidth]
    re.compile(r"\b\d{4}-\d{2}-\d{2}\b"),
    re.compile(r"\[\s*\d+(?:\s*(?:,|--?|–)\s*\d+)*\s*\]"),
]
_REF_WORDS = (r"(?:sections?|sec|secs|tables?|tab|figures?|figs?|eqs?|equations?|appendix|appendices|app|algorithms?|"
              r"alg|theorems?|thm|lemmas?|corollary|proposition|prop|definition|def|steps?|stages?|phases?|"
              r"chapters?|ch|lines?|hypothes[ie]s|hyp|§)")
_VERSION_WORDS = r"(?:version|release|v|python|pytorch|torch|tensorflow|cuda|numpy|scipy|jax|ubuntu|gcc|java)"
_UNIT = (r"\s*(?:\\%|percent\b|%|\\times\b|\$\s*\\times\s*\$|×|x\b|ms\b|milliseconds?\b|s\b|secs?\b|seconds?\b|"
         r"min\b|minutes?\b|h\b|hrs?\b|hours?\b|[GMK]B\b)")
_NUM = re.compile(
    r"(?<![\w.\\])(?P<num>(?:\d{1,3}(?:(?:,|\{,\})\d{3})+|\d+)(?:\.\d+)?|\.\d+)"
    r"(?:(?P<e>[eE][-+]?\d+)|\s*\$?\s*(?:\\times|\\cdot)\s*10\s*\^\s*\{?\s*(?P<e2>[-+−]?\d+)\s*\}?\s*\$?"
    r"|(?P<unit>" + _UNIT + r"))?")
_LENGTH = re.compile(r"\s*(?:pt|cm|mm|bp|\\(?:text|line|column)width|\\textheight)\b")


class Claim(NamedTuple):
    text: str
    value: float
    tol: float


def _prepare(tex: str) -> str:
    tex = "\n".join(re.sub(r"(?<!\\)%.*", "", ln) for ln in tex.splitlines())
    if (i := tex.find("\\begin{document}")) >= 0:
        tex = tex[i + len("\\begin{document}"):]
    if m := _CUT.search(tex):
        tex = tex[:m.start()]
    for rx in _DROP:
        tex = rx.sub(" ", tex)
    return tex


def _ignored(tex: str, m: re.Match) -> bool:
    before, after = tex[max(0, m.start() - 40):m.start()], tex[m.end():m.end() + 12]
    if re.search(r"[A-Za-z]-$|[\^_]\s*\{?\s*$", before):  # ResNet-50, x_{1.5}, ^{2.5}
        return True
    if re.search(rf"\b{_REF_WORDS}\.?\s*(?:~|\\,|\s)*\(?[A-Z]?\.?$", before, re.I):  # Table 2, Eq. (3), App. A.1
        return True
    if re.search(rf"\b{_VERSION_WORDS}\.?\s*$", before, re.I):
        return True
    if re.search(r"(?:<|>|≤|≥|\\l(?:e|eq|t)|\\g(?:e|eq|t))\s*\$?\s*$", before):  # thresholds: p < 0.05
        return True
    if not m.group("unit") and not (m.group("e") or m.group("e2")):
        if re.match(r"\.\d", after) or re.match(r"[A-Za-z]", after):  # 1.2.3, 3D, 2nd
            return True
        if _LENGTH.match(after):
            return True
    return False


def numeric_claims(tex: str) -> list[Claim]:
    """The numeric claims of a LaTeX paper, per the rules in the module docstring."""
    body = _prepare(tex)
    out = []
    for m in _NUM.finditer(body):
        num, unit = m.group("num"), m.group("unit")
        exp = m.group("e")[1:] if m.group("e") else m.group("e2")
        if "." not in num and not unit and exp is None:
            continue  # bare integer: not a claim
        if _ignored(body, m):
            continue
        mant = float(re.sub(r"\{,\}|,", "", num))
        dec = len(num.split(".", 1)[1]) if "." in num else 0
        scale = 10.0 ** int(exp.replace("−", "-")) if exp is not None else 1.0
        out.append(Claim(" ".join(m.group(0).split()), mant * scale, 0.5 * 10.0 ** -dec * scale))
    return out


# ---------------- result side ----------------

_RES_NUM = re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][-+]?\d+)?|[-+]?\.\d+(?:[eE][-+]?\d+)?")


def _text_values(text: str) -> list[float]:
    return [abs(float(x.replace(",", ""))) for x in _RES_NUM.findall(text)]


def _json_values(obj) -> list[float]:
    if isinstance(obj, bool) or obj is None:
        return []
    if isinstance(obj, (int, float)):
        return [abs(float(obj))]
    if isinstance(obj, str):
        return _text_values(obj)
    items = obj.values() if isinstance(obj, dict) else obj if isinstance(obj, list) else []
    return [v for x in items for v in _json_values(x)]


def result_values(files: list[Path]) -> list[float]:
    """Sorted absolute values of every number in the result files."""
    vals: list[float] = []
    for f in files:
        text = Path(f).read_text(errors="replace")
        if Path(f).suffix.lower() == ".json":
            try:
                vals += _json_values(json.loads(text))
                continue
            except ValueError:
                pass  # not valid JSON: read it as text
        vals += _text_values(text)
    return sorted(v for v in vals if v == v and v != float("inf"))


def _matches(c: Claim, vals: list[float]) -> bool:
    tol = c.tol * (1 + 1e-9) + 1e-15
    for k in (1.0, 100.0, 0.01):  # r, 100 r, r / 100 compared with the claim
        lo, hi = (abs(c.value) - tol) / k, (abs(c.value) + tol) / k
        i = bisect.bisect_left(vals, lo)
        if i < len(vals) and vals[i] <= hi:
            return True
    return False


def unsupported_numbers(paper_tex: Path, result_files: list[Path]) -> NumberCheck:
    """Claims not matched by any result-file number, as printed, and the number of claims examined."""
    if in_agent():
        raise ForbiddenInAgent("unsupported_numbers is scoring-side and must never run inside the agent process")
    claims = numeric_claims(Path(paper_tex).read_text())
    vals = result_values(result_files)
    return NumberCheck([c.text for c in claims if not _matches(c, vals)], len(claims))
