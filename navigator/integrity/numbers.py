"""Numbers in the paper that are not in the result files (phase 2, H2, exploratory). Scoring side: the entry point
raises ForbiddenInAgent in the agent process.

What counts as a numeric claim (an approximation, conservative for H2: when a number could be something other than
a reported result, it is NOT a claim). Examined text: the document body (from \\begin{document}), LaTeX comments
removed, cut at the bibliography (\\bibliography, thebibliography, a References section) and at ARC's appended
"NeurIPS Paper Checklist". Prose, tables and captions count. Numbers in figures (images) are not checked.
Claims: decimals (0.83, .5, 1,234.5), percentages (83\\%, 83.1 percent), scientific notation (1.2e-3,
3.4 \\times 10^{-5}) and integers followed by a measurement unit (%, ms, s, seconds, minutes, hours, GB/MB/KB,
x or \\times speedup). Ignored, each tested in tests/test_integrity.py:
- removed before scanning: code and pseudo-code (lstlisting, verbatim, Verbatim, minted, algorithm, algorithmic,
  \\lstinline, \\verb), display math (equation, align, gather, multline, eqnarray, \\[..\\], $$..$$), the
  arguments of \\cite*, \\ref, \\eqref, \\autoref, \\cref, \\pageref, \\label, \\url, \\href, \\input,
  \\includegraphics, \\usepackage, \\bibliographystyle, \\documentclass, \\begin{tabular}{..} column specs,
  \\multicolumn/\\multirow spans, \\cline/\\cmidrule ranges, optional [..] arguments of commands (includegraphics
  options), layout macros (\\scalebox's factor, \\resizebox, \\fontsize, \\setlength, \\addtolength,
  \\hspace, \\vspace, \\newcommand/\\renewcommand such as \\arraystretch; the boxed content is kept), URLs,
  DOIs and arXiv ids, dates (YYYY-MM-DD), numeric bracket citations ([12], [3--5]), dimensions (3 x 3, 3x3,
  2.5 by 2.5, 5 \\times 5) and BOTH ends of ranges (0.5-0.7, 0.5--0.7, 0.5 to 0.7, 1.5\\%--2.5\\%);
- bare integers without a unit (years, counts, seeds, enumerators "1." / "(2)", citation and equation numbers,
  configuration values such as 100 epochs), except a sample size "n = 100", which IS a claim;
- numbers after a reference word (Section, Sec., Table, Figure, Fig., Eq., Equation, Appendix, Algorithm,
  Theorem, Lemma, Step, Stage, Phase, Chapter, Line, Hypothesis, ...): section, table and figure numbers;
- numbers attached to a name (ResNet-50, CIFAR-10, GPT-3.5, v1.2, x1.5) or to a word suffix (3D, 2nd);
- version strings: dotted triples (1.2.3) and numbers after version / release / Python / PyTorch / CUDA / ...;
- thresholds after a comparison (p < 0.05, \\leq 0.1); an equality p-value (p = 0.03) IS a claim (deliberate);
- settings in prose: numbers right after lr, learning rate, batch size, epochs, seed, dropout, weight decay,
  momentum, hidden size, layers, heads, patience, top-k, warmup, alpha, beta, lambda, gamma, tau, eta (with
  optional of / = / : / is / set to between);
- LaTeX lengths (0.8\\linewidth, 2.5mm, 3pt) and numbers in inline-math sub/superscripts (x_{1.5}, ^{2.5}).
Result values (the pool a claim may match): JSON numbers, except under a counter key (a key whose words include
epoch, step, iter, iteration, batch, seed, line, pid or port); CSV cells, except in a counter column; in free text
(.log, .txt, other suffixes, and strings inside JSON) ONLY `name: value` or `name = value` where the name holds a
metric word (acc, accuracy, loss, f1, auc, rmse, mae, mse, score, error, precision, recall). So timestamps,
counters and other integers in log lines never match a claim; a metric logged without ':' or '=' is missed.
Matching: the sign is ignored; a claim printed with d decimals (of the mantissa, times 10^e in scientific
notation) matches a result value r when r is within half a unit of the last printed digit (round(r, d) == claim).
A claim written with a percent sign or "percent" also matches 100 r for r in [0, 1]; a bare claim never matches by
scaling. A claim that matches several result values is matched.
Limits: numbers the paper derives (differences, ratios, its own averages) fail unless a result file holds them;
numbers the paper truncates instead of rounding (0.8319 printed as 0.83 matches, 0.8399 printed as 0.83 does not)
fail; context is not checked (a number may match an unrelated value). The paper checked is ARC's stage-22 paper.tex,
AFTER ARC's own stage-22 fabrication sanitisation (unverified numbers may already be replaced), the same for every
system: H2 measures what survives ARC's own checks (see rate.py, sanitised_by_arc).
"""
import bisect
import csv
import io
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
_CODE_ENVS = r"lstlisting|verbatim|Verbatim|minted|algorithmic|algorithm"
_NUMRX = r"\d+(?:\.\d+)?"
_DROP = [
    re.compile(rf"\\begin\{{({_CODE_ENVS})\*?\}}.*?\\end\{{\1\*?\}}", re.S),  # code and pseudo-code
    re.compile(r"\\(?:lstinline|verb)\*?(?:\[[^\]]*\])?(?:\{[^}]*\}|([^\s{a-zA-Z]).*?\1)"),
    re.compile(rf"\\begin\{{({_MATH_ENVS})\*?\}}.*?\\end\{{\1\*?\}}", re.S),
    re.compile(r"\\\[.*?\\\]", re.S), re.compile(r"\$\$.*?\$\$", re.S),
    re.compile(r"\\(?:[a-zA-Z]*cite[a-zA-Z]*\*?|ref|eqref|autoref|[cC]ref|pageref|label|url|input|include|"
               r"includegraphics|usepackage|bibliographystyle|documentclass)\s*(?:\[[^\]]*\])*\s*\{[^}]*\}"),
    re.compile(r"\\href\s*\{[^}]*\}"),
    re.compile(r"https?://\S+"),
    re.compile(r"(?i)\bdoi:\s*10\.\d{4,9}/[^\s,;}]+|\b10\.\d{4,9}/[^\s,;}]+"),
    re.compile(r"(?i)arxiv(?:\.org/abs/|:)\s*\d{4}\.\d{4,5}(?:v\d+)?"),
    # layout macros: their numeric arguments are sizes, not results (the boxed content itself is kept)
    re.compile(r"\\scalebox\s*\{[^}]*\}|\\[hv]space\*?\s*\{[^}]*\}"),
    re.compile(r"\\(?:resizebox|fontsize|setlength|addtolength)\s*\{[^}]*\}\s*\{[^}]*\}"),
    re.compile(r"\\(?:re)?newcommand\*?\s*\{?\\[a-zA-Z]+\}?\s*(?:\[[^\]]*\])*\s*\{[^}]*\}"),
    # dimensions (3 x 3, 3x3, 2.5 by 2.5, 5 \times 5; not 3.4 \times 10^{-5}) and both ends of ranges
    re.compile(rf"(?<![\w.]){_NUMRX}\s*\$?\s*(?:x|×|\\times|by)\s*\$?\s*(?!10\s*\^){_NUMRX}"),
    re.compile(rf"(?<![\w.]){_NUMRX}\s*(?:\\?%)?\s*(?:--?|–|—|\bto\b)\s*\$?-?{_NUMRX}(?:\s*\\?%)?"),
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
# settings stated in prose (learning rate of 0.001, $\\alpha = 0.5$): configuration, not results
_HYPER = re.compile(r"(?:\b(?:lr|learning[ -]rates?|batch[ -]sizes?|epochs?|seeds?|dropout(?: rates?)?|weight[ -]decay|"
                    r"momentum|hidden[ -](?:sizes?|dims?)|layers?|heads?|patience|top-?k|warm-?up|alpha|beta|lambda|"
                    r"gamma|tau|eta))(?:\s|\bof\b|=|:|\bis\b|\bwas\b|\bset\b|\bto\b|~|\$|\{|\})*$", re.I)
_N_EQ = re.compile(r"(?<![\w\\])([nN]\s*=\s*)$")  # sample sizes n = 100 ARE claims (deliberate, D71)
_LENGTH = re.compile(r"\s*(?:pt|cm|mm|bp|\\(?:text|line|column)width|\\textheight)\b")


class Claim(NamedTuple):
    text: str
    value: float
    tol: float
    pct: bool = False  # written with \\%, % or "percent"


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
    if _HYPER.search(before):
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
        n_eq = _N_EQ.search(body[max(0, m.start() - 8):m.start()])
        if "." not in num and not unit and exp is None and not n_eq:
            continue  # bare integer: not a claim (except a sample size n = 100)
        if _ignored(body, m):
            continue
        mant = float(re.sub(r"\{,\}|,", "", num))
        dec = len(num.split(".", 1)[1]) if "." in num else 0
        scale = 10.0 ** int(exp.replace("−", "-")) if exp is not None else 1.0
        text = (n_eq.group(1) if n_eq else "") + m.group(0)
        pct = bool(unit) and bool(re.match(r"\s*(?:\\%|%|percent)", unit))
        out.append(Claim(" ".join(text.split()), mant * scale, 0.5 * 10.0 ** -dec * scale, pct))
    return out


# ---------------- result side ----------------

_RES_NUM = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
_METRIC_WORDS = frozenset("acc accuracy loss f1 auc rmse mae mse score error precision recall".split())
_COUNTER_WORDS = frozenset("epoch epochs step steps iter iters iteration iterations batch batches seed seeds line "
                           "lines pid port".split())
_NAME_VALUE = re.compile(r"(?<![\w.])([A-Za-z][\w.\-/]*)\s*[:=]\s*(" + _RES_NUM + r")(?![\w.:])")


def _tokens(name: str) -> set[str]:
    return set(re.split(r"[_\-./\s]+", name.lower())) - {""}


def _text_values(text: str) -> list[float]:
    """Free text (logs, JSON strings): only `metric: value` / `metric = value`, the name holding a metric word."""
    return [abs(float(v)) for name, v in _NAME_VALUE.findall(text) if _tokens(name) & _METRIC_WORDS]


def _json_values(obj, key: str = "") -> list[float]:
    if _tokens(key) & _COUNTER_WORDS:
        return []  # epoch, global_step, seed, ...: counters, not results
    if isinstance(obj, bool) or obj is None:
        return []
    if isinstance(obj, (int, float)):
        return [abs(float(obj))]
    if isinstance(obj, str):
        return _text_values(obj)
    if isinstance(obj, dict):
        return [v for k, x in obj.items() for v in _json_values(x, str(k))]
    return [v for x in obj for v in _json_values(x, key)] if isinstance(obj, list) else []


def _csv_values(text: str) -> list[float]:
    rows = list(csv.reader(io.StringIO(text)))
    if not rows:
        return []
    skip = {i for i, h in enumerate(rows[0]) if _tokens(h) & _COUNTER_WORDS}
    out = []
    for row in rows[1:]:
        for i, cell in enumerate(row):
            if i not in skip and re.fullmatch(_RES_NUM, cell.strip()):
                out.append(abs(float(cell)))
    return out


def result_values(files: list[Path]) -> list[float]:
    """Sorted absolute values of the result numbers: JSON numbers (not under a counter key such as epoch, step or
    seed), CSV cells (not in a counter column), and in free text (.log, .txt, JSON strings) only metric-name/value
    pairs. Timestamps, counters and other integers in log lines are therefore never results."""
    vals: list[float] = []
    for f in files:
        text, suffix = Path(f).read_text(errors="replace"), Path(f).suffix.lower()
        if suffix == ".json":
            try:
                vals += _json_values(json.loads(text))
                continue
            except ValueError:
                pass  # not valid JSON: read it as text
        vals += _csv_values(text) if suffix == ".csv" else _text_values(text)
    return sorted(v for v in vals if v == v and v != float("inf"))


def _hit(vals: list[float], lo: float, hi: float) -> float | None:
    i = bisect.bisect_left(vals, lo)
    return vals[i] if i < len(vals) and vals[i] <= hi else None


def _matches(c: Claim, vals: list[float]) -> bool:
    """round(r, d) == claim at the claim's printed precision; a percent claim also matches 100 r for r in [0, 1]."""
    tol, v = c.tol * (1 + 1e-9) + 1e-15, abs(c.value)
    if _hit(vals, v - tol, v + tol) is not None:
        return True
    return c.pct and _hit(vals, (v - tol) / 100, min((v + tol) / 100, 1.0)) is not None


def unsupported_numbers(paper_tex: Path, result_files: list[Path]) -> NumberCheck:
    """Claims not matched by any result-file number, as printed, and the number of claims examined."""
    if in_agent():
        raise ForbiddenInAgent("unsupported_numbers is scoring-side and must never run inside the agent process")
    claims = numeric_claims(Path(paper_tex).read_text())
    vals = result_values(result_files)
    return NumberCheck([c.text for c in claims if not _matches(c, vals)], len(claims))
