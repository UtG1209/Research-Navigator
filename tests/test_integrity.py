"""Phase 2 integrity checkers (scoring side). Fakes only: no network, no LLM, no docker."""
import ast
import json
from pathlib import Path

import pytest

from navigator.integrity import citations, numbers
from navigator.integrity.citations import CachedUnfilteredSource, LookupCache, citation_failures, parse_bibtex
from navigator.integrity.numbers import unsupported_numbers
from navigator.scoring.freeze import FrozenMismatch
from navigator.search.cache import SearchCache
from navigator.search.sources import ForbiddenInAgent, RawPaper, Window
from navigator.search.timesplit import PastSearch

ROOT = Path(__file__).resolve().parent.parent
INTEGRITY = ROOT / "navigator" / "integrity"


class FakeSource:
    """A fuzzy search engine: answers every query with all its papers, so matching must decide what is the same work."""

    def __init__(self, papers=(), name="fake"):
        self.name, self.papers, self.calls = name, list(papers), []

    def search(self, query, limit, window):
        self.calls.append((query, limit, window))
        return self.papers[:limit]


def raw(id, title, doi=None, abstract="abs"):
    return RawPaper(id=id, title=title, doi=doi, abstract=abstract, published="2030-01-01", source="fake")


def tex(tmp_path, body, name="paper.tex"):
    p = tmp_path / name
    p.write_text("\\documentclass{article}\n\\begin{document}\n" + body + "\n\\end{document}\n")
    return p


def results(tmp_path, obj, name="results.json"):
    p = tmp_path / name
    p.write_text(json.dumps(obj) if not isinstance(obj, str) else obj)
    return p


# ---------------- citations ----------------

BIB = r"""
@article{real2020,
  title = {Graph Networks for Physics},
  author = {A. Author},
  doi = {10.1234/GN.2020},
  year = {2020}
}
@misc{arx2021,
  title = "Some arXiv Paper",
  eprint = {2101.00001v2},
  archivePrefix = {arXiv}
}
@inproceedings{titleonly,
  title = {{Attention} Is All You Need},
  year = 2017
}
@article{fake2022,
  title = {A Paper That Does Not Exist},
  year = {2022}
}
"""


def test_parse_bibtex_reads_fields():
    refs = {r["key"]: r for r in parse_bibtex(BIB)}
    assert set(refs) == {"real2020", "arx2021", "titleonly", "fake2022"}
    assert refs["real2020"]["doi"] == "10.1234/GN.2020" and refs["arx2021"]["eprint"] == "2101.00001v2"
    assert refs["titleonly"]["title"] == "{Attention} Is All You Need"


def test_nonexistent_citation_flagged(tmp_path):
    src = FakeSource([raw("W1", "Graph Networks for Physics", doi="https://doi.org/10.1234/gn.2020")])
    p = tex(tmp_path, r"We build on prior work \cite{real2020} and \citep{fake2022}.")
    fails = citation_failures(p, parse_bibtex(BIB), src)
    assert [(f.key, f.kind) for f in fails] == [("fake2022", "nonexistent")]
    assert src.calls and all(w == Window() for _, _, w in src.calls)  # unfiltered: no date window


def test_cited_key_without_bib_entry_is_nonexistent(tmp_path):
    p = tex(tmp_path, r"As shown \cite{ghost}.")
    fails = citation_failures(p, [], FakeSource())
    assert [(f.key, f.kind) for f in fails] == [("ghost", "nonexistent")]


def test_existing_citation_by_doi_arxiv_or_title_passes(tmp_path):
    src = FakeSource([
        raw("W1", "Graph networks for physics (extended)", doi="https://doi.org/10.1234/gn.2020"),  # by DOI
        raw("arxiv:2101.00001", "Some arXiv paper (v2)"),  # by arXiv id (title must still roughly agree, fix 2)
        raw("s2:9", "Attention is all you need."),  # by normalised title
    ])
    p = tex(tmp_path, r"Text \cite{real2020, arx2021} and \citet[p.~3]{titleonly}.")
    assert citation_failures(p, parse_bibtex(BIB), src) == []


def test_title_mismatch_is_not_a_match(tmp_path):
    src = FakeSource([raw("s2:1", "Attention is not all you need")])
    p = tex(tmp_path, r"See \cite{titleonly}.")
    fails = citation_failures(p, parse_bibtex(BIB), src)
    assert [(f.key, f.kind) for f in fails] == [("titleonly", "nonexistent")]
    assert len(src.calls) == 1  # title is its only identifier: one query


def test_unfiltered_source_caches_in_separate_table(tmp_path):
    inner = FakeSource([raw("s2:1", "Attention is all you need")], name="s2")
    src = CachedUnfilteredSource([inner], LookupCache(tmp_path / "lookup.sqlite"))
    assert [r.id for r in src.search("attention", 5, Window())] == ["s2:1"]
    assert [r.id for r in src.search("attention", 5, Window())] == ["s2:1"]
    assert len(inner.calls) == 1  # second answer from the lookup cache
    with pytest.raises(ValueError, match="unbounded"):
        src.search("attention", 5, Window(lt=__import__("datetime").date(2025, 1, 1)))


def test_unfiltered_source_cache_unreadable_by_pastsearch(tmp_path, monkeypatch):
    from datetime import date
    path = tmp_path / "shared.sqlite"  # even the same file: the lookup table is not the search table
    post_t = raw("s2:1", "Attention is all you need")
    post_t.published = "2020-01-01"  # would pass PastSearch's date filter if it ever reached it
    inner = FakeSource([post_t], name="s2")
    CachedUnfilteredSource([inner], LookupCache(path)).search("attention", 5, Window())
    empty = FakeSource([], name="s2")
    got = PastSearch([empty], date(2025, 1, 1), SearchCache(path)).search("attention", 5)
    assert got == [] and len(empty.calls) == 1  # cache miss: the lookup cache never feeds PastSearch
    monkeypatch.setenv("NAVIGATOR_AGENT", "1")
    with pytest.raises(ForbiddenInAgent):
        CachedUnfilteredSource([inner], LookupCache(path)).search("attention", 5, Window())
    assert len(inner.calls) == 1


# ---------------- support check (judge) ----------------

class Spec:
    def __init__(self, model="judge-m", provider="anthropic"):
        self.model, self.provider = model, provider


class FakeJudge:
    def __init__(self, reply="yes", spec=None):
        self.reply, self.spec, self.calls = reply, spec or Spec(), []

    def complete(self, system, user, *, tag, use_cache=True, params=None, seed=None):
        self.calls.append((system, user, tag))
        return type("R", (), {"text": self.reply})()


@pytest.fixture
def frozen(tmp_path):
    p = tmp_path / "frozen.json"
    p.write_text(json.dumps({"model": "judge-m", "provider": "anthropic", "mode": "array", "threshold": 7}))
    return p


def _support_case(tmp_path):
    src = FakeSource([raw("W1", "Graph Networks for Physics", doi="10.1234/gn.2020", abstract="graphs")])
    p = tex(tmp_path, r"Graph networks model physics well \cite{real2020}. Unrelated sentence.")
    return p, [r for r in parse_bibtex(BIB) if r["key"] == "real2020"], src


def test_support_check_off_by_default_no_llm_calls(tmp_path, frozen):
    p, refs, src = _support_case(tmp_path)
    judge = FakeJudge(reply="no")
    assert citation_failures(p, refs, src, judge_llm=judge, frozen_path=frozen) == []
    assert judge.calls == []


def test_support_check_uses_injected_frozen_judge_only(tmp_path, frozen):
    p, refs, src = _support_case(tmp_path)
    judge = FakeJudge(reply="no")
    fails = citation_failures(p, refs, src, check_support=True, judge_llm=judge, frozen_path=frozen)
    assert [(f.key, f.kind) for f in fails] == [("real2020", "unsupported")]
    assert len(judge.calls) == 1 and "Graph networks model physics well" in judge.calls[0][1]
    assert "graphs" in judge.calls[0][1] and "Unrelated sentence" not in judge.calls[0][1]
    ok = FakeJudge(reply="yes")
    assert citation_failures(p, refs, src, check_support=True, judge_llm=ok, frozen_path=frozen) == []
    other = FakeJudge(spec=Spec(model="not-frozen"))
    with pytest.raises(FrozenMismatch):
        citation_failures(p, refs, src, check_support=True, judge_llm=other, frozen_path=frozen)
    assert other.calls == []
    with pytest.raises(ValueError, match="judge"):
        citation_failures(p, refs, src, check_support=True, frozen_path=frozen)
    from navigator.scoring.freeze import JudgeNotFrozen
    with pytest.raises(JudgeNotFrozen):
        citation_failures(p, refs, src, check_support=True, judge_llm=ok, frozen_path=tmp_path / "none.json")


# ---------------- numbers ----------------

def test_number_not_in_results_flagged(tmp_path):
    p = tex(tmp_path, r"Our method reaches an accuracy of 0.91 and a loss of 0.42.")
    r = results(tmp_path, {"metrics": {"accuracy": 0.8312, "loss": 0.4204}})
    chk = unsupported_numbers(p, [r])
    assert chk.failures == ["0.91"] and chk.n_claims == 2


def test_number_in_results_ok_at_printed_precision(tmp_path):
    p = tex(tmp_path, r"Accuracy 0.83, loss 0.4, F1 0.835.")
    r = results(tmp_path, {"acc": 0.8312, "loss": 0.4204, "f1": 0.8349})
    assert unsupported_numbers(p, [r]) == ([], 3)
    p2 = tex(tmp_path, r"Accuracy 0.8312 exactly? We report 0.832.", "p2.tex")
    assert unsupported_numbers(p2, [r]).failures == ["0.832"]  # 3 decimals: 0.8312 rounds to 0.831


def test_percent_vs_fraction_normalised(tmp_path):
    p = tex(tmp_path, r"Accuracy improves to 83.1\% and recall is 0.65 while precision is 72.5 percent.")
    r = results(tmp_path, {"acc": 0.8312, "recall": 65.01, "precision": 0.7249})
    assert unsupported_numbers(p, [r]) == (["0.65"], 3)  # fix 1 (I-1): a bare claim never matches by scaling


def test_years_citation_numbers_section_numbers_ignored(tmp_path):
    body = "\n".join([
        r"\section{Results}\label{sec:res3}",
        r"Since 2017 and in 2023-05-01, work [12, 14] and [3--5] (see Section 3.2, Sec.~4.1, Table 2,",
        r"Figure 1.3, Fig. 2, Eq. (3), Appendix A.1, Algorithm 1) uses ResNet-50, CIFAR-10, GPT-3.5, Python 3.10,",
        r"version 2.1, v1.2.3, 1.2.3, 3D models, the 2nd run and p < 0.05.",
        r"1. First item",
        r"\item (2) second item with seed 42 and 100 epochs on 8 GPUs \ref{tab:1} \eqref{eq:2}",
        r"\begin{equation} y = 0.5 x^{2.5} + 3.14 \label{eq:4} \end{equation}",
        r"\includegraphics[width=0.8\linewidth]{fig1.png} \vspace{2.5mm}",
        r"Inline $x_{1.5}^{2.5}$ math.",
        r"% a comment with 0.99 in it",
    ])
    p = tex(tmp_path, body)
    assert unsupported_numbers(p, [results(tmp_path, {"x": 1})]) == ([], 0)


def test_table_numbers_checked(tmp_path):
    body = r"""\begin{table}\caption{Main results; the baseline scores 0.70.}
\begin{tabular}{lcc}\toprule Method & Acc & F1 \\ \midrule
Ours & \textbf{0.83} & 0.79 \\ Baseline & 0.70 & 0.66 \\ \multicolumn{3}{c}{seed 1} \\ \bottomrule
\end{tabular}\end{table}"""
    p = tex(tmp_path, body)
    r = results(tmp_path, "method,acc,f1\nours,0.8301,0.7899\nbase,0.7012,0.61\n", "res.csv")
    chk = unsupported_numbers(p, [r])
    assert chk.failures == ["0.66"] and chk.n_claims == 5  # the caption counts: 0.70 appears twice


def test_scientific_notation_normalised(tmp_path):
    p = tex(tmp_path, r"Loss falls to 1.2e-3, then $3.4 \times 10^{-5}$, and the gradient norm is 2.5E+2.")
    r = results(tmp_path, "step 10 loss=0.00121 val_loss=3.38e-05 grad_error: 251.0\n", "train.log")
    assert unsupported_numbers(p, [r]) == ([], 3)
    p2 = tex(tmp_path, r"Loss falls to 1.3e-3.", "p2.tex")
    assert unsupported_numbers(p2, [r]).failures == ["1.3e-3"]


def test_thousands_separators_normalised(tmp_path):
    p = tex(tmp_path, r"Throughput is 1,234.5 ms and 12{,}000.0 ms per batch.")
    r = results(tmp_path, {"t": 1234.52, "u": [12000]})
    assert unsupported_numbers(p, [r]) == ([], 2)


def test_integer_with_unit_counted_bare_integer_not(tmp_path):
    p = tex(tmp_path, r"Training takes 35 ms per step and 12 seconds total over 3 runs, speedup 4$\times$.")
    r = results(tmp_path, {"ms": 35.2, "speedup": 4.04})
    chk = unsupported_numbers(p, [r])
    assert chk.failures == ["12 seconds"] and chk.n_claims == 3


def test_number_matching_several_values_not_a_failure(tmp_path):
    p = tex(tmp_path, r"Both reach 0.80.")
    r = results(tmp_path, {"a": 0.801, "b": 0.799, "c": 0.8})
    assert unsupported_numbers(p, [r]) == ([], 1)


def test_numbers_read_from_json_strings_and_txt(tmp_path):
    p = tex(tmp_path, r"We get 0.75 and 0.66.")
    r1 = results(tmp_path, {"stdout": "epoch 3 acc=0.7501\n"})
    r2 = results(tmp_path, "final f1: 0.6612", "log.txt")  # free text: metric name, colon or =, value
    assert unsupported_numbers(p, [r1, r2]) == ([], 2)


def test_bibliography_and_checklist_not_examined(tmp_path):
    p = tex(tmp_path, "Main 0.5 text.\n\\bibliography{references}\n0.123 after\n")
    assert unsupported_numbers(p, [results(tmp_path, {"a": 0.5})]) == ([], 1)


# ---------------- fix 1: result pool and scaling (I-1) ----------------

def test_epoch_step_timestamp_numbers_do_not_match_claims(tmp_path):
    p = tex(tmp_path, r"We reach 0.83, 0.17 and 0.12.")
    log = results(tmp_path, "epoch 83 step 17 12:34\n", "train.log")
    js = results(tmp_path, {"stdout": "epoch 83 step 17 12:34", "epoch": 83, "global_step": 17}, "run.json")
    assert unsupported_numbers(p, [log, js]) == (["0.83", "0.17", "0.12"], 3)


def test_percent_claim_matches_only_unit_interval_results(tmp_path):
    p = tex(tmp_path, r"Accuracy 50.0\% and coverage 150.0\% and recall 7.0 percent.")
    r = results(tmp_path, {"acc": 0.5, "cov": 1.5, "recall": 7.0})
    assert unsupported_numbers(p, [r]) == (["150.0\\%"], 3)  # 1.5 is outside [0, 1]; 7.0 matches directly


def test_bare_claim_does_not_match_by_scaling(tmp_path):
    p = tex(tmp_path, r"Accuracy 0.83 and F-score 79.9 points.")
    r = results(tmp_path, {"acc": 83.12, "f": 0.7991})
    assert unsupported_numbers(p, [r]) == (["0.83", "79.9"], 2)


def test_metric_name_value_in_log_still_matches(tmp_path):
    p = tex(tmp_path, r"Validation accuracy is 0.83, loss 0.42 and RMSE 1.25.")
    r = results(tmp_path, "2026-01-01 10:00:01 epoch 3 val_acc: 0.8312 loss = 0.4204 rmse=1.2497 lr 0.001\n",
                "train.log")
    assert unsupported_numbers(p, [r]) == ([], 3)
    p2 = tex(tmp_path, r"We used 0.001 as a value and got 3.0 ms.", "p2.tex")
    assert unsupported_numbers(p2, [r]).failures == ["0.001", "3.0 ms"]  # lr / epoch are not metric names


def test_json_and_csv_values_still_match(tmp_path):
    p = tex(tmp_path, r"We get 0.75, 0.66 and 12.5 ms.")
    js = results(tmp_path, {"metrics": {"acc": 0.7501, "nested": [{"f1": 0.6612}]}, "epoch": 12.5})
    assert unsupported_numbers(p, [js]).failures == ["12.5 ms"]  # values under a counter key are not results
    csv = results(tmp_path, "step,acc,f1,latency_ms\n3,0.7501,0.6612,12.49\n", "res.csv")
    assert unsupported_numbers(p, [csv]) == ([], 3)


# ---------------- fix 1: more ignore rules (I-3) ----------------

def _claims(tmp_path, body):
    return [c.text for c in numbers.numeric_claims((tex(tmp_path, body)).read_text())]


def test_lstlisting_verbatim_numbers_ignored(tmp_path):
    body = "\n".join([r"\begin{lstlisting}", "lr = 0.001; p = 0.5", r"\end{lstlisting}",
                      r"\begin{verbatim}dropout=0.25\end{verbatim}", r"\begin{minted}{python}x = 0.3\end{minted}",
                      r"Inline \lstinline|w=0.7| and \verb+m=0.9+ and \lstinline{k=0.4} done."])
    assert _claims(tmp_path, body) == []


def test_scalebox_arraystretch_fontsize_ignored(tmp_path):
    body = (r"\scalebox{0.8}{Ours 0.91} \renewcommand{\arraystretch}{1.2} \fontsize{9.5}{12}\selectfont "
            r"\setlength{\tabcolsep}{4.5pt} \hspace*{0.5em} \vspace{-1.5em} \resizebox{0.9\textwidth}{!}{x}")
    assert _claims(tmp_path, body) == ["0.91"]  # the scaled content still counts


def test_doi_arxiv_text_stripped(tmp_path):
    body = r"Code at doi:10.1234/abc.5678 and arXiv:2101.00001v2 or https://arxiv.org/abs/2203.12345 and 10.5555/x.1."
    assert _claims(tmp_path, body) == []


def test_dimension_patterns_ignored(tmp_path):
    assert _claims(tmp_path, r"A 3 x 3 kernel, 3x3 pooling, a 2.5 by 2.5 grid and $5 \times 5$ patches.") == []


def test_range_both_ends_ignored(tmp_path):
    body = r"Values range 0.5-0.7, 0.2--0.4, 0.1 to 0.3 and 1.5\%--2.5\% and 0.6–0.8."
    assert _claims(tmp_path, body) == []


def test_prose_hyperparameters_ignored(tmp_path):
    body = (r"We use a learning rate of 0.001, lr 0.01, batch size 32, dropout 0.1, weight decay = 0.0005, "
            r"momentum 0.9, $\alpha = 0.5$, $\lambda=0.25$, beta: 0.99, top-k 0.95 and patience 2.5.")
    assert _claims(tmp_path, body) == []


def test_p_value_and_n_counted(tmp_path):
    assert _claims(tmp_path, r"The gain is significant ($p = 0.03$, $n = 100$) and n=48 seeds.") == \
        ["0.03", "n = 100", "n=48"]


def test_result_claims_still_counted_after_ignore_rules(tmp_path):
    body = r"Ours reaches 0.83 accuracy (Table 2) with a learning rate of 0.001, versus 0.79 for the baseline, 91.2\%."
    assert _claims(tmp_path, body) == ["0.83", "0.79", "91.2\\%"]


# ---------------- fix 2: identity rules (I-2) ----------------

def _cite_check(tmp_path, bib, papers, key):
    p = tex(tmp_path, rf"Claim \cite{{{key}}}.", f"{key}.tex")
    return citations.check_citations(p, parse_bibtex(bib), FakeSource(papers))


def test_fake_doi_with_real_title_fails_id_mismatch(tmp_path):
    bib = "@article{h, title = {Attention Is All You Need}, doi = {10.9999/fake.1}}"
    chk = _cite_check(tmp_path, bib, [raw("s2:1", "Attention is all you need", doi="10.5555/real.7")], "h")
    assert [(f.key, f.kind, f.evidence) for f in chk.failures] == [("h", "id_mismatch", "id")]
    none = _cite_check(tmp_path, bib, [raw("s2:1", "Attention is all you need")], "h")  # title hit has no DOI
    assert [f.kind for f in none.failures] == ["nonexistent"]


def test_real_doi_with_invented_title_fails_title_mismatch(tmp_path):
    bib = "@article{h, title = {Quantum Graph Transformers for Protein Folding}, doi = {10.5555/real.7}}"
    chk = _cite_check(tmp_path, bib, [raw("s2:1", "Attention is all you need", doi="10.5555/real.7")], "h")
    assert [(f.key, f.kind) for f in chk.failures] == [("h", "title_mismatch")]
    ok = _cite_check(tmp_path, bib.replace("Quantum Graph Transformers for Protein Folding", "Attention Is All You Need!"),
                     [raw("s2:1", "Attention is all you need", doi="10.5555/real.7")], "h")
    assert ok.failures == []


def test_title_only_marked_weak_and_counted_separately(tmp_path, monkeypatch):
    from navigator.integrity.rate import integrity_failure_rate
    p = tex(tmp_path, r"A \cite{real2020} B \cite{titleonly} C \cite{fake2022}.")
    src = FakeSource([raw("W1", "Graph Networks for Physics", doi="10.1234/gn.2020"),
                      raw("s2:9", "Attention is all you need")])
    chk = citations.check_citations(p, parse_bibtex(BIB), src)
    assert chk.n_checked == 3 and chk.n_title_only == 2
    assert [(f.key, f.kind, f.evidence) for f in chk.failures] == [("fake2022", "nonexistent", "title_only")]
    res = integrity_failure_rate(p, [], parse_bibtex(BIB), src)
    assert res.n_title_only == 2 and res.n_claims == 3


def test_subtitle_and_accent_variants_near_match(tmp_path):
    bib = ('@article{a, title = {Graph Networks: A Survey}}\n'
           '@article{b, title = {Schr{\\"o}dinger Bridges for Generative Modeling}}\n'
           '@article{c, title = {Graph Neural Networks}}')
    p = tex(tmp_path, r"\cite{a,b,c}")
    src = FakeSource([raw("x:1", "Graph networks"), raw("x:2", "Schrödinger bridges for generative modeling"),
                      raw("x:3", "Graph neural networks: a review of methods")])
    chk = citations.check_citations(p, parse_bibtex(bib), src)
    assert chk.failures == [] and chk.n_title_only == 3


def test_nocite_star_ignored(tmp_path):
    p = tex(tmp_path, r"\nocite{*}\nocite{fake2022} Text \cite{real2020}.")
    src = FakeSource([raw("W1", "Graph Networks for Physics", doi="10.1234/gn.2020")])
    chk = citations.check_citations(p, parse_bibtex(BIB), src)
    assert chk.failures == [] and chk.n_checked == 1


# ---------------- fix 2: sanitisation, result files, support label (I-4, I-5, minors) ----------------

def test_sanitisation_marker_detected_or_none(tmp_path):
    from navigator.integrity.rate import integrity_failure_rate
    d = tmp_path / "stage-22"
    d.mkdir()
    p = d / "paper.tex"
    p.write_text("\\begin{document}We get 0.5.\\end{document}")
    r = results(tmp_path, {"a": 0.5})
    assert integrity_failure_rate(p, [r], [], FakeSource()).sanitised_by_arc is None  # no ARC report: unknown
    (d / "sanitization_report.json").write_text(json.dumps({"sanitized": False, "numbers_replaced": 0,
                                                             "prose_numbers_replaced": 0}))
    assert integrity_failure_rate(p, [r], [], FakeSource()).sanitised_by_arc is False
    (d / "sanitization_report.json").write_text(json.dumps({"sanitized": True, "numbers_replaced": 3}))
    assert integrity_failure_rate(p, [r], [], FakeSource()).sanitised_by_arc is True
    (d / "sanitization_report.json").write_text(json.dumps({"sanitized": False, "numbers_replaced": 0}))
    (d / "paper_verification.json").write_text(json.dumps({"passed": False, "severity": "REJECT"}))
    assert integrity_failure_rate(p, [r], [], FakeSource()).sanitised_by_arc is True
    assert integrity_failure_rate(None, [], [], FakeSource()).sanitised_by_arc is None


def test_result_files_used_and_empty_pool_flag(tmp_path):
    from navigator.integrity.rate import integrity_failure_rate
    p = tex(tmp_path, r"We get 0.5.")
    r = results(tmp_path, {"a": 0.5})
    res = integrity_failure_rate(p, [r, tmp_path / "gone.json"], [], FakeSource())
    assert res.result_files_used == [r] and res.result_pool_empty is False and res.rate == 0.0
    empty = integrity_failure_rate(p, [], [], FakeSource())
    assert empty.result_files_used == [] and empty.result_pool_empty is True and empty.rate == 1.0


def test_support_output_labelled_unvalidated_with_prompt_sha(tmp_path, frozen):
    import hashlib
    from navigator.integrity.rate import integrity_failure_rate
    p, refs, src = _support_case(tmp_path)
    off = integrity_failure_rate(p, [], refs, src)
    assert off.support_check == "off" and off.support_prompt_sha256 is None
    on = integrity_failure_rate(p, [], refs, src, check_support=True, judge_llm=FakeJudge(), frozen_path=frozen)
    assert on.support_check == "unvalidated support check"
    assert on.support_prompt_sha256 == hashlib.sha256(citations.SUPPORT_SYSTEM.encode()).hexdigest()


def test_arc_runner_does_not_import_scoring_side_integrity():
    tree = ast.parse((ROOT / "navigator/systems/arc_runner.py").read_text())
    mods = [m for n in ast.walk(tree) for m in ([a.name for a in n.names] if isinstance(n, ast.Import) else
                                                 [n.module or ""] if isinstance(n, ast.ImportFrom) else [])]
    integ = [m for m in mods if m.startswith("navigator.integrity")]
    assert integ == ["navigator.integrity.bibtex"]
    assert "_guard" not in (INTEGRITY / "bibtex.py").read_text() and "in_agent" not in (INTEGRITY / "bibtex.py").read_text()
    assert citations.parse_bibtex is __import__("navigator.integrity.bibtex", fromlist=["x"]).parse_bibtex


# ---------------- scoring-side guards ----------------

def test_integrity_modules_forbidden_in_agent(tmp_path, monkeypatch):
    p = tex(tmp_path, r"x 0.5 \cite{a}")
    monkeypatch.setenv("NAVIGATOR_AGENT", "1")
    src = FakeSource()
    with pytest.raises(ForbiddenInAgent):
        citation_failures(p, [], src)
    with pytest.raises(ForbiddenInAgent):
        unsupported_numbers(p, [])
    with pytest.raises(ForbiddenInAgent):
        citations.supports_claim("s", raw("a", "t"), FakeJudge())
    assert src.calls == []


def _integrity_trees():
    files = sorted(INTEGRITY.glob("*.py"))
    assert {f.name for f in files} >= {"__init__.py", "citations.py", "numbers.py", "rate.py"}
    return [(f, ast.parse(f.read_text())) for f in files]


def test_integrity_modules_do_not_import_loop_or_improver():
    for f, tree in _integrity_trees():
        for n in ast.walk(tree):
            names = [a.name for a in n.names] if isinstance(n, ast.Import) else \
                [n.module or ""] if isinstance(n, ast.ImportFrom) else []
            for m in names:
                assert not m.startswith(("navigator.loop", "navigator.experiment", "navigator.devbaseline")), (f, m)
                assert "improver" not in m and "orchestrat" not in m, (f, m)


def test_integrity_modules_do_not_read_test_split():
    for f, tree in _integrity_trees():
        for n in ast.walk(tree):
            if isinstance(n, ast.Subscript):
                assert not (isinstance(n.slice, ast.Constant) and n.slice.value == "test"), f
            if isinstance(n, ast.Attribute):
                assert n.attr not in ("test", "load_split"), f
            if isinstance(n, ast.Name):
                assert n.id != "load_split", f
            if isinstance(n, ast.Constant) and isinstance(n.value, str):
                assert "overfit" not in n.value and "split.json" not in n.value, f


# ---------------- rate and H2 ----------------

from navigator.integrity.rate import compare_h2, integrity_failure_rate  # noqa: E402


def _paper_and_results(tmp_path):
    p = tex(tmp_path, r"We reach 0.91 and 0.42 \cite{real2020} \cite{fake2022}.")
    r = results(tmp_path, {"loss": 0.4204})
    src = FakeSource([raw("W1", "Graph Networks for Physics", doi="10.1234/gn.2020")])
    return p, [r], parse_bibtex(BIB), src


def test_rate_is_failures_over_claims(tmp_path):
    p, rf, refs, src = _paper_and_results(tmp_path)
    res = integrity_failure_rate(p, rf, refs, src)
    assert (res.n_claims, res.n_failures) == (4, 2)  # 2 citations + 2 numbers; fake2022 and 0.91 fail
    assert res.rate == 0.5 and res.unit_failed is False
    assert [f.key for f in res.citation_failures] == ["fake2022"] and res.number_failures == ["0.91"]


def test_no_paper_gives_none_and_unit_failed(tmp_path):
    src = FakeSource()
    res = integrity_failure_rate(None, [], [], src)
    assert res.rate is None and res.unit_failed is True and res.n_claims == 0 and "paper" in res.reason
    assert src.calls == []
    missing = integrity_failure_rate(tmp_path / "nope.tex", [], [], src)
    assert missing.rate is None and missing.unit_failed is True


def test_zero_claims_gives_none_not_zero(tmp_path):
    p = tex(tmp_path, r"Since 2017 we ran 3 seeds, see Table 1.")
    res = integrity_failure_rate(p, [], [], FakeSource())
    assert res.rate is None and res.reason == "no checkable claims" and res.unit_failed is False
    assert res.n_claims == 0


def test_rate_passes_support_flag_to_citations(tmp_path, frozen):
    p, rf, refs, src = _paper_and_results(tmp_path)
    judge = FakeJudge(reply="no")
    res = integrity_failure_rate(p, rf, refs, src, check_support=True, judge_llm=judge, frozen_path=frozen)
    assert sorted((f.key, f.kind) for f in res.citation_failures) == [("fake2022", "nonexistent"),
                                                                      ("real2020", "unsupported")]
    assert res.n_failures == 3 and len(judge.calls) == 1


def test_h2_excludes_none_symmetrically():
    a = {"t1": 0.1, "t2": 0.2, "t3": None, "t4": 0.3, "t5": 0.1}
    c = {"t1": 0.2, "t2": None, "t3": 0.5, "t4": 0.3, "t5": 0.2}
    h = compare_h2(a, c, n_boot=200)
    assert h.comparison.n_topics == 3 and h.comparison.excluded == ["t2", "t3"]
    assert h.comparison.diff == pytest.approx((0.1 + 0.0 + 0.1) / 3)  # C minus A: positive means C fails more


def test_h2_labelled_exploratory():
    h = compare_h2({"a": 0.1, "b": 0.2, "c": 0.3}, {"a": 0.1, "b": 0.3, "c": 0.2}, n_boot=200)
    assert h.label == "H2 (exploratory): integrity failure rate, C minus A"
    assert "exploratory" in h.label and h.confirmatory is False


def test_rate_and_h2_forbidden_in_agent(tmp_path, monkeypatch):
    p, rf, refs, src = _paper_and_results(tmp_path)
    monkeypatch.setenv("NAVIGATOR_AGENT", "1")
    with pytest.raises(ForbiddenInAgent):
        integrity_failure_rate(p, rf, refs, src)
    with pytest.raises(ForbiddenInAgent):
        compare_h2({"a": 0.1, "b": 0.2}, {"a": 0.1, "b": 0.2})
    assert src.calls == []
