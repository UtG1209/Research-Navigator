"""Manual smoke test (not run by pytest): one tiny query per real source, prints parsed dates."""
from datetime import date

from navigator.search.sources import ArxivSource, OpenAlexSource, SemanticScholarSource, Window

w = Window(lt=date(2025, 8, 1))
for s in (ArxivSource(), OpenAlexSource(), SemanticScholarSource()):
    try:
        res = s.search("graph neural networks", 3, w)
        print(s.name, [(p.id, p.published) for p in res])
    except Exception as e:  # noqa: BLE001
        print(s.name, "FAILED", type(e).__name__, e)
