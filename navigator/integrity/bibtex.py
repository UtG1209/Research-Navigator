"""BibTeX parsing, neutral (no scoring-side guard, no lookups): the runner uses it to record a run's references and
the scoring-side citation checker uses it to read them."""
import re

_ENTRY = re.compile(r"@(\w+)\s*\{\s*([^,\s]+)\s*,(.*?)\}\s*(?=@|\Z)", re.S)  # same shape ARC's parser accepts
_FIELD = re.compile(r"(\w+)\s*=\s*(?:\{((?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*)\}|\"([^\"]*)\"|([^,{}\s][^,{}]*?))\s*(?:,|$)",
                    re.S)


def parse_bibtex(text: str) -> list[dict]:
    """BibTeX entries as dicts with `key`, `type` and lower-cased field names (values stripped, braces inside kept)."""
    out = []
    for m in _ENTRY.finditer(text):
        e = {"type": m.group(1).lower(), "key": m.group(2).strip()}
        for f in _FIELD.finditer(m.group(3)):
            e[f.group(1).lower()] = next((v for v in f.group(2, 3, 4) if v is not None), "").strip()
        out.append(e)
    return out
