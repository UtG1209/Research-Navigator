"""Pydantic output schemas (Task 22, decisions.md D87).

GapList is sent to Ollama as a JSON-schema `format` (constrained decoding) and re-checked here after the tolerant
parser in arc_runner.parse_gaps, which stays the authority for what counts as a gap. JudgeScores is for validation
only: the judge runs on Claude, which takes no schema through this code."""
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

MARKER = "[navigator-schema:gap_list]"  # a line of its own in the frozen stage-8 and S prompts; never sent on


class Gap(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    rank: int = Field(ge=1)
    text: str = Field(min_length=8, max_length=600)


class GapList(BaseModel):
    gaps: list[Gap] = Field(max_length=10)

    @field_validator("gaps")
    @classmethod
    def _unique_ranks(cls, v: list[Gap]) -> list[Gap]:
        if len({g.rank for g in v}) != len(v):
            raise ValueError("gap ranks must be unique")
        return v


class JudgeScores(BaseModel):
    scores: dict[str, Annotated[int, Field(ge=1, le=10)]]


def _inline(node, defs: dict):
    if isinstance(node, dict):
        if "$ref" in node:
            return _inline(defs[node["$ref"].rsplit("/", 1)[-1]], defs)
        return {k: _inline(v, defs) for k, v in node.items() if k != "$defs"}
    if isinstance(node, list):
        return [_inline(v, defs) for v in node]
    return node


def schema_for(model: type[BaseModel]) -> dict:
    """model_json_schema() with every $ref inlined and $defs dropped: the spike verified only a ref-free schema
    with Ollama, so refs are inlined conservatively (no recursive models here)."""
    s = model.model_json_schema()
    return _inline(s, s.get("$defs", {}))


def parse_gap_list(text: str) -> GapList:
    """The tolerant JSON extraction of parse_gaps, then pydantic. Any failure is a GapParseError, so callers fall
    into their existing retry-once path."""
    from navigator.systems.arc_runner import GapParseError, _extract_json  # lazy: arc_runner imports this module
    data = _extract_json(text)
    if isinstance(data, list):
        data = {"gaps": data}
    try:
        return GapList.model_validate(data)
    except ValidationError as e:
        raise GapParseError(f"gap list fails the schema: {e.error_count()} error(s)") from None


def strip_marker(text: str) -> tuple[str, bool]:
    """Remove lines that are exactly MARKER (surrounding whitespace ignored); report whether any was found."""
    lines = text.split("\n")
    kept = [ln for ln in lines if ln.strip() != MARKER]
    return "\n".join(kept), len(kept) != len(lines)

