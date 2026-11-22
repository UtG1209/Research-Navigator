from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from navigator.config.loader import load_config

BASE = Path(__file__).parent.parent / "navigator" / "config" / "base.yaml"


def _cfg(tmp_path, **over):
    d = yaml.safe_load(BASE.read_text())
    for k, v in over.items():
        if isinstance(v, dict):
            d[k].update(v)
        else:
            d[k] = v
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(d))
    return p


def test_base_loads():
    c = load_config(BASE)
    assert c.agent.model == "openai/gpt-oss-120b" and c.seeds == 3


def test_rejects_same_provider(tmp_path):
    with pytest.raises(ValidationError, match="different providers"):
        load_config(_cfg(tmp_path, judge={"provider": "groq"}))


def test_rejects_cutoff_within_3_months_of_T(tmp_path):
    with pytest.raises(ValidationError, match="3 months"):
        load_config(_cfg(tmp_path, agent={"training_cutoff": "2025-05-15"}))


def test_accepts_cutoff_exactly_3_months_before_T(tmp_path):
    load_config(_cfg(tmp_path, agent={"training_cutoff": "2025-05-01"}))


def test_rejects_scoring_date_under_12_months_after_T(tmp_path):
    with pytest.raises(ValidationError, match="12 months"):
        load_config(_cfg(tmp_path, scoring_date="2026-07-31"))


def test_config_rejects_per_run_above_per_round(tmp_path):
    with pytest.raises(ValidationError, match="per_run"):
        load_config(_cfg(tmp_path, budgets={"per_run_usd": 50.0, "per_round_usd": 30.0}))
