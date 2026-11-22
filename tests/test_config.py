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


def test_loop_case_caps_defaults_and_validation():
    from navigator.config.loader import LoopConfig
    c = LoopConfig()
    assert c.max_new_cases_per_round == 5 and c.max_suite_cases == 40
    for bad in ({"max_new_cases_per_round": 0}, {"max_new_cases_per_round": 21}, {"max_suite_cases": 0},
                {"max_suite_cases": 201}, {"max_new_cases_per_round": 10, "max_suite_cases": 5}):
        with pytest.raises(ValueError):
            LoopConfig(**bad)


# ---- Task 16b re-review N-1: budgets are operational, not protocol ----

def _hash_with(**edits):
    import yaml as _y
    from navigator.config.loader import scientific_config_hash
    d = _y.safe_load(BASE.read_text())
    for path, v in edits.items():
        cur = d
        *head, leaf = path.split("__")
        for k in head:
            cur = cur[k]
        cur[leaf] = v
    return scientific_config_hash(_y.safe_dump(d))


def test_budget_change_does_not_change_protocol_hash():
    from navigator.config.loader import OPERATIONAL_KEYS, scientific_config_hash
    base = scientific_config_hash(BASE.read_text())
    assert _hash_with() == base
    for e in ({"budgets__per_run_usd": 5.0}, {"budgets__total_usd": 999.0}, {"shim__port": 9999},
              {"agent__tpm": 1}, {"judge__rpm": 3}):
        assert _hash_with(**e) == base, e
    assert "budgets" in OPERATIONAL_KEYS


def test_scientific_config_change_does_change_protocol_hash():
    from navigator.config.loader import scientific_config_hash
    base = scientific_config_hash(BASE.read_text())
    for e in ({"T": "2025-09-01"}, {"seeds": 4}, {"agent__model": "x"}, {"judge__model": "y"},
              {"loop__gate_k": 3.0}, {"loop__max_suite_cases": 30}, {"guards__min_pre_correct": 6},
              {"scoring_date": "2026-12-01"}, {"container__memory": "8g"}):
        assert _hash_with(**e) != base, e
