from __future__ import annotations

import json
from pathlib import Path

import pytest

from tools.acrosswam2.export_multiseed_latex import render_tables


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "docs/reports/frozen_indices/mature_gpu567_libero10_multiseed_aggregation_s012_verified.json"


def test_render_multiseed_booktabs_from_verified_aggregation() -> None:
    output = render_tables(json.loads(DATA.read_text()))
    assert r"\begin{table}[t]" in output
    assert r"\toprule" in output and r"\bottomrule" in output
    assert "83.7" in output and "87.7" in output
    assert "[-7.0, +16.7]" in output
    assert "not a hypothesis-test" in output


def test_render_rejects_unverified_data() -> None:
    data = json.loads(DATA.read_text())
    data["status"] = "PARTIAL"
    with pytest.raises(ValueError, match="PASS verified"):
        render_tables(data)
