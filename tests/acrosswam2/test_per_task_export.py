import json
from pathlib import Path

import pytest

from tools.acrosswam2.export_libero10_per_task import build_per_task, render_csv, render_latex


ROOT = Path(__file__).resolve().parents[2]
AGGREGATION = ROOT / "docs/reports/frozen_indices/mature_gpu567_libero10_multiseed_aggregation_s012_verified.json"


def test_per_task_exports_preserve_all_three_seed_counts() -> None:
    source = AGGREGATION.read_bytes()
    result = build_per_task(json.loads(source), source)
    assert len(result["tasks"]) == 10
    assert result["tasks"][0]["per_arm"]["e1"]["successes_by_training_seed"] == [7, 7, 9]
    assert result["tasks"][0]["per_arm"]["e1"]["successes_total"] == 23
    assert "30 episodes per task" in render_latex(result)
    assert "E1_seed0_successes" in render_csv(result)


def test_per_task_export_rejects_inconsistent_pairing_metadata() -> None:
    data = json.loads(AGGREGATION.read_text())
    data["per_training_seed"][0]["methods"]["e2d"]["per_task"][0]["episodes"] = 9
    with pytest.raises(ValueError, match="10 episodes"):
        build_per_task(data)
