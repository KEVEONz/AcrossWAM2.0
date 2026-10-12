import json
from pathlib import Path

from tools.acrosswam2.audit_paper_claims import audit_claims


ROOT = Path(__file__).resolve().parents[2]
FROZEN = ROOT / "docs/reports/frozen_indices"


def _inputs() -> tuple[dict, bytes, str, str, str, dict]:
    aggregation_path = FROZEN / "mature_gpu567_libero10_multiseed_aggregation_s012_verified.json"
    return (
        json.loads(aggregation_path.read_text(encoding="utf-8")),
        aggregation_path.read_bytes(),
        (ROOT / "iclr2027/acrosswam2_v1.tex").read_text(encoding="utf-8"),
        (ROOT / "docs/manuscripts/acrosswam2_v1_zh.md").read_text(encoding="utf-8"),
        (FROZEN / "libero10_multiseed_main_tables.tex").read_text(encoding="utf-8"),
        json.loads((FROZEN / "libero10_per_task_multiseed.json").read_text(encoding="utf-8")),
    )


def test_paper_claims_match_verified_aggregation() -> None:
    result = audit_claims(*_inputs())
    assert result["status"] == "PASS", result["errors"]
    assert len(result["checks"]) == 3


def test_paper_claim_audit_detects_changed_chinese_mean() -> None:
    aggregation, raw, english, chinese, table, task = _inputs()
    chinese = chinese.replace("87.7±3.8%", "88.7±3.8%", 1)
    result = audit_claims(aggregation, raw, english, chinese, table, task)
    assert result["status"] == "FAIL"
    assert any("Chinese manuscript missing source-derived mean" in error for error in result["errors"])


def test_paper_claim_audit_detects_stale_per_task_export() -> None:
    aggregation, raw, english, chinese, table, task = _inputs()
    task["source_aggregation_sha256"] = "0" * 64
    result = audit_claims(aggregation, raw, english, chinese, table, task)
    assert result["status"] == "FAIL"
    assert any("source hash does not match" in error for error in result["errors"])


def test_paper_claim_audit_rejects_text_en_dash_used_as_negative_number() -> None:
    aggregation, raw, english, chinese, table, task = _inputs()
    english = english.replace("$[-7.0, +16.7]$", "[--7.0, +16.7]")
    result = audit_claims(aggregation, raw, english, chinese, table, task)
    assert result["status"] == "FAIL"
    assert any("English manuscript interval" in error for error in result["errors"])
