from pathlib import Path

from tools.acrosswam2.audit_manuscript_sources import audit_paper, check_tex_structure


ROOT = Path(__file__).resolve().parents[2]


def test_acrosswam2_manuscript_static_contracts() -> None:
    result = audit_paper(ROOT / "iclr2027/acrosswam2_v1.tex")
    assert result["status"] == "PASS", result["errors"]
    assert len(result["figures"]) == 2
    assert result["citation_count"] >= 8


def test_tex_structure_finds_unbalanced_groups_and_environments() -> None:
    errors = check_tex_structure(r"\begin{table}{\textbf{x}\end{figure}")
    assert errors
    assert any("unmatched opening brace" in error for error in errors)
    assert any("environment mismatch" in error for error in errors)
