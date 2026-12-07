#!/usr/bin/env python3
"""Create and independently compile the minimal AcrossWAM2 arXiv source bundle."""

from __future__ import annotations

import hashlib
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = Path(
    "/data/models/vam2-data-1/AcrossWAM2.0_migrated/"
    "paper_build_arxiv_20261101"
)

FILES = (
    "acrosswam2_arxiv.tex",
    "math_commands.tex",
    "cvpr.sty",
    "ieeenat_etal.bst",
    "iclr2027_conference.bib",
    "build_arxiv.sh",
    "README_arxiv.md",
    "audit_completed_results_20261030.py",
    "figures/acrosswam2_pipeline_cvpr.pdf",
    "figures/libero10_paired_comparison_v2.pdf",
    "figures/libero_qwen_e1_success_rollouts.pdf",
    "tables/libero10_multiseed_main_tables_cvpr.tex",
)

DIRECTORIES = ("results_20261030",)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    output = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else DEFAULT_OUTPUT
    stage = output / "arxiv_source"
    archive = output / "acrosswam2_arxiv_source.zip"
    clean_build = output / "source_bundle_build"

    for path in (stage, clean_build):
        if path.exists():
            shutil.rmtree(path)
        path.mkdir(parents=True)

    for relative in FILES:
        source = ROOT / relative
        if not source.is_file():
            raise FileNotFoundError(source)
        destination = stage / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
    for relative in DIRECTORIES:
        source = ROOT / relative
        if not source.is_dir():
            raise FileNotFoundError(source)
        shutil.copytree(source, stage / relative)

    source_text = (stage / "acrosswam2_arxiv.tex").read_text(encoding="utf-8")
    required = (
        "Yafei Zhang",
        "Nan Wu",
        "18453881970@163.com",
        "across2026@163.com",
        "Across Physical AI, Beijing, China",
        "\\usepackage[pagenumbers]{cvpr}",
    )
    for value in required:
        if value not in source_text:
            raise RuntimeError(f"missing required arXiv source field: {value}")
    for forbidden in ("Anonymous Authors", "\\usepackage[review]{cvpr}"):
        if forbidden in source_text:
            raise RuntimeError(f"review artifact remains in arXiv source: {forbidden}")

    subprocess.run(
        ["bash", str(stage / "build_arxiv.sh"), str(clean_build)],
        cwd=stage,
        check=True,
    )

    staged_files = sorted(
        path.relative_to(stage).as_posix()
        for path in stage.rglob("*")
        if path.is_file()
    )
    manifest_lines = [
        f"{sha256(stage / relative)}  {relative}" for relative in staged_files
    ]
    (stage / "MANIFEST.sha256").write_text(
        "\n".join(manifest_lines) + "\n", encoding="utf-8"
    )

    if archive.exists():
        archive.unlink()
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        for source in sorted(stage.rglob("*")):
            if source.is_file():
                bundle.write(source, source.relative_to(stage).as_posix())

    print(f"source archive: {archive}")
    print(f"archive sha256: {sha256(archive)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
