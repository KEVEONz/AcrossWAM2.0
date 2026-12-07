#!/usr/bin/env bash
set -euo pipefail

SOURCE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUTPUT_DIR="${1:-/data/models/vam2-data-1/AcrossWAM2.0_migrated/paper_build_cvpr2027_20261029}"
mkdir -p "$OUTPUT_DIR/texmf-var" "$OUTPUT_DIR/texmf-config"
OUTPUT_DIR="$(cd "$OUTPUT_DIR" && pwd)"
export TEXMFVAR="$OUTPUT_DIR/texmf-var"
export TEXMFCONFIG="$OUTPUT_DIR/texmf-config"
export SOURCE_DATE_EPOCH="${SOURCE_DATE_EPOCH:-1793155200}"
export FORCE_SOURCE_DATE=1

for name in acrosswam2_cvpr2027 acrosswam2_cvpr2027_supplement; do
  # Resolve both pagebackref links and review line-number columns after BibTeX.
  # The expanded bibliography needs a fifth pass from a clean output directory;
  # the sixth pass also checks the settled page layout.
  for pass in 1 2 3 4 5 6; do
    (
      cd "$SOURCE_DIR"
      pdflatex -interaction=nonstopmode -halt-on-error -file-line-error \
        -output-directory="$OUTPUT_DIR" "$name.tex" >"$OUTPUT_DIR/$name.pass$pass.stdout.log"
    )
    if [[ "$pass" -eq 1 && "$name" == acrosswam2_cvpr2027 ]]; then
      (
        cd "$OUTPUT_DIR"
        BIBINPUTS="$SOURCE_DIR:" \
          BSTINPUTS="$SOURCE_DIR:" bibtex "$name" >"$OUTPUT_DIR/$name.bibtex.stdout.log"
      )
    fi
  done
  if rg -q 'Fatal error|Overfull \\hbox|Overfull \\vbox|Float too large|There were undefined citations|There were undefined references' "$OUTPUT_DIR/$name.log"; then
    echo "Blocking LaTeX diagnostic in $name.log" >&2
    exit 1
  fi
  pdfinfo "$OUTPUT_DIR/$name.pdf" | rg '^Pages:'
  sha256sum "$OUTPUT_DIR/$name.pdf"
done
