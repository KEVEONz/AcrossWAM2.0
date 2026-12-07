#!/usr/bin/env bash
set -euo pipefail

SOURCE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUTPUT_DIR="${1:-/data/models/vam2-data-1/AcrossWAM2.0_migrated/paper_build_arxiv_20261101}"
mkdir -p "$OUTPUT_DIR/texmf-var" "$OUTPUT_DIR/texmf-config"
OUTPUT_DIR="$(cd "$OUTPUT_DIR" && pwd)"
export TEXMFVAR="$OUTPUT_DIR/texmf-var"
export TEXMFCONFIG="$OUTPUT_DIR/texmf-config"
export SOURCE_DATE_EPOCH="${SOURCE_DATE_EPOCH:-1793491200}"
export FORCE_SOURCE_DATE=1

name="acrosswam2_arxiv"
for pass in 1 2 3 4 5; do
  (
    cd "$SOURCE_DIR"
    pdflatex -interaction=nonstopmode -halt-on-error -file-line-error \
      -output-directory="$OUTPUT_DIR" "$name.tex" >"$OUTPUT_DIR/$name.pass$pass.stdout.log"
  )
  if [[ "$pass" -eq 1 ]]; then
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

pdftotext "$OUTPUT_DIR/$name.pdf" "$OUTPUT_DIR/$name.txt"
for required in 'Yafei Zhang' 'Nan Wu' '18453881970@163.com' 'across2026@163.com' 'Across Physical AI, Beijing, China'; do
  if ! rg -Fq "$required" "$OUTPUT_DIR/$name.txt"; then
    echo "Missing required author field in PDF text: $required" >&2
    exit 1
  fi
done
if rg -q 'Anonymous Authors|CONFIDENTIAL REVIEW COPY|DO NOT DISTRIBUTE' "$OUTPUT_DIR/$name.txt"; then
  echo "Anonymous-review text remains in the arXiv PDF" >&2
  exit 1
fi

pdfinfo "$OUTPUT_DIR/$name.pdf" | rg '^(Title|Author|Pages|Page size):'
sha256sum "$OUTPUT_DIR/$name.pdf"
