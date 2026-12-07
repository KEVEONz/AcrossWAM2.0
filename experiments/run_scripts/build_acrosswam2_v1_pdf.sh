#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SOURCE_DIR="$PROJECT_ROOT/iclr2027"
OUTPUT_DIR="${1:-/data/models/vam2-data-1/AcrossWAM2.0_migrated/paper_build_manual}"

command -v pdflatex >/dev/null
command -v bibtex >/dev/null
command -v pdfinfo >/dev/null
mkdir -p "$OUTPUT_DIR/texmf-var" "$OUTPUT_DIR/texmf-config"
OUTPUT_DIR="$(cd "$OUTPUT_DIR" && pwd)"
export TEXMFVAR="$OUTPUT_DIR/texmf-var"
export TEXMFCONFIG="$OUTPUT_DIR/texmf-config"
export SOURCE_DATE_EPOCH="${SOURCE_DATE_EPOCH:-1792598400}"
export FORCE_SOURCE_DATE=1

(
  cd "$SOURCE_DIR"
  pdflatex -interaction=nonstopmode -halt-on-error -file-line-error \
    -output-directory="$OUTPUT_DIR" acrosswam2_v1.tex >"$OUTPUT_DIR/pass1.stdout.log"
)
(
  cd "$OUTPUT_DIR"
  BIBINPUTS="$SOURCE_DIR:" BSTINPUTS="$SOURCE_DIR:" bibtex acrosswam2_v1 \
    >"$OUTPUT_DIR/bibtex.stdout.log"
)
for pass in 2 3; do
  (
    cd "$SOURCE_DIR"
    pdflatex -interaction=nonstopmode -halt-on-error -file-line-error \
      -output-directory="$OUTPUT_DIR" acrosswam2_v1.tex \
      >"$OUTPUT_DIR/pass${pass}.stdout.log"
  )
done

if rg -q 'Fatal error|Overfull \\hbox|There were undefined citations|There were undefined references' \
    "$OUTPUT_DIR/acrosswam2_v1.log"; then
  echo "PDF log has a blocking error or unresolved reference" >&2
  exit 1
fi
pdfinfo "$OUTPUT_DIR/acrosswam2_v1.pdf" | rg '^Pages:'
sha256sum "$OUTPUT_DIR/acrosswam2_v1.pdf"
