# AcrossWAM2 arXiv source

The submission entry point is `acrosswam2_arxiv.tex`. It produces the two-column
preprint without supplementary material.

Authors, in paper order:

1. Yafei Zhang — 18453881970@163.com
2. Nan Wu — across2026@163.com

Both authors are affiliated with Across Physical AI, Beijing, China.

Compile with:

```bash
bash build_arxiv.sh
```

The build uses pdfLaTeX and BibTeX. The separate anonymous CVPR review source is
not part of this arXiv submission bundle.

The `results_20261030/` directory and
`audit_completed_results_20261030.py` retain the evidence bundle referenced by
the paper. They are not required for typesetting.
