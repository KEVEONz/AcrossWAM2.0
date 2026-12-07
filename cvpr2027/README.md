# AcrossWAM2 CVPR 2027 review-layout draft

This directory uses the `cvpr.sty` and `ieeenat_fullname.bst` files from
`/data/models/AcrossWAM2.0/docs/author-kit-CVPR2027-v1-latex.zip`
(SHA-256 `da1ec5db9b73531ea82a87723e4aedb631083331fe655d1972279b48a7bdb2fe`).
The source is anonymous and uses the official `review` option. It is a layout
variant of `iclr2027/acrosswam2_v1.tex` at SHA-256
`b5e70f230abbcfc08331547252593b2354f1ddb6806e6e1375ec9bfa92373f6f`.
The primary three-seed Qwen LIBERO values remain tied to the pinned source.
The current main text focuses on the paired three-seed LIBERO study.
At the user's direction, extended VAM2 adaptation and RoboTwin control results
appear only in the supplement and evidence bundle. They are no longer headline
results in the abstract, contributions or conclusion. The pipeline diagram,
300 exact-paired E1--E2D outcome map and qualitative success montage are retained.

The paper is `acrosswam2_cvpr2027.tex`; the separate supplement is
`acrosswam2_cvpr2027_supplement.tex`. The two generated table files retain the
frozen LIBERO values and use CVPR-appropriate widths. Figures, bibliography,
math macros and the official style files are included locally so the source
package compiles without the original project tree.

To compile both PDFs from this directory, run:

```bash
bash build_cvpr2027.sh /tmp/acrosswam2_cvpr2027_build
```

The generated review PDF is nine pages including references; references begin
on page eight. The supplement is four pages: the second contains the paired
outcome map, and the remaining pages contain the extended control/transfer
results, diagnostics and provenance. The parameter table now uses one column
to keep it before the bibliography; its values are unchanged.
Three newly rerun Qwen E1 5k success sequences appear without a caption in
the main Results section. Both PDFs pass the LaTeX log checks for overfull boxes, oversized floats,
undefined references and undefined citations. Before submission, authors
should review the scientific claims, current experiment status, anonymization,
venue-specific requirements, and PDF validation. Ongoing experiments are tracked separately in
`docs/acrosswam2_schedule_update_20260922.md` in the original project.

`render_cvpr_figures.py` regenerates both new vector figures and their PNG/TIFF
previews. The outcome figure requires the verified 12-file LIBERO archive in
the project root; it checks the frozen historical SHA-256 hashes and all 300
paired E1--E2D keys before drawing. `figures/libero10_paired_outcomes_receipt.json`
records the joint outcome counts. The figure PDF, editable SVG, 600 dpi TIFF,
rendered text-size checks, panel-alignment report, and collision audit form the
figure QA bundle.

The main-text success frames come from a new, separate three-episode
LIBERO-10 rerun of a locally available 5,000-step Qwen E1 checkpoint. They are
not the historical validation-selected 25,000-step policies in the main
three-seed analysis. All three raw MP4s, episode records, protocol, and figure
receipt are packaged in `acrosswam2_new_qwen_e1_success_videos_20261030.zip`
beside the compiled PDF. `render_success_rollouts_20261030.py` decodes 12
unaltered frames and builds the main-text image plate.

The supplementary evidence retained is:

- Full RoboTwin paired control comparison: 496/2500 (19.84%) for the 12-step
  baseline, 994/2500 (39.76%) with action ensembling, and 1000/2500 (40.00%)
  with 24-step execution. Paired task--seed bootstrap intervals for the changes
  are +19.92 pp [15.04, 25.12] and +20.16 pp [15.36, 25.24]. This is one fixed
  Direct checkpoint, not a world-route or backbone comparison.
- VAM2 LIBERO: all eight 100-episode evaluations at steps 30k/50k/75k/100k
  for a higher-rate restart (0/0/9/5 successes) and lower-rate continuation
  (0/1/8/10). The routes share seed 0 and prior training, and differ in resume
  point; they are not independent replicates or an isolated LR ablation.
- Earlier RoboTwin diagnostic in the supplement: three tasks, ten seeds, 12/24-step x action-ensemble
  factorial, with totals 11/17/18/16 out of 30. Task-level reversals remain
  visible. This earlier diagnostic evaluator is separate from raster-v6.
- A separate four-step replanning test, 13/40 versus the concurrent 12-step
  control's 26/40; the original/repeated 12-step 7/30 versus 22/30 gap is
  reported to expose repeatability variation.

`audit_completed_results_20261030.py` recomputes these counts, checks exact
episode keys, historical raw-file digests, protocol metadata and LaTeX cells,
then writes `results_20261030/receipt.json` and CSVs. Its original experiment
paths must be available to rerun the audit. The source ZIP also includes
hash-bound copies of the raw records and metadata for independent inspection.
The full RoboTwin checkpoint and frozen source hashes are freshly verified.
Historical LIBERO checkpoint and simulator bytes are not freshly verified by
this episode audit. Incomplete world-route arms contribute no added rate.

`results_20261030/revision_audit.json` records result allocation, terminology,
provenance relocation, and subsection word-count changes. To update and package:

```bash
python audit_completed_results_20261030.py
bash build_cvpr2027.sh
python package_cvpr2027.py
```

`prepare_acrosswam2_cvpr.py` is the original one-time layout converter from the
pinned ICLR draft. Running it again would overwrite this results revision.

The reference revision expands the actually cited bibliography from 13 to 40
entries. It adds mechanism-based related work on generalist policies, action
generation, compact interfaces, world models and predictive representations,
plus method/evaluation attribution. No `\nocite` entries inflate the count.
Formal publications are preferred where verified. Full ordered author data
and version conflicts are documented; RT-2 and Octo author-order conflicts use
the actual published PDFs. The official OXE collaboration attribution is used
in the rendered reference, with its full individual author metadata retained.
The local `ieeenat_etal.bst` derivative lists all names for up to five authors;
longer lists show the first five names followed by `et al.`. Complete author
lists remain in the BibTeX database, and the original template style is retained.

`citation_expansion_20261030/citation_map.tsv` maps every reference to its
source-backed claim, boundary and manuscript location. `used_references.json`
and `citation_audit.json` provide structured metadata and verification status.
After building, check source keys and all 40 resolved bibliography entries with:

```bash
python citation_expansion_20261030/verify_citations.py
```

Then rerun `package_cvpr2027.py` to include the current citation audit and
verify a clean standalone build. Numerical experiment results and the
supplement-only placement of the extended RoboTwin/VAM2 studies are unchanged.
