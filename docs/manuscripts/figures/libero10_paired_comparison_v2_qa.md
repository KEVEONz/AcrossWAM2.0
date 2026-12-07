# Figure 2 source and QA, 2026-10-28

Figure-level question. Does the descriptive Direct lead in LIBERO-10 hold across three training seeds, and is a Residual advantage established?

Figure-level conclusion. Direct has the largest equal-weighted mean, but its paired seed differences vary in sign and the descriptive hierarchical interval crosses zero. Residual does not show a stable success advantage.

The quantitative-grid figure has two complementary panels. Panel a gives the absolute 0–100% success scale for all four arms and all three training seeds. Panel b gives same-seed paired differences for Direct versus no-world, Residual versus no-world, Residual versus Direct, and Residual versus capacity control. Diamonds are equal-weighted means. Panel a error bars are sample SD across three training seeds. Panel b thick gray bars are the recorded descriptive 95% hierarchical-bootstrap intervals, resampling seed, task and episode with shared paired draws. They are not p-values or confirmatory intervals from a large set of independent training runs. Point colors identify training seeds in both panels.

Source. The unmodified verified aggregation is `docs/reports/frozen_indices/mature_gpu567_libero10_multiseed_aggregation_s012_verified.json`. The plotting script is `tools/acrosswam2/render_libero_paired_figure.py`. The extracted source tables are `libero10_paired_figure_rates.csv` (12 arm-seed rows) and `libero10_paired_figure_deltas.csv` (four contrasts). All 12 arm-seed observations and all four planned contrasts are displayed. Residual minus capacity reverses the sign and endpoints of the aggregation's stored capacity-minus-Residual contrast; this is an exact algebraic reorientation, not a re-estimated interval. No data rows were excluded.

Render and QA. The selected Python/matplotlib backend produced the 182.9 mm-wide PDF, editable SVG, PNG preview and 600 dpi TIFF. Source preflight returned 21 PASS, 0 WARN, 0 FAIL. The final rendered two-panel alignment report is PASS with 0 fail and 0 warn at 1.5 pt tolerance. The PDF text audit found minimum glyph size 7 pt, above the 5 pt floor. The final PDF collision audit is PASS with 0 fail and 0 warn. Both panels and the complete figure were visually inspected at final size.

Evidence boundary. The figure visualizes the frozen derived aggregation. The 12 original episode JSONLs are absent from the current host, so this figure cannot by itself independently validate the episode-level pairing or bootstrap reconstruction. It does not use the running RoboTwin or VAM2 results.
