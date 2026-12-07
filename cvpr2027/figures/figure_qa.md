# CVPR figure contract and provenance

## Figure 1: AcrossWAM2 pipeline

**Question.** Which components supply training targets, and which components
run at closed-loop inference? The upper lane describes the joint training
objective for the mature LIBERO Qwen3.5-backed direct/residual arms. The lower
lane shows the deployed policy and exact E1/E2W bypass. This is an
implementation schematic, not an RGB reconstruction or a claim that VAM2 was
used in the mature LIBERO result. The diagram was drawn anew in Python and
uses no robot images from the WAM1 reference.

## Supplementary figure: Paired episode outcomes

**Question.** Is the descriptive Direct-versus-no-world difference uniform
across training seeds, tasks, and exact paired episode keys? Every cell is one
of the 300 paired task--episode keys (three training seeds, 10 LIBERO-10 tasks,
10 fixed episodes per task). Green means both succeed, blue only Direct E2D,
orange only no-world E1, and gray neither. The complete joint counts are 225,
38, 26, and 11 respectively; E2D minus E1 is +12/300. Cells are visually
independent positions but not statistically independent training replicates;
the paper's uncertainty analysis uses three training seeds. This figure
complements the all-four-arm aggregate/interval panel rather than replacing it.

The figure renderer reads the original 12-file archive in the project root,
checks the E1/E2D source JSONL hashes against the frozen aggregation, checks
all 100 task--episode keys per arm and seed, and checks per-arm success totals.
No records are removed or sampled. The source archive contains outcome JSONL,
not the mature rollout videos, so no qualitative robot-frame sequence is
claimed. The figure contains no synthetic data or enhanced images. See
`libero10_paired_outcomes_receipt.json` for archive hash and exact counts.

Both figures are exported as editable-text PDF/SVG and 600-dpi TIFF, with PNG
previews. The source preflight, rendered 5-pt text audit, panel-alignment gate,
and PDF collision audit passed. The PDF is the manuscript source asset.

## Supplementary success-rollout image plate

The uncaptioned main-text plate shows three newly recorded Qwen3.5-0.8B E1 rollouts
from a locally available 5,000-step checkpoint. The run uses simulator seed 0,
task IDs 0/1/2, episode index 0, action execution chunk 8, and video saving for
both successes and failures. All three completed with evaluator success=true.
These cases were chosen for visualization after their prior outcomes were
known; 3/3 is not a population-level rate. This checkpoint is different from
the validation-selected 25,000-step models in the mature three-seed result.

The original full MP4s, summary and episode JSONL, protocol, and figure receipt
are distributed as a separate video bundle. The frame plate decodes video
indices 0, approximately one-third, two-thirds and the last frame per task;
it preserves each full 512 x 256 main-plus-wrist frame without cropping,
brightness/contrast changes, gamma changes, pseudo-color, or stitching beyond
the original evaluator video layout. There is no metric derived from the
selected frames. The PDF text-size, panel-alignment, and collision checks pass.
