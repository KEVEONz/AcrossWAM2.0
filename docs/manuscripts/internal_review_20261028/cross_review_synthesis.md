# Cross-review synthesis (post-review; not shown to reviewers)

The three reports were written in isolated contexts against the same immutable packet and frozen before comparison. This is an internal critique of the 2026-10-28 ICLR-style draft, not an editorial decision. The original reports remain unchanged: [technical](reviewer_1_technical.md), [novelty and significance](reviewer_2_novelty.md), and [readability](reviewer_3_readability.md).

## Consensus strengths

All three reviewers find the matched four-arm, three-seed LIBERO comparison and the explicit separation of feature-prediction error from closed-loop success useful. They credit the manuscript for reporting uncertainty and treating the VAM2 screen, RoboTwin work, WAM1 parameter count, and other-family interface checks as bounded evidence. These strengths support a careful field-specific control study, not a general success or portability claim.

## Consensus blocking concerns

There is no concern that two reviewers both marked `Blocking Yes`. **Primary episode provenance, R1-M1 and R3-M3**, is a consensus major issue with different severity judgments. Both independently identify the absent 12 original LIBERO episode JSONLs. Reviewer 1 marks this blocking for independent validation of the central paired result; Reviewer 3 considers the carefully bounded negative conclusion still readable but its episode-level analysis only partly auditable. Restore hash-matched files or an immutable episode-level export, then independently regenerate task, seed, pairwise and bootstrap results. Until then, describe the current source and numerical audits as aggregate consistency checks only.

After the reports were frozen, a [current-host recovery check](raw_libero_recovery_check.json) searched 56 visible `/data` files named `episodes.jsonl` against all 12 recorded hashes and found no exact match. The historical `/9950backfile` mount is absent. This follow-up is not part of any reviewer's frozen evidence packet.

## Other consensus major concerns

- **No established control benefit mediated by predicted features, R1-M2, R1-M3, R2-M3, R3-M1.** Direct minus no-world is +4.0 percentage points on average across three seeds, with a descriptive 95% interval from -7.0 to +16.7 points. Prediction MSE improves offline, but the four-arm contrast also changes auxiliary supervision, and the only gate-zero intervention is seed 0 on a different diagnostic cohort. Keep the main inference as a bounded, unresolved route effect. A stronger mechanism or benefit claim needs matched same-checkpoint, same-key multi-seed gate and auxiliary-loss controls.
- **Cross-family policy generality is not demonstrated, R1-M4, R2-M2, R3-M1.** One Qwen family supplies the mature comparison. The second VLM has interface and short-training checks, while VAM2 is a capacity-asymmetric backbone experiment with an exploratory 0/48 paired screen. Retain the implemented adapter contract as an engineering contribution. A portability claim needs a matched second-family closed-loop test.
- **Result hierarchy obscures the main finding, R2-m1 and R3-M2.** Lead the abstract and Introduction with the bounded prediction-versus-control finding, then distinguish mature LIBERO evidence from integration and diagnostic streams. This is a presentation correction, not a new empirical result.

## Distinct concerns and differences in judgment

- Reviewer 2 alone marks the novelty and significance framing blocking (R2-M1). The nearest cited latent world-action comparison is too compressed to show what the controlled negative result newly establishes. This is a manuscript-positioning concern, not verified global priority. Reviewer 1 instead treats missing raw episodes as blocking; Reviewer 3 marks no issue blocking for the narrowly worded negative result.
- Reviewer 2 also notes that the local WAM1 parameter reduction is an accounting fact without matched success or operational cost (R2-M4). Reviewer 1 emphasizes three-seed precision and causal isolation (R1-M2, R1-M3). Reviewer 3 emphasizes the diagram, paired-effect figure, and crowded status sections (R3-m1 to R3-m4).

## Minor revision checklist

1. Identify the prespecified Q2 decision criterion and protocol source, or remove the registration implication (R1-m1).
2. Explain why the mature seed-0 direct count is 86/100 while the gate-zero diagnostic default is 90/100 and the text intervention default is 92/100. Name each checkpoint, cohort and evaluator at first mention (R1-M3, R3-m3).
3. Document the 128-sample feature diagnostic checkpoint and selection rule, and use precision commensurate with a descriptive single-checkpoint diagnostic (R1-m2, R3-m4).
4. Define arm codes before the first results table, simplify Figure 1, and display the paired seed differences that drive the conclusion alongside raw success rates (R3-m1 to R3-m3).
5. Add a source-grounded comparison with the nearest cited latent visual target method, stating shared components, distinct question and limits without asserting unverified priority (R2-M1, R2-m2).

## Broad-interest and significance readout

The most defensible transferable lesson is methodological. Better future-representation prediction did not establish better decisions in the tested policy and benchmark. Whether that lesson extends across families, tasks, gate designs, or training seeds remains open. The present packet cannot establish practical superiority over WAM1 or an end-to-end control-speed gain.

## Prioritized resolution before the monthly draft

1. Recover and independently reanalyse the episode-level LIBERO observations. This is the only primary-result provenance blocker raised by two reviewers.
2. Revise title, abstract, Introduction, Related Work and evidence-scope text to match the actual negative or uncertain control finding. This addresses Reviewer 2's originality blocker without inventing a positive effect.
3. If the running RoboTwin evaluations pass their complete postflight, include only the audited full-benchmark results before the numerical cutoff. Keep partial prefixes and exploratory VAM2 results outside headline claims.
4. Schedule a mature same-checkpoint gate or auxiliary-supervision intervention and a matched second-family rollout as subsequent evidence. Do not wait for these to finish before delivering the bounded October draft.

## Risk and unsupported claims

The supplied packet does not support a residual-induced success gain, a stable positive effect of predicted features on action, family-general closed-loop performance, WAM1 performance or runtime superiority, a completed VAM2 replacement, or real-world safety. Source and claim audit PASS states do not independently validate the absent primary rollout observations. The three reviewers did not reproduce training or verify literature-wide novelty.
