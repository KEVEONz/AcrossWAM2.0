# Review setup

- **Input scope** The frozen English manuscript, Chinese companion, rendered PDF, and evidence files named in the immutable packet dated 2026-10-28. The English source and PDF hashes match the packet. This is an internal review of an ICLR-style draft, using the supplied five assessment axes as a review framework.
- **Assessment boundary** I assessed the manuscript as written. The manuscript's unfinished RoboTwin evaluations and later live experiments are outside the evidence base. The source and numerical audit files check consistency, not scientific validity. I did not independently reproduce model training or rollouts.
- **Shared manuscript claim summary** AcrossWAM2 maps family-native VLM representations to a fixed policy context, optionally predicts future OpenCLIP features, and compares direct prediction, residual prediction, no-world, and a parameter-matched action-head control on LIBERO-10. The main result is a bounded negative finding for a residual advantage, with direct prediction descriptively strongest but uncertain.
- **Visible evidence base** Three training seeds, four matched LIBERO arms, 100 paired episodes per arm and seed, a frozen aggregation with per-task and pairwise summaries, source-to-manuscript audits, a 128-sample offline feature diagnostic, seed-0 gate and language interventions, parameter accounting, and bounded RoboTwin and VAM2 records.
- **Missing materials affecting confidence** The build manifest and extended claim audit report that all 12 original LIBERO episode JSONL files are absent from this host. Raw episode-level pairing, eligibility, and bootstrap reconstruction therefore cannot be independently checked from this packet. A matched WAM1 rollout and full paired RoboTwin comparison are also absent, as the manuscript states.

# Reviewer 1

## Overall assessment

The draft is unusually careful about what its data do and do not establish. The four-arm LIBERO comparison and explicit negative result are useful, and the reported summary numbers agree with the frozen aggregation and numerical audits. The scientific case remains limited by three training seeds, the inability to independently recompute the main paired analysis from raw episodes, and the absence of a matched second-family closed-loop validation. The paper can support a documented interface and a bounded evaluation of predictive-feature routing. It cannot yet support a general control benefit or broad portability claim.

## Who would be interested in the results, and why

Researchers building robot VLA and world-action policies would value the controlled direct-versus-residual comparison, especially the separation between lower feature error and unproven control benefit. Systems researchers may value the fixed adapter contract and the explicit inventory of what passed an engineering gate versus a closed-loop policy test.

## Major strengths

The main arms share training data, update budget, backbone, validation-based checkpoint selection, and exact episode keys within each seed. The report treats training seed as the replication unit, exposes per-seed differences, and labels the hierarchical intervals descriptive. It avoids turning the 128-sample feature MSE, selected RoboTwin screens, parameter count, or VAM2 oracle replay into success, speed, or mechanism claims. The WAM1 checkpoint identity audit supports the narrow parameter reference without asserting a matched performance comparison.

## Major Concerns

### R1-M1 [reproducibility]

**Severity** Major  
**Blocking** Yes  
**Claim pointer** The central LIBERO result is an exact-paired, three-seed comparison with hierarchical uncertainty and per-task behavior.  
**Evidence pointer** English manuscript, Experiments, Questions and Protocol and Main Closed-Loop Results, lines 145–158; Reproducibility and Claim Boundary, line 257. Frozen aggregation, `per_training_seed`, `pairwise`, and `hierarchical_bootstrap`. Build manifest, `raw_libero_rollouts`; extended claim audit, `raw_libero_rollouts`.  
**Concern** The aggregation records 12 episode-file hashes and derived counts, and its numerical audit passes, but none of the 12 original episode JSONLs is present on this host. A reviewer cannot reconstruct the exact episode keys and success labels, inspect exclusions or rollout failures, or rerun the paired resampling from the supplied primary observations. The packet therefore supports source-to-text consistency, not independent validation of the primary experimental result.  
**Why it matters** The paper's central contribution is the controlled comparison and its uncertainty analysis. The underlying paired observations must be inspectable for that case to be established independently.  
**Resolution test** Restore the 12 raw episode files or provide an equivalent immutable episode-level export with task, training seed, evaluation key, arm, success outcome, and audit metadata. Verify the recorded hashes where applicable, and show an independent recomputation of pairing, per-seed counts, task summaries, and all reported bootstrap intervals from that export.

### R1-M2 [statistical-rigor]

**Severity** Major  
**Blocking** No  
**Claim pointer** Direct prediction is a descriptive leader, while residual prediction does not show a stable success advantage under the reported comparison.  
**Evidence pointer** Abstract, line 53; Main Closed-Loop Results, lines 151–158 and Tables 1–2 in `libero10_multiseed_main_tables.tex`; Appendix Per-task LIBERO-10 Results, lines 293–297 and `libero10_per_task_multiseed.tex`; frozen aggregation, `equal_weighted_seed_summary` and `hierarchical_bootstrap`.  
**Concern** The direct-minus-no-world differences are +1, +13, and −2 percentage points, and the descriptive 95% interval spans −7.0 to +16.7 points. With only three training seeds, the large seed-1 contribution and near-ceiling performance on several tasks leave a small route benefit or harm unresolved. The residual results likewise justify “not demonstrated” rather than equivalence or absence of an effect. The manuscript largely uses that careful wording, but the strength of the empirical result is correspondingly narrow.  
**Why it matters** The current study cannot decide Q1 or estimate a small Q2 effect with useful precision. This limits the strength and transferability of the scientific conclusion even though the observed counts are correctly reported.  
**Resolution test** For an efficacy claim, predefine a meaningful effect size and decision rule, increase independent training seeds, and repeat a frozen paired evaluation on tasks with headroom or a randomized protocol. If that study is not part of this submission, maintain the present descriptive wording throughout and avoid interpreting failure to show a residual advantage as evidence of equivalence.

### R1-M3 [experimental-design]

**Severity** Major  
**Blocking** No  
**Claim pointer** The four arms offer a controlled evaluation of whether predictive-feature routing, rather than extra action-head capacity, affects closed-loop behavior.  
**Evidence pointer** Method, Gated World-Action Fusion and Training Objective, lines 121–137; Experiments, Questions and Protocol, lines 142–149; Feature Prediction Versus Persistence, lines 167–187; Discussion and Limitations, line 245. The mature seed-0 direct count is 86/100 in `libero10_multiseed_main_tables.tex`, whereas the gate-zero diagnostic reports a default 90/100 in manuscript line 187.  
**Concern** E2W matches stored parameter count by changing the action-head architecture, while E2D and E2R also receive future-feature and anchor supervision. Thus the four-arm comparison does not isolate the effect of information flowing through the learned world gate from auxiliary training losses or architecture changes. The gate-zero test is the closest intervention, but its reported default direct count of 90/100 differs from the mature seed-0 table's 86/100. The text does not identify the checkpoint or evaluation version behind this difference at the point where the diagnostic is discussed.  
**Why it matters** Even if a later route benefit appears, the current contrasts would not establish that the predicted features caused it. The unmatched gate-zero diagnostic also makes it difficult to relate the route-use observation to the main LIBERO result.  
**Resolution test** State the exact checkpoint, training run, episode-key set, and evaluator for the 90/100 gate experiment, and explain its relation to the 86/100 mature arm. Run a same-checkpoint gate-zero intervention on each validation-selected mature world arm and seed, preserving the exact paired keys. If attributing a benefit to predicted information, add a control that separates auxiliary supervision from inference-time feature fusion or narrow the claim to an arm-level association.

### R1-M4 [claim-moderation]

**Severity** Major  
**Blocking** No  
**Claim pointer** The fixed adapter boundary is positioned as a replaceable, family-general policy interface.  
**Evidence pointer** Abstract and Introduction, lines 53 and 61–70; Method, Problem and Canonical Policy Context, lines 95–101; Adapter and VAM2 Integration Status, lines 232–237; Appendix Experiment Registry, lines 269–288. VAM2/Qwen trainability audit, `runs` and `interpretation`; VAM2 paired snapshot, `status`, `tasks`, and successes.  
**Concern** All mature LIBERO policy comparisons use Qwen3.5-0.8B. Qwen3-VL evidence ends at short conformance and training checks. The VAM2 backbone route is a distinct, capacity-asymmetric experiment, and its selected paired screen records 0/48 versus 16/48 for the Qwen direct arm. These records demonstrate interface execution and training feasibility, but do not validate comparable policy behavior across backbone families. The paper acknowledges this boundary, yet the interface contribution would be stronger with a controlled second-family closed-loop test.  
**Why it matters** The generality of the adapter contract is a central part of the paper's scientific positioning. Engineering conformance does not by itself establish that the policy interface preserves useful control information across families.  
**Resolution test** Either report a frozen, matched second-family closed-loop study with the relevant trainability and evaluator conditions controlled, or consistently describe the contribution as an implemented adapter contract demonstrated for one mature policy family plus bounded integration checks.

## Minor Comments

### R1-m1 [writing-clarity]

**Severity** Minor  
**Affected element** The “prespecified criterion” used to call Q2 a no-go.  
**Evidence pointer** Introduction, line 61; Main Closed-Loop Results, line 156.  
**Issue** The decision criterion is invoked but its numerical threshold, comparison set, and registration location are not stated in the manuscript passage.  
**Required correction** Define the criterion and point to its dated protocol, or describe Q2 only as the reported descriptive comparison.

### R1-m2 [reproducibility]

**Severity** Minor  
**Affected element** The 128-sample feature-prediction versus persistence diagnostic.  
**Evidence pointer** Feature Prediction Versus Persistence, lines 167–187 and Table `tab:persistence`.  
**Issue** The table gives precise MSE reductions but does not identify the predictor checkpoints or training seeds, the 128-sample selection rule, or paired uncertainty for those reductions. The text correctly treats the result as offline and noncausal.  
**Required correction** Add the checkpoint and sample-selection provenance and report paired sample-level variation, or explicitly label the four values as single-checkpoint descriptive measurements.

## Technical failings that need to be addressed before the case is established

R1-M1 is blocking for independent assessment of the primary paired result. R1-M2 and R1-M3 limit any claim that the world route improves control or that an observed arm difference is caused by inference-time predicted features. R1-M4 limits claims of cross-family policy generality.

## Assessment against Nature-style criteria

- **Originality** The fixed adapter and direct-versus-residual design form a concrete systems contribution, but the visible evidence does not establish a new control mechanism or a uniquely effective world-model method.
- **Scientific importance** The carefully reported negative result is useful to robot-policy researchers. Its reach is constrained by one mature backbone, one mature benchmark, and broad uncertainty for the main contrast.
- **Interdisciplinary readership** The result may interest machine learning and robotics readers concerned with whether predictive auxiliary objectives actually alter behavior. A broader impact beyond those communities is not established from this packet.
- **Technical soundness** The comparison design, numerical consistency, and explicit caveats are strengths. Raw-rollout availability, causal isolation of the world route, and independent-seed precision remain the decisive weaknesses.
- **Readability for nonspecialists** The abstract and discussion state the main evidence boundary clearly. The architecture, target-feature, gate, and separate VAM2 routes require a short plain-language explanation to make the scientific question accessible outside robot learning.

## Recommendation posture

Promising as a bounded technical and negative-result paper after the primary rollout evidence is made independently auditable. A broader claim about world-route efficacy or family-general policy performance is not established by the frozen manuscript.

## Risk and unsupported-claim boundary

No residual-induced success gain, WAM1 success or runtime superiority, full-benchmark RoboTwin world-route effect, successful VAM2 policy replacement, or end-to-end control-frequency claim is supported by the packet. The manuscript generally refrains from these claims. The review cannot assess real-robot safety or independently verify the missing LIBERO episode observations.
