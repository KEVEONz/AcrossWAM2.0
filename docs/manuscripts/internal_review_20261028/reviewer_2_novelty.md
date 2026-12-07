# Reviewer 2

## Review setup

**Input scope** The frozen English AcrossWAM2 v1 manuscript, its Chinese companion, rendered build, and the evidence files named in the immutable packet. The manuscript is an internal ICLR-style draft.

**Assessment boundary** This review assesses the manuscript as frozen on 2026-10-28. Later or running experiments are excluded. The supplied bibliography establishes how the authors describe related work, but this packet does not independently verify the literature or prove global priority. Twelve original LIBERO rollout JSONL files are unavailable on this host. The stored aggregation, hashes, and claim audits support the reported summary numbers, while independent episode-level reanalysis awaits those files.

**Shared manuscript claim summary** AcrossWAM2 uses a family adapter to expose a fixed 64 by 512 policy context, optionally predicts frozen OpenCLIP features at two future horizons, and compares direct, residual, no-world, and parameter-matched action-head policies. The mature three-seed LIBERO-10 study finds a descriptive direct-arm lead, no stable residual advantage, and broad uncertainty. Other VLM and VAM2 evidence is presented as bounded engineering or exploratory work.

**Visible evidence base** Manuscript Abstract, Introduction, Related Work, Method, Experiments, Discussion, and Appendix; the frozen LIBERO aggregation and generated tables; build and claim audits; the completed RoboTwin direct audit; VAM2 exploratory snapshot and trainability audit; and the local WAM1 slim identity audit.

## Overall assessment

The paper is unusually disciplined about negative results and comparison boundaries. The paired four-arm LIBERO experiment is useful, and the authors correctly refrain from converting a descriptive direct-arm lead into an established success gain. The strongest current contribution is a careful field-specific control study. The case for a distinctive predictive policy method or a broadly important compact interface is weaker. The manuscript needs a sharper account of what knowledge its controls add beyond prior latent world-action work, and the family-agnostic interface claim needs to be aligned with the much narrower policy evidence.

## Who would be interested in the results, and why

Robot learning researchers evaluating auxiliary future-feature losses, world-action routing, and action-head capacity would value the paired comparison and the failed residual hypothesis. Developers of modular vision-language-action policies could use the fixed context contract and the explicit distinction between conformance and closed-loop performance. The present results give readers outside robot manipulation a limited reason to expect a general advance because the demonstrated success effect is uncertain and the second-family evidence is an engineering check.

## Major strengths

- The four LIBERO arms share episode keys within each training seed, and the paper reports seed-level differences and a hierarchical interval. The main text acknowledges that three training seeds limit precision.
- The residual hypothesis is treated as an empirical question. The manuscript states that residual has no stable success advantage and that better offline feature prediction does not prove control use.
- The manuscript labels the WAM1 comparison as parameter accounting only and separates incomplete RoboTwin and VAM2 work from the mature LIBERO result. The source and numerical audits passed for the frozen build.

## Major Concerns

### R2-M1 [novelty-significance]

**Severity** Major  
**Blocking** Yes  
**Axis** Originality and scientific importance  
**Claim pointer** The fixed family-adapter context and supervised future-feature route constitute the paper's principal original technical contribution.  
**Evidence pointer** English manuscript Introduction, lines 61 and 65 to 70; Related Work, lines 83 to 90; Method, lines 95 to 137; Conclusion, lines 251 to 254.  
**Concern** The Related Work distinguishes WorldVLA by image generation and LaWAM by latent visual subgoals, but does not isolate the specific algorithmic or empirical advance over the latter. The components named as contributions, namely a resampled context, frozen feature targets, future prediction, gated fusion, and action chunking, are presented together without showing which combination is new or indispensable. The most distinctive empirical outcome is the negative residual result, yet the manuscript does not explain whether that result challenges a specific prior expectation or resolves an unsettled question. This assessment is limited to the manuscript's positioning of cited work; priority across the full literature is not assessable from this packet.  
**Why it matters** The central originality and importance case currently rests on a system combination and a careful control study whose new scientific inference is not fully articulated. That gap prevents a confident assessment of the paper's principal advance.  
**Resolution test** Provide a precise, source-grounded comparison of the method and inference with the closest cited latent world-action work, including what is shared, what differs, and which result is newly established by the matched controls. Tie the contribution statement to a discriminating empirical finding, or narrow the framing to a reproducible negative control study if that is the actual advance.

### R2-M2 [claim-moderation]

**Severity** Major  
**Blocking** No  
**Axis** Originality, technical soundness, and interdisciplinary readership  
**Claim pointer** A family-adapter boundary permits replaceable VLM backbones to feed the same predictive-world and action modules.  
**Evidence pointer** English manuscript Introduction, lines 61 and 67 to 70; Method, lines 95 to 101; Experiments, lines 232 to 237; Appendix Table 4, lines 279 to 284.  
**Concern** All mature policy comparisons use Qwen3.5-0.8B. The second VLM has passed conformance, short training, resume, and checkpoint tests, but has no matched closed-loop policy result. The VAM2 substitution is a distinct frozen-backbone experiment with substantially different trainable capacity and poor selected-screen success, so it cannot demonstrate interchangeable policy performance. The interface contract is implemented, but its claimed practical cross-family benefit remains unshown.  
**Why it matters** Generality across model families is a prominent reason to care about this particular system design. The present evidence supports software conformance more strongly than transferable policy effectiveness.  
**Resolution test** Demonstrate at least one second-family, same-downstream-core closed-loop comparison under a clearly matched protocol, including success and failure behavior, or state the contribution consistently as an implemented interface with bounded engineering conformance and no demonstrated cross-family policy advantage.

### R2-M3 [mechanism-evidence]

**Severity** Major  
**Blocking** No  
**Axis** Scientific importance and technical soundness  
**Claim pointer** The matched LIBERO experiment evaluates whether routing predicted future features affects control.  
**Evidence pointer** English manuscript Experiments, lines 142 to 156 and 167 to 187; Discussion, lines 242 to 245; frozen LIBERO aggregation, `hierarchical_bootstrap.comparisons` and `per_training_seed`.  
**Concern** Both predictors improve the offline feature metric relative to persistence, but that metric is not a control result. The direct arm's mean advantage over no-world is +4.0 points with per-seed differences of +1, +13, and -2 and a descriptive interval of [-7.0, +16.7]. The only gate-zero intervention is seed 0 and leaves aggregate direct success at 90/100. The four-arm design also changes auxiliary future-feature supervision along with the inference route. Thus the paper can report a descriptive association and a negative residual comparison, but it does not yet identify a reproducible benefit mediated by using predicted features at action time. The manuscript mostly acknowledges this boundary, so this concern bears on significance rather than numerical correctness.  
**Why it matters** A predictive interface becomes scientifically consequential for control if its predictions alter useful actions. The current evidence leaves that central functional premise unresolved.  
**Resolution test** Run a prespecified, multi-seed paired gate or world-feature intervention and a control that separates auxiliary supervision from test-time feature routing, on tasks with enough headroom to reveal either improvement or harm. If the route remains unused, make that a central negative result and remove any implication of established control utility.

### R2-M4 [novelty-significance]

**Severity** Major  
**Blocking** No  
**Axis** Scientific importance and interdisciplinary readership  
**Claim pointer** The compact implementation's parameter reduction motivates the interface as a consequential alternative to a local WAM1 reference.  
**Evidence pointer** English manuscript Abstract, line 53; Table 3 and text, lines 209 to 227; Discussion, lines 245 to 249; WAM1 slim identity audit, `evaluation_scope`.  
**Concern** The 0.88 to 0.90B stored-parameter count and roughly 39 to 40 percent reduction versus the local WAM1 slim checkpoint are supported. Yet the reference has no same-protocol LIBERO success or runtime evaluation, and the paper's fixed-request RoboTwin timing is not an end-to-end or WAM1 comparison. The manuscript explicitly disclaims superiority, but the remaining compactness result is principally an accounting fact. Its practical scientific impact is therefore not established.  
**Why it matters** Without matched performance or resource tradeoffs, it is hard to judge whether the smaller policy changes what robot-learning researchers can do. This limits the broad-interest case while leaving the reported parameter calculation intact.  
**Resolution test** Provide a matched WAM1 or other relevant comparator for task success and operational cost under the same protocol, or sharpen the significance claim to explain what new scientific question is answered by the smaller model independent of deployment gains.

## Minor Comments

### R2-m1 [writing-clarity]

**Severity** Minor  
**Axis** Readability for nonspecialists  
**Affected element** The opening explanation of the paper's distinction and result.  
**Evidence pointer** English manuscript Abstract, line 53; Introduction, lines 59 to 63.  
**Issue** A reader new to robot policies must infer why frozen spatial features at 0.2 and 0.4 seconds might help an action decision, and what a negative residual result teaches beyond this benchmark. The abstract gives architecture and numbers before making the conceptual inference clear.  
**Required correction** Add one plain-language sentence that describes the intended control mechanism and one that states the knowledge gained when feature prediction improves but control does not clearly improve.

### R2-m2 [writing-clarity]

**Severity** Minor  
**Axis** Originality and readability  
**Affected element** Related Work comparison with the closest latent visual target approach.  
**Evidence pointer** English manuscript Related Work, lines 86 to 90.  
**Issue** The phrase describing LaWAM as using latent visual subgoals does not specify the comparison dimensions needed to follow the novelty claim, including target representation, prediction objective, action coupling, and evaluation question.  
**Required correction** Add a compact, citation-grounded comparison on those dimensions, without claiming unverified priority.

## Technical failings that need to be addressed before the case is established

R2-M1 blocks a clear originality case for the stated principal advance. R2-M2 and R2-M3 limit evidence for generality and for a functional control effect of the predicted feature route. R2-M4 limits the claimed significance of compactness. These concerns do not dispute the frozen LIBERO summary counts or the manuscript's narrow negative residual conclusion.

## Assessment against Nature-style criteria

**Originality** The paired negative comparison may be original and useful, but the method's distinction from the nearest cited latent world-action work is not yet precise enough to judge its main novelty.  
**Scientific importance** The study could clarify a common design assumption, but current control evidence is inconclusive and the compactness advantage has no demonstrated task or deployment consequence.  
**Interdisciplinary readership** The result is presently most relevant to robot-learning specialists. A broader readership would need a clearer general principle about when predictive representations help action.  
**Technical soundness** The primary numerical reporting is carefully bounded and matches the supplied aggregation. The causal role of the world route and cross-family policy behavior remain unresolved.  
**Readability for nonspecialists** The manuscript is organized and candid, but its abstract and Related Work compress the conceptual distinction into specialist terminology.

## Recommendation posture

Promising as a careful field-specific negative control study. The originality framing and evidence for a broader technical advance need substantial revision before a strong Nature-style case can be assessed. This is a reviewer assessment of an ICLR-style internal draft, not an editorial decision or an acceptance prediction.

## Risk and unsupported claims

The packet does not permit independent verification of global novelty or the original episode-level LIBERO analysis. A cross-family policy benefit, a test-time control benefit from predicted features, and practical superiority over WAM1 are not established by the frozen manuscript. The paper generally states these limitations accurately; they should remain explicit in any revised claim of significance.
