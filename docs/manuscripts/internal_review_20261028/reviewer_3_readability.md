# Reviewer 3

**Input scope** The frozen English AcrossWAM2 v1 manuscript, its Chinese companion, the rendered 11-page PDF, and the evidence files named in `immutable_packet.md`.

**Assessment boundary** This is an internal review of the frozen draft. Ongoing RoboTwin and VAM2 evaluations are outside the manuscript result set. The LIBERO aggregation and recorded hashes are available, while the 12 original episode JSONL files are absent from this host. I can assess the reported pattern and presentation but cannot independently rerun the episode-level pairing or bootstrap from those raw files.

**Overall assessment** The most intelligible and potentially useful result is the separation between better offline feature prediction and unproven closed-loop benefit. The authors report the negative and uncertain findings with unusual care. The current title and abstract also foreground a compact, reusable predictive interface, although the only mature controlled policy comparison uses one backbone and the prediction route has not shown a stable control benefit. A broad reader needs a clearer statement of what has been learned about robot control, what is an engineering implementation, and what remains an open experiment.

**Who would be interested in the results, and why** Robot learning researchers comparing auxiliary world-model losses with closed-loop outcomes would value the paired controls and the seed-level negative result. Researchers designing multimodal policy interfaces may value the fixed context boundary and the documented swap tests. Readers outside these groups could care about the general lesson that a model can predict a plausible future representation without measurably improving its decisions. The draft does not yet make that lesson sufficiently prominent or establish how far it generalizes.

**Major strengths** The paper asks three explicit questions, includes a parameter-matched capacity control, reports training-seed variation and intervals that cross zero, and distinguishes offline prediction, language sensitivity, parameter count, and closed-loop success. The rendered Tables 1 and 2 expose the per-seed outcomes and paired differences. The manuscript correctly labels the RoboTwin and VAM2 results as bounded or exploratory.

## Major Concerns

### R3-M1 [claim-moderation]

**Severity** Major  
**Blocking** No  
**Axis** Interdisciplinary readership and scientific importance  
**Claim pointer** AcrossWAM2 is presented as a compact, reusable predictive policy interface whose evaluation yields a general lesson about predictive-feature routing.  
**Evidence pointer** English abstract, lines 52–54; Introduction, lines 61–70; Method, lines 95–101 and 121–137; Results, lines 151–187 and 232–237; Discussion, lines 245–249. The frozen LIBERO aggregation reports Direct minus no-world as +4.0 percentage points with a hierarchical interval of [−7.0, +16.7], and the draft reports a seed-0 gate-zero intervention with no aggregate Direct change.  
**Concern** The design is coherent, but the mature controlled evidence demonstrates a negative or unresolved effect for this particular backbone, target, benchmark, and gate. The second VLM has short conformance and training checks, not a matched closed-loop result. The general interface claim and the broad lesson about whether prediction helps decisions therefore occupy different evidential levels. The abstract joins them without stating clearly which is the scientific result and which is a reusable engineering artifact.  
**Why it matters** Readers across fields will look for a transferable conclusion. The strongest one presently concerns the failure of improved feature prediction to establish control benefit in this evaluated setting. Broader portability or usefulness of the interface remains plausible but untested at comparable depth. This limits the stated scientific importance without invalidating the reported LIBERO comparison.  
**Resolution test** Reframe the title, abstract, and end of the Introduction around one explicit, bounded take-home claim, with the benchmark and uncertainty in the same sentence. Describe cross-family support as interface feasibility unless a second family receives a matched closed-loop evaluation. Explain why the negative comparison changes practice or experimental design beyond this implementation, without implying a general impossibility result.

### R3-M2 [writing-clarity]

**Severity** Major  
**Blocking** No  
**Axis** Readability for nonspecialists and interdisciplinary readership  
**Claim pointer** The manuscript offers one controlled LIBERO study and separately documents RoboTwin, VAM2 provider, VAM2 backbone, language, size, and warm-query engineering results.  
**Evidence pointer** English abstract, lines 52–54; Introduction, lines 63–70; Experiments, lines 229–240; Discussion, lines 245–249; Conclusion, lines 251–254; rendered PDF, pages 1 and 7–8.  
**Concern** The result hierarchy is difficult to follow. The abstract asks a control question but spends much of its limited space on dimensions, modules, and parameter counts. The late Results introduce several separate VAM2 roles and evaluation protocols in dense paragraphs, then the Discussion repeats their limits. A reader unfamiliar with the project can readily mistake an interface contract, a teacher pilot, a backbone replacement, and a completed but unpaired RoboTwin rollout for successive tests of the same claim.  
**Why it matters** The distinction between controlled evidence and engineering status is central to interpretation, not only to style. If readers cannot assign each result to the question it answers, the apparent breadth of experiments may overstate support for the central control hypothesis.  
**Resolution test** Add a short plain-language summary after the Introduction that maps Q1–Q3 to the decisive results and their limits. Give the main LIBERO comparison visual and textual priority. Place the engineering status in a compact evidence-scope table or appendix and label each route by its distinct role. In the abstract and conclusion, lead with the observed prediction-to-control disconnect and retain only the implementation detail needed to understand it.

### R3-M3 [reproducibility]

**Severity** Major  
**Blocking** No  
**Axis** Technical soundness  
**Claim pointer** The central LIBERO comparison is exact-paired at episode level and its hierarchical interval supports the manuscript's uncertainty statement.  
**Evidence pointer** English protocol, lines 145–149; Reproducibility and Claim Boundary, lines 256–257; frozen build manifest `raw_libero_rollouts`; verified aggregation `episode_pairing` and `hierarchical_bootstrap`; extended claim audit `raw_libero_rollouts`.  
**Concern** The aggregation records paired counts, derived intervals, and hashes, but the 12 underlying episode JSONLs are unavailable in the frozen packet on this host. The source audits check consistency of the reported numbers with the aggregation. They do not permit an independent episode-level reconstruction of pairing, task heterogeneity, or resampling. The manuscript acknowledges this boundary, which is appropriate, but the main statistical evidence remains only partly auditable here.  
**Why it matters** Exact pairing and the unusually wide interval carry the interpretation of the paper. A reader needs access to the episode-level units or an equivalent immutable public analysis artifact to verify that interpretation.  
**Resolution test** Restore and archive the 12 hash-matched episode files with the analysis recipe, then independently regenerate Tables 1 and 2 and the interval. If they cannot be supplied at submission, state precisely which checks the aggregation permits and which cannot be reproduced, and moderate any claim of full episode-level auditability.

## Minor Comments

### R3-m1 [figures-and-tables]

**Severity** Minor  
**Axis** Readability for nonspecialists  
**Affected element** Figure 1  
**Evidence pointer** English Figure 1 and caption, lines 73–78; rendered PDF, page 2.  
**Issue** Several labels inside the dataflow diagram are too small at the rendered page width. The optional VAM2 provider appears as a disconnected box, which leaves its relationship to the mature policy path unclear even though the caption says LIBERO does not call it.  
**Required correction** Enlarge or simplify the internal labels and either draw the provider's separate boundary explicitly or remove it from the main schematic and point to the integration-status table.

### R3-m2 [figures-and-tables]

**Severity** Minor  
**Axis** Readability for nonspecialists  
**Affected element** Figure 2  
**Evidence pointer** English Figure 2 and caption, lines 160–165; rendered PDF, page 6; Tables 1 and 2, rendered PDF, page 5.  
**Issue** The plot shows raw success percentages and mean plus sample SD. It does not visually encode which seed outcomes are paired across arms or the uncertainty of the paired contrasts, although those contrasts carry the conclusion. The broad 0–100 percent axis makes the seed differences hard to see.  
**Required correction** Add a companion paired-difference panel or link matching seed points across methods, with the descriptive interval clearly distinguished from sample SD. Retain the raw success scale or provide both views so the effect size remains honest.

### R3-m3 [writing-clarity]

**Severity** Minor  
**Axis** Readability for nonspecialists  
**Affected element** Arm labels and intervention results  
**Evidence pointer** English Experiments, lines 145–156 and 187–207; Tables 1, 2, and 4 in the rendered PDF, pages 5 and 7.  
**Issue** E1, E2D, E2R, and E2W are introduced in tables after the Methods has used verbal arm names. The gate-zero Direct comparison begins at 90/100 and the text intervention at 92/100, while Table 1 gives 86/100 for Direct seed 0. These are explicitly separate diagnostics, but the draft does not explain the differing evaluation sets or checkpoints at the first comparison.  
**Required correction** Define all arm codes once before Table 1 and give a compact protocol qualifier for each seed-0 intervention, including why its correct-text or unmodified success count differs from the mature Table 1 seed-0 result.

### R3-m4 [figures-and-tables]

**Severity** Minor  
**Axis** Readability for nonspecialists  
**Affected element** Table 3  
**Evidence pointer** English feature-prediction section, lines 167–187; rendered PDF, pages 5–6.  
**Issue** The table reports MSE to seven decimals for a 128-sample diagnostic, giving visual prominence to precision that is not needed to interpret the difference between 0.2 and 0.4 seconds. The prose explaining the diagnostic precedes the table by a page break.  
**Required correction** Round MSE to a justified number of digits, keep the scope label prominent, and place the explanatory passage beside the table if layout permits.

**Technical failings that need to be addressed before the case is established** No `Blocking Yes` issue is identified for the carefully bounded negative LIBERO conclusion. R3-M3 limits independent verification of the central uncertainty analysis. R3-M1 limits a broader claim that the interface is already useful across model families.

**Assessment against Nature-style criteria** Originality is plausible in the specific adapter and controlled comparison, but the distinction from adjacent policy and latent-world work is primarily architectural in this draft. Scientific importance is strongest as a rigorous negative lesson about predictive features and action success; its reach beyond this setup is unresolved. Interdisciplinary interest could come from that prediction-versus-decision distinction, yet the current presentation asks readers to infer it from several specialized experiment streams. Technical soundness is helped by paired controls, seed-level reporting, and cautious inference; independent raw-episode reanalysis is unavailable in this packet. Readability for nonspecialists is limited by dense abstraction in the abstract, small Figure 1 labels, a Figure 2 that does not show the decisive paired contrasts, and the crowded engineering-status sections.

**Recommendation posture** Promising as a transparent, bounded internal study. The broad-interest and reusable-interface case needs sharper framing and stronger scope discipline; the raw episode provenance should be restored for independent scrutiny. This is not an editorial judgment about acceptance at any venue.

## Risk and unsupported claims

The provided evidence does not establish a general gain from predictive routing, a residual advantage, cross-family closed-loop portability, end-to-end speed, WAM1 performance superiority, or real-world safety. The manuscript largely states these limits correctly. A broad novelty or impact claim would require either a clearer transferable scientific lesson or further matched evidence. The present review cannot independently reconstruct the LIBERO episode-level analysis because the raw JSONLs are absent from the frozen host packet.
