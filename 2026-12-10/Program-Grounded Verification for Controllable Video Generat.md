# Program-Grounded Verification for Controllable Video Generation

## Motivation

Controllable video generation methods such as Program2Video (arXiv:2612.13678) compile a DSL program into a rasterized control video and assume that this control signal sufficiently specifies object identity, stacking/occlusion order, and event timing in the generated output. However, no structural guarantee ties the compiled control video's spatiotemporal layout to the generated video's actual object identities, occlusion ordering, or timing, so the shared control vocabulary's semantics remain unverified against the generator's behavior. This gap recurs across control representations (optical-flow conditioning in FloVD, trajectory/layout control in IM-Zero) where the control signal is trusted rather than checked, making it a meta-level bottleneck for the field.

## Key Insight

The compiled control video is itself a deterministic, program-executable specification, so it can serve as a frame-by-frame temporal reference against which generated object identities, depth ordering, and event timestamps are verifiably measured, turning an assumed-sufficient control signal into a validated one.

## Method

**What it is.** We introduce **ProGVer** (Program-Grounded Verifier), a post-hoc verification and rejection framework for DSL-controlled video generation. Inputs: a DSL program P, its compiled control video C (rendered by Program2Video's compiler), and a candidate generated video G. Outputs: a per-frame grounding score vector and a binary accept/reject decision with a structured violation report (identity mismatch, occlusion-order inversion, timing offset).

**How it works.**

```pseudocode
# Phase 1: parse program into an executable timeline
T = compile_timeline(P)          # list of events (t_start, t_end, object_id, depth_rank, bbox_traj)

# Phase 2: track objects in generated video G
for frame f in G:
    D_f = open_vocab_detector(G[f])          # Grounding-DINO, threshold 0.35
    M_f = SAM_mask(D_f)                      # instance masks (SAM ViT-H)
    ID_f = assign_identity(M_f, reference=C[f])  # match to program object IDs via mask IoU > 0.5
    depth_f = monocular_depth(G[f])          # Depth-Anything-ViT-L

# Phase 3: compute three grounding scores per event e in T
s_id(e)     = mean_t IoU(mask(ID_f, e.obj), mask(C[t], e.obj))          # identity persistence
s_occ(e1,e2)= fraction of frames where sign(depth(e1)-depth(e2)) matches e.depth_rank  # occlusion order
s_time(e)   = -|argmax_t visibility(e.obj) - e.t_start| / duration(e)  # event timing

# Phase 4: aggregate and decide
S = weighted_sum(s_id, s_occ, s_time; w=(0.4, 0.35, 0.25))
if S < tau_accept (0.6):
    reject G and resample with violation-conditioned prompt
else:
    accept G
```

**Occlusion-score calibration (load-bearing assumption made explicit).** The occlusion score s_occ assumes that monocular depth estimates are ordinally consistent with true occlusion order within each generated frame. This assumption is load-bearing because s_occ is defined as sign agreement between estimated depth and the program's depth_rank; if the depth estimator is biased on a given object pair, the error is deterministic and correlated across all frames of that event, so s_occ can be near-zero or near-one for reasons unrelated to the generator. To make s_occ a measurement of the generator rather than of the depth model, we apply two concrete safeguards inside Phase 3:

1. **Depth-estimator ordinal validation.** Before using Depth-Anything-ViT-L as a measurement instrument, we validate its pairwise ordinal accuracy on a held-out set of 512 template-rendered frames from the Program2Video training distribution. For each frame, we sample all object pairs whose depth separation in the control video's z-buffer exceeds a margin δ = 0.1 (normalized depth units). We compute the fraction of pairs where sign(depth_est(e1)-depth_est(e2)) matches the control video's depth_rank. If this fraction is below 0.85 on the validation set, we do not use s_occ for that object-pair category and report the category as unverifiable.
2. **Margin-restricted s_occ.** In Phase 3, s_occ(e1,e2) is computed only over frames where the control video's depth separation between e1 and e2 exceeds δ = 0.1. For pairs with smaller separation, s_occ is set to a neutral value (0.5) and flagged in the violation report as low-confidence. This prevents the score from being dominated by near-tie ordinal comparisons where the depth estimator is least reliable.

These safeguards do not change the score definition; they restrict its application to the regime where the ordinal assumption is empirically checked.

**Why this design.** We chose a deterministic program-compiled timeline over a learned temporal classifier because the DSL compiler already produces exact per-frame object/depth/timing annotations from Program2Video's deterministic execution, accepting that this ties verification to template-derived scenes where such annotations exist. We chose open-vocabulary detection plus SAM masks over a closed-set classifier because the DSL supports arbitrary object identities, accepting the cost that detector recall bounds identity verification. We chose a weighted additive score with fixed weights over a learned fusion head because a learned head would need labeled accept/reject data that does not exist, accepting that fixed weights may be suboptimal per-domain. The occlusion-score calibration above is a direct consequence of this design choice: because we rely on monocular depth as a measurement instrument, we must validate its ordinal accuracy on the template distribution before trusting s_occ. A domain expert would not describe this as a variant of Program2Video: Program2Video uses the control video only as a conditioning input to the generator, whereas ProGVer treats the same control video as a ground-truth reference for post-hoc measurement, a role the original method never assigns it.

**Why it measures what we claim.** The identity score s_id measures semantic identity grounding because mask IoU against the compiled control video's object masks is equivalent to identity persistence under the assumption that the compiler's object IDs are stable across frames; this assumption fails when an object leaves and re-enters the scene with a different appearance, in which case s_id reflects appearance similarity rather than true identity continuity. The occlusion score s_occ measures depth-order grounding because sign agreement between monocular depth estimates and the program's depth_rank is equivalent to correct occlusion under the assumption that monocular depth is ordinally consistent within a frame for object pairs with depth separation above δ = 0.1; this assumption fails under transparent or reflective surfaces or for pairs with small depth separation, in which case s_occ reflects depth-estimator bias rather than occlusion correctness (and is flagged low-confidence by the margin restriction). The timing score s_time measures event-timing grounding because the offset between peak visibility and the program's t_start is equivalent to temporal alignment under the assumption that visibility peak is a valid event proxy; this assumption fails for gradual events, in which case s_time reflects visibility dynamics rather than timing error.

## Contribution

['A program-grounded verification framework (ProGVer) that converts a DSL-compiled control video into an executable temporal reference for measuring identity, occlusion-order, and timing grounding of generated videos.', 'A structured violation report and rejection-sampling procedure that uses grounding scores to resample generations, providing a concrete mechanism for enforcing control-to-output semantic binding.', 'An analysis of when the compiled control video is a sufficient reference (deterministic template scenes) versus when detector/depth-estimator assumptions break, yielding design guidelines for control representations.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | Program2Video template-rendered DSL clips (200 clips, 5s each, 24fps) | Only source with exact per-frame program annotations |
| Primary metric | Rejection AUC on identity/occlusion/timing violations | Directly tests grounding-score separability, not raw video quality |
| Baseline | No-verification accept-all | Tests whether verification adds any discrimination |
| Baseline | CLIP-similarity video scorer (ViT-L/14, cosine similarity between frame CLIP embeddings and text prompt) | Tests whether generic semantic scoring suffices |
| Baseline | Learned temporal classifier (3-layer Transformer, hidden=256, 4 heads, trained on 1000 template clips with injected violations) | Tests whether deterministic timeline beats learned fusion |
| Baseline | Trajectory-alignment error (IM-Zero-style: L2 distance between detected object centroids and control bbox_traj) | Tests whether ProGVer's scores are reducible to existing layout-control metrics |
| Baseline | Flow-endpoint error (FloVD-style: endpoint error between estimated optical flow and control video's flow) | Tests whether ProGVer's scores are reducible to existing flow-conditioning metrics |
| Ablation-of-ours | ProGVer with fixed weights vs. single-score variants (s_id only, s_occ only, s_time only) | Isolates contribution of each grounding score |
| Ablation-of-ours | ProGVer with occlusion margin δ = 0.0 (no margin restriction) vs. δ = 0.1 | Tests the effect of the depth-estimator ordinal validation |

### Why this setup validates the claim

The central claim is that ProGVer's deterministic program-compiled timeline yields grounding scores that separate acceptable from violated generations, and that this separation is driven by the specific violation types the scores target. The dataset is the only one where the DSL compiler provides exact per-frame object identity, depth rank, and event timing, so a violation can be injected and its ground truth known without human labeling. The accept-all baseline establishes the null: if violations are rare or undetectable, AUC sits near chance. The CLIP-similarity baseline tests whether generic semantic similarity already captures grounding, which would make the structured scores redundant. The learned temporal classifier tests whether the deterministic timeline is actually necessary or whether a small model trained on template data matches it. The trajectory-alignment and flow-endpoint baselines test whether ProGVer's scores are reducible to existing controllability metrics from IM-Zero and FloVD; if they are, the contribution is a unified metric rather than a new verifier. The ablation isolates whether each of the three scores contributes, or whether one dominates, and the margin ablation tests whether the depth-estimator ordinal validation is necessary for s_occ to be a valid measurement. Rejection AUC is the right metric because the claim is about discriminating violated from valid generations, not about video aesthetics; a metric like FVD would be dominated by generation quality and insensitive to the predicted failure modes. All violation injections are performed with a fixed seed set (seeds 0–9) and a released script that programmatically swaps depth_rank of two objects, deletes an object's frames, or shifts t_start by k frames (k ∈ {2,4,6}).

### Expected outcome and causal chain

**vs. No-verification accept-all** — On a case where the generator drops an object mid-sequence or swaps two occluding objects, accept-all produces no signal at all because it has no measurement stage. Our method instead tracks object masks against the compiled control video and computes per-frame identity and depth-order scores, so violations produce a score drop below threshold. We expect rejection AUC far above chance (≥ 0.85), with the gap concentrated on identity-swap and occlusion-inversion subsets rather than on clean clips.

**vs. CLIP-similarity video scorer** — On a case where the generated video is semantically plausible (correct objects, right setting) but an object's depth rank is inverted, CLIP-similarity yields a high score because global semantics match, missing the violation. Our method instead compares monocular depth ordering against the program's depth_rank, so the inversion registers as a sign disagreement. We expect CLIP to show near-chance AUC (≈ 0.55) on occlusion-order violations while our method shows a clear gap (≥ 0.80), with parity on gross identity failures where CLIP does catch the mismatch.

**vs. Learned temporal classifier** — On a case where a violation is subtle and rare in template training data, the learned classifier overfits to common violation patterns and produces uncertain or wrong decisions because it lacks explicit temporal structure. Our method instead derives the timeline deterministically from the DSL, so even rare event-timing offsets are measurable without training examples. We expect the learned classifier to match our method on frequent violations but degrade noticeably on rare timing and re-entry cases, producing a larger variance across violation types.

**vs. Trajectory-alignment error (IM-Zero-style)** — On a case where an object's identity is swapped but its trajectory is preserved, trajectory-alignment error remains low because the centroid path matches the control bbox_traj, missing the identity violation. Our method instead compares mask IoU against the compiled control video's object masks, so identity swaps register as a drop in s_id. We expect trajectory-alignment to show near-chance AUC on identity-swap subsets while our method shows a clear gap, with parity on pure trajectory deviations.

**vs. Flow-endpoint error (FloVD-style)** — On a case where occlusion order is inverted but optical flow is consistent with the control video's flow (e.g., two objects moving past each other with correct motion but wrong depth ordering), flow-endpoint error remains low because flow does not encode depth order. Our method instead compares monocular depth ordering against the program's depth_rank, so the inversion registers as a sign disagreement. We expect flow-endpoint to show near-chance AUC on occlusion-inversion subsets while our method shows a clear gap, with parity on motion inconsistencies.

### What would falsify this idea

If the gain over CLIP-similarity, the learned classifier, and the trajectory/flow baselines is uniform across all violation subsets rather than concentrated on the identity, occlusion, and timing subsets the scores target, the claim that structured program grounding drives the improvement is wrong. Equally, if the single-score ablation variants match the full weighted sum on every subset, the three-score decomposition adds nothing and the central design choice is unsupported; and if the margin ablation (δ = 0.0 vs. δ = 0.1) shows no difference, the depth-estimator ordinal validation is unnecessary.

## References

1. Program2Video: Visual Programs as a Unified Vocabulary for Controllable Video Generation
