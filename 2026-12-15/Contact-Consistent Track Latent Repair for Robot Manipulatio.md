# Contact-Consistent Track Latent Repair for Robot Manipulation Policies

## Motivation

Policies built on dense 3D point-track latents, exemplified by Track Action Model (TAM), inherit the rigid-scene point-identity assumption of pretrained video-diffusion trackers, so contact-induced deformation, occlusion, and tracker drift silently corrupt the motion latents consumed by the action head. This is a structural closure failure rather than a data-scarcity problem: the observation-to-action mapping is never conditioned on whether a tracked point remains physically the same material point during manipulation contact, so adding demonstrations or a new backbone cannot repair latents whose correspondence has already been invalidated.

## Key Insight

Because contact is the only event that can invalidate a tracked point's identity, force/contact observations and short-horizon re-identification provide an external validity signal that lets corrupted track latents be detected and re-anchored before action prediction, restoring a contact-consistent observation-to-action mapping without retraining the pretrained tracker.

## Method

**What it is.** Contact-Consistent Track Latent Repair (CTLR) wraps a pretrained TAM-style tracker and its action head with a per-point correspondence-validity estimator and a latent repair stage. Inputs are a single RGB-D observation, a language instruction, and the tracker's dense 3D point-track motion latents; outputs are repaired motion latents passed to the existing action head, which predicts robot poses and gripper commands. **Load-bearing assumption (stated explicitly):** CTLR assumes the frozen TAM action head consumes the dense track latents as an index-agnostic, permutation-invariant sufficient statistic, so substituting a re-anchored or inpainted latent at point index i (from a different point j* or a diffusion sample) yields a valid input the head was never trained to see. TAM's action head reads motion latents at task-relevant points by index (E6), so this assumption is load-bearing and is verified explicitly in the experiment via a point-index permutation sensitivity test and a head-compatibility calibration check.

**How it works.**
```pseudocode
# Inputs: RGB-D obs o_t, instruction l, tracker latents M_t (N points x H horizon x 3)
#         force/contact observations F_t (wrist F/T + binary contact flags)
M_t, A_t = Tracker(o_t, l)              # pretrained, frozen; A_t = per-point visibility
V_t = ValidityEstimator(o_t, M_t, A_t, F_t)   # per-point validity in [0,1]
# ValidityEstimator: 2-layer MLP, hidden=256, GeLU, input = [point latent (H*3),
#   visibility A_t[i], wrist F/T (6), contact flag (1), local 3D neighborhood
#   descriptor (64)]; trained with InfoNCE, temperature tau=0.07, on synthetic
#   contact episodes with ground-truth point identity (positive = same material
#   point before/after contact; negative = geometrically close distinct points).
B_t = {i : V_t[i] < tau_valid}          # tau_valid = 0.5, contact-invalidated points
for each i in B_t:
    # short-horizon re-identification: match point i's pre-contact appearance
    # against a local 3D neighborhood within radius r=0.05 m using a learned
    # appearance+geometry descriptor (64-d, cosine similarity); re-anchor to
    # best match j* with score > tau_match = 0.7
    j* = ReID(i, o_t, M_t, radius=r)
    if j* exists:
        M_t[i] = M_t[j*] + delta_contact(i, F_t)   # re-anchor, preserve contact offset
    else:
        M_t[i] = Inpaint(i, M_t, F_t)              # contact-conditioned latent inpainting
# Head-compatibility calibration: before passing M_hat_t to the frozen head,
# compute a per-point trust channel T_t[i] = V_t[i] (soft validity-weighted
# attention mask) concatenated to the latent, and verify on a 512-episode
# synthetic calibration set that the repaired latent distribution lies within
# the head's training input manifold (per-index latent mean/std within 1 sigma
# of frozen-tracker statistics); if not, fall back to trust-masked pass-through
# (M_t unchanged, T_t supplied) rather than hard index substitution.
M_hat_t = M_t
pose_seq, gripper = ActionHead(M_hat_t, T_t)  # existing TAM action head, unchanged
```
The validity estimator is a small per-point MLP (2-layer, hidden=256, GeLU) trained with a contrastive correspondence objective (InfoNCE, tau=0.07) on synthetic contact episodes where ground-truth point identity is known: positive pairs are the same material point before and after contact, negatives are geometrically close but distinct points. The re-identification step is a local descriptor match (64-d appearance+geometry descriptor, cosine similarity, radius r=0.05 m, threshold tau_match=0.7), not a global retrieval library, and the inpaint branch is a contact-conditioned diffusion step over the affected latent coordinates. The trust channel T_t is a per-point scalar in [0,1] concatenated to the latent so the head can down-weight invalidated points rather than being fed substituted values it never saw; the 512-episode synthetic calibration set checks that repaired latents stay within the frozen head's input manifold (per-index latent mean/std within 1 sigma of frozen-tracker statistics) before hard substitution is allowed.

**Why this design.** We chose a per-point validity estimator over a global policy-level confidence gate because contact invalidation is spatially localized to the points actually touching the object, and a global signal cannot tell the action head which latent coordinates to trust, accepting the cost of per-point annotation on synthetic contact episodes. We chose local short-horizon re-identification over re-running the full tracker because re-running the video-diffusion tracker is expensive and still assumes rigid identity, accepting the cost that re-identification can fail under heavy occlusion and must fall back to inpainting. We chose to keep the pretrained tracker and action head frozen rather than fine-tuning them because the goal is to preserve TAM's zero-shot transfer substrate, accepting the cost that CTLR cannot correct systematic tracker biases that are consistent across all points. We chose a trust channel plus a 512-episode head-compatibility calibration check over unconditional hard index substitution because the frozen action head reads latents by point index (E6) and was trained end-to-end with dense track supervision, so repaired coordinates must be verified to lie in the head's input manifold; this accepts the cost that if the head cannot be conditioned on validity without retraining, the contribution reduces to retraining TAM with a validity signal, which we state as such. This is not a variant of TAM: TAM's contribution is repurposing a 3D point tracker as a policy substrate, whereas CTLR introduces a contact-conditioned validity and repair loop that operates on the latent surface before action prediction and is trained with a correspondence-validity signal TAM does not use.

**Why it measures what we claim.** The per-point validity score V_t[i] measures contact-induced correspondence invalidation because the contrastive training pairs make high validity equivalent to preserved material-point identity under the assumption that synthetic contact episodes cover the deformation and occlusion modes seen at test time; this assumption fails when real contact produces deformation modes absent from synthetic data, in which case V_t reflects synthetic-distribution familiarity rather than physical identity. The re-identification match score measures recoverability of a valid correspondence because local descriptor matching within radius r is equivalent to re-anchoring the same material point under the assumption that the point remains within r of its pre-contact location; this assumption fails under large object displacement, in which case the match reflects geometric proximity rather than identity. The repaired latent M_hat_t measures contact-consistent motion because the action head consumes it as a sufficient statistic for pose prediction under the assumption that the action head's mapping is invariant to which valid point supplies a latent; this assumption fails when the action head relies on point index identity, in which case repair changes the input distribution in a way the frozen head was not trained for. The trust channel T_t and the 512-episode calibration check measure head compatibility because per-index latent statistics within 1 sigma of frozen-tracker statistics are equivalent to lying in the head's training input manifold under the assumption that the head's input distribution is approximately Gaussian per index; this assumption fails when the head's sensitivity is non-Gaussian or index-coupled, in which case calibration reflects marginal statistics rather than true head compatibility.

## Contribution

(1) A contact-aware track-latent repair framework that detects per-point correspondence invalidation from force/contact observations and re-anchors or inpaints corrupted latents before a frozen action head consumes them. (2) A contrastive correspondence-validity training signal that ties latent validity to physical material-point identity under contact, enabling repair without retraining the pretrained tracker. (3) A diagnostic protocol separating latent-validity errors from action-head errors on contact-rich, occluded manipulation tasks.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | TAM real-world contact/occlusion tasks | Matches TAM's zero-shot transfer testbed |
| Primary metric | Task success rate | Directly measures manipulation outcome |
| Baseline | Video-generation pipeline | Tests whether track-latent repair beats generation |
| Baseline | Simulation-trained VLM policy | Tests whether repair beats a policy baseline |
| Baseline | Frozen TAM tracker | Isolates repair gain over unmodified substrate |
| Baseline | Learned tracker fine-tuning | Tests structural difference vs. retraining substrate |
| Ablation-of-ours | No validity estimator | Tests whether contact-localized gating matters |
| Ablation-of-ours | Hard index substitution without trust channel | Tests head-compatibility assumption |
| Ablation-of-ours | Trust channel only (no re-anchor/inpaint) | Isolates repair vs. gating contribution |
| Diagnostic | Point-index permutation sensitivity | Directly tests action-head index-invariance assumption |
| Diagnostic | Validity estimator precision/recall on synthetic GT identity | Directly tests V_t measures physical identity |
| Calibration | 512-episode synthetic head-compatibility set | Verifies repaired latents lie in head input manifold |

### Why this setup validates the claim

The central claim is that contact-induced correspondence invalidation is spatially localized and that repairing those invalidated latent coordinates before action prediction improves manipulation success without retraining the tracker or action head. Evaluating on TAM's real-world contact, occlusion, distractor, and pouring tasks is the right testbed because it is the same zero-shot transfer setting where TAM's frozen tracker and action head are already known to operate, so any gain is attributable to the repair loop rather than a new training regime. The frozen-TAM baseline isolates exactly that repair contribution: if CTLR's validity estimator and re-identification/inpainting stages add nothing, success should match frozen TAM. The video-generation and simulation-trained VLM baselines test whether the repaired track-latent substrate is a better policy input than alternative action-generation pipelines. The learned tracker fine-tuning baseline tests the structural difference between repairing latents and retraining the substrate. The no-validity-estimator ablation tests the specific sub-claim that contact invalidation is per-point and localized: removing the estimator should degrade performance disproportionately on contact-rich tasks, which is the diagnostic pattern the metric must reveal. The hard-index-substitution-without-trust-channel ablation and the point-index permutation sensitivity diagnostic directly test the load-bearing assumption that the frozen action head is index-agnostic; the validity estimator precision/recall diagnostic on synthetic ground-truth identity tests that V_t measures physical identity; and the 512-episode calibration set verifies that repaired latents lie within the frozen head's input manifold before hard substitution is permitted. Success rate is the right primary metric because the claim is about task completion, not latent fidelity; a repair that improves latent smoothness but not success would not support the claim.

### Expected outcome and causal chain

**vs. Video-generation pipeline** — On a case where the object is occluded during contact and the tracker's point tracks drift onto background or adjacent surfaces, the video-generation baseline produces a plausible but physically inconsistent motion sequence because it regenerates appearance rather than preserving material-point identity. Our method instead flags the drifted points via the validity estimator, re-identifies them locally or inpaints them with contact conditioning, and passes repaired latents to the unchanged action head, so we expect a noticeable success gap concentrated on occlusion and contact-rich tasks, with parity on clean, unoccluded pouring cases.

**vs. Simulation-trained VLM policy** — On a case where the instruction requires precise contact timing under distractors, the simulation-trained VLM policy produces coarse pose commands because its visual-language grounding lacks dense 3D motion dynamics. Our method instead supplies repaired dense 3D track latents that encode contact-consistent motion, so the action head can read task-relevant points and emit precise pose and gripper sequences; we expect a clear advantage on contact-rich and distractor-heavy tasks and a smaller gap on simple reaching tasks where both policies succeed.

**vs. Frozen TAM tracker** — On a case where contact deforms or occludes a subset of tracked points, frozen TAM produces action predictions from invalidated latent coordinates because it assumes rigid point identity and has no repair stage. Our method instead detects the low-validity points, re-anchors or inpaints them, and leaves valid points untouched, so we expect a moderate but consistent success gain over frozen TAM specifically on contact and occlusion subsets, with near-identical performance on tasks where no contact invalidation occurs.

**vs. Learned tracker fine-tuning** — On a case where contact deformation is systematic across many points, a fine-tuned tracker can absorb the bias into its weights but loses the zero-shot transfer substrate and requires retraining on contact data. Our method instead keeps the tracker frozen and repairs only the invalidated coordinates at inference, so we expect CTLR to match or exceed fine-tuning on contact-rich tasks while preserving zero-shot performance on contact-free tasks where fine-tuning may overfit; the structural difference is that CTLR's repair is a per-point correspondence operator, not a weight update.

**Ablation: no validity estimator** — Removing the validity estimator means all points are passed through unmodified (or all are repaired), so contact-invalidated points are not selectively gated. We expect success to drop disproportionately on contact-rich tasks and remain near frozen TAM on contact-free tasks, confirming that contact invalidation is per-point and localized.

**Ablation: hard index substitution without trust channel** — Removing the trust channel and the 512-episode calibration check means repaired latents are substituted unconditionally. We expect this to degrade performance relative to full CTLR on tasks where the action head relies on point-index identity, directly testing the load-bearing head-compatibility assumption; if performance is unchanged, the head is index-agnostic and the trust channel is unnecessary.

**Ablation: trust channel only (no re-anchor/inpaint)** — Supplying only the validity trust channel without repairing coordinates isolates gating from repair. We expect a smaller gain than full CTLR on occlusion and contact-rich tasks, confirming that re-anchoring/inpainting contributes beyond down-weighting.

**Diagnostic: point-index permutation sensitivity** — Permuting point indices in the latent input to the frozen action head and measuring success-rate change directly tests the index-invariance assumption. If permutation causes a large drop, the head is index-coupled and the trust-channel/calibration path is required; if not, hard substitution is safe.

**Diagnostic: validity estimator precision/recall** — On synthetic contact episodes with ground-truth point identity, we measure precision and recall of V_t[i] < tau_valid against true identity invalidation. High precision/recall supports the claim that V_t measures physical identity; low recall indicates synthetic coverage gaps.

### What would falsify this idea

If CTLR's gain over frozen TAM is uniform across contact-rich and contact-free subsets rather than concentrated where the validity estimator predicts invalidation, then the repair loop is not acting through the claimed contact-consistency mechanism. Likewise, if removing the validity estimator leaves success unchanged, the per-point gating claim is unsupported; and if the point-index permutation diagnostic shows the head is index-coupled while the trust-channel ablation shows no benefit, the load-bearing head-compatibility assumption is false and the contribution reduces to retraining TAM with a validity signal.

## References

1. Track Action Model: Repurposing a 3D Point Tracker as a Generalizable Manipulation Policy
