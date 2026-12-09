# Identifiability-Regularized Latent Retargeting for Egocentric Dexterous World-Action Models

## Motivation

Human-to-robot retargeting pipelines such as DexWAM's curation stage (filtering, retargeting, alignment, hierarchical language annotation) and DexTrack's demonstration flywheel both treat the retargeted latent/reference as a sufficient statistic for downstream control, yet neither characterizes how retargeting error under partial observation (occluded fingers, noisy egocentric wrist views) propagates into the world-action model's latent state or the controller's tracking error. The structural root cause is that the latent state is optimized only for downstream action prediction, so it is free to absorb unobserved degrees of freedom into arbitrary directions that are indistinguishable from the true human-hand configuration at training time but diverge at deployment when the observation distribution shifts. This is a meta-level gap across the human-reference branch (DexTrack, ManipTrans) and the world-action branch (DexWAM), not a local defect of either.

## Key Insight

A latent hand state is identifiable from partial egocentric observation exactly when its posterior is invariant to the unobserved-finger nuisance group, so enforcing nuisance-invariance and cross-view consistency on the latent — rather than on the action head — makes downstream tracking error a function of observable evidence rather than of retargeting ambiguity.

## Method

**What it is.** IR-Latent (Identifiability-Regularized Latent) is a training procedure for a dexterous world-action model that takes egocentric RGB frames (with random wrist-view dropout and finger occlusion), a language task annotation, and a noisy human-hand keypoint estimate, and outputs a latent hand-object state `z` plus an action chunk. It augments DexWAM's unified-representation pretraining with two constraints on `z`: a nuisance-invariance constraint over the unobserved-finger group and a cross-view consistency constraint tying `z` to observable hand evidence.

**How it works.**
```pseudocode
Input: egocentric frames x_t, wrist-view frames w_t (may be dropped),
       noisy hand keypoints k_t (subset observed O_t), language l
Encoder E(x_t, w_t, k_t, l) -> z_t in R^d   # d=256, 2-layer MLP after frozen ViT-B/16 visual backbone
Action head A(z_t) -> a_{t:t+H};  World head W(z_t) -> x_{t+1}

For each batch (batch size 256):
  1. Sample occlusion mask M over finger joints (each joint dropped i.i.d. with p=0.3); produce k_t^M (unobserved joints dropped)
  2. z_t      = E(x_t, w_t, k_t, l)
  3. z_t^M    = E(x_t, w_t, k_t^M, l)              # same scene, partial hand
  4. z_t^w    = E(x_t, w_t=dropout, k_t, l)        # wrist view dropped
  5. L_task   = |A(z_t) - a*|^2 + |W(z_t) - x_{t+1}|^2
  6. L_inv    = || z_t - z_t^M ||^2                # nuisance invariance
  7. L_cons   = InfoNCE(z_t, z_t^w; positives = same episode, negatives = other episodes, temperature τ=0.07)
  8. L_id     = -log q(k_t^O | z_t)                # identifiability: z must decode observed joints
  9. L        = L_task + λ_inv L_inv + λ_cons L_cons + λ_id L_id
     with λ_inv = 0.5, λ_cons = 0.1, λ_id = 0.2 (tuned on held-out occlusion splits)
```
At deployment, `z_t` is used for action prediction; the decoder `q(k^O | z)` is discarded but its training forces `z_t` to remain a sufficient statistic of the observable hand evidence.

**Why this design.** We chose a nuisance-invariance penalty over the unobserved-finger group rather than a learned disentanglement head (Anti-Pattern 1) because the unobserved joints are not statistically independent of the observed ones — they are coupled through hand kinematics — so we cannot ask a head to separate them; instead we ask `z` to be invariant to the *masking operation*, which is a well-defined group action on the input, accepting the cost that invariance may also discard some genuinely predictive information about occluded joints that the world head would have used. We chose an InfoNCE cross-view term over a simple L2 consistency term because wrist-view dropout produces a distribution shift rather than additive noise, and contrastive negatives from other episodes force `z` to retain episode-discriminative structure that L2 would average away, accepting the cost of a larger negative-sample memory and sensitivity to batch composition. We chose an explicit decoder `q(k^O | z)` over an information-bottleneck term because a decoder gives a directly checkable identifiability condition (observed joints must be recoverable), whereas an IB term only bounds mutual information without guaranteeing recoverability, accepting the cost that the decoder adds parameters and must be dropped at deployment. A domain expert would not describe this as a variant of DexWAM's post-training recipe (multi-view adaptation, random wrist-view dropout, RTC) because those are input-augmentation and execution-smoothing strategies applied to the action head, whereas IR-Latent constrains the latent state itself via a nuisance-group invariance and a recoverability decoder — a different object being regularized with a different signal.

**Why it measures what we claim.** The invariance penalty `L_inv` measures *identifiability of the latent under partial observation* because the assumption that the masking operation is a nuisance group action on the input — i.e., that the true hand configuration is unchanged by which fingers are observed — makes the two encodings `z_t` and `z_t^M` equal in distribution iff `z` depends only on observable evidence; this assumption fails when the occluded fingers carry task-relevant information (e.g., a grasp that requires the thumb to be visible), in which case `L_inv` reflects a loss of genuinely useful signal rather than ambiguity. The cross-view InfoNCE term `L_cons` measures *cross-view consistency of the latent* because the assumption that the wrist view and the third-person view are conditionally independent given the hand state makes episode-matched positives the only consistent pairing; this assumption fails when the wrist camera is itself occluded by the hand, in which case `L_cons` reflects camera geometry rather than state consistency. The decoder term `L_id` measures *recoverability of observed hand evidence from `z`* because the assumption that the observed keypoints are a deterministic function of the true hand state plus bounded noise makes a low reconstruction loss equivalent to `z` being a sufficient statistic; this assumption fails when the keypoint estimator is systematically biased (e.g., depth ambiguity), in which case `L_id` reflects the estimator's bias rather than the latent's sufficiency.

## Contribution

['An identifiability-regularized latent training procedure (IR-Latent) for egocentric dexterous world-action models that combines a nuisance-group invariance penalty over finger-occlusion masks, a cross-view contrastive consistency term, and an observed-joint recoverability decoder on the latent state.', 'A design principle: regularizing the retargeted latent state — rather than the action head — under partial observation is what makes downstream tracking error attributable to observable evidence, and this is testable by comparing latent-space vs. action-space regularization under matched occlusion.', 'An occlusion-stratified evaluation protocol for egocentric dexterous manipulation that reports tracking error as a function of observed-finger fraction, isolating retargeting ambiguity from controller error.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Egocentric human data with occlusion splits (synthetic masks, p=0.3 per joint) | Matches noisy, partially observed deployment condition |
| Primary metric | Success rate on occlusion-heavy subset (≥3 fingers occluded) | Directly tests latent sufficiency under missing fingers |
| Baseline | DexWAM | Tests whether latent regularization beats augmentation-only recipe |
| Baseline | VTDexManip-style vision-tactile RL | Tests whether added sensing substitutes for latent structure |
| Baseline | DexTrack tracking controller | Tests whether tracking demos substitute for latent identifiability |
| Ablation-of-ours | IR-Latent without L_inv | Isolates the nuisance-invariance contribution |
| Ablation-of-ours | IR-Latent without L_id | Isolates the identifiability-decoder contribution |
| Ablation-of-ours | IR-Latent without L_cons | Isolates the cross-view consistency contribution |
| Diagnostic probe | Held-out occluded-joint decoder on z (accuracy) | Separates ambiguity-removal from signal-discard |

### Why this setup validates the claim

The central claim is that constraining the latent `z` to be invariant to finger occlusion, cross-view consistent, and decodable to observed joints yields a more reliable action policy than DexWAM's input-augmentation and execution-smoothing recipe. DexWAM is the right primary baseline because it shares our data and world-action architecture, so any gain isolates the latent constraints rather than the pretraining corpus. The VTDexManip-style baseline tests the competing hypothesis that extra modality (touch) substitutes for latent identifiability, while DexTrack tests whether reference-trajectory supervision removes the need for it. The ablation (dropping `L_inv`) is essential: if the gain persists without it, our causal story about masking-invariance is wrong and the effect is attributable to `L_cons` or `L_id`. The additional ablations (without `L_id`, without `L_cons`) further isolate each term's contribution. The diagnostic probe (held-out occluded-joint decoder on `z`) directly measures whether `L_inv` removes ambiguity or discards predictive information: if probe accuracy on occluded joints drops significantly when `L_inv` is active, the invariance is discarding signal; if it stays high, the invariance is removing only ambiguity. Success rate on the occlusion-heavy subset is the correct metric because our predicted failure mode is precisely that baselines degrade when fingers are unobserved; a metric averaged over all splits would dilute exactly the signal the claim predicts.

### Expected outcome and causal chain

**vs. DexWAM** — On a case where the thumb is occluded during a grasp, DexWAM's wrist-view dropout augmentation leaves the latent free to encode whichever fingers happen to be visible, so its action head commits to a grasp pose that the hidden thumb cannot realize and the object slips. Our method instead forces `z_t` and `z_t^M` together via `L_inv`, so the latent encodes only occlusion-stable evidence and the action head produces a grasp that tolerates the hidden finger; we expect a noticeable success-rate gap concentrated on occlusion-heavy splits with near-parity on fully observed splits. The diagnostic probe will show whether this gap comes from ambiguity removal (probe accuracy on occluded joints remains high) or signal discard (probe accuracy drops).

**vs. VTDexManip-style vision-tactile RL** — On a case where binary tactile contact is sparse and the finger is visually occluded, the tactile-augmented baseline receives no informative contact signal at the moment of decision and its policy reverts to the visual prior, producing premature closure. Our method instead keeps `z_t` a sufficient statistic of observable hand evidence through `L_id`, so the action head still has a well-constrained estimate of hand configuration even without contact; we expect our gain to appear on occluded-contact tasks while the tactile baseline retains an edge on tasks with dense contact, giving a crossover pattern rather than uniform dominance.

**vs. DexTrack** — On a case where the human reference is noisy and the corresponding finger is unobserved, DexTrack's tracking controller follows the reference trajectory into a configuration that the partial observation cannot support, producing jitter or a failed regrasp. Our method instead uses `L_cons` to tie `z_t` to episode-consistent cross-view structure, so the latent does not chase a single noisy reference and the action chunk stays smooth; we expect a moderate gap on noisy-reference, occlusion-heavy episodes and parity where references are clean and fully observed.

### What would falsify this idea

If the gain over DexWAM is uniform across occlusion-heavy and fully observed splits rather than concentrated where fingers are unobserved, the masking-invariance mechanism is not the cause. If removing `L_inv` leaves success unchanged while removing `L_id` collapses performance, the claimed identifiability story is wrong and the decoder alone explains the result. If the diagnostic probe shows that `L_inv` significantly reduces accuracy on occluded joints, then the invariance is discarding task-relevant signal rather than removing ambiguity, falsifying the nuisance-group assumption.

## References

1. DexWAM: Learning General Dexterous World Action Model from Egocentric Human Data
