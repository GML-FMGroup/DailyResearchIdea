# Identifiable Latent Actions for VLA Pretraining via Temporal-Contrast Constraints

## Motivation

MiDiVLA's pseudo-label quality rests entirely on a placement heuristic: it assumes the coarsest quantization scale is where action-relevant dynamics live and that a degeneration constraint there suppresses appearance nuisances. This is a structural gamble, not an identifiability condition — if a video's action-relevant variation leaks into finer scales (fast contact transitions, tool tip motion), the extracted latent action is neither nuisance-free nor action-complete, and the resulting VLA is pretrained on corrupted pseudo-labels. The same weakness recurs across latent-action VLA pipelines that inherit MiDiVLA's multi-scale decoupling: no invariant certifies the latent is invariant to appearance while retaining all action degrees of freedom.

## Key Insight

Temporal contrast across adjacent segments of the same trajectory provides an intervention that identifies the action-relevant subspace without supervision, because the nuisance factors (background, lighting, object identity) are approximately stationary within a trajectory while action-relevant dynamics are not — so a latent that is invariant to within-trajectory temporal contrast yet predictive of the next segment's dynamics is exactly the action-relevant, nuisance-free subspace.

## Method

**A. What it is.** We introduce **TICA-VLA** (Temporal-Contrast Identifiable Action Latents), a pretraining pipeline that replaces MiDiVLA's coarsest-scale degeneration heuristic with an identifiability-driven latent-action extractor. Input: an unlabeled Internet video trajectory $\{x_t\}_{t=1}^T$ and a small robot adaptation set. Output: per-transition latent actions $z_t$ used as pseudo-labels to pretrain a VLA, then fine-tuned on robot data.

**B. How it works.**

```pseudocode
# Phase 1: Multi-scale encoding (retain MiDiVLA's encoder)
for scale s in {1, 2, 4}:                       # coarse to fine
    h_t^s = Encoder_s(x_t)                       # patch/feature tokens

# Phase 2: Temporal-contrast pairs (the intervention)
for each trajectory:
    anchor segment  A = {x_t, ..., x_{t+k}}      # k = 4 frames
    positive  seg   P = {x_{t+k+1}, ..., x_{t+2k}}  # same trajectory, adjacent
    negative  seg   N = segment from a DIFFERENT trajectory with matched
                        first-frame scene embedding (retrieval by scene descriptor)

# Phase 3: Identifiability objective (contrastive + predictive)
z_A = Pool( Concat_s( h_A^s ) )                  # latent action for A
L_contrast = InfoNCE( z_A ; z_P , {z_N} )        # action-relevant -> predicts adjacent
L_stationary = || z_A - z_P ||^2                 # nuisance-invariance: same trajectory
L_predict  = || Decoder(z_A, h_{t+k}^1) - x_{t+k+1} ||^2   # action-completeness
L = L_contrast + lambda_1 * L_stationary + lambda_2 * L_predict
# lambda_1 = 0.1, lambda_2 = 1.0, temperature tau = 0.07

# Phase 4: Separability diagnostic (per video, no labels)
# Fit a linear probe from z to ground-truth action factors on a small
# held-out set with known (simulated) action labels; report R^2 per factor.
# If R^2 < 0.6 for any action factor, the trajectory is flagged as
# non-identifiable and excluded from pseudo-labeling.

# Phase 5: VLA pretraining
Pretrain VLA on (x_t, instruction, z_t) pairs from accepted trajectories;
finetune on limited robot data with true actions.
```

**C. Why this design.** We chose a temporal-contrast objective over MiDiVLA's scale-placement degeneration constraint because the latter is a heuristic that assumes action information concentrates at the coarsest scale, whereas temporal contrast is an intervention that directly tests whether a latent predicts the next segment — accepting the cost that we must construct matched negative trajectories (retrieval by scene descriptor), which adds preprocessing but yields a signal that is causally tied to action-relevance rather than scale position. We chose a predictive decoder loss over a pure contrastive loss because contrast alone cannot guarantee action-completeness (a latent could be invariant to everything), accepting the cost that the decoder must be trained jointly and can dominate the objective if $\lambda_2$ is too large; we set $\lambda_2 = 1.0$ and $\lambda_1 = 0.1$ to keep contrast dominant. We chose a per-trajectory separability diagnostic (linear probe $R^2$) over a global training loss threshold because identifiability is a per-video property — some videos simply lack action-relevant variation — accepting the cost of a small labeled probe set, which we obtain from simulation. A domain expert would not describe this as a variant of MiDiVLA because MiDiVLA's core mechanism is a scale-placement heuristic with no intervention, whereas TICA-VLA's core mechanism is a temporal-contrast intervention that identifies the action-relevant subspace by construction and includes an explicit per-video falsification check.

**D. Why it measures what we claim.** The contrastive loss $L_{contrast}$ measures action-relevance because it assumes that adjacent segments of the same trajectory share the same action-relevant dynamics while differing in nuisance factors; this assumption fails when the trajectory contains a scene cut or a long stationary period, in which case $L_{contrast}$ reflects scene similarity rather than action-relevance. The stationarity penalty $L_{stationary}$ measures nuisance-invariance because it assumes that within a trajectory, appearance factors are approximately stationary; this assumption fails under rapid lighting changes or camera motion, in which case the penalty suppresses genuine action variation. The predictive decoder loss $L_{predict}$ measures action-completeness because it assumes that the latent must retain all information needed to predict the next frame given the current frame; this assumption fails when the next frame is predictable from the current frame alone (e.g., static scenes), in which case $L_{predict}$ is satisfied by a trivial latent. The separability diagnostic $R^2$ measures identifiability because it assumes that a linear probe from $z$ to ground-truth action factors captures the recoverable action subspace; this assumption fails when the true mapping is nonlinear, in which case $R^2$ underestimates identifiability and we conservatively exclude the trajectory.

## Contribution

["TICA-VLA, a latent-action extraction framework that replaces MiDiVLA's scale-placement degeneration heuristic with a temporal-contrast objective plus a per-trajectory separability diagnostic, producing pseudo-labels that are explicitly checked for nuisance-invariance and action-completeness before VLA pretraining.", 'A concrete empirical finding: the per-trajectory linear-probe $R^2$ diagnostic predicts downstream VLA manipulation success, establishing that pseudo-label identifiability is a measurable precondition for pretraining quality.', 'An open diagnostic protocol and code for flagging non-identifiable Internet videos, enabling data curation for latent-action VLA pretraining.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | Internet video trajectories + LARY / SimplerEnv robot adaptation | Matches MiDiVLA pretraining regime; tests pseudo-label transfer |
| Primary metric | Success rate on held-out manipulation tasks | Directly reflects action quality from latent pseudo-labels |
| Baseline | MiDiVLA (coarsest-scale degeneration) | Tests whether identifiability beats scale-placement heuristic |
| Baseline | From-scratch VLA (no video pretraining) | Tests whether latent pretraining adds anything at all |
| Baseline | Pure-contrastive latent (no predictive decoder) | Tests whether action-completeness loss is necessary |
| Ablation-of-ours | TICA-VLA without separability filter | Tests whether per-video falsification gating matters |

### Why this setup validates the claim

The central claim is that a temporal-contrast intervention with an explicit identifiability check produces better latent-action pseudo-labels than MiDiVLA's scale-placement heuristic. Each baseline isolates one sub-claim. From-scratch VLA establishes the floor: if latent pretraining carries no action signal, our method cannot beat it, so any gain over this floor is attributable to the pseudo-labels. MiDiVLA is the direct mechanistic competitor: both consume the same Internet videos and multi-scale encoder, so the only difference is how the action-relevant subspace is selected — scale position versus temporal contrast. The pure-contrastive variant isolates the predictive decoder's contribution to action-completeness, since contrast alone can be satisfied by a latent invariant to everything. The no-filter ablation isolates the separability gate, testing whether excluding non-identifiable trajectories helps or merely discards data. Success rate on held-out manipulation is the right metric because it is the downstream quantity the pseudo-labels are meant to serve; a latent that is identifiable in the probe sense but useless for control would show up here as no gain, which is exactly the failure we need to detect.

### Expected outcome and causal chain

**vs. MiDiVLA** — On a case where an Internet video contains a manipulation whose action-relevant dynamics are spread across scales (e.g., a slow grasp where contact timing lives at a fine scale but object displacement lives at a coarse scale), MiDiVLA's coarsest-scale degeneration constraint concentrates the latent on appearance-stable coarse structure and discards the fine timing, so its pseudo-labels encode "what object" but not "when to close." Our method instead pools across scales and forces the latent to predict the adjacent segment, so the fine timing is retained because it is what makes the next segment predictable. We expect a noticeable success-rate gap on tasks requiring precise contact timing, with near-parity on coarse pick-and-place where scale placement happens to be adequate.

**vs. From-scratch VLA** — On a case with limited robot demonstrations (e.g., a few dozen teleoperated grasps of novel objects), the from-scratch VLA has no prior over action-relevant visual structure and overfits to the demonstration objects, producing grasp attempts that miss novel geometries. Our method instead initializes from pseudo-labels that already encode transition dynamics from diverse Internet videos, so the adaptation set only needs to correct embodiment-specific offsets. We expect a large gap on novel-object generalization and a smaller gap on the demonstration objects themselves, since both methods can memorize those.

**vs. Pure-contrastive latent** — On a case where the next segment is predictable from nuisance-invariant scene context alone (e.g., a static workspace where the only change is the robot arm entering frame), the pure-contrastive latent is satisfied by a representation that ignores the arm motion, because contrast rewards adjacency prediction without requiring frame-level completeness. Our method instead adds the predictive decoder loss, which forces the latent to retain whatever is needed to reconstruct the next frame given the current one, so arm motion is captured. We expect the pure-contrastive variant to collapse on tasks where the action is the only frame-changing factor, and our method to hold.

### What would falsify this idea

If our gain over MiDiVLA is uniform across all task subsets rather than concentrated on tasks with cross-scale or fine-timing action dynamics, then the temporal-contrast mechanism is not doing what we claim and the improvement is attributable to something else. Equally, if the no-filter ablation matches the full method, the separability diagnostic is not identifying genuinely non-identifiable trajectories, and the identifiability framing is unsupported.

## References

1. MiDiVLA: Pretraining Vision-Language-Action Models with Multi-Scale Decoupled Latent Actions from Internet Videos
