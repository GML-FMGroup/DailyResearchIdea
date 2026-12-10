# Sub-Task Compositional Latents for Robot Control

## Motivation

Across the visual-representation-for-control literature, every branch trains a monolithic latent on full-task data and assumes it will transfer across sub-task boundaries without an explicit compositional structure: GEVRM's internal embeddings, ReViWo's view-invariant representation, MCR's manipulation-centric encoder, and VR4WAM's Feature-Forced representation latent are all fit to whole-task trajectories. The structural root cause is that no mechanism enforces or tests that the latent of a composite task equals the composition of its sub-task latents, so recomposition across boundaries is never validated and any drift at a boundary is silently absorbed into downstream policy error. VR4WAM in particular shows representation latents are the better state space but never probes whether that state factorizes over sub-tasks, leaving compositionality an untested assumption.

## Key Insight

A representation latent is compositional exactly when recomposing per-sub-task latents along a shared boundary state reconstructs the composite-task latent, and this closure condition can be imposed as a training constraint rather than hoped for as an emergent property.

## Method

**What it is.** COLA (Compositional Latent Alignment) takes a pretrained visual encoder's representation latent $z_t$ and a sub-task segmentation of each demonstration, and outputs a structured latent $(s_t, r_t)$ — a sub-task-invariant component $s_t$ and a sub-task-specific residual $r_t$ — plus a trained closure constraint that makes recomposition across sub-task boundaries preserve task-relevant state.

**Load-bearing assumption (stated explicitly).** The method assumes that a sub-task boundary is a well-defined, identifiable point at which the latent factorizes into a sub-task-invariant component $s$ and a sub-task-specific residual $r$, such that recomposing $s$ from the pre-boundary frame with $r$ from the post-boundary frame reconstructs the true post-boundary latent/observation — i.e., that the invariant/specific split is identifiable from boundary-conditioned data alone. This assumption is not taken for granted: it is made testable by (i) constructing matched boundary pairs that differ only in sub-task label (same pose, viewpoint, lighting) to define $L_{comp}$ and $L_{inv}$, and (ii) replacing the image-space closure residual with a latent-space closure checked against a held-out decoder, so the split is identified by controlled variation rather than assumed from boundary conditioning.

**How it works.**

```pseudocode
Input: encoder f_theta (from VR4WAM-style representation latent), demos D
       each = (o_1..o_T, a_1..a_T, sub-task labels k_1..k_T)
       matched boundary pairs M = {(b, b')} where b and b' differ ONLY in sub-task label
       (same pose, viewpoint, lighting), constructed by pairing frames from different
       demonstrations that share the same ground-truth joint configuration but different k.
Output: structured latent (s_t, r_t); closure-regularized encoder

1. Encode: z_t = f_theta(o_t)                       # 256-d, frozen init
2. Split:  s_t = g_phi(z_t, k_t)  (sub-task-invariant head, 128-d)
           r_t = h_psi(z_t, k_t)  (sub-task-specific head, 128-d)
           z_t ~= [s_t ; r_t]  reconstructed by decoder d_omega(z_t)
3. Compositional contrastive loss (sub-task boundaries, using matched pairs M):
   for each matched pair (b, b') in M:
       z_b^comp = compose(s_b, r_{b'})   # invariant from b, specific from b'
       L_comp = InfoNCE( z_b^comp, z_{b'} )  # positive = true post-boundary latent
                + InfoNCE( z_b^comp, z_b )     # negative = pre-boundary latent
4. Closure rule (recomposition preserves state, latent-space checked against held-out decoder):
   L_close = || d_omega^heldout([s_b ; r_{b'}]) - z_{b'} ||^2
             weighted by w_close = 1.0
   where d_omega^heldout is a decoder trained on a held-out split of demonstrations
   (not updated during COLA training) to prevent the trivial collapse where s and r
   are redefined to make any composition match.
5. Invariance pressure on s (using matched pairs M):
   L_inv = || s_b - s_{b'} ||^2 / || s_b ||^2,
   weighted by w_inv = 0.1
6. Total: L = L_comp + w_close * L_close + w_inv * L_inv + L_recon
   Adam, lr=1e-4, batch=256, tau=0.07 for InfoNCE, 200 epochs
7. Downstream: freeze (s, r), train world model + policy as in VR4WAM
```

**Why this design.** We chose a boundary-anchored contrastive loss over a global disentanglement objective because the boundary is the only place where sub-task identity actually changes, so it is the only place where the invariant/specific split is identifiable from data, accepting the cost that boundaries must be labeled or detected. We chose to enforce closure through a latent-space reconstruction of the post-boundary latent checked against a held-out decoder rather than through an image-space equality, because the held-out decoder ties the composition to observable state without allowing the trivial collapse where $s$ and $r$ are redefined to make any composition match, accepting the cost of a held-out decoder. We chose a frozen pretrained encoder from the VR4WAM representation-latent family rather than training from scratch, because the controlled study already established representation latents as the better state space, accepting dependence on that pretraining scale. A domain expert would not describe this as a variant of VR4WAM's Feature Forcing: Feature Forcing aligns one latent to a second space as a training target, whereas COLA imposes a closure constraint across sub-task boundaries that Feature Forcing has no notion of, and it is not a disentanglement head because the split is identified by boundary conditioning rather than asserted as statistical independence.

**Why it measures what we claim.** The compositional contrastive loss $L_{comp}$ measures cross-boundary compositional consistency because it assumes that the true post-boundary latent is the unique positive that a valid recomposition must match; this assumption fails when two sub-tasks share overlapping visual state (e.g., the arm resting in the same pose), in which case the loss reflects visual similarity rather than compositional validity. The closure residual $L_{close}$ measures whether recomposition preserves task-relevant state because it assumes the held-out decoder's reconstruction error is monotone in state information lost at the boundary; this assumption fails when the held-out decoder is under-trained on rare post-boundary observations, in which case the residual reflects decoder capacity rather than state preservation. The invariance penalty $L_{inv}$ measures sub-task invariance of $s$ because it assumes matched boundary pairs differ mainly in sub-task identity; this fails when matched pairs also differ in viewpoint or lighting, in which case $L_{inv}$ reflects nuisance robustness rather than invariance.

## Contribution

['A compositional latent training framework (COLA) that introduces a boundary-anchored compositional contrastive loss and a reconstruction-based closure rule enforcing that recomposition across sub-task boundaries preserves task-relevant state.', 'An empirical design principle: sub-task-invariant and sub-task-specific components are identifiable from boundary-conditioned data alone, without a disentanglement objective, and closure in observation space is what prevents compositional collapse.', 'A compositional generalization benchmark protocol that evaluates representation latents on held-out sub-task orderings and boundary perturbations, complementing standard full-task evaluation.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | RoboTwin manipulation suite (Phase 1); RoboCasa added in Phase 2 | Matches VR4WAM benchmarks; has sub-task structure. |
| Primary metric | Success rate on sub-task-boundary-crossing tasks | Directly probes compositional state preservation. |
| Baseline | VR4WAM Feature-Forcing latent | Strongest representation-latent recipe; no boundary structure. |
| Baseline | MCR manipulation-centric encoder | Dynamics-aware but no sub-task decomposition. |
| Baseline | ReViWo view-invariant representation | Robust to nuisance, not to sub-task shifts. |
| Ablation-of-ours | COLA without closure loss (L_comp + L_inv only) | Isolates closure's contribution to state preservation. |
| Ablation-of-ours | COLA with boundary-agnostic split (k_t removed from g_phi and h_psi) | Isolates boundary conditioning from generic invariant/specific decomposition. |
| Ablation-of-ours | COLA with closure as post-hoc regularizer on frozen VR4WAM latent | Tests whether closure is a general add-on without retraining. |
| Probe | Synthetic arm with ground-truth joint configuration at seam | Measures correlation between L_close residual and ground-truth state error. |

### Why this setup validates the claim

The central claim is that boundary-anchored compositional structure in the latent produces a state space that survives sub-task transitions, which VR4WAM-style representation latents and dynamics-centric encoders do not explicitly model. VR4WAM's Feature-Forcing baseline tests the sub-claim that a well-aligned single latent is insufficient: if COLA beats it specifically on boundary-crossing tasks but ties it on within-sub-task tasks, the gain is attributable to compositional structure rather than general representation quality. MCR tests whether dynamics supervision alone already supplies the missing information; if COLA still wins at boundaries, sub-task decomposition is doing work that proprioceptive-action alignment cannot. ReViWo tests whether the gain is merely nuisance robustness, since it already handles viewpoint disturbance; a COLA advantage concentrated on boundary cases rather than viewpoint-shifted cases would rule that out. The ablation without closure is the load-bearing test: removing the closure constraint keeps the contrastive and invariance pressures but drops the latent-space recomposition anchor, so if the ablation degrades toward baseline at boundaries, the closure term—not the split itself—is what preserves state. The boundary-agnostic split ablation tests whether boundary conditioning, not the generic invariant/specific decomposition, is what produces any gain. The post-hoc closure regularizer tests whether the mechanism is a general add-on that others can adopt without retraining from scratch. The synthetic probe with ground-truth joint configuration tests the monotonicity assumption of L_close empirically. The primary metric is success rate on tasks whose demonstrations contain labeled sub-task boundaries, because that is exactly the population where the predicted failure mode of all baselines occurs; a metric averaged over all tasks would dilute the diagnostic signal. Phase 1 is scoped to RoboTwin with the VR4WAM baseline and the closure ablation only, deferring MCR, ReViWo, and RoboCasa to Phase 2, so the load-bearing falsification test is run before the full comparison matrix.

### Expected outcome and causal chain

**vs. VR4WAM Feature-Forcing latent** — On a case where the policy must transition from reaching to grasping and the arm pose at the boundary is visually ambiguous, the baseline produces a latent that conflates pre- and post-boundary state because Feature Forcing aligns to a second space without any notion of sub-task identity, so its state estimate drifts across the seam. Our method instead recomposes the invariant component with the post-boundary residual and anchors it via closure to the observed post-boundary latent, so the transition is disambiguated by construction. We expect a noticeable success-rate gap concentrated on boundary-crossing task segments, with near-parity on single-sub-task segments.

**vs. MCR manipulation-centric encoder** — On a case where two sub-tasks share similar proprioceptive dynamics but differ in visual goal state, the baseline produces an embedding dominated by action-dynamics similarity because its contrastive loss aligns vision with state-action dynamics rather than with sub-task structure. Our method instead separates the sub-task-invariant component from the boundary-specific residual, so visually distinct but dynamically similar sub-tasks remain separable. We expect a moderate gap on tasks with high dynamics overlap between adjacent sub-tasks, and parity where adjacent sub-tasks already differ strongly in dynamics.

**vs. ReViWo view-invariant representation** — On a case where the camera is stable but the sub-task changes, the baseline produces a representation that is invariant to the wrong factor: it suppresses viewpoint variation while treating sub-task identity as part of the state to be preserved, so boundary transitions look like ordinary state evolution. Our method instead applies invariance pressure only to the sub-task-invariant head and forces the residual to carry boundary-specific information, so sub-task change is explicitly represented. We expect a clear gap on stable-camera boundary tasks and no advantage—possibly slight loss—under heavy camera shake, where ReViWo's design is better matched.

**vs. COLA without closure loss** — On a boundary-crossing task, the ablation keeps the contrastive and invariance pressures but drops the latent-space recomposition anchor, so the split is free to collapse in ways that make any composition match. Our method instead anchors recomposition to a held-out decoder, so the closure term—not the split itself—is what preserves state. We expect the ablation to degrade toward baseline at boundaries, confirming closure's contribution.

**vs. COLA with boundary-agnostic split** — On a boundary-crossing task, the ablation removes sub-task labels from the split heads, so the invariant/specific decomposition is not conditioned on boundary identity. Our method instead conditions the split on $k_t$, so boundary conditioning, not the generic decomposition, is what produces any gain. We expect the boundary-agnostic split to perform similarly to baseline, isolating the effect of boundary conditioning.

**vs. COLA with post-hoc closure regularizer** — On a boundary-crossing task, the ablation applies the closure constraint as a post-hoc regularizer on an already-trained VR4WAM latent, fine-tuning only the closure term. Our method instead trains the full structured latent from scratch. We expect the post-hoc regularizer to recover most of COLA's gain, demonstrating that the mechanism is a general add-on that others can adopt without retraining from scratch.

**vs. Synthetic probe** — On a simulated arm with ground-truth joint configuration at the seam, we measure the correlation between the L_close residual and ground-truth state error. Our method assumes the held-out decoder's reconstruction error is monotone in state information lost at the boundary. We expect a positive monotonic relationship, reporting it as an empirical curve rather than a claim.

### What would falsify this idea

If COLA's gain over VR4WAM Feature Forcing is uniform across within-sub-task and boundary-crossing segments rather than concentrated at boundaries, or if removing the closure loss leaves boundary performance unchanged, or if the boundary-agnostic split matches COLA's performance, then the compositional-closure mechanism is not what produces the effect and the central claim is wrong.

## References

1. Exploring Visual Representations for World-Action Models
