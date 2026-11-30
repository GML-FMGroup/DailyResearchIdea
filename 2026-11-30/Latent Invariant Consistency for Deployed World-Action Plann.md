# Latent Invariant Consistency for Deployed World-Action Planners

## Motivation

Deployed world-action planners such as EponaX compress the full predictive backbone into a trajectory-only pathway at inference, but nothing in that pipeline certifies that the compact action latent still carries the geometric and semantic structure the backbone was trained to predict; the discard step is unverified. This is a field-level pattern, not a one-off: Diffusion Planner and CarPlanner likewise optimize a single planning objective while treating the auxiliary predictive representation as training-time scaffolding whose invariants are assumed—never measured—to survive into the deployed pathway. The root cause is structural: consistency between the training-time backbone and the deployed latent is never made an explicit optimization target, so any drift is invisible until it shows as a planning error, and no deployment-time signal exists to detect it.

## Key Insight

The geometry and semantics predicted by the world-action backbone form a set of invariants that can be made a training-time contrastive target between the backbone representation and the action-conditioned latent, turning an untested transfer assumption into an explicitly enforced and deployment-checkable property.

## Method

**What it is.** LIC (Latent Invariant Consistency) is a training objective plus a deployment-time monitor for EponaX-style world-action planners. Inputs: the backbone's future-geometry/semantics predictive features and the compact trajectory latent produced along the deployment pathway. Outputs: an invariant-consistency loss used during training, and a scalar drift score at inference from a lightweight checker trained on the same objective.

**Load-bearing assumption (stated explicitly).** LIC assumes that same-scene backbone features `u` and deployment-latent features `v` share a scene-specific geometric/semantic invariant that dominates the contrastive objective, so that pulling `u` and `v` together forces the compact trajectory latent to retain the future-geometry/semantics the backbone predicts rather than merely encoding scene identity. This assumption is load-bearing: if the contrastive objective is satisfied by a shared scene-ID code that carries zero future geometry, the method fails. The construction below is designed to make this assumption testable rather than assumed: positives are same-scene pairs under geometry/semantics-preserving augmentations, and negatives are counterfactual scene perturbations that differ only in the invariant of interest, so that scene identity is held constant across the contrastive decision.

**How it works.**

```pseudocode
# Phase 1: training
for batch in loader:                      # 35K-hour driving corpus
    h_backbone = backbone(multiview, nav) # full predictive representation
    z_traj     = traj_encoder(multiview, nav)  # deployment-pathway latent
    f_geo, f_sem = predict_heads(h_backbone)   # future geometry, semantics
    # project both to shared invariant space
    u = proj_b(h_backbone)                # dim 256, 2-layer MLP (256->256, GeLU)
    v = proj_z(z_traj)                    # dim 256, 2-layer MLP (256->256, GeLU)
    # invariant-specific contrastive construction:
    #   positives: same scene, geometry/semantics-preserving augmentations
    #     (view dropout p=0.2, calibrated surround perturbation sigma=0.05m,
    #      navigation-route rephrasing via synonym substitution p=0.3)
    #   negatives: counterfactual scene perturbations that differ only in the
    #     invariant of interest (lane-shift 0.5m, agent-permutation, maneuver-flip)
    L_inv = InfoNCE(u, v; tau=0.07, negatives=counterfactual_perturbations)
    L_plan = planning_loss(z_traj, gt_traj)
    L_geo  = geo_recon_loss(f_geo, gt_geo)
    L_sem  = sem_recon_loss(f_sem, gt_sem)
    L = L_plan + lambda_inv*L_inv + lambda_geo*L_geo + lambda_sem*L_sem  # lambda_inv=0.5
    update all params

# Phase 2: lightweight invariant checker (trained jointly, frozen at deploy)
checker = MLP(256 -> 64 -> 1)           # 2-layer MLP, hidden=64, GeLU, sigmoid output
# trained with contrastive pairs: consistent=1 (same-scene augmented pairs),
# drifted pairs (counterfactual perturbations)=0

# Phase 3: inference monitor
z_traj = traj_encoder(multiview, nav)
v = proj_z(z_traj)
s = checker(v)                          # drift score in [0,1]
if s < threshold (0.5): flag drift; fall back to conservative rule planner
else: execute trajectory from z_traj
```

**Why this design.** We chose a contrastive InfoNCE objective over a direct regression (MSE) between backbone and latent features because the backbone's predictive features are high-dimensional and multi-modal (geometry and semantics live on different manifolds), and MSE would collapse them to a mean prediction that erases exactly the multi-modality a planner needs; the cost is that InfoNCE needs in-batch negatives and a temperature, which we fix at tau=0.07 following standard practice. We chose to train the checker jointly with the contrastive objective rather than post-hoc because a post-hoc checker would be calibrated to a frozen latent distribution that shifts as training proceeds, accepting the cost that the checker's training signal is entangled with the main loss and must be validated on held-out scenes. We chose a lightweight MLP checker over a full backbone re-run at inference because deployment compute is the binding constraint EponaX was designed around, accepting the cost that the checker can only detect drift the contrastive space exposes, not arbitrary failures. Unlike a generic auxiliary-consistency regularizer, LIC makes the backbone-to-latent transfer itself the object of a contrastive invariant target and pairs it with a deployment-time detector, so a domain expert would not describe it as a variant of standard auxiliary losses.

**Why it measures what we claim.** The InfoNCE loss L_inv measures invariant preservation between the backbone representation and the deployed latent because the assumption is that same-scene backbone and latent features are positive pairs whose shared geometry/semantics dominate the contrastive objective; this assumption fails when a scene contains multiple plausible futures (e.g., an intersection with two valid maneuvers), in which case L_inv reflects scene-level identity rather than the specific geometric/semantic invariants the planner needs. The checker score s measures deployment-time drift because the assumption is that the checker's negative pairs (permuted/augmented features) cover the drift modes that occur at inference; this assumption fails when real drift arises from distribution shift not represented in the negative set, in which case s reflects familiarity with the training distribution rather than geometric/semantic consistency. The planning loss L_plan measures trajectory quality under the standard EponaX objective; it is not claimed to measure invariant preservation, which is why L_inv and the checker are separate quantities.

## Contribution

(1) A contrastive invariant-consistency objective that explicitly aligns the deployed trajectory latent with the world-action backbone's geometric and semantic predictive features, making the training-to-deployment transfer an enforced target rather than an assumption. (2) A lightweight latent-invariant checker trained on the same contrastive pairs that provides a deployment-time drift score, giving the first explicit monitor for the representation-discard step in world-action planners. (3) A design principle—invariant preservation as a first-class, monitored property of compressed action pathways—demonstrated on an EponaX-style planner.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | EponaX 35K-hour corpus + NAVSIM v1 | Matches deployment regime and held-out planning benchmark. |
| Primary metric | PDMS on NAVSIM v1 | Closed-loop planning quality, the claimed target. |
| Baseline | EponaX (no LIC) | Isolates the contribution of the invariant objective. |
| Baseline | Diffusion Planner | Tests whether LIC beats multimodal generative planning. |
| Baseline | CarPlanner (RL) | Tests whether LIC beats RL trajectory planning. |
| Ablation-of-ours | LIC without checker | Separates training-time invariance from monitor gains. |
| Ablation-of-ours | LIC with scene-identity InfoNCE (standard in-batch negatives) | Tests whether invariant-specific negatives are necessary. |
| Probe control | Linear probe from v to ground-truth future geometry and semantics | Directly measures what the aligned latent encodes. |
| Probe control | Scene-identity probe from v | Control: LIC should not raise identity probe accuracy. |
| Calibration | Checker AUROC against ground-truth planning failures on held-out real drift | Validates the deployment monitor. |

### Why this setup validates the claim

The central claim is that forcing the deployment-pathway trajectory latent to be contrastively invariant to the backbone's future-geometry/semantics features yields a latent that is both better for planning and auditable at deployment. NAVSIM v1 PDMS is the right metric because it scores closed-loop driving success, not open-loop imitation, so any gain must come from the latent actually carrying the invariants into action; an auxiliary loss that only improves representation similarity without improving closed-loop behavior would show up as a flat PDMS line. The unmodified EponaX baseline tests the pure sub-claim that LIC's invariant objective improves the deployed planner; Diffusion Planner tests whether contrastive invariant transfer is competitive with a strong multimodal generative planner that models future behavior explicitly; CarPlanner tests whether LIC's training-time signal can rival large-scale RL trajectory optimization. The LIC-without-checker ablation is the decisive control: if the gain only appears when the monitor is active, then LIC is acting as a safety filter rather than improving the latent, which would refute the representation claim. The scene-identity InfoNCE ablation tests whether the invariant-specific negative construction is necessary: if plain in-batch negatives yield the same PDMS gain, then LIC's mechanism is scene-identity contrastive, not invariant preservation, and the load-bearing assumption is false. The linear probes directly test what the aligned latent encodes: if LIC raises geometry/semantics probe accuracy but not scene-identity probe accuracy, the invariant claim is grounded in measurement rather than assertion. The checker AUROC calibration against real planning failures tests whether the deployment monitor detects actual drift, not just synthetic permutations. Together, a PDMS improvement over EponaX that survives the no-checker ablation, plus competitive or better PDMS against both external planners, plus the probe and calibration controls, is a falsifiable test of the whole design.

### Expected outcome and causal chain

**vs. EponaX (no LIC)** — On a case where the deployment pathway compresses a multi-view scene into a trajectory latent that drops long-horizon geometry cues, the baseline produces trajectories that are locally smooth but commit late to lane changes and merge points because its latent is trained only by planning loss and has no pressure to retain backbone invariants. Our method instead aligns the latent with the backbone's future-geometry/semantics via InfoNCE with invariant-specific negatives, so the latent retains the cues that determine maneuver timing, and we expect a visible PDMS gain concentrated on merge/intersection scenes with parity on simple straight-road scenes. The linear probe from v to future geometry/semantics should show higher accuracy after LIC, while the scene-identity probe should remain flat, confirming the gain is not scene-ID coding.

**vs. Diffusion Planner** — On a case where multiple plausible futures exist at an intersection, the baseline samples multimodal trajectories but its score guidance must trade off safety and progress per-sample, occasionally selecting an over-conservative or oscillating plan because its multimodality is not anchored to a scene-specific invariant. Our method instead constrains the deployed latent to the same invariant space as the backbone's predictive features, so the trajectory hypothesis is tied to the scene's actual geometry and semantics, and we expect comparable overall PDMS with a narrower gap on interactive, multi-agent subsets.

**vs. CarPlanner (RL)** — On a case where RL training has seen sparse reward coverage, the baseline's auto-regressive policy produces temporally consistent but suboptimal trajectories because its consistency is enforced across time steps rather than against scene-level predictive invariants. Our method instead anchors each latent to the backbone's geometry/semantics, giving a scene-grounded signal that does not depend on reward density, and we expect a modest but consistent PDMS edge on rare long-tail scenarios with near-parity on common ones.

**vs. LIC with scene-identity InfoNCE (ablation)** — On a case where the contrastive objective is satisfied by a shared scene-ID code, the ablation produces a latent that discriminates scenes but carries no future geometry, so its PDMS gain over EponaX is either absent or uniform across scene subsets. Our method's invariant-specific negatives force the contrastive decision to depend on geometry/semantics rather than scene identity, so we expect the ablation to show a smaller or non-concentrated PDMS gain and lower geometry/semantics probe accuracy, confirming the load-bearing assumption.

**Checker calibration** — On held-out real drift (distribution shift from the training corpus), the checker's AUROC against ground-truth planning failures should be above 0.7; if it is near 0.5, the checker reflects training-distribution familiarity rather than geometric/semantic consistency, and the deployment monitor claim fails.

### What would falsify this idea

If the PDMS gain over EponaX disappears once the checker is removed, or if gains are uniform across all scene subsets rather than concentrated on the long-horizon and interactive cases where the latent is predicted to lose invariants, or if the scene-identity InfoNCE ablation matches LIC's PDMS gain, or if LIC raises scene-identity probe accuracy as much as geometry/semantics probe accuracy, then LIC is not improving the deployed representation and the central claim is wrong.

## References

1. EponaX: Recipes for Training and Deploying World-Action Models in the Real World
