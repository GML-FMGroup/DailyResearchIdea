# Occlusion-Injective Trajectory Latents for End-to-End Driving via Contrastive Reconstruction

## Motivation

Across the current planner lineage — EponaX's compact multi-view world-action compression, Diffusion Planner's trajectory-score latent, and DiMA's distilled vision planner — every method assumes a fixed-dimension latent is a sufficient statistic for planning, yet none tests whether that latent remains injective (distinct futures map to distinct codes) when the surround observation is partially occluded or compressed. EponaX explicitly compresses calibrated surround observations into a compact multi-view representation and keeps only the trajectory pathway at deployment, so collisions of the latent under occlusion are silently absorbed into planning error rather than detected; this is a structural gap, not a tuning issue, because the training objective never places a constraint on the latent's separation of future trajectories.

## Key Insight

Injectivity of the trajectory latent under occlusion is a property that can be enforced by a contrastive reconstruction objective over occlusion-augmented observation pairs, and it is measurable at deployment as latent-trajectory mutual information, so latent collisions become a monitored quantity rather than an invisible assumption.

## Method

**What it is.** OITL (Occlusion-Injective Trajectory Latent) is a training-time regularizer plus a deployment-time probe for any world-action planner that maps a compressed surround observation $o$ to a trajectory latent $z$ and then to a future trajectory $\tau$. Inputs: paired clean/occluded observations $(o, o^{+})$ from the same scene, their ground-truth futures $(\tau, \tau^{+})$. Outputs: a planner whose latent $z$ separates distinct futures even under occlusion, plus a scalar $\hat{I}(z;\tau)$ reported at deployment.

**Load-bearing assumption (stated explicitly).** The paired contrastive and reconstruction objectives are only valid when the positive pair $(o, o^{+})$ shares the same ground-truth future. A random 20–40% contiguous occluder does not guarantee this: in occlusion-critical scenes the occluder is future-relevant by construction, so pulling $z$ and $z_\text{occ}$ together would train the latent to collapse distinct futures. We therefore make the invariance target conditional on future-preservation via a future-consistency gate, and we treat occlusion-critical pairs where the future changes as hard negatives rather than positives.

**How it works.**

```pseudocode
# Phase 1: paired occlusion augmentation with future-consistency gate
for each scene s with surround frames F and future tau:
    o      = compress(F)                      # EponaX-style multi-view compression
    F_occ  = mask(F, B)                       # B ~ random contiguous occluder, 20-40% area
    o_occ  = compress(F_occ)
    tau    = gt_future(s)
    # Future-consistency gate: check whether any logged agent trajectory
    # intersects the occluded region B within horizon H=3.0 s.
    future_changed = any(agent_traj(t) ∩ B for t in [0, H])
    if not future_changed:
        label = POSITIVE   # (o, o_occ) share future tau
    else:
        label = HARD_NEGATIVE  # occluder hides future-relevant agent; future differs

# Phase 2: latent + contrastive injectivity loss
z      = E_phi(o)                             # trajectory latent, dim d=64
z_occ  = E_phi(o_occ)
z_neg  = E_phi(o')  for o' from a DIFFERENT scene with ||tau' - tau||_traj > eps (eps=2.0 m)
tau_hat = D_psi(z)                             # trajectory decoder

L_plan   = ||tau_hat - tau||_1
# Reconstruction only on gated positives (future-preserving occlusions)
L_recon  = ||D_psi(z_occ) - tau||_1   if label == POSITIVE else 0
# Contrastive: positives are gated pairs; hard negatives are future-changed pairs
L_contra = -log( exp(sim(z, z_occ)/T) / [ exp(sim(z, z_occ)/T) + sum_j exp(sim(z, z_neg^j)/T) + sum_k exp(sim(z, z_hard_neg^k)/T) ] )
           # T=0.1, sim=cosine; z_hard_neg from future-changed pairs
# Margin-based injectivity: same-future latents closer than different-future latents
# Only applied to gated positives; future-changed pairs are pushed apart.
L_inj    = max(0, m - ||z - z_neg||_2 + ||z - z_occ||_2)   if label == POSITIVE
           else max(0, m - ||z - z_occ||_2 + ||z - z_neg||_2)  # hard negative: push apart
           # margin m=1.0
L        = L_plan + lambda_r*L_recon + lambda_c*L_contra + lambda_i*L_inj   # lambda_r=0.5, lambda_c=0.3, lambda_i=0.2

# Phase 3: deployment-time mutual-information probe
# collect N=512 (z, tau) pairs from the eval split; bin trajectories by k-means (K=16)
I_hat = sum_{k,z-bin} p(k, b) log( p(k,b) / (p(k) p(b)) )   # plug-in MI estimate
# flag if I_hat drops below I_ref (clean-observation reference) by > delta=0.05 nats
```

**Why this design.** We chose a *paired* contrastive objective over a single-view reconstruction loss because the paired design isolates the occlusion variable: the positive pair shares the future but not the observation, so the gradient that pushes $z$ and $z_\text{occ}$ together is exactly the gradient that removes occlusion sensitivity from the latent, accepting the cost that augmentation must be temporally consistent (we mask whole frames, not pixels, to keep this tractable). We chose a margin-based injectivity term $L_\text{inj}$ over a pure InfoNCE objective because InfoNCE only guarantees separation relative to sampled negatives and can leave distinct futures arbitrarily close when negatives are easy; the explicit margin forces a hard separation floor, accepting the cost that a poorly chosen $m$ can over-constrain the latent and hurt planning smoothness. We chose a plug-in k-means MI estimator over a learned MI neural estimator because the plug-in version is auditable and reproducible across planner variants, accepting the cost that it is biased downward for small $N$ (we report the clean-observation $I_\text{ref}$ as the reference so the bias cancels in the delta). A domain expert would not describe this as a variant of EponaX: EponaX's contribution is the *compression and world-action training recipe*, whereas OITL adds a constraint on the *geometry of the latent space under a specific perturbation* and a deployment-time measurement of that geometry — the mechanism is an identifiability constraint, not a representation recipe. The future-consistency gate is the concrete calibration that makes the invariance target conditional on future-preservation rather than assumed; without it, the objective would be minimized by discarding the discriminative signal exactly in the occlusion-critical scenes the method targets.

**Why it measures what we claim.** $L_\text{contra}$ measures occlusion-invariance of the trajectory latent because the assumption that the positive pair $(o,o^\text{occ})$ shares the same future is valid whenever the occluder does not cover the ego-relevant future-relevant region; this assumption fails when the occluder hides an oncoming vehicle that changes the future, in which case the loss pushes together latents that should be separated and reflects *apparent* invariance rather than true injectivity. $L_\text{inj}$ measures latent-trajectory separability because the assumption that $\|\tau-\tau'\|_\text{traj}>\epsilon$ implies the latents should differ is valid when trajectory distance is a faithful proxy for planning-relevant difference; this assumption fails for trajectories that differ only in timing along the same path, in which case the margin reflects path-shape separation but not speed separation. $\hat{I}(z;\tau)$ measures latent identifiability at deployment because the assumption that a drop in plug-in MI under occlusion corresponds to a latent collision (not estimator noise) holds when $N$ is large enough that the clean-observation reference is stable; this assumption fails at small $N$ or in low-diversity eval splits, in which case $\hat{I}$ reflects sampling variance rather than genuine identifiability loss. The future-consistency gate ensures that the positive pairs used in $L_\text{contra}$ and $L_\text{inj}$ are those where the shared-future assumption is verified, so the measured invariance is genuine rather than forced collapse.

## Contribution

(1) A paired-occlusion contrastive-reconstruction regularizer with an explicit margin-based injectivity term that constrains the trajectory latent geometry of world-action planners. (2) A deployment-time plug-in mutual-information probe that turns latent injectivity from an untested assumption into a monitored quantity, with a clean-observation reference that cancels estimator bias. (3) An empirical finding on how occlusion severity trades off against planning smoothness under the injectivity constraint.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | NAVSIM v1 planning split | Closed-loop real-world benchmark with occluded-view scenes |
| Primary metric | PDMS on occlusion-stratified subsets | Directly scores planning under degraded observation |
| Baseline | EponaX world-action planner | Tests whether injectivity helps a strong same-family planner |
| Baseline | Diffusion Planner (nuPlan SOTA) | Tests injectivity against multi-modal sampling planners |
| Baseline | CarPlanner (RL planner) | Tests injectivity against RL trajectory generators |
| Ablation-of-ours | OITL minus $L_\text{inj}$ margin term | Isolates the hard-separation floor from contrastive pairing |
| Ablation-of-ours | OITL minus future-consistency gate (random positives) | Tests whether gating prevents forced collapse of distinct futures |
| Control | Same $L_\text{contra}+L_\text{inj}$ on a non-trajectory scene-classification latent | Isolates trajectory-latent injectivity as causal ingredient |
| Calibration | Synthetic Gaussian-copula latents with known MI | Measures plug-in MI bias/variance to justify delta=0.05 nats |

### Why this setup validates the claim

The central claim is that forcing the trajectory latent to be injective under occlusion improves planning precisely where observation quality degrades, and that a deployment-time MI probe detects when this property is lost. NAVSIM v1 is the right substrate because it supplies real surround frames, closed-loop scoring, and enough scene diversity to stratify by occluder severity, so the predicted effect has somewhere to appear and somewhere to be absent. The three baselines test three distinct sub-claims: EponaX tests whether a same-family world-action planner gains from an identifiability constraint rather than a new representation recipe; Diffusion Planner tests whether injectivity helps a multi-modal sampler that already models behavioral diversity; CarPlanner tests whether injectivity composes with an RL-trained generator whose latent geometry is shaped by reward. The ablation dropping $L_\text{inj}$ while keeping the paired contrastive term leaves occlusion-invariance intact but removes the separation floor, so any gain that survives only with the margin is attributable to injectivity rather than to augmentation alone. The ablation removing the future-consistency gate tests the load-bearing assumption directly: if random positives (including future-changed pairs) do not hurt or even help, the gating is unnecessary; if they collapse distinct futures, the gate is validated. The non-trajectory control applies the identical $L_\text{contra}+L_\text{inj}$ to a scene-classification latent; if PDMS does not improve there, the effect is specific to trajectory-latent injectivity rather than generic contrastive regularization. The synthetic-MI calibration computes $\hat{I}$ on Gaussian-copula latents with known ground-truth MI across the same $N=512$ and $K=16$ settings, reporting bias and variance so the $\delta=0.05$ nats threshold is empirically justified rather than assumed. PDMS on occlusion-stratified subsets is the right metric because it scores the actual planning output under the perturbation the method targets, and a uniform rather than stratified gain would be uninformative about the mechanism.

### Expected outcome and causal chain

**vs. EponaX** — On a case where a parked truck occludes a crossing pedestrian until late in the approach, EponaX's compressed multi-view representation collapses the occluded and clean observations into nearby latents because its training objective never penalizes latent proximity across observation perturbations. Our method instead pulls the occluded latent toward the clean latent of the same future while pushing both away from the different-future negatives, because the margin term enforces a separation floor independent of negative sampling. The future-consistency gate ensures that when the occluder hides a future-relevant agent (future changed), the pair is treated as a hard negative rather than a positive, so the latent is not forced to collapse distinct futures. We expect a noticeable PDMS gap on the high-occlusion subset with near-parity on the clear-view subset, plus a smaller $\hat{I}$ drop under occlusion than EponaX.

**vs. Diffusion Planner** — On a case where two futures share the same path but differ in speed through an intersection, the diffusion planner samples multi-modal trajectories but its latent is not constrained to separate them, so under occlusion it can resample toward the slower mode because the score gradient is dominated by the degraded observation. Our method instead keeps the occluded latent anchored to the same future through $L_\text{recon}$ (on gated positives) and separates speed-distinct futures through the margin, so the sampled mode stays consistent with the clean-view hypothesis. We expect the gain concentrated on timing-sensitive intersection scenes, with the diffusion baseline matching us on path-shape-only scenes.

**vs. CarPlanner** — On a case where an occluder hides an oncoming vehicle that alters the safe future, CarPlanner's RL policy shifts its trajectory distribution because the reward-shaped latent has no explicit invariance constraint and the occluded observation is out of its training distribution. Our method instead decodes the occluded latent to the same future via $L_\text{recon}$ only when the future is preserved, and treats future-changed pairs as hard negatives via $L_\text{inj}$, so the policy's trajectory hypothesis is stabilized before reward selection without collapsing distinct futures. We expect a collision-rate reduction on occlusion-critical scenes and a smaller $\hat{I}$ delta than CarPlanner, with parity on unoccluded scenes.

### What would falsify this idea

If the PDMS gain over EponaX is uniform across occlusion strata rather than concentrated on high-occlusion scenes, or if removing $L_\text{inj}$ leaves performance unchanged while $\hat{I}$ still drops under occlusion, or if the future-consistency gate ablation shows no difference from random positives, then the injectivity mechanism is not what produces the improvement and the central claim is wrong.

## References

1. EponaX: Recipes for Training and Deploying World-Action Models in the Real World
