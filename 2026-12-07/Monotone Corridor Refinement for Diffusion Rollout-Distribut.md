# Monotone Corridor Refinement for Diffusion Rollout-Distribution Matching

## Motivation

Diffusion post-training methods that match rollout-state distributions to data — most concretely DaRo, which aligns per-step rollout-state feature distributions to equally noised target images — supervise sampling states without ever defining an ordering on the family of output distributions those supervisions induce. Because DaRo's corridor is specified only as a set of per-step matching losses with no nested structure, adding more rollout steps, more target samples, or a wider corridor can shift the induced output distribution non-monotonically: the per-step losses are each applied only to their originating step, so a finer supervision schedule reweights which states receive gradient and can move the aggregate distribution away from the target even as each individual loss decreases. The same structural gap recurs on the parameter side: SaRA re-utilizes small-magnitude weights as a sparse support but never orders supports by inclusion, so enlarging the support is not tied to any consistency property of the induced generator. Neither line gives a refinement operator whose application is guaranteed not to worsen the distance to the target distribution, which is why supervision refinement is currently a hyperparameter search rather than a design principle.

## Key Insight

If the corridor is defined as a nested filtration — corridor widths and target-sample sets that are monotone by inclusion across refinement levels, with each refinement's step-local losses constrained to leave the coarser level's matched moments invariant — then the induced output-distribution family is totally ordered by refinement and the integral-probability-metric distance to the target is non-increasing along that order, because each refinement can only add matching constraints on a superset of states without disturbing the constraints already satisfied.

## Method

**What it is.** We introduce MCR (Monotone Corridor Refinement), a post-training procedure that replaces DaRo's fixed per-step corridor with a filtration of nested corridors and a projection step, taking as input a pre-trained (possibly timestep-distilled or pruned) diffusion model, a target image set, and a refinement schedule, and producing a sequence of fine-tuned models whose induced output distributions are ordered by refinement with non-increasing IPM distance to the target.

**How it works.**

```pseudocode
Input: base model eps_theta, target set D_t (|D_t| = 2048 images),
       refinement levels R = 3, corridor widths w_1=0.05, w_2=0.10, w_3=0.20
       (energy-distance tolerance in frozen-encoder feature space),
       target subsets D_1 (512 imgs) subset D_2 (1024) subset D_3 (2048),
       frozen encoder phi (CLIP ViT-L/14 image encoder, 768-dim, L2-normalized),
       independent evaluation feature class psi (DINOv2 ViT-g/14 CLS features, 1536-dim,
       L2-normalized, disjoint from phi),
       held-out target split D_eval (512 images disjoint from D_t),
       projection tolerance tau = 0.01 (relative L2 on moment vector),
       penalty coefficient lambda = 10.0, inner steps K = 50, lr = 1e-5
Output: refined models theta_1, ..., theta_R

# Level 1: coarse corridor, small target set
theta_0 <- eps_theta
M_0 <- E_{s~rollout(theta_0)}[phi(s)]   # coarse moment certificate
for r = 1..R:
    # (a) Build nested supervision: rollout states S_r from theta_{r-1},
    #     matched to D_r noised to the same levels; corridor half-width w_r
    S_r <- rollout(theta_{r-1}, steps=N_r)          # N_1=4, N_2=8, N_3=16
    # (b) Step-local energy-distance loss, as in DaRo
    L_r(theta) <- sum_{s in S_r} E_dist( phi(s), phi(noise(D_r, level(s))) )
    # (c) Projection step: constrain the refined model to preserve the
    #     coarser level's matched feature moments M_{r-1} within tolerance tau.
    #     Implemented as a penalty with coefficient lambda on the moment-preservation
    #     term, solved by K=50 gradient steps of Adam (lr=1e-5):
    #     theta_r <- argmin_theta  L_r(theta) + lambda * || E_{s~rollout(theta)}[phi(s)] - M_{r-1} ||^2
    #     (soft projection; feasibility checked in (e))
    # (d) Update the moment certificate for the next level
    M_r <- E_{s~rollout(theta_r)}[phi(s)]
    # (e) Monotonicity check on an INDEPENDENT feature class psi and held-out split D_eval:
    #     IPM_psi( P_{theta_r}, P_target ) computed as MMD with Gaussian kernel (bandwidth = median
    #     pairwise distance on D_eval) over psi features of 512 samples from theta_r and D_eval.
    #     Accept theta_r only if IPM_psi(theta_r) <= IPM_psi(theta_{r-1}) + eps_tol (eps_tol=0.005)
    #     AND moment residual ||E[phi(s)] - M_{r-1}|| <= tau.
    if check(theta_r, theta_{r-1}) fails: rollback to theta_{r-1}, widen w_r by 1.5x, repeat (a)-(e) once
return theta_R
```

The projection in (c) is implemented as a penalty with coefficient lambda=10.0 on the moment-preservation term, solved by K=50 inner gradient steps; the check in (e) uses a held-out IPM estimator over an independent frozen-encoder feature class psi (DINOv2) that is disjoint from the encoder phi (CLIP) used to define the moment constraint M_{r-1}, so the acceptance test is not circular with the constraint.

**Why this design.** We chose a nested filtration over a free-form corridor because DaRo's per-step losses, applied independently to each originating step, do not compose: a finer schedule reweights gradient across states and can move the aggregate distribution away from the target, so we need an inclusion structure that makes refinement a monotone operation rather than a reweighting. We chose an explicit projection step over simply adding more loss terms because adding terms to an unconstrained objective is exactly the non-monotone operation we are trying to rule out — the projection makes the coarse-level matched moments a hard constraint on the refined model, accepting the cost that the refined model has less freedom to fit the finer corridor. We chose a moment certificate over re-deriving the coarse solution from scratch because re-solving would discard the coarse model's fit and reintroduce the ordering ambiguity, accepting the cost that the certificate is only as good as the frozen encoder's feature moments. We chose a rollback-and-widen fallback over always accepting the refined model because the monotonicity claim is conditional on the projection being feasible, and a domain expert would not describe this as a variant of DaRo: DaRo is a fixed-corridor distribution-matching loss, whereas MCR is an ordered family of such losses linked by a moment-preservation projection that makes the family monotone — the projection, not the matching loss, is the contribution.

**Why it measures what we claim.** The moment-preservation residual ||E[phi(s)] - M_{r-1}|| measures refinement consistency because it is the empirical counterpart of the constraint that the refined model's feature distribution agrees with the coarse model's on the coarse corridor, under the assumption (A) that the frozen encoder's feature moments are a sufficient statistic for the corridor's matched distribution; this assumption fails when the encoder collapses distinct rollout states to similar features, in which case the residual reflects encoder insensitivity rather than genuine distributional agreement. The held-out IPM estimate over the independent feature class psi measures distance-to-target monotonicity because IPM over a rich feature class is a metric on distributions, under the assumption that psi's feature class is rich enough to detect the shifts the corridor is meant to control and is not the same class used to define the constraint; this assumption fails when psi's feature class is narrower than the corridor's, in which case the check reflects only the subspace psi sees. The corridor width w_r measures supervision granularity because nested widths correspond to nested constraint sets, under the assumption that the energy-distance loss is minimized at the target distribution for each width; this assumption fails when the target set D_r is unrepresentative, in which case a wider corridor matches noise rather than signal.

## Contribution

(1) A nested-filtration formulation of diffusion rollout-distribution matching, in which corridor widths and target-sample sets form a monotone inclusion chain, turning supervision refinement from a hyperparameter search into an ordered design space. (2) A moment-preservation projection step that constrains each refinement level to preserve the coarser level's matched feature moments, together with a rollback-and-widen acceptance rule that makes the refinement sequence empirically monotone in held-out IPM distance. (3) An empirical study of whether monotone refinement holds across refinement schedules and encoder choices on standard post-training benchmarks, including the failure modes under which the moment certificate is not sufficient.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Qwen-Image target image sets (multi-style), 2048 images total, split into D_1=512, D_2=1024, D_3=2048 nested subsets and a held-out D_eval=512 | Matches DaRo's demonstrated black-box fine-tuning regime |
| Primary metric | Held-out IPM distance-to-target across R=3 refinement levels, computed as MMD with Gaussian kernel (bandwidth = median pairwise distance) over DINOv2 ViT-g/14 CLS features (psi), disjoint from the CLIP ViT-L/14 encoder (phi) used for the moment constraint | Directly tests monotone refinement claim on an independent feature class |
| Secondary metric | Moment-preservation residual ||E[phi(s)] - M_{r-1}|| (relative L2) per level | Measures refinement consistency under assumption A |
| Baseline | DaRo fixed-corridor post-training (same loss, no nesting, no projection) | Tests whether nesting+projection beats independent per-step matching |
| Baseline | Teacher-based post-training (distillation from a fine-tuned teacher) | Tests whether data-only refinement avoids teacher-distribution constraint |
| Baseline | Reward-based post-training (reward model fine-tuning) | Tests whether corridor matching beats reward optimization on diversity |
| Ablation-of-ours | MCR without projection step (lambda=0) | Isolates projection as the source of monotonicity |
| Ablation-of-ours | MCR with circular check (IPM evaluated on phi instead of psi) | Tests whether independent feature class matters for the monotonicity monitor |

### Why this setup validates the claim

The central claim is that an ordered family of corridor losses linked by a moment-preservation projection yields non-increasing IPM distance to the target, whereas DaRo's independent per-step losses do not compose. DaRo is the right primary baseline because it shares our matching loss but lacks the inclusion structure and projection, so any monotonicity we observe beyond DaRo is attributable to the mechanism we introduced rather than to the loss form. Teacher-based and reward-based baselines test the secondary claim that data-only supervision with a corridor avoids constraining the student to a teacher or reward distribution, which should surface as better target-distribution shift and preserved diversity. The no-projection ablation is the decisive control: if monotonicity survives without the projection, then the projection is not the contribution and the design rationale collapses. The circular-check ablation tests the adversarial alert: if the independent feature class psi is not necessary (i.e., the circular check on phi gives the same monotonicity verdict), then the moment constraint and the acceptance test are redundant, and the monotonicity claim is untested rather than established. Held-out IPM over psi is the correct primary metric because the claim is literally about ordered distances to the target distribution, and IPM over a rich frozen-encoder feature class disjoint from the constraint class detects exactly the distributional shifts the corridor is meant to control, whereas FID or reward scores would not directly measure ordering.

### Expected outcome and causal chain

**vs. DaRo fixed-corridor post-training** — On a case where the refinement schedule is made finer (more steps, tighter corridor) on a style subset, DaRo reweights gradient across rollout states independently per step, so the aggregate distribution can drift and its IPM trace across refinement levels is non-monotone, occasionally rising at finer levels. Our method instead constrains each refined model to preserve the coarse level's matched feature moments via the projection, so finer refinement cannot undo coarse fit, and we expect a monotone or near-monotone IPM trace versus DaRo's jittery one, with the gap concentrated at the finest refinement levels (r=3).

**vs. Teacher-based post-training** — On a case where the target image set departs from the teacher's distribution (e.g., a distinctive style absent from teacher training), the teacher-based baseline pulls the student toward teacher scores, producing outputs that are high quality but systematically off-target, so its IPM-to-target plateaus above the target's own level. Our method instead supervises only against target images noised to matched levels through the corridor, so we expect a visibly lower IPM-to-target on the off-distribution style subset while remaining comparable on in-distribution subsets, plus higher sample diversity.

**vs. Reward-based post-training** — On a case where the reward model is a proxy that under-rewards rare but valid target modes, the reward baseline collapses diversity toward high-reward modes, showing low IPM-to-target on the mean but poor mode coverage on held-out target subsets. Our method instead matches rollout-state distributions to target distributions directly, so we expect comparable or better mean IPM-to-target with noticeably higher diversity (fewer collapsed modes) on the multi-modal target subsets, and the advantage should widen as target-set multimodality increases.

### What would falsify this idea

If the no-projection ablation shows the same monotone IPM trace as full MCR across refinement levels, then the projection is not doing the work and the central claim about the projection as the contribution is wrong. Likewise, if the circular-check ablation (IPM on phi) gives the same monotonicity verdict as the independent-check (IPM on psi), then the independent feature class is not necessary and the monotonicity claim is untested rather than established.

## References

1. The True Teacher Is Data: Matching Diffusion Rollouts to Data Distributions
