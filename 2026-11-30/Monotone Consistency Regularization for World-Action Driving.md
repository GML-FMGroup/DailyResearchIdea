# Monotone Consistency Regularization for World-Action Driving Planners under Distribution Shift

## Motivation

Across the planning literature, auxiliary training objectives are assumed to transfer monotonically to closed-loop deployment: EponaX trains on future appearance/geometry/semantics prediction and reports PDMS gains, Diffusion Planner (E2/E8) assumes its multi-modal generative objective yields safe closed-loop behavior, and CarPlanner (E3/E9) assumes RL training-efficiency gains translate to on-road trajectory quality — yet none of these works establishes that improving the auxiliary signal cannot coincide with closed-loop PDMS degradation when the deployment distribution shifts. The structural root cause is that the auxiliary objective and the deployed trajectory policy are optimized on different data manifolds (training-time predictive supervision vs. closed-loop state visitation), so a reduction in training loss provides no constraint on the deployed policy's behavior on out-of-distribution states; EponaX inherits this gap directly because its evaluation is a single in-distribution PDMS number with no monotonicity check across shifted splits.

## Key Insight

A monotone consistency regularizer that penalizes the sign-reversal between auxiliary-objective improvement and closed-loop PDMS change on perturbed driving splits makes the auxiliary training gradient a certified non-adversary of the deployed policy, because the regularizer's gradient vanishes precisely on the manifold where auxiliary improvement implies deployment improvement.

## Method

**What it is.** MACRO (Monotone-Auxiliary Consistency Regularizer) is a training-time loss added to EponaX's existing world-action objective. Inputs: a batch of driving scenes, the current planner parameters θ, and a set of K=4 distribution-shift perturbations applied to the scene (sensor dropout, viewpoint jitter, traffic-density resampling, and a temporal lag). Outputs: a scalar regularizer loss L_MACRO that is added to the EponaX training loss, plus a per-checkpoint monotonicity score M(θ) logged for deployment gating.

**Load-bearing assumption (stated explicitly).** The regularizer's monotonicity target is a *learned differentiable surrogate* of PDMS, denoted P̂_φ, trained offline on logged rollouts (see calibration below). The method assumes that the sign of the paired surrogate gap dP̂[s] = P̂_φ(shift) − P̂_φ(clean) tracks the sign of the true closed-loop PDMS change under the same shift. This assumption is *verified before use* by a held-out calibration set (512 scene-shift pairs) on which we report the sign-agreement rate between dP̂ and the true PDMS gap; if sign-agreement < 0.80 on any shift type, that shift is excluded from S and the claim is restricted to the remaining shifts. The deployment-readiness gate M(θ) is reported only for shifts that pass this calibration; otherwise M(θ) is logged as diagnostic and not used for gating.

**How it works.**

```pseudocode
# Given: EponaX backbone f_θ, trajectory head h_θ, auxiliary heads g_θ
# (appearance, geometry, semantics), shift set S = {s_1..s_K}
# Learned PDMS surrogate P̂_φ: 3-layer MLP, hidden=256, GeLU, trained offline
#   on 50k logged (trajectory, scene) → PDMS tuples; frozen during MACRO training.
# Hyperparameters: λ=0.1 (regularizer weight), τ=0.02 (margin),
#                  B=8 (paired batch size), α=1e-3 (finite-diff step)
# Normalization: dL and dP̂ are each divided by their running std over the last 100 steps
#   (σ_L, σ_P) before entering the gap, so the gap is scale-invariant.

for each training step:
    # 1. Paired clean/shifted batch
    x_clean  ~ D_train                      # B scenes
    for s in S:
        x_shift[s] = perturb(x_clean, s)    # same scenes, shifted

    # 2. Auxiliary loss on each view
    L_aux_clean   = mean_over_B( aux_loss(g_θ(f_θ(x_clean))) )
    L_aux_shift[s]= mean_over_B( aux_loss(g_θ(f_θ(x_shift[s]))) )

    # 3. Learned differentiable PDMS surrogate on each view
    P̂_clean   = P̂_φ(h_θ(f_θ(x_clean)))
    P̂_shift[s]= P̂_φ(h_θ(f_θ(x_shift[s])))

    # 4. Normalized monotonicity gap: we want  dP̂/d(-L_aux) >= 0
    dL[s] = (L_aux_shift[s] - L_aux_clean) / σ_L
    dP[s] = (P̂_shift[s]      - P̂_clean)   / σ_P
    gap[s] = relu( -dP[s] - dL[s] - τ )   # penalize sign reversal + margin

    # 5. Consistency gradient alignment (finite-difference)
    #    Require that the gradient of aux loss and of P̂ agree in sign
    #    on the shifted batch.
    grad_aux = ∇_θ L_aux_shift[s]           # detached stop-grad on P̂
    grad_pdms= ∇_θ P̂_shift[s]
    align[s] = 1 - cos(grad_aux, grad_pdms) # in [0,2]

    # 6. Total loss
    L_MACRO = λ * mean_s( gap[s] + align[s] )
    L_total = L_EponaX + L_MACRO
    θ ← θ - η ∇_θ L_total

# Per-checkpoint monotonicity score (deployment gate)
M(θ) = mean_s( 1[ dP[s] >= -τ ] )   # fraction of shifts with no PDMS drop
# Deploy only if M(θ) >= 0.75 AND all shifts in S passed the calibration sign-agreement check.
```

**Why this design.** We chose a *paired* clean/shifted batch over an unpaired OOD batch because the paired design cancels scene-identity variance, so dP and dL isolate the shift effect rather than confounding it with scene difficulty — accepting the cost that perturbation design (K=4 specific transforms) becomes a modeling choice we must justify. We chose a *relu-with-margin* gap over a smooth squared penalty because the monotonicity requirement is a one-sided constraint (we only penalize degradation, not improvement), and a squared penalty would wrongly push PDMS up on shifted data even when that requires overfitting — accepting the cost of a non-differentiable point at the margin, handled by the subgradient. We chose a *cosine gradient-alignment* term over a pure loss-value gap because two losses can have equal values while their gradients point in opposite directions (the classic multi-task conflict identified by PCGrad and GradNorm), and a value-only gap would miss this — accepting the cost that the cosine term is scale-invariant and can be gamed by shrinking one gradient. We chose to *detach* the PDMS surrogate from the auxiliary gradient path (stop-grad on P when computing grad_aux) so the regularizer shapes the auxiliary head rather than corrupting the planner's RL signal — accepting the cost that the auxiliary head may be pushed away from its own optimum. A domain expert would not describe MACRO as a variant of PCGrad or GradNorm because those methods reconcile *co-training* gradients on the same data distribution, whereas MACRO explicitly constructs a *distribution-shift intervention* and requires the sign of the auxiliary-PDMS relationship to be preserved across that intervention — a property none of those methods test or enforce.

**Why this measures what we claim.** The quantity `dP[s] = P̂_shift[s] - P̂_clean` measures *closed-loop deployment robustness under distribution shift* because we assume the learned surrogate P̂_φ, after calibration on held-out real PDMS, preserves the sign of the true PDMS change under the K=4 perturbations; this assumption fails when the perturbation family does not cover the actual deployment shift (e.g., a novel weather condition not in S), in which case dP reflects robustness to our synthetic perturbations only, not to real OOD. The quantity `dL[s]` measures *auxiliary-objective improvement* because we assume the auxiliary loss on shifted scenes is comparable in scale to the clean loss (same heads, same normalization); this fails when the auxiliary heads are under-trained on shifted data, in which case dL reflects head calibration rather than genuine representational improvement. The quantity `cos(grad_aux, grad_pdms)` measures *gradient-level consistency between training and deployment objectives* because we assume local linearity of both losses in θ over the finite-difference step α=1e-3; this fails when the losses are highly non-convex at the current θ, in which case the cosine reflects local curvature rather than global alignment. The monotonicity score `M(θ)` measures *deployment readiness* because we assume the K=4 shifts are representative of the deployment distribution and that the surrogate sign-agreement calibration holds; this fails when deployment shifts are heavier-tailed than our perturbations, in which case M(θ) over-estimates readiness.

## Contribution

["A paired clean/shifted monotone-consistency regularizer (MACRO) that adds a one-sided margin penalty on the sign reversal between auxiliary-objective improvement and closed-loop PDMS change, plus a gradient-alignment term, to any world-action planner's training objective.", 'An empirical characterization of the monotonicity gap — the frequency and magnitude with which auxiliary-loss improvements coincide with closed-loop PDMS degradation — across EponaX checkpoints on OOD driving splits, establishing that the gap is non-trivial and that MACRO reduces it.', 'A per-checkpoint monotonicity score M(θ) usable as a deployment gate that flags checkpoints whose auxiliary gains do not transfer, together with a perturbation-family construction (sensor dropout, viewpoint jitter, traffic-density resampling, temporal lag) for evaluating OOD planning robustness.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | NAVSIM v1 + perturbation suite | EponaX's native closed-loop benchmark, PDMS-native |
| Primary metric | PDMS on shifted splits | Directly measures deployment robustness claim |
| Baseline | EponaX (unmodified) | Tests whether MACRO adds anything at all |
| Baseline | EponaX + PCGrad | Tests whether generic gradient reconciliation suffices |
| Baseline | EponaX + unpaired OOD augmentation | Tests whether pairing is essential to the mechanism |
| Ablation-of-ours | MACRO minus cosine-alignment term | Isolates the gradient-consistency sub-claim |
| Ablation-of-ours | MACRO with unnormalized dL, dP | Tests scale-sensitivity of the gap term |
| Diagnostic | Cosine at α ∈ {1e-4, 1e-3, 1e-2} | Tests local-linearity assumption |
| Diagnostic | Surrogate sign-agreement rate on 512 held-out pairs | Verifies load-bearing assumption |

### Why this setup validates the claim

The central claim is that enforcing sign-consistency between the auxiliary-objective gradient and the closed-loop PDMS surrogate *across a distribution-shift intervention* yields robustness that generic multi-task reconciliation cannot. The unmodified EponaX baseline establishes the floor: if MACRO does not beat it on shifted splits, the regularizer is inert. PCGrad is the sharp baseline because it is exactly the method a skeptic would say MACRO reduces to — if MACRO's gain over EponaX is matched by PCGrad, the distribution-shift framing is doing no work, and the idea is falsified. The unpaired-OOD baseline isolates the *pairing* design choice: it applies the same perturbations but without scene-identity cancellation, so if it matches MACRO, the pairing justification is wrong. The cosine-removal ablation isolates the gradient-alignment mechanism from the value-gap mechanism, so a gain that survives its removal would show the cosine term is decorative. The unnormalized-gap ablation tests whether the gap term fires on scale artifacts rather than sign reversal. The α-sweep diagnostic tests the local-linearity assumption behind the cosine. The surrogate sign-agreement diagnostic tests the load-bearing assumption that the learned P̂_φ tracks true PDMS under shift. PDMS on shifted splits is the right metric because the claim is specifically about *closed-loop deployment robustness*: a metric on clean data or an open-loop L2 error cannot distinguish a planner that generalizes from one that merely fits the perturbation-free distribution, and the whole argument turns on the shifted-vs-clean gap.

### Expected outcome and causal chain

**vs. EponaX (unmodified)** — On a case where a sensor-dropout shift removes a lane marking the planner relied on, unmodified EponaX produces a trajectory that drifts toward the missing boundary because its auxiliary heads were never asked to stay calibrated under that input corruption, so the appearance/geometry features silently degrade and the trajectory head inherits the degradation. MACRO instead penalizes exactly the checkpoints where dP goes negative while dL improves, pushing the auxiliary head to preserve PDMS-relevant structure under the same corruption, so we expect a noticeable PDMS gap on the dropout and temporal-lag subsets and near-parity on the clean split — a gain concentrated where the predicted failure mode lives, not spread uniformly.

**vs. EponaX + PCGrad** — On a case where traffic-density resampling creates a scene with far more nearby agents than the clean batch, PCGrad reconciles the auxiliary and planning gradients on the *same* shifted batch but never constructs the clean/shifted contrast, so it cannot detect that the auxiliary loss is improving while PDMS is falling — it equalizes gradient directions without a sign-reversal constraint. MACRO's paired gap term makes that reversal explicit and its cosine term forbids the opposing-gradient configuration, so we expect MACRO to edge out PCGrad specifically on the high-density subset while the two are close on mild perturbations, and we expect MACRO's monotonicity score M(θ) to clear the 0.75 gate while PCGrad's hovers below it.

**vs. EponaX + unpaired OOD augmentation** — On a case where viewpoint jitter is applied to a *different* scene than the clean reference, the unpaired baseline's dP and dL are confounded by scene difficulty: a hard scene with high PDMS loss looks like a robustness failure even when the shift caused nothing, so the regularizer's gradient signal is noise-dominated and it under-corrects on genuinely shift-sensitive scenes. MACRO's paired design cancels scene identity, so dP isolates the shift effect and the penalty fires precisely on the shifts that actually hurt, so we expect the unpaired baseline to show a smaller and noisier gain that fails to concentrate on any subset, while MACRO's gain is sharply localized to the shift types that degrade PDMS.

**vs. MACRO minus cosine-alignment term** — Without the cosine term, the regularizer only sees the value gap; on a shift where auxiliary loss and PDMS move in the same direction but their gradients oppose, the gap term is silent. We expect the ablation to match MACRO on mild shifts but lose on the high-density and dropout subsets where gradient conflict is strongest, confirming the cosine term is load-bearing.

**vs. MACRO with unnormalized dL, dP** — Without per-term normalization, the gap term's magnitude is dominated by whichever loss has larger raw scale, so it fires on scale artifacts rather than sign reversal. We expect this ablation to show erratic training and no consistent gain over EponaX, confirming the normalization is necessary for the gap to measure sign-consistency.

### What would falsify this idea

If MACRO's PDMS gain over unmodified EponaX is uniform across clean and shifted splits — rather than concentrated on the dropout, density, and lag subsets where the sign-reversal failure is predicted to occur — then the regularizer is acting as generic regularization and the distribution-shift-intervention claim is wrong. Equivalently, if PCGrad matches MACRO's shifted-split gain, the pairing and sign-consistency machinery adds nothing beyond standard multi-task gradient reconciliation. Additionally, if the surrogate sign-agreement rate on held-out pairs is below 0.80 for a shift type, the load-bearing assumption fails for that shift and the claim must be restricted to the remaining shifts.

## References

1. EponaX: Recipes for Training and Deploying World-Action Models in the Real World
