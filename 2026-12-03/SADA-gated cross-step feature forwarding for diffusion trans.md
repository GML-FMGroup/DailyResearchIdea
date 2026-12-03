# SADA-gated cross-step feature forwarding for diffusion transformer acceleration

## Motivation

Cross-step feature forwarding (fwDiT, arXiv:2612.02632) improves unguided FID by injecting late-layer features into the next sampling step, but its trainable projector has no trajectory-level error bound: forwarded features are accepted unconditionally, so when the ODE trajectory is locally unstable (large solver gradient, prompt-sensitive denoising path) the stale forwarded feature silently corrupts the next step. The same structural gap recurs across the acceleration lineage — feature caching (HarmoniCa, venue:icml:2025:7d2478747674) and dynamic/sparsity methods (DyDiT, venue:iclr:2025:03e27a438d20; SADA, venue:icml:2025:e7b8b37f2c26) — none of which defines a per-step fidelity invariant that the acceleration operator must satisfy before it is applied.

## Key Insight

The forwarded-feature correction is only admissible when its induced perturbation to the numerical ODE step is bounded by the solver's own local truncation error, so the ODE gradient itself supplies the acceptance criterion and no separate learned gate is needed.

## Method

**What it is.** We call the method **SGF-fwDiT** (Stability-Gated Forwarding for fwDiT). Inputs: a frozen pre-trained DiT, the fwDiT projector π and LoRA adapter, a prompt, and a numerical ODE solver (DPM++ or EDM). Output: a sampling trajectory in which each cross-step forwarded feature is either accepted (used as in fwDiT) or rejected (fall back to the unforwarded activation), decided per step by an ODE-gradient-derived error bound.

**Load-bearing assumption (stated explicitly).** The gate assumes that the relative LTE proxy e_t = ||h(g1−g0)||₂ / (||h·g0||₂ + ε), computed as the difference between the solver-gradient vector fields of the forwarded and unforwarded model evaluations at the same x_t, is a faithful, monotone surrogate for the actual one-step trajectory error induced by the forwarded feature — i.e., rejecting steps where e_t > τ_t removes the forwarding-induced FID degradation rather than merely correlating with it. This assumption holds when the solver step size h is fixed and the gradient difference h(g1−g0) equals the one-step perturbation of the forwarded feature under the same integrator. It fails when the solver is adaptive (h changes within the comparison), when the map from vector-field difference to state error is non-monotone (stiff or high-curvature points), or when the denominator is near zero at late denoising (e_t dominated by ε). In those regimes e_t reflects step-size mismatch, curvature, or numerical artifact rather than forwarding-induced error. We therefore add a numerical validation experiment (see experiment section) that computes the true one-step trajectory error against a high-precision reference integration and reports the correlation with e_t across timesteps and prompts, plus the regimes where the proxy diverges.

**How it works.**

```pseudocode
# per sampling step t, given current latent x_t, model f_theta, projector pi, LoRA adapter A
# solver: DPM++ (order 2, fixed step size h) or EDM (Heun corrector, fixed h)
def step(x_t, t, h, prev_feat):
    # 1. baseline model evaluation (no forwarding)
    f0 = f_theta(x_t, t)                      # DiT forward, frozen
    # 2. candidate forwarded feature (fwDiT mechanism)
    fwd = pi(prev_feat)                       # projector output, shape = model input
    f1  = f_theta(x_t + fwd, t, adapter=A)    # LoRA-conditioned forward
    # 3. local truncation error of the ODE step, via solver gradient
    g0  = solver_gradient(f0, x_t, t)         # d x / d t from DPM++/EDM
    g1  = solver_gradient(f1, x_t, t)
    e_t = || h * (g1 - g0) ||_2 / (|| h * g0 ||_2 + eps)   # relative LTE proxy
    # 4. acceptance: bound must be below the solver's own LTE scale
    tau_t = kappa * solver_lte_scale(t, h)    # kappa = 1.0 default; solver_lte_scale from DPM++ order
    if e_t <= tau_t:
        x_next = x_t + h * g1                 # accept forwarded correction
        prev_feat = last_layer_feature(f1)    # forward late-layer feature
    else:
        x_next = x_t + h * g0                 # fall back to unforwarded
        prev_feat = last_layer_feature(f0)
    return x_next, prev_feat
```

Hyperparameters: κ=1.0 (bound tightness relative to solver LTE scale), ε=1e-6, solver order from DPM++/EDM schedule, no extra learned parameters beyond fwDiT's projector and LoRA. For the initial study we fix the solver to DPM++ order 2 with fixed step size h (no adaptive stepping) and model SiT-L/2; EDM and SiT-XL/2 are added only after the core FID gap is confirmed. The derivation of solver_lte_scale(t,h) for DPM++ order 2 is pre-registered in an appendix: for DPM++ order 2, solver_lte_scale(t,h) = C · h³ · ||d²x/dt²||₂ estimated from the two most recent solver-gradient evaluations, with C=1/6 (standard order-2 LTE constant).

**Why this design.** We chose to derive the acceptance threshold τ_t from the solver's own local truncation error rather than from a learned confidence head, because the ODE solver already defines what “locally admissible” means for a single step; a learned head would need its own calibration data and would reintroduce the calibration problem that SADA (venue:icml:2025:e7b8b37f2c26) avoids by using the solver gradient, accepting the cost that τ_t is solver-specific and must be re-derived per integrator. We chose a relative (normalized) error e_t over an absolute norm because the latent magnitude varies across timesteps and resolutions; an absolute threshold would over-reject early steps and under-reject late ones, accepting the cost that a near-zero denominator (late denoising) needs ε and can make e_t noisy. We chose hard fallback to the unforwarded activation over blending the two forwards, because blending would require a second mixing hyperparameter with no trajectory-level justification and would make the per-step error attribution ambiguous; the cost is that a rejected step forgoes fwDiT's acceleration benefit entirely, which we mitigate by allowing the projector to re-enter at the next step. A domain expert would not describe this as “SADA + fwDiT”: SADA uses the stability criterion to allocate step-wise and token-wise sparsity, whereas here the criterion gates a cross-step feature-injection operator whose error source (projector mismatch) is structurally different from sparsity-induced approximation error, and the gate's output is a binary accept/reject of a forwarded feature, not a sparsity budget.

**Why it measures what we claim.** The relative LTE proxy e_t measures local trajectory instability because the solver gradient g is the ODE vector field and the difference h(g1−g0) is exactly the one-step perturbation introduced by the forwarded feature under the same integrator; this assumption makes e_t equivalent to the local error attributable to forwarding, and it fails when the solver is adaptive (step size h changes within the comparison), in which case e_t reflects step-size mismatch rather than forwarded-feature error. The threshold τ_t = κ·solver_lte_scale(t,h) measures the solver's own admissible error because the LTE scale is the integrator's intrinsic per-step error magnitude; this assumption makes acceptance equivalent to “forwarding does not dominate the solver's error budget,” and it fails when the solver's LTE scale is itself misestimated (e.g., near a stiffness boundary), in which case τ_t reflects solver-order bookkeeping rather than true admissibility. The fallback branch measures the unforwarded trajectory because f0 is exactly the frozen model's output at x_t; this assumption makes the rejected step equivalent to vanilla fwDiT-free sampling, and it fails when the LoRA adapter has drifted the frozen model's effective behavior, in which case the fallback reflects adapter-conditioned rather than pre-trained dynamics.

**Contribution framing.** Relative to fwDiT (arXiv:2612.02632), which forwards features unconditionally, SGF-fwDiT adds a per-step, solver-derived acceptance invariant; relative to SADA (venue:icml:2025:e7b8b37f2c26), which gates sparsity, it gates feature injection. The structural property it establishes is a per-step admissibility certificate for the forwarding operator, which neither prior method provides.

## Contribution

["A stability-gated forwarding operator (SGF-fwDiT) that derives a per-step acceptance threshold from the numerical ODE solver's local truncation error and uses it to accept or reject fwDiT's cross-step forwarded feature, with hard fallback to the unforwarded activation.", "A design principle: cross-step feature injection in DiT acceleration is admissible exactly when its induced one-step perturbation stays within the solver's own LTE budget, making the solver gradient — not a learned confidence head — the natural gating signal.", "An empirical protocol that measures the fraction of accepted forwarding steps and its correlation with unguided FID across sampling budgets, exposing when fwDiT's unconditional forwarding is trajectory-unstable."]

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | ImageNet 256×256 | Matches fwDiT's reported unguided FID setting |
| Primary metric | Unguided FID | Directly reflects forwarding-induced trajectory error |
| Baseline | fwDiT (unconditional forwarding) | Tests whether gating removes forwarding's error |
| Baseline | SADA (stability-guided sparsity) | Tests gate target: injection vs. sparsity |
| Baseline | Pre-trained + CFG (matched budget) | Tests quality-vs-compute tradeoff parity |
| Ablation-of-ours | SGF-fwDiT with κ→∞ (always accept) | Isolates the gate's contribution |
| Validation experiment | True one-step error vs. e_t correlation | Tests the load-bearing proxy assumption |

### Why this setup validates the claim

The central claim is that a solver-derived per-step acceptance invariant on the forwarding operator removes fwDiT's unconditional-forwarding error without sacrificing its acceleration. fwDiT is the right primary baseline because it isolates exactly the operator being gated: if SGF-fwDiT beats it on unguided FID at matched sampling budget, the gate is doing real work; if it merely matches, the gate is inert. SADA tests the target-of-gating sub-claim, since it applies a stability criterion to sparsity rather than injection — if our gains come from the same place as SADA's, the contribution framing collapses. The CFG-matched baseline anchors whether we preserve fwDiT's headline advantage over guidance. The κ→∞ ablation is the falsification lever: it keeps fwDiT's projector and LoRA but disables the gate, so any gap between it and full SGF-fwDiT is attributable to acceptance decisions alone. Unguided FID is the right metric because forwarding error manifests as unguided-sample degradation, which CFG can mask. The validation experiment directly tests the load-bearing assumption: we compute the true one-step trajectory error by comparing against a high-precision reference integration (DPM++ with 10× smaller step size) and plot it against e_t across timesteps and prompts, reporting the Pearson correlation and the regimes (early/mid/late steps, high-curvature prompts) where the proxy diverges. If the correlation is weak in the late-step regime where forwarding is predicted to hurt, the gate's decisions there are not driven by trajectory instability and the central claim is unsupported.

### Expected outcome and causal chain

**vs. fwDiT (unconditional forwarding)** — On late denoising steps where the latent magnitude is small and the projector's forwarded feature is poorly matched to the current trajectory, fwDiT accepts the forwarded correction unconditionally, injecting a perturbation that the ODE integrator cannot absorb, so unguided samples drift toward artifacts. Our method computes e_t from the solver gradient difference and rejects exactly those steps, falling back to f0, so the trajectory stays on the unforwarded manifold where forwarding would dominate the LTE budget. We expect a visible FID gap concentrated in late-step-dominated sampling budgets, with near-parity at very short budgets where few steps are rejected. The validation experiment should show that e_t correlates with true one-step error most strongly in the late-step regime (Pearson r ≥ 0.7) and that rejected steps have higher true error than accepted steps.

**vs. SADA (stability-guided sparsity)** — On prompts with sharp trajectory curvature, SADA's stability criterion allocates sparsity across steps and tokens, but its approximation error is sparsity-induced and does not address projector mismatch; forwarded features under SADA-style gating would still be accepted when the sparsity budget permits. Our method instead gates the injection operator directly, so the same high-curvature instance triggers rejection of the forwarded feature rather than a sparsity reallocation. We expect SGF-fwDiT to match SADA on smooth-trajectory prompts and to show a modest fidelity edge where curvature is high, since the gate targets the actual error source.

**vs. Pre-trained + CFG (matched budget)** — On unguided sampling at a matched step budget, the pre-trained model with CFG recovers quality but doubles effective forward cost, so at fixed compute it loses sampling resolution. fwDiT closes part of this gap; our method should close more of it on the subset where forwarding is locally admissible, because accepted steps carry genuine cross-step information while rejected steps preserve baseline fidelity. We expect SGF-fwDiT to sit between fwDiT and CFG-matched quality at equal compute, with the gap to CFG concentrated on admissible-step-heavy regimes.

**vs. SGF-fwDiT with κ→∞ (always accept)** — This ablation keeps fwDiT's projector and LoRA but disables the gate, so any FID gap between it and full SGF-fwDiT is attributable to acceptance decisions alone. We expect the κ→∞ variant to match fwDiT's FID (since it always accepts) and to be worse than full SGF-fwDiT on late-step-dominated budgets, confirming the gate's contribution.

### What would falsify this idea

If SGF-fwDiT's FID gain over unconditional fwDiT is uniform across early, mid, and late denoising steps rather than concentrated where e_t exceeds τ_t, the gate is not targeting the predicted failure mode and the acceptance invariant is decorative. Equally fatal: if the κ→∞ ablation matches full SGF-fwDiT, the gate contributes nothing and the central claim is false. Additionally, if the validation experiment shows that e_t does not correlate with true one-step error in the late-step regime (Pearson r < 0.3), the load-bearing proxy assumption is false and the gate's decisions there are not driven by trajectory instability.

## References

1. fwDiT: Boosting Diffusion Transformers with Cross-Step Feature Forwarding
