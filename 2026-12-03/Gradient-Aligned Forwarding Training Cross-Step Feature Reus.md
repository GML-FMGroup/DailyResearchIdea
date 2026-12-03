# Gradient-Aligned Forwarding: Training Cross-Step Feature Reuse to Follow the ODE Solver's Update Direction

## Motivation

Cross-step feature forwarding methods such as fwDiT (arxiv:2612.02632) inject late-layer features from step t into step t+1 through a trainable projector and LoRA adapter, but the training objective only minimizes the final FID: nothing constrains the forwarded-feature correction to point in the same direction as the numerical ODE solver's per-step update, so the learned forwarding can drift and there is no per-step fidelity invariant. SADA (venue:icml:2025:e7b8b37f2c26) supplies such an invariant for sparsity decisions via a stability criterion tied to the ODE gradient, but it is a test-time gate, not a trainable constraint, and it does not apply to learned cross-step forwarding. The structural gap is that feature-forwarding acceleration has no per-step alignment signal between the injected correction and the solver's gradient, which is exactly the quantity that controls trajectory faithfulness.

## Key Insight

The per-step ODE solver gradient is an accessible, model-internal target direction, so penalizing the cosine deviation between the forwarded-feature correction and that gradient during LoRA/projector training makes the forwarding correction a first-order-consistent perturbation of the solver step rather than an unconstrained learned bias.

## Method

**What it is.** Gradient-Aligned Forwarding (GAF) trains fwDiT's projector and LoRA adapter with an auxiliary alignment loss that penalizes the angle between the forwarded-feature correction and the numerical ODE solver's per-step gradient. Inputs: a pre-trained DiT (SiT/REPA), a sampler (EDM/DPM++), and a calibration set of 512 ImageNet-256 images (fixed seed). Outputs: projector and LoRA weights whose forwarded corrections are directionally aligned with the solver update.

**Load-bearing assumption (stated explicitly).** GAF assumes that the per-step ODE solver gradient `g_ref` computed from the frozen DiT is a faithful, well-conditioned reference direction, so that penalizing the cosine angle between the forwarded-feature correction `delta` and `g_ref` during training yields forwarded corrections that improve trajectory faithfulness and hence unguided FID at inference. This assumption is load-bearing: if `g_ref` is unreliable (e.g., at low step counts or high guidance) or ill-conditioned (near-zero at late steps), the alignment term may reward drift toward a wrong target. GAF therefore conditions the alignment term on step count and guidance scale (see pseudocode) and includes a trajectory-level consistency check (see below) to verify the assumption empirically.

**How it works.**

```pseudocode
# Hyperparameters: alpha=0.5, beta=0.1, lambda=0.1, eps=1e-6, gamma=0.2
# Alignment active only when t_index >= T_min (T_min=5) and guidance_scale <= 4.0
for each fine-tuning minibatch of (x_T, prompt):
    # 1. Reference solver step (no forwarding) at sampled step t
    eps_ref  = model_frozen(x_t, t, c)                  # frozen DiT
    g_ref    = ODE_update(eps_ref, x_t, t, solver)      # solver gradient direction, shape = x
    x_ref    = x_t + dt * g_ref

    # 2. Forwarded step: same t, with forwarded features h_{t+1} from previous step
    h_prev   = late_layer_features(model_frozen(x_{t+1}, t+1, c))
    f_t      = Projector_theta(h_prev)                  # trainable projector: 2-layer MLP, hidden=256, GeLU
    eps_fw   = model_frozen(x_t, t, c, input_shift=f_t, lora=LoRA_phi)  # LoRA rank=8, alpha=16
    g_fw     = ODE_update(eps_fw, x_t, t, solver)

    # 3. Losses
    L_task   = ||eps_fw - eps_ref||^2                    # preserve denoising target
    delta    = g_fw - g_ref                              # forwarded-feature correction in gradient space
    # Alignment term gated by step count and guidance scale
    if t_index >= T_min and guidance_scale <= 4.0:
        L_align = 1 - cos(delta, g_ref)                  # directional alignment
    else:
        L_align = 0.0
    L_mag    = max(0, ||delta|| - lambda * ||g_ref||)^2  # bounded magnitude, lambda = 0.1
    L        = L_task + alpha * L_align + beta * L_mag   # alpha = 0.5, beta = 0.1
    update theta, phi by Adam on L

# Trajectory-level consistency check (every 500 iterations, no gradient):
#   Sample a batch of 16 prompts, run full 50-step EDM sampling with frozen model (no forwarding) -> x_ref_traj
#   Run same with current GAF weights -> x_gaf_traj
#   Compute L2 distance between trajectories at each step: d_t = ||x_gaf_t - x_ref_t||_2
#   Log mean d_t and correlation with L_align over training.
```

**Why this design.** We chose to align in the solver-gradient space rather than in the raw feature or noise-prediction space because the ODE update is the quantity the sampler actually integrates, so a correction that is small in feature space but large in gradient space is precisely the drift we want to forbid; the cost is that we must run the solver update twice per training step, roughly doubling training compute. We chose a cosine alignment loss over an L2 penalty on the correction because L2 would suppress useful corrections of any direction, whereas cosine isolates direction and lets magnitude be governed separately; the cost is that cosine is undefined when the reference gradient is near zero, so we add a small epsilon floor (eps=1e-6) and gate the term by step count and guidance scale. We chose a separate magnitude cap (L_mag) over folding magnitude into the same loss because fwDiT's benefit comes from a non-trivial correction, and a single combined loss would trade direction against magnitude in an uncontrolled way; the cost is one extra hyperparameter. We chose a differentiable regularizer over SADA's test-time stability gate because a gate can only accept or reject a step after the fact, whereas a training-time penalty shapes the projector so that accepted steps are the default; the cost is that the guarantee is empirical rather than enforced at inference. A domain expert would not describe GAF as 'SADA plus fwDiT' because SADA's criterion operates on sparsity decisions at test time and never touches the forwarding weights, while GAF changes the training signal of the forwarding module itself and uses the solver gradient as a regression target rather than a gate threshold.

**Why it measures what we claim.** The cosine similarity `cos(delta, g_ref)` measures per-step directional consistency between the forwarded-feature correction and the ODE solver's update because we assume the solver gradient `g_ref` computed from the frozen model is the faithful reference direction for that step; this assumption fails when the frozen model's own step is itself inaccurate (e.g., at very low step counts or high guidance), in which case the metric reflects alignment with a noisy reference rather than with the true trajectory. The magnitude ratio `||delta|| / ||g_ref||` measures boundedness of the correction because we assume the reference gradient norm is a meaningful scale for permissible deviation; this assumption fails when `g_ref` is near zero at late denoising steps, in which case the ratio inflates and the cap becomes vacuous. The task loss `||eps_fw - eps_ref||^2` measures preservation of the denoising target because we assume matching the frozen model's noise prediction at each step is sufficient for sample quality; this assumption fails when compounding errors across steps dominate single-step error, in which case low task loss does not imply low FID. The trajectory-level consistency check (L2 distance between GAF and frozen sampling paths) measures end-to-end trajectory faithfulness because we assume the frozen solver's multi-step rollout is a faithful reference; this assumption fails when the frozen solver itself is inaccurate (e.g., at very low step counts), in which case the check reflects deviation from a noisy reference rather than true faithfulness.

## Contribution

["A training-time gradient-alignment regularizer (GAF) for cross-step feature-forwarding modules in diffusion transformers, consisting of a cosine directional loss plus a bounded-magnitude penalty computed against the numerical ODE solver's per-step update.", "A design principle: forwarding corrections should be trained to be first-order-consistent perturbations of the solver step, which converts SADA's test-time stability gate into a differentiable training signal applicable to learned forwarding.", 'An empirical protocol comparing aligned vs. unaligned forwarding at matched fine-tuning budget on unguided ImageNet 256x256 FID and step-count sweeps.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | ImageNet 256×256 (SiT/REPA) | Matches fwDiT's reported unguided-FID regime directly |
| Primary metric | Unguided FID at matched sampling budget | Isolates forwarding quality from CFG confound |
| Baseline | fwDiT (unmodified) | Tests whether alignment loss beats plain forwarding |
| Baseline | SADA stability-gated sampling | Tests training-time shaping vs test-time gating |
| Baseline | Pre-trained + CFG (matched budget) | Tests whether forwarding replaces guidance |
| Ablation-of-ours | GAF without L_align (task loss only) | Isolates the directional-alignment sub-claim |
| Control | GAF with L_align replaced by random-direction alignment (matched norm) | Tests whether solver-gradient direction matters vs any regularizer |
| Control | GAF with L_align replaced by alignment to noise-prediction residual (eps_fw - eps_ref) | Tests whether solver-gradient space is necessary |
| Transfer test | Apply GAF alignment loss to HarmoniCa feature caching | Tests generality of training principle |

### Why this setup validates the claim

The central claim is that aligning the forwarded-feature correction with the solver-gradient direction, rather than merely matching the denoising target, is what recovers quality lost by naive forwarding. Each baseline tests a distinct sub-claim. Unmodified fwDiT tests whether our training signal improves on fwDiT's own objective at equal sampling budget; if GAF's gain over fwDiT is real, it must come from the alignment term, not from extra capacity. SADA tests the mechanism claim that a training-time penalty beats a test-time accept/reject gate, since SADA's gate never touches forwarding weights. Pre-trained-plus-CFG tests the practical claim that forwarding can substitute for guidance. The ablation (dropping L_align, keeping L_task) is the decisive control: it holds architecture, data, and compute fixed and removes only the directional term, so any gap between full GAF and the ablation is attributable to alignment. The random-direction control tests whether any directional regularizer suffices or whether the solver-gradient direction specifically is necessary; if GAF does not beat random-direction alignment, the 'solver-gradient-space' novelty collapses. The noise-prediction-residual control tests whether aligning in solver-gradient space is redundant with aligning in noise-prediction space; if GAF does not beat it, the solver-gradient formulation adds nothing. The transfer test to HarmoniCa checks whether the alignment loss is a general training principle for cross-step reuse, not a single-paper patch. Unguided FID at a matched sampling budget is the right metric because it directly measures the quality of the trajectory the sampler integrates, which is exactly what the solver-gradient-space loss is designed to protect; a metric on noise-prediction error alone would not distinguish directionally-wrong-but-small corrections from directionally-right ones. Additionally, we measure the correlation between per-step cos(delta, g_ref) and end-to-end trajectory deviation (L2 between GAF and unaccelerated sampling paths) across steps, to ground the alignment-to-faithfulness link in data.

### Expected outcome and causal chain

**vs. fwDiT (unmodified)** — On a case where the projector outputs a correction whose magnitude is moderate but whose direction is nearly orthogonal to the solver update (common when late-layer features encode semantic content not yet reflected in the current step's gradient), unmodified fwDiT accepts it because its task loss only constrains the noise prediction at that step, so the sample drifts off-trajectory and the error compounds over remaining steps, surfacing as elevated unguided FID. Our method instead penalizes `1 - cos(delta, g_ref)` so orthogonal corrections are driven toward the reference direction, keeping the integrated trajectory close to the frozen solver's. We expect a visible FID gap between GAF and fwDiT concentrated at low step counts (e.g., 10–20 steps), where per-step drift compounds most, and near-parity at high step counts (e.g., 50 steps).

**vs. SADA stability-gated sampling** — On a case where a sparse or forwarded step is accepted by the gate because the post-hoc stability criterion passes, yet the accepted correction is directionally biased (the gate checks stability, not alignment), SADA accumulates a small consistent bias that its per-step gate cannot see, producing fidelity degradation that shows up as a modest FID increase relative to the unaccelerated baseline. Our method instead shapes the projector during training so that forwarded corrections are directionally aligned by default, meaning the accepted steps are already the aligned ones rather than being filtered after the fact. We expect GAF to show a smaller FID gap to the unaccelerated baseline than SADA at comparable speedup, with the advantage largest where the gate's criterion is weakest (e.g., low step counts).

**vs. Pre-trained + CFG (matched budget)** — On a case where guidance is needed to reach low FID, the pre-trained-plus-CFG baseline spends its sampling budget on doubled forward passes, so at a matched budget it takes fewer effective steps and its samples show guidance-induced oversaturation alongside residual noise. Our method instead recovers unguided quality through forwarded cross-step information, so at the same budget it uses every step once and its samples should show neither oversaturation nor the noise floor of a starved step count. We expect GAF's unguided FID to approach the CFG baseline's FID at matched budget, with the observable signature being parity in FID but visibly different sample statistics (less saturation).

**vs. GAF without L_align (task loss only)** — This ablation holds architecture, data, and compute fixed and removes only the directional term. If the full GAF model and the L_align-ablated model produce indistinguishable unguided FID at matched budget, then the directional-alignment term contributes nothing and the central claim is wrong. We expect a significant FID gap (e.g., ≥0.5 FID) between full GAF and the ablation, concentrated at low step counts.

**vs. GAF with random-direction alignment** — This control replaces the solver-gradient direction with a random unit direction of matched norm. If GAF does not beat this control, the 'solver-gradient-space' novelty collapses because any directional regularizer would suffice. We expect GAF to outperform the random-direction control by a margin similar to its gain over the ablation, confirming that the specific solver-gradient direction matters.

**vs. GAF with noise-prediction-residual alignment** — This control aligns delta to the raw noise-prediction residual (eps_fw - eps_ref) instead of the solver gradient. If GAF does not beat this control, the solver-gradient formulation is redundant with aligning in noise-prediction space. We expect GAF to outperform this control, especially at low step counts where the solver gradient captures integration dynamics not present in the raw residual.

**vs. HarmoniCa with GAF alignment loss** — This transfer test applies the same alignment loss to HarmoniCa's feature caching. If the alignment loss improves HarmoniCa's FID at matched speedup, it supports the claim that the alignment principle generalizes beyond fwDiT. We expect a smaller but positive improvement (e.g., 0.2–0.5 FID) relative to unmodified HarmoniCa.

### What would falsify this idea

If the full GAF model and the L_align-ablated model produce indistinguishable unguided FID at matched budget, then the directional-alignment term contributes nothing and the central claim is wrong. Equally fatal: if GAF's advantage over fwDiT is uniform across step counts rather than concentrated at low step counts where per-step directional drift should compound, the posited causal mechanism is not the source of any gain. Additionally, if GAF does not beat the random-direction control or the noise-prediction-residual control, the solver-gradient-space novelty is falsified.

## References

1. fwDiT: Boosting Diffusion Transformers with Cross-Step Feature Forwarding
