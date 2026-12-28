# Restartable Angular Schedules with Per-Layer Norm-Ratio State for Orthogonalized Optimizers

## Motivation

Existing optimization schedules for deep learning are defined on a single global scalar learning rate, so their warmup-stable-decay (WSD) and restart semantics cannot be transferred to per-matrix angular-step rules such as Angle-Scheduled Muon (ASM), which prescribes each update as a fraction of the current weight norm but never defines how that angular schedule behaves under phase restarts, continuous training, or domain adaptation. The root cause is structural: a restart defined on a scalar LR resets a quantity that ASM does not use, while the angular variable that ASM actually controls is coupled to each matrix's norm and therefore has no shared state across layers. Disentangling adaptive methods from learning-rate schedules (E1) and benchmarking optimizers across a crowded valley (E2) show that schedule semantics confound optimizer comparisons, yet no existing work defines restartable phase semantics over an angular variable with per-layer state.

## Key Insight

An angular-step schedule is restartable without losing its intended effective-learning-rate trajectory because the angular variable is the ratio of update norm to current weight norm, a scale-invariant quantity whose phase state can be carried explicitly per layer and whose restart preserves the same fractional geometry of the weight space across continuous training and domain shifts.

## Method

**What it is.** R-WSD-ASM (Restartable Warmup-Stable-Decay Angular Schedule for Muon) is a drop-in optimizer wrapper that takes Muon's orthogonalized update direction and, for every weight matrix, scales the update so that its length equals a scheduled fraction of that matrix's current norm. Its inputs are the orthogonalized direction, the current per-layer weight norm, and a per-layer norm-ratio state; its outputs are the scaled update and an updated state that survives phase restarts, checkpointing, and domain adaptation.

**Load-bearing assumption (stated explicitly).** The method assumes that the per-layer exponentially weighted norm-ratio state `S.ratio` is a meaningful, slowly-varying geometric anchor whose carried value across a restart (or domain shift) still reflects the layer's current norm regime, so that restarting the angular phase while preserving `S.ratio` yields a better effective-learning-rate trajectory than resetting it. This assumption is load-bearing because `S.ratio` enters the angular schedule through the anchor term `alpha_eff = alpha * (S.ratio / ratio_ref)` (see step 4 below); if `S.ratio` were not wired into `alpha`, the carried-state claim would be inert. The assumption is verified, not merely asserted, by the calibration procedure in step 2b and by the reset-state ablation in the experiment.

**How it works.**

```python
# Per weight matrix W (shape d x d), global step t, phase state S
# Schedule hyperparameters: warmup_steps W_u, stable_steps S_t, decay_steps D_t,
# peak angular step alpha_max, floor alpha_min, restart factor rho, state decay beta
# Anchor hyperparameters: ratio_ref (reference norm-ratio, set at cycle start),
#   anchor_clip (clip range for S.ratio / ratio_ref, default [0.5, 2.0]),
#   reestimate_steps R (post-restart re-estimation window, default 50 steps)

def r_wsd_asm_step(W, G, t, S, hparams):
    # 1. Muon orthogonalized direction (unchanged from Muon)
    U = muon_orthogonalize(G)                      # same direction as Muon
    # 2. Per-layer norm-ratio state: exponentially weighted ratio of
    #    update norm to weight norm, used to anchor the angular schedule
    w_norm = norm(W)
    ratio = norm(U) / (w_norm + eps)               # instantaneous angular ratio
    S.ratio = beta * S.ratio + (1 - beta) * ratio  # beta = 0.9, per layer
    # 2b. Restart-aware re-estimation: for the first R steps after a restart,
    #     re-estimate S.ratio from post-shift batches by decaying toward the
    #     instantaneous ratio with a faster rate beta_fast = 0.5, so the carried
    #     state is refreshed rather than left stale after an abrupt domain shift
    if S.steps_since_restart < R:
        S.ratio = beta_fast * S.ratio + (1 - beta_fast) * ratio
        S.steps_since_restart += 1
    # 3. Phase index within the current WSD cycle, restartable
    phase_t = (t - S.cycle_start) % (W_u + S_t + D_t)
    if phase_t < W_u:
        # warmup: angular step ramps linearly from alpha_min to alpha_max
        alpha = alpha_min + (alpha_max - alpha_min) * (phase_t / W_u)
    elif phase_t < W_u + S_t:
        alpha = alpha_max                         # stable phase
    else:
        # decay: cosine decay from alpha_max to alpha_min
        frac = (phase_t - W_u - S_t) / D_t
        alpha = alpha_min + (alpha_max - alpha_min) * 0.5 * (1 + cos(pi * frac))
    # 4. Anchor the angular step to the carried norm-ratio state:
    #    alpha_eff = alpha * clip(S.ratio / ratio_ref, anchor_clip)
    #    ratio_ref is set to S.ratio at the start of each cycle (cycle_start)
    anchor = clip(S.ratio / (S.ratio_ref + eps), anchor_clip[0], anchor_clip[1])
    alpha_eff = alpha * anchor
    # 5. Restart semantics defined on the angular variable, not a scalar LR:
    #    on restart, rescale alpha_eff by rho and reset phase; ratio state is
    #    carried (not reset) so the restart is anchored to the current geometry
    if S.restart_flag:
        alpha_eff = alpha_eff * rho
        S.cycle_start = t
        S.ratio_ref = S.ratio                     # re-anchor reference to current state
        S.steps_since_restart = 0
        S.restart_flag = False
    # 6. Scale orthogonalized direction to the scheduled angular step
    step = alpha_eff * w_norm * U / (norm(U) + eps)
    W_new = W - step
    return W_new, S
```

A phase restart is triggered by the caller (e.g., at a domain shift or a continuous-training checkpoint) by setting `S.restart_flag = True`; the per-layer `S.ratio` is preserved so the new cycle's angular schedule is anchored to the layer's current norm-ratio rather than reset to a global scalar. The anchor term `S.ratio / ratio_ref` is clipped to `[0.5, 2.0]` to bound the effect of stale state, and the post-restart re-estimation window `R = 50` steps refreshes `S.ratio` from post-shift batches so the carried state is verified rather than assumed.

**Why this design.** We chose to define the schedule on the angular variable (update norm divided by current weight norm) rather than on a global scalar learning rate because ASM's benefit comes from prescribing a fraction of the weight norm per update, and a scalar-LR restart would reset a quantity ASM does not use; the cost is that the schedule must be tracked per layer, increasing state memory. We chose to carry the per-layer norm-ratio state across restarts rather than reset it because the ratio encodes the layer's current geometry and resetting it would make the restarted cycle behave like a fresh initialization; the cost is that stale ratio state can lag after abrupt domain shifts, which is why we add the post-restart re-estimation window and the clipped anchor term. We chose a cosine decay to the angular floor rather than a step decay because the angular variable is bounded and a smooth decay avoids discontinuous jumps in weight-space geometry; the cost is that the decay length becomes a sensitive hyperparameter. Unlike Angle-Scheduled Muon, which fixes a single angular-step schedule with no restart semantics, R-WSD-ASM makes the angular variable itself the object of warmup-stable-decay phase logic and restart, and unlike a scalar-LR WSD schedule it cannot be applied by simply resetting a global learning rate.

**Why it measures what we claim.** The per-layer angular step `alpha_eff` measures the intended effective-learning-rate trajectory because the assumption that update length proportional to current weight norm is equivalent to a fixed angular displacement in weight space holds when the orthogonalized direction is approximately tangent to the weight sphere; this assumption fails when weight norms change rapidly (e.g., during aggressive decay), in which case `alpha_eff` reflects a transient radial component rather than pure angular motion. The per-layer norm-ratio state `S.ratio` measures the layer's current geometric scale because the assumption that an exponentially weighted ratio tracks the local norm regime holds when the ratio varies slowly relative to `beta`; this assumption fails after an abrupt domain shift, in which case `S.ratio` reflects the pre-shift geometry — the post-restart re-estimation window `R` and the clipped anchor term are the concrete mechanisms that bound this failure. The phase index `phase_t` measures progress through the warmup-stable-decay cycle because the assumption that a restart resets only the phase and not the geometry holds when `S.ratio` is carried; this assumption fails if a restart is triggered mid-warmup, in which case the phase index reflects a partial cycle rather than a full trajectory.

## Contribution

(1) R-WSD-ASM, a restartable warmup-stable-decay schedule defined on the per-matrix angular variable with explicit per-layer norm-ratio state, extending Angle-Scheduled Muon with phase semantics that survive continuous training and domain adaptation. (2) A design principle showing that restart semantics for angular-step optimizers must be carried on the angular variable and per-layer ratio state rather than on a global scalar learning rate, with a concrete state representation that makes restarts geometry-anchored. (3) An evaluation protocol for comparing restartable angular schedules against scalar-LR WSD and non-restartable ASM under continuous training and domain-shift settings.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | Language modeling with mid-run domain shift: GPT-2 small (124M params) pretrained on OpenWebText, then shifted at step 10k to a 50/50 mix of OpenWebText and a held-out domain (e.g., PubMed abstracts); 3 seeds (0, 1, 2) | Tests restart anchoring under distribution change |
| Primary metric | Validation loss on the shifted domain, measured at 100, 500, and 2000 steps after restart; plus per-layer post-restart loss spike regressed on `|log(S.ratio_after / S.ratio_before)|` | Directly detects schedule restart quality |
| Baseline | Muon (fixed orthogonalized update, no angular schedule) | Isolates value of angular scheduling |
| Baseline | Scalar-LR WSD restart (global LR reset to warmup value at restart) | Tests whether angular variable matters |
| Baseline | Angle-Scheduled Muon (fixed angular schedule, no restart semantics) | Tests restart and phase semantics |
| Baseline | R-WSD-ASM with `S.ratio` replaced by a constant 1.0 (anchor disabled) | Tests whether carried state is load-bearing |
| Ablation | Reset norm-ratio state on restart (`S.ratio` set to instantaneous ratio at restart) | Isolates carried geometry state |
| Ablation | Disable post-restart re-estimation window (`R = 0`) | Isolates re-estimation contribution |
| Stratification | Per-layer analysis grouped by `|log(w_norm_after_shift / w_norm_before_shift)|` quartiles | Tests where angular restart advantage concentrates |

Compute budget: 4 GPUs × 24 GPU-hours per run × 3 seeds × 6 configurations ≈ 1,728 GPU-hours total; checkpoint/restart trigger at step 10k (domain shift), with `S.restart_flag = True` set by the training loop.

### Why this setup validates the claim

The central claim is that defining warmup-stable-decay and restart on the per-layer angular variable, while carrying the norm-ratio state across restarts, improves post-restart optimization relative to scalar-LR restarts and fixed angular schedules. Muon isolates the contribution of angular scheduling itself; scalar-LR WSD restart tests whether the angular variable is the right object for restart; Angle-Scheduled Muon tests whether adding phase logic and restart semantics matters beyond a fixed angular schedule. The constant-`S.ratio` baseline tests whether the carried state is load-bearing rather than merely logged, and the reset-state ablation isolates the carried-geometry sub-claim. Validation loss immediately after restart is the right metric because it directly reflects how well the new cycle re-enters a productive optimization regime, rather than conflating the effect with long-horizon capacity or data effects. The domain-shift setting is essential because it is where stale versus carried geometry state should diverge most sharply, and the per-layer stratification by norm change makes the causal mechanism testable rather than aggregate.

### Expected outcome and causal chain

**vs. Muon** — On a case where a mid-run domain shift makes the current weight norm and gradient scale mismatch the original training regime, Muon produces a post-shift loss spike and slow recovery because its update scale is not explicitly tied to current per-layer geometry. Our method instead rescales each orthogonalized update to a scheduled fraction of the current weight norm, because the angular schedule adapts to the layer's present scale. We expect a noticeably smaller post-restart loss spike and faster recovery for our method, with parity on the pre-shift stable phase.

**vs. Scalar-LR WSD restart** — On a case where a restart is triggered mid-training and the scalar learning rate is reset to its warmup value, the scalar-LR baseline produces an abrupt effective step-size change that ignores each layer's current norm, because its restart resets a global quantity unrelated to angular displacement. Our method instead restarts the phase while preserving the per-layer norm-ratio anchor, because the restart is defined on the angular variable. We expect our method to show a clear post-restart loss advantage concentrated in layers whose norm changed most, and near-parity where norms were stable.

**vs. Angle-Scheduled Muon** — On a case where training continues across a domain shift without a fresh initialization, Angle-Scheduled Muon produces degraded post-shift loss because its fixed angular schedule has no restart semantics and cannot re-enter a warmup-stable-decay trajectory. Our method instead exposes explicit phase restarts on the angular variable, because its schedule state is restartable and carries geometry across cycles. We expect our method to recover faster after the shift, with the gap largest immediately after restart and shrinking as training stabilizes.

**vs. R-WSD-ASM with constant `S.ratio`** — On a case where the anchor term is disabled, the constant-`S.ratio` baseline produces a post-restart trajectory that differs from our method only through the anchor term `S.ratio / ratio_ref`, because all other components are identical. If our method outperforms this baseline, the carried state is load-bearing; if not, the anchor term is inert and the contribution reduces to phase-restartable angular scheduling. We expect a measurable gap concentrated in the high-norm-change quartile, with near-parity in the low-norm-change quartile.

### What would falsify this idea

If carrying the norm-ratio state across restarts yields no advantage over resetting it, or if the angular-schedule gain is uniform across layers rather than concentrated where weight norms changed most, then the claimed mechanism is not what produces the effect. Likewise, if scalar-LR WSD restart matches our method after domain shifts, the central claim that the angular variable is the correct object for restart would be wrong.

## References

1. Angle-Scheduled Muon: Replacing Implicit Step Decay with an Explicit Schedule
2. Rotational Equilibrium: How Weight Decay Balances Learning Across Neural Networks
3. Disentangling Adaptive Gradient Methods from Learning Rates
4. The Step Decay Schedule: A Near Optimal, Geometrically Decaying Learning Rate Procedure
5. Super-convergence: very fast training of neural networks using large learning rates
6. Reconciling Modern Deep Learning with Traditional Optimization Analyses: The Intrinsic Learning Rate
7. Characterizing signal propagation to close the performance gap in unnormalized ResNets
8. On the Overlooked Pitfalls of Weight Decay and How to Mitigate Them: A Gradient-Norm Perspective
