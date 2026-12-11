# Drift-Budgeted Sparse Editing: Adaptive Dense-Refresh Control from Measured Velocity-Residual Growth

## Motivation

Sparse localized inference (SLICE, arxiv:2612.16694) accelerates pretrained image editors by running only edit-relevant tokens, then periodically re-running all tokens to measure and correct the resulting prediction drift. The structural limitation is that SLICE's refresh cadence is an ad-hoc schedule: it assumes a single dense drift measurement stays valid for an unspecified number of subsequent sparse steps, with no calibrated model of how correction error accumulates as the interval lengthens. This is a field-level problem for efficient image generation, because every token-sparsification method that trades compute for drift (sparse attention, sparse denoising, cached features as in DreamCache) must decide when to re-synchronize, and none of them derives that decision from a measured error-growth law rather than a hand-tuned period.

## Key Insight

The per-step velocity residual that SLICE already measures at each dense refresh is not just a correction to be applied but also a direct sample of the drift-growth rate, so fitting a local error-accumulation model to successive residuals yields a refresh interval that holds accumulated correction error under a target tolerance without any extra forward passes.

## Method

**What it is.** DBS-Edit (Drift-Budgeted Sparse Editing) is a drop-in controller wrapped around a pretrained diffusion image editor that replaces SLICE's fixed refresh schedule. Its inputs are the editor's per-step velocity predictions on the selected sparse token set, the dense-evaluation drift measurements SLICE already performs, and a user-set tolerance τ on accumulated correction error; its output is, at every denoising step, a decision of *sparse step (reuse current correction)* or *dense step (re-measure and refit)*, plus the correction applied to sparse predictions.

**Load-bearing assumption (stated explicitly).** The controller assumes that the per-token velocity residual r_t = v_dense(t) − v_sparse(t) measured at a dense refresh is a sufficient statistic for the drift-growth rate g, such that a single scalar g fitted from successive residuals predicts accumulated correction error linearly over the intervening sparse steps (predicted_error = g·Δt) well enough to hold error under τ/κ. This assumption is load-bearing: if it fails, the budget test is optimistic and refreshes arrive later than the true budget requires. The method therefore includes (i) a per-token envelope fit that replaces the scalar g·Δt test with a worst-case per-token bound plus a curvature term, and (ii) a cheap consistency check that gates each sparse step, so the controller does not rely on residuals at different latent states being directly comparable.

**How it works.**

```pseudocode
# State: correction c (per-token velocity offset, vector over S), drift model g (scalar growth rate),
#        per-token envelope e (vector over S), curvature term h (scalar), step t
# Inputs: editor E, selected token set S with context, tolerance tau, safety factor kappa=1.5,
#         consistency-check sample size m=8 tokens, curvature weight lambda=0.1
# Every dense evaluation returns residual r_t = v_dense(t) - v_sparse(t) on tokens in S

initialize: run one dense step; c <- r_0 ; g <- None ; e <- |r_0| ; h <- 0 ; steps_since_refresh <- 0

for t in denoising_steps:
    if g is None or steps_since_refresh == 0:
        # no growth estimate yet -> must refresh to sample a second residual
        v <- E(all tokens)                      # dense step
        r <- v[S] - E_sparse(S, c)              # measure residual
        c <- r ; steps_since_refresh <- 0
        if previous residual exists:
            g <- max(eps, ||r - r_prev|| / delta_t)   # empirical drift-growth rate (scalar)
            e <- max(|r|, |r_prev|) + lambda * ||r - r_prev||   # per-token envelope
            h <- ||r - r_prev|| / delta_t                  # curvature term (change in residual direction)
    else:
        # per-token budget test: predicted error envelope over next step
        predicted_error_vec <- e + (g + h) * (steps_since_refresh + 1)   # vector over S
        predicted_error <- max(predicted_error_vec)                       # worst-case token
        # cheap consistency check: re-evaluate m random tokens in S densely
        sample_idx <- random_sample(S, m)
        r_sample <- E(sample_idx) - E_sparse(sample_idx, c)
        consistency_ok <- ||r_sample - c[sample_idx]|| <= tau / kappa
        if predicted_error <= tau / kappa and consistency_ok:
            v_sparse <- E_sparse(S, c)          # sparse step, reuse correction
            steps_since_refresh += 1
        else:
            v <- E(all tokens)                  # dense refresh triggered by budget or consistency
            r <- v[S] - E_sparse(S, c)
            # refit growth rate and envelope with the freshly measured residual (exponential smoothing, alpha=0.5)
            g <- alpha * (||r - c|| / max(1,steps_since_refresh)) + (1-alpha) * g
            e <- alpha * (|r| + lambda * ||r - c||) + (1-alpha) * e
            h <- alpha * (||r - c|| / max(1,steps_since_refresh)) + (1-alpha) * h
            c <- r ; steps_since_refresh <- 0
    apply v or v_sparse to the denoising update

# After each dense refresh, also recompute the context-retention width
# (number of source-context tokens kept around S) as width <- clip(round(beta / g), w_min, w_max), beta=0.02
```

Hyperparameters: tolerance τ (default 0.05 in velocity units, matching SLICE's reported residual scale), safety factor κ=1.5, smoothing α=0.5, curvature weight λ=0.1, consistency-check sample size m=8 tokens, context width bounds [w_min, w_max] inherited from SLICE's default context window, β=0.02.

**Why this design.** We chose an explicit linear error-accumulation model (predicted_error = g · Δt) over SLICE's fixed refresh period because the drift-growth rate g is directly observable from the residual sequence SLICE already computes, so the interval becomes a *derived* quantity rather than a tuned one, accepting the cost that a mis-estimated g (e.g., after a sharp edit-region change) can trigger an early or late refresh. We chose to refit g with exponential smoothing rather than a full regression over all past residuals because drift growth is non-stationary across denoising steps and recent residuals are more predictive, accepting the cost of noisier estimates early in the trajectory. We chose to re-derive the context-retention width from the same g rather than keep SLICE's fixed width because the two quantities trade off against the same drift budget, accepting the cost of an extra hyperparameter β. A domain expert would not call this a variant of SLICE: SLICE's calibrated predictors decide *when* to refresh from a heuristic on the same measurement, whereas DBS-Edit turns the measurement into a growth-rate estimate and derives the interval from an explicit error budget, so the controller's decision surface is a function of a fitted dynamical quantity rather than a schedule.

**Why it measures what we claim.** The per-step residual norm ||r_t − c|| measures *correction error growth* because the residual at a dense step is, by construction, exactly the offset between the sparse prediction and the full-editor prediction that the correction is supposed to cancel; this assumption fails when the edit region changes spatially between refreshes, in which case the residual reflects a *relocated* edit rather than accumulated drift. The fitted growth rate g measures the *local drift velocity* because successive residuals differ by the drift accrued over the intervening sparse steps under the assumption that the editor's velocity field is locally smooth in step index; this assumption fails at trajectory points where the denoiser's velocity changes sharply (e.g., the final few steps), in which case g over-estimates the steady-state drift. The per-token envelope e and curvature term h measure *worst-case per-token drift plus direction change* because they bound the residual vector componentwise and add the change in residual direction between refreshes; this assumption fails when the residual direction rotates faster than the smoothing can track, in which case the envelope is loose and triggers early refreshes. The budget test max(e + (g+h)·Δt) ≤ τ/κ measures *whether accumulated correction error stays under tolerance* because it assumes linear accumulation of per-step drift plus a curvature correction; this assumption fails when drift compounds super-linearly (large edits), in which case the test is optimistic and refreshes arrive later than the true budget requires. The consistency check ||r_sample − c[sample_idx]|| ≤ τ/κ measures *whether the sparse branch has diverged from the dense branch at the current latent state* because it re-evaluates a small random subset of tokens densely and compares to the correction; this assumption fails when the sampled tokens are not representative of the edit region, in which case the check misses divergence. The context width β/g measures *how much source context is needed to keep drift within budget* because it assumes context width and drift rate are inversely related; this assumption fails for edits whose relevant context is spatially distant, in which case width reflects proximity rather than drift control.

## Contribution

(1) A drift-budgeted refresh controller that converts the per-step velocity residual already measured by sparse editors into a fitted error-growth rate and derives the dense-refresh interval from an explicit tolerance, replacing fixed schedules with a measured-quantity-driven rule. (2) A design principle for token-sparsified diffusion editing: the same residual signal that supplies the drift correction also supplies the drift-growth estimate, so refresh scheduling and context-width selection can be co-derived from one fitted quantity rather than tuned separately. (3) An open controller module that wraps pretrained editors without retraining and exposes a single tolerance knob that trades speedup against editing fidelity.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Local edit benchmark from SLICE (Qwen-Image-Edit / FLUX.1 Kontext tasks) | Same edits where SLICE speedups were established |
| Dataset | Sparse-attention or cached-feature denoising setting (e.g., DreamCache-style feature caching) | Tests whether drift-budget controller generalizes beyond SLICE |
| Primary metric | Speedup at matched editing quality (dense-baseline parity) | Isolates whether adaptive refresh beats fixed schedule |
| Baseline | SLICE (fixed refresh schedule) | Direct predecessor; tests derived-interval claim |
| Baseline | Full dense editor (no sparsity) | Upper-bound quality, lower-bound speed reference |
| Baseline | SLICE with over-frequent refresh (conservative fixed period) | Tests whether adaptivity beats brute-force safety |
| Baseline | Kalman-filter or PI-controller on the residual (non-adaptive principled scheduler) | Tests whether fitted-growth-rate formulation is interchangeable with standard adaptive schedulers |
| Ablation-of-ours | DBS-Edit with fixed context width (no β/g re-derivation) | Isolates the context-width coupling contribution |
| Ablation-of-ours | DBS-Edit with scalar g·Δt test only (no per-token envelope, no consistency check) | Isolates the load-bearing assumption repair |
| Diagnostic | Empirical residual-growth curve (linear/sub-linear/super-linear) across denoising steps | Validates or replaces the assumed linear accumulation law |

### Why this setup validates the claim

The central claim is that replacing SLICE's fixed refresh schedule with a drift-budgeted, growth-rate-derived interval yields more speedup at equal editing quality, and that the same fitted growth rate can also set context width. SLICE is the correct primary baseline because it is the only method that already performs the dense-drift measurement our controller consumes; beating it on speed at matched quality directly tests whether the measurement is better used as a fitted dynamical quantity than as a heuristic trigger. The full dense editor anchors the quality ceiling and the speed floor, so any speedup claim is bounded by an honest reference. The conservative fixed-period SLICE variant tests the stronger sub-claim that adaptivity, not merely more refresh, drives the gain: if a brute-force frequent refresh matches our speedup, our budget logic adds nothing. The Kalman-filter or PI-controller baseline tests whether our fitted-growth-rate formulation is interchangeable with any standard adaptive scheduler; if it matches our speedup, the specific dynamical assumption about the velocity field that our linear model encodes adds no value. The fixed-context ablation isolates the second sub-claim, that width should track drift rate. The scalar-g ablation isolates the load-bearing assumption repair: if removing the per-token envelope and consistency check leaves speedup and quality unchanged, the repair is unnecessary. The empirical residual-growth diagnostic directly tests the linear-accumulation assumption by measuring whether the actual residual-growth curve is linear, sub-linear, or super-linear on the target benchmark, and reporting the fit residual as a diagnostic. Speedup-at-matched-quality is the right primary metric because our mechanism trades refresh count against correction error; a metric that ignores quality would reward skipping refreshes indiscriminately, and a pure quality metric would not detect the efficiency claim at all. Together these form a falsifiable test: the gain must be concentrated where drift rate is non-stationary, must shrink when the budget logic or width coupling is removed, and must not be matched by a standard adaptive scheduler.

### Expected outcome and causal chain

**vs. SLICE (fixed refresh schedule)** — On a case where the edit is local but the denoiser's velocity field shifts sharply mid-trajectory, SLICE refreshes on its fixed period, spending dense evaluations on steps where drift is already small and missing steps where drift spikes because its calibrated predictor treats the measurement as a trigger rather than a rate. Our method instead fits a growth rate from successive residuals and refreshes only when the predicted accumulated error crosses τ/κ, so dense steps concentrate where drift actually grows. We expect a visible speedup gap over SLICE on trajectories with non-stationary drift and near-parity on trajectories with steady drift, at matched editing quality.

**vs. Full dense editor** — On any local edit, the dense editor recomputes all tokens at every step, so a small edit costs a full redraw because it has no mechanism to restrict computation to the edited region and its context. Our method runs sparse steps on the selected token set with a reused correction and refreshes only under budget pressure, so computation scales with edit locality rather than image size. We expect a large, consistent speedup on local edits with editing quality within the competitive band SLICE already reports, and the gap should widen as the edited region shrinks relative to the image.

**vs. SLICE with over-frequent refresh** — On a case where drift is genuinely slow for most of the trajectory, a conservative fixed period pays dense cost at every short interval regardless of need, because its schedule cannot distinguish slow-drift from fast-drift phases. Our method instead observes a small fitted g and lengthens the interval automatically, so it spends its dense budget only where g rises. We expect our method to match this baseline's quality while achieving a higher speedup on slow-drift trajectories, and to converge toward the same refresh count on fast-drift trajectories where safety genuinely demands density.

**vs. Kalman-filter or PI-controller on the residual** — On a case where the velocity field is locally stationary in step index, a standard adaptive scheduler that treats the residual as a noisy measurement of a hidden state should match our speedup, because both derive intervals from the same signal. Our method's advantage should appear only where the velocity field is non-stationary and the edit region is fixed between refreshes: the per-token envelope and curvature term encode the assumption that drift accumulates linearly per token plus a direction-change correction, which a scalar Kalman or PI controller does not represent. We expect our method to match the Kalman/PI baseline on steady-drift trajectories and to outperform it on trajectories with sharp velocity changes or spatially structured drift, at matched editing quality.

**vs. DBS-Edit with scalar g·Δt test only (no per-token envelope, no consistency check)** — On a case where the edit region is fixed and drift accumulates linearly, the scalar test should match the full method, because the per-token envelope and consistency check add no information beyond the scalar rate. On a case where the edit region relocates or the velocity field changes sharply, the scalar test should be optimistic and refresh late, producing lower editing quality at similar speed. We expect the full method to match the scalar ablation on steady-drift trajectories and to outperform it on non-stationary trajectories, at matched speedup.

### What would falsify this idea

If our speedup over SLICE is uniform across slow-drift and fast-drift trajectories rather than concentrated where drift is non-stationary, the growth-rate mechanism is not doing the work and the gain is just a schedule retune. Likewise, if removing the β/g context-width coupling leaves speedup and quality unchanged on edits with spatially distant relevant context, the claimed drift-budget coupling is not real. If the empirical residual-growth diagnostic shows the curve is strongly super-linear and the per-token envelope plus consistency check do not recover quality, the load-bearing linear-accumulation assumption is false and the contribution reduces to a schedule retune.

## References

1. Edit What Matters: Context-Aware Sparse Inference for Visual Editing
