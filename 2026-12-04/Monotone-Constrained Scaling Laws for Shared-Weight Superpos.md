# Monotone-Constrained Scaling Laws for Shared-Weight Superposition Transformers

## Motivation

Parameter-efficient architectures that reuse weights across depth and tokens, such as the Recurloop Transformer, have demonstrated FLOP efficiency up to 2.39x, but only across a narrow 113M–1.3B parameter sweep; there is no scaling-law closure that would let a practitioner predict whether loop depth or cross-token recurrence length remains beneficial at frontier scale. The root cause is structural: existing work treats the monotone consistency of shared-weight superposition under loop-depth refinement as an empirical observation from ablations, rather than as a testable invariant that could constrain extrapolation. Consequently, the field cannot distinguish a genuine architectural scaling property from a small-scale artifact, and practitioners lack any principled basis for choosing loop depth or recurrence length at larger scales.

## Key Insight

The gated RMS-rescaled feedback and asymmetric two-stream multiplexing of Recurloop induce a per-parameter capability function that is provably non-decreasing in loop depth under a stated norm-contraction condition, and this monotonicity invariant can be imposed as a shape constraint on a closed-form scaling law, converting an empirical trend into a certified extrapolation constraint.

## Method

**What it is.** We introduce MONOSCALE, a fitting and extrapolation framework that produces a closed-form capability-per-parameter law for the Recurloop superposition operator. Its inputs are (i) a grid of training runs over loop depth $d \in \{1,\dots,D_{\max}\}$, cross-token recurrence length $r \in \{0,\dots,R_{\max}\}$, and parameter count $N$, and (ii) a per-run monotonicity diagnostic computed from the gated feedback pathway; its output is a closed-form function $\hat{C}(N,d,r)$ with a certified monotone region in $d$ and an extrapolation bound to frontier $N$.

**Load-bearing assumption (stated explicitly).** The method assumes that the spectral norm $\rho(N,d,r)$ of the gated RMS-rescaled feedback Jacobian, when $\rho < 1$, is a valid certificate that validation loss is non-increasing in loop depth $d$. This assumption is load-bearing: the certified monotone subset and the exclusion of $\rho \ge 1$ runs both depend on it. We do not assume it silently; we test it directly (Phase 2b) and report the fraction of runs where it holds and the residual correlation between $\rho$ and observed non-monotonicity. If the assumption fails, the certified region is unverified and the extrapolation gains are reported as conditional on the empirically observed monotone region, not as certified.

**How it works.**

```pseudocode
# Phase 1: Architecture-parameterized sweep
# Feasible budget: N in {113M, 350M} for fitting; N=700M held out for extrapolation test.
# Depth grid d in {1,2,4,8}; recurrence grid r in {0,1,2,4}.
# 3 seeds per cell. Total runs: 2 scales * 4 depths * 4 recurrences * 3 seeds = 96 runs.
for N in {113M, 350M}:
    for d in {1,2,4,8}:
        for r in {0,1,2,4}:
            for seed in {0,1,2}:
                train Recurloop(N, d, r) with gated RMS-rescaled feedback
                record C(N,d,r,seed)  # validation loss at matched tokens/FLOPs
                record rho(N,d,r) = max_layer ||J_feedback||_2  # spectral norm of gated feedback Jacobian, estimated by 20 power-iteration steps

# Phase 2: Monotonicity certificate (per run)
# Under asymmetric two-stream multiplexing, the carried-history stream is
# gated by alpha_t = sigmoid(W_g h_t) with RMS rescaling s_t = sqrt(mean(h_t^2)).
# Certificate: if rho(N,d,r) < 1 for all layers, then C(N,d+1,r) <= C(N,d,r).
# We estimate rho empirically via power iteration on the feedback Jacobian
# and flag runs where rho >= 1 as certificate violations.

# Phase 2b: Certificate validation (direct test of the load-bearing assumption)
# For each (N,r) pair, run paired same-seed training at d and d+1 (d in {1,2,4}).
# Compute observed depth-marginal loss change Delta_obs = C(N,d+1,r) - C(N,d,r).
# Compute the composed depth-map Lipschitz constant L_composed by finite-difference
# perturbation of the input hidden state through d layers, and compare to prod_l rho_l.
# Report: (i) fraction of runs with rho<1; (ii) Spearman correlation between rho and
# sign(Delta_obs); (iii) mean |L_composed - prod_l rho_l| / prod_l rho_l.
# If correlation is not significantly negative (i.e., rho<1 does not predict Delta_obs<=0),
# demote rho to a descriptive covariate and report extrapolation gains conditional on
# the empirically observed monotone region, dropping the word 'certified'.

# Phase 3: Constrained closed-form fit
# Base law (Chinchilla-style in N) times a superposition factor:
#   C_hat(N,d,r) = A / N^a + B / (N^b * (1 + d)^g) + E(r)
#   E(r) = c0 + c1 * exp(-r / tau)
# Fit (A,a,B,b,g,c0,c1,tau) by minimizing squared error on certified runs
# (rho<1 and Delta_obs<=0 for all available paired depths).
# SUBJECT TO: g >= 0  (monotone in d)
#             dC_hat/dd <= 0 for all d in [1, D_max]  (enforced via g>=0 and B>=0)
#             tau > 0
# Runs with rho >= 1 or Delta_obs > 0 are excluded from the fit and reported separately.

# Phase 4: Extrapolation with certificate
# Fit on N in {113M, 350M}; predict C_hat at N=700M (held-out scale) for d in {1,2,4,8}.
# Report confidence band from bootstrap over certified runs (1000 resamples).
# Report the largest d* such that predicted marginal gain per parameter
#   Delta(d) = C_hat(N,d) - C_hat(N,d+1) exceeds a threshold epsilon = 0.01 nats.
```

**Why this design.** We chose a constrained parametric fit over an unconstrained neural scaling-law regressor because the monotonicity invariant must be a hard shape constraint, not a soft regularizer; the cost is that the functional form may underfit non-monotone regimes, which we accept by explicitly reporting certificate-violating runs separately. We chose the spectral-norm certificate $\rho < 1$ over a purely empirical monotonicity check because the gated RMS-rescaled feedback of Recurloop has a known contraction structure that makes $\rho$ the natural diagnostic; the cost is that power iteration on the feedback Jacobian is an approximation, which we mitigate by validating $\rho$ against finite-difference perturbation tests on a subset of runs (Phase 2b) and by reporting the correlation between $\rho$ and observed depth-marginal loss changes. We chose to parameterize loop depth $d$ and recurrence length $r$ as continuous control variables in the fit (rather than as categorical levels) because the extrapolation target is a continuous allocation decision; the cost is that integer-valued architectural choices are treated as points on a continuum, which we accept by rounding at deployment and reporting the rounding penalty. A domain expert would not describe MONOSCALE as a variant of Chinchilla or of standard neural scaling-law fitting because those methods fit an unconstrained power law in $N$ and $D$; MONOSCALE's contribution is the certificate-constrained superposition factor and the exclusion of certificate-violating runs, which changes both the estimator and its validity domain.

**Why it measures what we claim.** The spectral norm $\rho(N,d,r)$ measures the contraction margin of the gated feedback pathway because the assumption that the gated RMS-rescaled feedback operator is layerwise Lipschitz with constant $\rho$ makes $\rho < 1$ equivalent to non-expansive depth composition; this assumption fails when the gating saturates and the RMS rescaling amplifies small perturbations, in which case $\rho$ reflects local Jacobian geometry rather than a global contraction certificate. The fitted exponent $g$ measures the per-parameter capability gain from loop depth because the assumption that the superposition factor enters multiplicatively with the parameter-count term makes $g$ the elasticity of capability with respect to depth; this assumption fails when depth and parameter count interact non-multiplicatively (e.g., at very small $N$), in which case $g$ reflects a local slope rather than a scale-invariant elasticity. The recurrence decay $\tau$ measures the effective memory length of cross-token superposition because the assumption that carried-history influence decays exponentially with distance makes $\tau$ the decay constant; this assumption fails when the periodic multi-pass schedule introduces non-exponential periodicity, in which case $\tau$ reflects an average decay rather than a per-step constant.

## Contribution

['MONOSCALE, a certificate-constrained scaling-law fitting framework that takes loop depth and cross-token recurrence length as continuous control variables and imposes a spectral-norm-derived monotonicity constraint on the fitted capability-per-parameter function.', 'A per-run monotonicity diagnostic based on the spectral norm of the gated feedback Jacobian, together with an empirical characterization of which (N, d, r) regimes satisfy the contraction condition and which violate it.', 'A closed-form extrapolation procedure that reports the largest loop depth with positive marginal per-parameter gain at a target parameter count, along with bootstrap confidence bands over certified runs.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | Validation loss on held-out pretraining corpus | Matched-token loss is the capability proxy the law predicts |
| Primary metric | Extrapolation error of C_hat at held-out scale N=700M (fit on 113M and 350M) | Directly tests the fit-and-extrapolate claim without frontier training |
| Baseline | Unconstrained Chinchilla-style power law in N | Tests whether the superposition factor adds predictive value |
| Baseline | Unconstrained neural scaling-law regressor | Tests whether hard monotonicity constraints help, not hurt |
| Baseline | Empirical monotonicity check without rho certificate | Tests whether the contraction certificate is load-bearing |
| Ablation-of-ours | MONOSCALE fit including certificate-violating runs | Tests whether exclusion of rho>=1 runs drives the gain |
| Diagnostic | Phase 2b certificate validation: fraction of runs with rho<1, Spearman correlation between rho and sign(Delta_obs), and relative error between composed depth-map Lipschitz constant and product of layerwise rho | Directly tests the load-bearing assumption that rho<1 certifies monotone loss in d |

### Why this setup validates the claim

The central claim is that a certificate-constrained superposition factor yields a capability-per-parameter law that extrapolates to held-out scale N=700M better than unconstrained fits, and that the contraction diagnostic rho identifies where monotonicity genuinely holds. The unconstrained Chinchilla-style law tests the first sub-claim: if depth and recurrence carry real signal, a law ignoring them must extrapolate worse. The unconstrained neural regressor tests whether the hard shape constraint is a help or a hindrance. The empirical-only baseline tests whether rho is doing work beyond a post-hoc monotonicity scan. The ablation, by refitting with certificate-violating runs included, isolates whether the exclusion rule—not merely the functional form—produces the extrapolation gain. The Phase 2b diagnostic directly tests the load-bearing assumption: if rho<1 does not predict non-increasing loss in d, the certified region is unverified and we report gains conditional on the empirically observed monotone region. Extrapolation error at held-out scale is the right metric because it is exactly what the law is claimed to deliver; in-distribution fit quality would not distinguish a memorizing interpolant from a genuine capability law.

### Expected outcome and causal chain

**vs. Unconstrained Chinchilla-style power law in N** — On runs where depth d grows while N is held fixed, the Chinchilla-style law produces a flat or slightly worsening prediction because its only control variable is parameter count, so it cannot represent depth-driven capability gains. Our method instead carries the multiplicative superposition factor (1+d)^g, which absorbs the depth elasticity, so we expect the held-out-scale extrapolation error to drop most sharply on the high-d, low-N cells of the grid, with near-parity at d=1 where the two laws coincide.

**vs. Unconstrained neural scaling-law regressor** — On runs where the fitted surface is non-monotone in d (a local bump at intermediate depth), the unconstrained regressor produces a wiggling fit that extrapolates the bump forward and over-predicts capability at held-out scale, because it has no shape prior and treats the bump as signal. Our method instead imposes g>=0 and B>=0, forcing monotone decay in d, so we expect the regressor to fit training cells comparably but to diverge from ours precisely on the extrapolation band, with our curves remaining monotone where the regressor oscillates.

**vs. Empirical monotonicity check without rho certificate** — On runs where the gating saturates and the RMS rescaling amplifies small perturbations, the empirical check produces a monotonicity verdict from finite training noise alone and mislabels near-boundary runs as safe, because it has no access to the feedback Jacobian geometry. Our method instead flags these runs via rho>=1 and excludes them, so we expect the empirical baseline to show a cluster of large fit residuals concentrated on the flagged runs, while our fit residuals on the certified subset stay tight—a gap on the flagged subset with parity elsewhere. If Phase 2b shows that rho<1 does not predict non-increasing loss in d, we report this as a failure of the load-bearing assumption and present extrapolation gains conditional on the empirically observed monotone region.

### What would falsify this idea

If the extrapolation gain over the unconstrained Chinchilla-style law were uniform across the depth grid rather than concentrated in the high-d cells where the superposition factor is supposed to act, the claim that the factor captures depth-driven capability would be wrong. Likewise, if the certificate-violating runs showed no worse residuals than certified runs, or if Phase 2b showed no negative correlation between rho and observed depth-marginal loss increases, rho would not be identifying a real validity boundary and the exclusion rule would be unjustified.

## References

1. Recurloop Transformer: Superposition Across Depth and Tokens
