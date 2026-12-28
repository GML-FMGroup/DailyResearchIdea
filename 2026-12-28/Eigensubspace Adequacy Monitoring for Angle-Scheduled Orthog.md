# Eigensubspace Adequacy Monitoring for Angle-Scheduled Orthogonalized Updates

## Motivation

Angle-Scheduled Muon (ASM) and Muon inherit a fixed orthogonalized direction rule that assumes the leading momentum eigensubspace remains the dominant gradient-information subspace throughout training, while ASM only rescales the update norm to a prescribed angular fraction. This structural inheritance leaves stage-dependent direction adequacy unmonitored: when the leading eigensubspace of the momentum matrix no longer captures dominant gradient information, ASM's angular-step magnitude control faithfully scales a stale direction, so the prescribed angular fraction is applied to an update that no longer tracks the dominant curvature or gradient structure. The root cause is the absence of any detection or adaptation mechanism for the direction rule itself, not a deficiency in magnitude scheduling.

## Key Insight

The leading eigensubspace of the momentum matrix is a valid surrogate for dominant gradient information only when the residual energy outside that subspace is small relative to the subspace energy; monitoring this spectral residual ratio provides a scale-free, optimizer-internal signal that detects direction inadequacy and triggers a refresh without requiring extra gradient evaluations or a second orthogonalization.

## Method

**What it is.** Eigensubspace Adequacy Monitoring (EAM) is a drop-in wrapper around Angle-Scheduled Muon (ASM) that computes, at each optimizer step, a spectral adequacy statistic from the momentum matrix and conditionally replaces the orthogonalized update direction with an eigensubspace-split update when the statistic crosses a threshold. Inputs are the momentum matrix $M_t$, the current weight matrix $W_t$, the prescribed angular fraction $\eta_t$, the refresh threshold $\tau$, and a short-window baseline of the adequacy statistic; outputs are the updated weight matrix $W_{t+1}$ and a per-step adequacy flag.

**Load-bearing assumption (stated explicitly).** EAM assumes that the leading eigensubspace of the momentum matrix $M_t$ is a sufficient statistic for the dominant gradient-information subspace, so that residual energy outside that subspace is equivalent to lost dominant information. This assumption is what makes $\rho_t$ a detector of direction inadequacy rather than a detector of momentum lag or heavy-tailed gradient noise. It fails when the gradient distribution is heavy-tailed or when momentum lags a sudden curvature change; in those cases $\rho_t$ reflects transient momentum noise rather than genuine direction inadequacy. The calibration and verification protocol below is designed to test this assumption directly rather than take it on faith.

**How it works.**

```pseudocode
# EAM step, given ASM angular fraction eta_t and threshold tau
M_t = momentum_update(grad_t, M_{t-1})          # Muon momentum buffer

# Rank-adaptive truncation: smallest r whose leading energy captures >= 0.90 of ||M_t||_F^2
# (r capped at min(rank, 32); computed via randomized SVD with 2 power iterations)
U, S, V = truncated_svd(M_t, r=r_t)              # r_t chosen from M_t's own spectral decay
E_in  = sum(S[:r_t]^2)                           # energy in leading eigensubspace
E_out = ||M_t||_F^2 - E_in                       # residual energy outside subspace
rho_t = E_out / (E_in + eps)                     # scale-free adequacy statistic

# Schedule-conditioned normalization: compare rho_t to a short-window baseline
# rho_bar_t = mean(rho_{t-16..t-1}) (initialized to rho_t at step 0)
rho_norm_t = rho_t / (rho_bar_t + eps)

if rho_norm_t > tau:
    # direction refresh: eigensubspace-split orthogonalized update
    D_t = U @ V.T                                # leading-subspace orthogonal direction
    R_t = M_t - U @ diag(S) @ V.T                # residual component
    # alpha_t is a function of the measured residual-to-noise ratio, not fixed
    # noise_ratio_t = ||R_t||_F^2 / (||M_t||_F^2 + eps); alpha_t = clip(1 - noise_ratio_t, 0, 1)
    alpha_t = clip(1.0 - (||R_t||_F^2 / (||M_t||_F^2 + eps)), 0.0, 1.0)
    D_refresh = D_t + alpha_t * R_t / (||R_t||_F + eps)
    direction = D_refresh / (||D_refresh||_F + eps)
    refresh_flag = True
else:
    direction = orthogonalize(M_t)               # standard Muon/ASM direction
    refresh_flag = False

# ASM angular-step magnitude control, retained unchanged
step_len = eta_t * ||W_t||_F
delta = step_len * direction
W_{t+1} = W_t - delta
```

Hyperparameters: truncation rank $r_t$ is chosen adaptively as the smallest rank capturing 90% of $\|M_t\|_F^2$ (capped at 32; randomized SVD with 2 power iterations, rank-8 default when the cap binds), refresh threshold $\tau=2.0$ on the schedule-normalized ratio $\rho_{\text{norm},t}$ (calibrated once on a held-out short run of 500 steps by selecting the threshold that maximizes validation-loss improvement over ASM at step 500), residual mixing coefficient $\alpha_t = \text{clip}(1 - \|R_t\|_F^2/\|M_t\|_F^2, 0, 1)$ (computed per step, not fixed), and the ASM angular fraction schedule $\eta_t$ inherited unchanged. The short-window baseline $\bar{\rho}_t$ is a 16-step moving average of $\rho_t$.

**Why this design.** We chose a rank-adaptive truncated-SVD spectral residual ratio over a full eigendecomposition because the leading eigensubspace is what Muon's orthogonalization implicitly relies on, and choosing $r_t$ from the momentum spectrum's own decay keeps the per-step cost comparable to the norm computations ASM already performs while avoiding the rank-truncation dependence of a fixed $r=8$, accepting the cost that very high-rank momentum structure is still not monitored. We chose a schedule-normalized threshold $\tau$ with a single held-out calibration over a learned or adaptive gate because a learned gate would reintroduce the coupling between direction and magnitude that ASM deliberately separates, accepting the cost that the threshold may be suboptimal for tasks with unusual spectral decay. We chose an eigensubspace-split refresh (leading-subspace orthogonal direction plus a scaled residual component) over a full orthogonalization reset because a full reset discards the accumulated momentum geometry that ASM's angular schedule is designed to exploit, accepting the cost that the residual mixing coefficient $\alpha_t$ introduces one additional per-step computation. Unlike the grafting experiment of Disentangling Adaptive Gradient Methods from Learning Rates, which decouples magnitude from direction only for offline evaluation, EAM makes the direction rule itself stage-adaptive while preserving ASM's explicit angular-step magnitude control, so a domain expert would not describe it as a variant of grafting or of ASM alone.

**Why it measures what we claim.** The computational quantity $\rho_t = E_{out}/E_{in}$ measures direction inadequacy — the degree to which the leading eigensubspace of the momentum matrix fails to capture dominant gradient information — because the assumption that the momentum matrix's leading eigensubspace is a sufficient statistic for the dominant gradient subspace makes residual energy outside that subspace equivalent to lost dominant information; this assumption fails when the gradient distribution is heavy-tailed or when momentum lags a sudden curvature change, in which case $\rho_t$ reflects transient momentum noise rather than genuine direction inadequacy. The schedule-normalized ratio $\rho_{\text{norm},t} = \rho_t / (\bar{\rho}_t + \epsilon)$ measures the stage-dependent need for a direction refresh because the assumption that a threshold on the deviation from the short-window baseline separates adequate from inadequate stages makes the flag equivalent to a stage transition rather than a response to the ASM angular schedule; this assumption fails when $\tau$ is miscalibrated for a task with different spectral decay, in which case the flag reflects threshold sensitivity rather than a true stage change. The residual mixing coefficient $\alpha_t = \text{clip}(1 - \|R_t\|_F^2/\|M_t\|_F^2, 0, 1)$ measures how much of the discarded residual energy should be reintroduced into the direction because the assumption that residual energy is informative but subdominant makes a residual-to-noise-ratio-dependent fraction equivalent to a conservative refresh; this assumption fails when the residual is dominated by noise, in which case $\alpha_t$ reflects noise injection rather than information recovery.

## Contribution

(1) Eigensubspace Adequacy Monitoring (EAM), a drop-in wrapper for Angle-Scheduled Muon that computes a scale-free spectral residual ratio from the momentum matrix and conditionally triggers an eigensubspace-split direction refresh while retaining ASM's explicit angular-step magnitude control. (2) The design principle that direction adequacy in orthogonalized updates can be monitored from optimizer-internal spectral quantities without extra gradient evaluations or a second orthogonalization, and that the refresh should be split (leading-subspace orthogonal direction plus scaled residual) rather than a full reset to preserve accumulated momentum geometry. (3) A diagnostic protocol relating the adequacy statistic $\rho_t$ to the prescribed angular fraction $\eta_t$, enabling analysis of whether direction refresh interacts with the angular-step schedule.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | nanoGPT language modeling (GPT-2 small, 124M params, 10k steps) | Muon/ASM native setting with spectral structure |
| Dataset | CIFAR-10 ResNet-18 (45k train / 5k val, 50 epochs) | Second architecture/modality for generalization check |
| Primary metric | Validation loss at fixed step budget (10k steps nanoGPT; 50 epochs CIFAR-10) | Directly detects direction-quality gains |
| Secondary metric | Subspace overlap (mean principal-angle cosine) between top-8 momentum eigenspace and top-8 gradient eigenspace, logged every 100 steps | Grounds the surrogate claim in data |
| Baseline | Angle-Scheduled Muon (ASM) | Isolates the refresh mechanism's contribution |
| Baseline | Muon | Tests whether refresh helps beyond fixed orthogonalization |
| Baseline | AdamW | Tests whether gains are Muon-specific |
| Baseline | Shampoo (rank-8 preconditioner) | Tests whether spectral residual ratio adds information beyond Shampoo's singular-value spectrum |
| Ablation-of-ours | EAM with τ=∞ (refresh disabled) | Confirms refresh, not overhead, drives gains |
| Ablation-of-ours | EAM with fixed α=0.5 (original) | Tests whether adaptive α improves over fixed mixing |
| Ablation-of-ours | EAM with fixed r=8 (original) | Tests whether rank-adaptive truncation matters |
| Ablation-of-ours | EAM with α=0, 0.25, 0.5, 1.0 sweep | Distinguishes information recovery from noise injection |

### Why this setup validates the claim

The central claim is that a spectral adequacy statistic on the momentum matrix detects stages where Muon's orthogonalized direction is misaligned with dominant gradient structure, and that an eigensubspace-split refresh recovers direction quality without disturbing ASM's magnitude control. ASM is the decisive baseline: it shares the angular schedule and differs only in the direction rule, so any gap between ASM and EAM isolates the refresh mechanism rather than schedule or magnitude effects. Muon tests whether the gain requires ASM's explicit angular control or arises from orthogonalization alone; AdamW tests whether the effect is specific to orthogonalized momentum methods. Shampoo is the novelty anchor: it already uses singular-value structure for preconditioning, so a gap between EAM and Shampoo isolates whether the residual ratio provides information beyond the singular-value spectrum. The τ=∞ ablation is the falsification anchor: it runs the identical truncated-SVD overhead and gating code path but never refreshes, so if EAM's gain survives with the refresh disabled, the claimed causal mechanism is wrong. The subspace-overlap diagnostic directly tests the load-bearing assumption: if ρ_t does not track the principal-angle alignment between the momentum eigenspace and the gradient eigenspace, then ρ_t is not measuring direction inadequacy. Validation loss at a fixed step budget is the right metric because direction inadequacy should manifest as slower loss descent per step, not as a final-accuracy difference confounded by schedule length. The CIFAR-10 ResNet-18 run tests whether the signal generalizes beyond nanoGPT.

### Expected outcome and causal chain

**vs. Angle-Scheduled Muon (ASM)** — On a case where the momentum matrix's energy spreads across many singular directions after a curvature shift, ASM produces an orthogonalized direction dominated by stale leading structure because its fixed rule cannot detect residual energy outside the leading subspace. Our method instead flags ρ_norm,t > τ and blends the leading orthogonal direction with a scaled residual component because the spectral ratio exposes the misalignment, so we expect a modest but consistent validation-loss gap concentrated in mid-training steps where ρ_norm,t spikes, with near-parity in early steps where ρ_norm,t stays low. The subspace-overlap diagnostic should show ρ_norm,t negatively correlated with principal-angle cosine at the same steps.

**vs. Muon** — On a case where the implicit step-size schedule drifts away from the curvature scale, Muon produces oversized or undersized angular steps because it lacks explicit magnitude control, confounding direction quality with step length. Our method inherits ASM's angular step length and adds only the conditional refresh, so we expect EAM to beat Muon by a larger margin than it beats ASM, with the extra gap appearing where Muon's step length is visibly mismatched rather than where ρ_norm,t crosses τ.

**vs. AdamW** — On a case with heterogeneous parameter scales across layers, AdamW produces per-coordinate preconditioned updates that ignore cross-coordinate spectral structure, so its direction is not directly comparable to an orthogonalized one. Our method operates on the momentum matrix's eigensubspace and preserves ASM's Frobenius-norm step, so we expect EAM to retain ASM's advantage over AdamW and to widen it slightly at stages where ρ_norm,t flags refresh, while parity holds on stages where neither Muon-family method has a structural advantage.

**vs. Shampoo** — On a case where the momentum matrix's singular-value spectrum is informative for preconditioning, Shampoo already exploits that spectrum and should match or beat EAM on steps where the residual ratio is low. Our method differs in using the residual ratio to gate a direction refresh rather than to precondition, so we expect EAM to match Shampoo on low-ρ_norm,t steps and to gain only on steps where ρ_norm,t spikes and Shampoo's fixed preconditioner cannot adapt; if EAM does not beat Shampoo on those steps, the residual ratio adds no information beyond the singular-value spectrum.

### What would falsify this idea

If the τ=∞ ablation matches EAM's validation loss, or if EAM's gain over ASM is uniform across all training steps rather than concentrated where ρ_norm,t crosses τ, or if the subspace-overlap diagnostic shows ρ_norm,t is uncorrelated with principal-angle alignment between the momentum and gradient eigenspaces, then the refresh mechanism is not the cause of any improvement and the central claim is wrong.

## References

1. Angle-Scheduled Muon: Replacing Implicit Step Decay with an Explicit Schedule
2. Rotational Equilibrium: How Weight Decay Balances Learning Across Neural Networks
3. Disentangling Adaptive Gradient Methods from Learning Rates
4. The Step Decay Schedule: A Near Optimal, Geometrically Decaying Learning Rate Procedure
5. Super-convergence: very fast training of neural networks using large learning rates
6. Reconciling Modern Deep Learning with Traditional Optimization Analyses: The Intrinsic Learning Rate
7. Characterizing signal propagation to close the performance gap in unnormalized ResNets
8. On the Overlooked Pitfalls of Weight Decay and How to Mitigate Them: A Gradient-Norm Perspective
