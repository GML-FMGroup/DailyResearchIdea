# Score-Contractive Recursive Diffusion Transformers with Trajectory-Coupled Depth

## Motivation

R-DiT introduces recursion depth as a compute-scaling axis and uses a learned time-adaptive recursion schedule, but it provides no structural guarantee that repeatedly applying the shared Transformer block preserves the denoising score or the sampling distribution as recursion depth changes across diffusion time. Because the shared block is an unconstrained residual update, deeper recursion can drift the predicted score away from the score-matching target, so the learned depth allocation is an empirical compute knob rather than an identifiable function of denoising progress. This is the same cross-path residual gap seen in depth-modifying diffusion Transformers such as TinyFusion, where pruning or repeating layers changes the denoising score without a formal depth-modification invariance.

## Key Insight

Constraining the shared Transformer block to a score-contractive residual map makes the recursion operator a nonexpansive fixed-point iteration on the score, so the recursion-depth schedule is identifiable from the denoising trajectory through a monotone score-consistency condition rather than being an unconstrained learned allocation.

## Method

**What it is.** SC-RDiT (Score-Contractive Recursive Diffusion Transformer) is a recursive DiT in which the shared Transformer block is wrapped as a score-contractive residual map and the number of recursive refinements at diffusion time $t$ is set by a closed-form monotone consistency rule. Inputs are a noisy latent $x_t$, diffusion time $t$, and recursion index $r$; outputs are a denoised score estimate $s_\theta(x_t,t)$ and the recursion depth $R(t)$ actually used.

**How it works.**

```pseudocode
# Shared block: one Transformer block B_theta with recursion modulation
# Inputs: x_t, t, recursion index r
# Score-contractive residual wrapper (score-space update)
# ScoreHead is spectral-normalized: Lip(ScoreHead) <= L_head (estimated by
# power iteration every 500 steps; L_head logged).
# Learned gain g_r in (0,1) is parameterized as sigmoid(a_r) with a_r init -2.0
# (so g_r ~ 0.12 at init), and is clipped to g_r <= 0.9 / L_head so that
# Lip(ScoreHead) * g_r < 0.9 < 1.
for r = 0 .. R(t)-1:
    h_0 = PatchEmbed(x_t)
    delta_r = B_theta(h_r, t, r)              # raw residual update
    # Score-space contractive step: update the score head output directly
    s_r = ScoreHead(h_r)
    f_r = ScoreHead(h_r + delta_r)            # candidate score from raw update
    s_{r+1} = s_r + g_r * (f_r - s_r)         # contraction on score output
    h_{r+1} = h_r + delta_r                   # hidden state still advances
    # Monotone score-consistency residual (per recursion step)
    c_r = || s_{r+1} - s_r ||_2 / (|| s_0 ||_2 + eps)
    if c_r < tau(t): break                # early stop when score is stationary

# Trajectory-coupled depth schedule (closed form, no learned allocator)
# Monotone consistency condition: R(t) is the smallest r such that
#   c_r <= kappa * (1 - alpha_bar(t)) / (1 - alpha_bar(t_prev))
# i.e. depth grows monotonically as the denoising trajectory progresses.
R(t) = min{ r : c_r <= kappa * SNR_ratio(t) }   # SNR_ratio from diffusion schedule

# Training objective
L = L_score(s_R(t), eps) + lambda * sum_r max(0, c_r - kappa*SNR_ratio(t))^2
```

Concretely, the shared block is a standard DiT Transformer block with recursion modulation conditioned jointly on diffusion time $t$ and recursion index $r$ (retaining R-DiT's modulation interface). The score head is spectral-normalized so that its Lipschitz constant $L_{\mathrm{head}}$ is bounded and measured by power iteration every 500 optimizer steps; the learned gain $g_r=\sigma(a_r)\in(0,1)$ is clipped to $g_r\le 0.9/L_{\mathrm{head}}$, so each recursion step is a contraction on the score head output with factor $L_{\mathrm{head}}g_r<0.9$. The score-consistency residual $c_r$ is the relative change in the score head output between recursion steps. The depth schedule $R(t)$ is not learned: it is the smallest recursion index whose consistency residual falls below a threshold proportional to the local signal-to-noise ratio ratio $\kappa\,\mathrm{SNR\_ratio}(t)$, which is monotone in diffusion progress. A hinge penalty enforces the same inequality during training. Hyperparameters: $\kappa=0.05$, $\lambda=0.1$, $\tau(t)=\kappa\,\mathrm{SNR\_ratio}(t)$, max depth $R_{\max}=8$. The threshold $\tau(t)$ is calibrated per noise level on a held-out calibration set of 512 ImageNet 256x256 samples: for each of 16 log-spaced $t$-bins we record the $c_r$ value at which the score stops changing under a reference unconstrained recursion (measured as $\|s_{r+1}-s_r\|/\|s_0\|$ plateauing over 3 consecutive steps), and set $\tau(t)$ to the 90th percentile of those plateau values in that bin; the calibrated $\tau(t)$ is then used in the stopping rule and the hinge penalty.

**Why this design.** We chose a score-space contractive residual wrapper over an unconstrained residual block because R-DiT's shared block is an arbitrary residual map whose repeated application has no fixed-point guarantee, accepting the cost that contraction can slow representation refinement and requires tuning the gain $g_r$. We chose a closed-form monotone threshold on the score-consistency residual over a learned depth allocator because a learned allocator (as in R-DiT's time-adaptive recursion) has no identifiability link to diffusion progress, accepting the cost that the schedule cannot adapt to instance-specific difficulty beyond what the residual reveals. We chose to enforce the same consistency inequality as a training hinge penalty over post-hoc depth selection because it couples the shared block's parameters to the depth rule during optimization, accepting the cost of an extra loss term and a second forward pass through recursion indices. A domain expert would not describe this as R-DiT with a regularizer: R-DiT's recursion modulation and time-adaptive recursion are retained only as the interface, while the load-bearing mechanism is the score-contractive residual and the closed-form trajectory-coupled depth rule, which R-DiT does not possess.

**Why it measures what we claim.** The score-consistency residual $c_r$ measures score preservation across recursion depth because the spectral-normalized score head and the clipped gain $g_r\le 0.9/L_{\mathrm{head}}$ make each recursion step a contraction on the score head output with factor $L_{\mathrm{head}}g_r<0.9$, so a small $c_r$ is equivalent to the score having reached a fixed point of the recursion operator; this assumption fails when the score head is poorly conditioned or the gain $g_r$ saturates, in which case $c_r$ reflects optimization stagnation rather than true score invariance. The threshold $\kappa\,\mathrm{SNR\_ratio}(t)$ measures denoising progress because the diffusion schedule's SNR ratio is monotone in $t$ and the threshold is calibrated per noise level on held-out data so that it fires only at measured score stationarity, so the depth rule $R(t)=\min\{r: c_r\le\kappa\,\mathrm{SNR\_ratio}(t)\}$ is identifiable as a function of diffusion progress; this assumption fails when the schedule is reparameterized non-monotonically (e.g., learned noise schedules), in which case $R(t)$ reflects the schedule parameterization rather than trajectory progress. The hinge penalty $\max(0,c_r-\kappa\,\mathrm{SNR\_ratio}(t))^2$ measures violation of the monotone consistency condition because it is zero exactly when the depth rule holds at every recursion index; this assumption fails when the penalty weight $\lambda$ is too small relative to $L_{\mathrm{score}}$, in which case the penalty reflects a soft preference rather than an enforced invariant.

## Contribution

(1) A score-contractive residual wrapper for shared Transformer blocks in recursive DiTs that constrains each recursion step to a nonexpansive map on the denoising score, together with a closed-form monotone consistency rule that makes recursion depth an identifiable function of diffusion progress. (2) A training objective that couples the shared block parameters to the depth rule via a hinge penalty on the score-consistency residual, replacing R-DiT's unconstrained learned depth allocation. (3) A design principle for depth-modifying diffusion Transformers: depth changes should be governed by a score-stationarity residual normalized by the diffusion schedule's SNR ratio rather than by a free learned allocator.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | ImageNet 256x256 class-conditional | Matches R-DiT evaluation, isolates recursion effects |
| Primary metric | FID at matched compute budget | Directly detects score-quality gains from depth allocation |
| Baseline | R-DiT (recursive DiT) | Tests unconstrained recursion with learned time-adaptive depth |
| Baseline | DiT-XL (non-recursive) | Tests whether recursion adds value beyond standard depth |
| Baseline | TinyFusion-pruned DiT | Tests efficiency-parity against layer-pruning approach |
| Baseline | Closed-form SNR depth rule without contraction | Isolates the contractive wrapper as the novel component |
| Ablation-of-ours | SC-RDiT without hinge penalty | Isolates whether consistency enforcement drives gains |
| Diagnostic | Measured Lipschitz constant of shared block per recursion step | Verifies the contraction assumption empirically |
| Diagnostic | Calibrated vs. uncalibrated $\tau(t)$ | Verifies threshold fires at score stationarity, not stagnation |

### Why this setup validates the claim

The central claim is that coupling a score-contractive residual to a closed-form, SNR-monotone depth rule yields better score quality per unit compute than unconstrained recursion or static depth. ImageNet 256x256 with FID at matched compute is the right test because FID is sensitive to score-estimation error accumulated across the denoising trajectory, which is exactly what the contractive wrapper and depth schedule are designed to reduce. R-DiT tests the sub-claim that a learned, instance-agnostic allocator is inferior to a trajectory-coupled rule; DiT-XL tests whether recursion itself is load-bearing; TinyFusion tests whether the gains are competitive with architectural pruning rather than merely beating a weaker recursive baseline. The closed-form-SNR-depth-without-contraction baseline is the decisive control for the novel component: it uses the same trajectory-coupled depth rule but an unconstrained residual, so any gap isolates the contractive wrapper rather than the schedule. The no-hinge ablation is the decisive control for the coupling: if the hinge is what couples parameters to the depth rule, removing it should selectively degrade the late-trajectory regime where the monotone threshold binds. The Lipschitz diagnostic measures the actual Lipschitz constant of the shared block across recursion steps to check the contraction assumption, and the calibrated-vs-uncalibrated $\tau(t)$ diagnostic checks that the stopping rule fires at true score stationarity rather than at optimization stagnation. A small-scale prototype on ImageNet 64x64 (batch 256, 50k steps, 4x A100) validates the hinge penalty and depth rule before scaling to 256x256; the full 256x256 run is budgeted at ~2,000 A100 GPU-hours per model, with all baselines matched to the same total inference FLOPs.

### Expected outcome and causal chain

**vs. R-DiT** — On a case where the denoising trajectory reaches a high-SNR regime and the learned allocator has not seen enough similar instances to calibrate depth, R-DiT produces either over-recursion (wasted compute, no score change) or under-recursion (unrefined score) because its allocator has no identifiability link to diffusion progress. Our method instead sets depth by the smallest index where the score-consistency residual falls below a threshold proportional to local SNR ratio, because that threshold is monotone in trajectory progress. We expect a modest FID gap concentrated in the late-trajectory, low-noise regime, with near-parity early.

**vs. DiT-XL** — On a case where a fixed-depth non-recursive DiT must allocate the same parameter budget across all noise levels, DiT-XL produces a score estimate that is under-refined at high noise and over-parameterized at low noise because its depth cannot vary with diffusion progress. Our method instead spends recursive refinements where the consistency residual indicates the score has not yet reached its fixed point, because the contractive wrapper makes each step nonexpansive and the depth rule reads that residual. We expect SC-RDiT to match or slightly exceed DiT-XL FID at lower compute, with the advantage growing as the compute budget tightens.

**vs. TinyFusion-pruned DiT** — On a case where a pruned shallow DiT loses capacity that mattered for fine detail, TinyFusion produces degraded score estimates at low noise because layer removal is a static, depth-agnostic compression. Our method instead retains the shared block and varies recursion depth per diffusion time, because the contractive residual guarantees each recursion step improves the score rather than merely adding capacity. We expect SC-RDiT to reach comparable FID at similar inference cost, with the gap favoring SC-RDiT on low-noise detail and favoring TinyFusion only if the shared block is too small to represent the score at all.

**vs. Closed-form SNR depth rule without contraction** — On a case where the unconstrained residual is applied repeatedly at high recursion depth, the closed-form-rule baseline produces a score that drifts away from the score-matching target because its residual map has no fixed-point guarantee, so its depth rule fires on a stalled or drifting score. Our method instead applies the same depth rule to a score-space contraction with $L_{\mathrm{head}}g_r<0.9$, so the residual $c_r$ decreases monotonically toward the fixed point. We expect the gap to grow with recursion depth and to be largest in the late-trajectory regime where the depth rule binds.

### What would falsify this idea

If the no-hinge ablation matches SC-RDiT across the late-trajectory regime where the monotone threshold should bind, then the consistency penalty is not load-bearing and the claimed coupling mechanism is wrong. Likewise, if the measured Lipschitz constant of the shared block exceeds $1/g_r$ at any recursion step, or if the calibrated $\tau(t)$ fires at the same $c_r$ values as the uncalibrated threshold, then the contraction and stationarity assumptions are not doing what the design claims.

## References

1. R-DiT: Recursive Diffusion Transformers
