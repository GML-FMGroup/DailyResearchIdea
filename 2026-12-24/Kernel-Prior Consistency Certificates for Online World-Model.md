# Kernel-Prior Consistency Certificates for Online World-Model Control

## Motivation

Existing world-model controllers treat latent representation quality as the control lever: SunyaWM enforces an isotropic SIGReg prior and lets Mutual Phase-Coupled Attention infer state-action completions, while trajectory- and codebook-based world models (e.g., TrajWorld and DCWM) optimize transition prediction or discrete latent encodings. None of these methods certifies that the action-conditioned transition kernel remains dynamically consistent when the latent prior is re-estimated online under shifted dynamics, so distribution shift can be absorbed silently by latent geometry rather than detected at the transition-kernel level. This structural gap recurs across world-model lineages because representation quality is optimized while the relation between the prior and the action-conditioned dynamics is never subject to an online invariant.

## Key Insight

A bounded transport divergence between the action-conditioned transition kernel induced by Mutual Phase-Coupled Attention and the kernel implied by the re-estimated SIGReg prior is an online invariant that separates genuine dynamics shift from harmless latent reparameterization, because the prior-induced kernel is fixed by the prior update while the attention-induced kernel is fixed by the learned dynamics.

## Method

**What it is.** Kernel-Prior Consistency Certificates (KPCC) augment SunyaWM with an online certificate that compares two action-conditioned transition kernels at each prior re-estimation: the attention-induced kernel $K_\theta(s' \mid s, a)$ produced by Mutual Phase-Coupled Attention and the prior-implied kernel $K_\pi(s' \mid s, a)$ obtained by pushing the updated SIGReg isotropic prior through the learned action-conditioned flow. KPCC outputs a scalar transport budget $\delta_t$ and a certificate-conditioned reweighting of the 4-mode Masked Rectified Flow completions, triggering targeted transition-kernel correction or conservative fallback when $\delta_t$ exceeds a threshold.

**Load-bearing assumption (stated explicitly).** KPCC assumes that $K_\pi$, obtained by pushing the re-estimated SIGReg isotropic prior through the learned action-conditioned flow, is a valid, shift-free reference for the true action-conditioned dynamics, so that Sinkhorn transport between $K_\theta$ and $K_\pi$ isolates genuine dynamics shift rather than prior-update noise or harmless latent reparameterization. This assumption is made explicit because it is the equivalence on which the certificate rests: (A) the prior-implied kernel is a stationary reference and prior updates are uncorrupted; (F) under non-stationary latent batches the prior update itself is corrupted, in which case $\delta_t$ reflects prior-update noise rather than dynamics shift. To keep the assumption testable, the method includes a calibration and verification story: a frozen, slowly-updated replay buffer of observed $(s, a, s')$ transitions provides an empirically anchored reference $K_{\text{ref}}$; $\delta_t$ is computed as transport between $K_\theta$ and $K_{\text{ref}}$ (with $K_\pi$ retained as the prior-implied diagnostic kernel); the threshold $\tau$ is set per environment by dividing by the median Sinkhorn distance on stationary calibration batches; and prior re-estimation itself is gated (SIGReg updates are frozen when $\delta_t > \tau$) so the reference cannot be corrupted by the shift it is supposed to detect.

**How it works.**

```pseudocode
Input: SunyaWM model (SIGReg prior pi_t, MPCA attention, 4-mode Masked Rectified Flow F),
       planning state s_t, candidate action a_t, horizon H, budget B, threshold tau,
       frozen replay buffer R (observed (s,a,s') transitions), stationary calibration set C
Output: certified plan trajectory, fallback flag

0. Reference construction (empirical anchor):
   K_ref <- empirical_kernel(R, n_samples=256)          # frozen, slowly-updated replay buffer
   tau_env <- median_{batch in C} Sinkhorn_Wasserstein(K_theta(batch), K_ref, eps=0.05)
   tau <- tau_env * tau_mult                             # tau_mult=1.5, per-environment normalized

1. Prior re-estimation (online, gated):
   if delta_{t-1} <= tau:
       pi_t <- SIGReg_update(pi_{t-1}, recent latent batch Z_t)   # isotropic prior update
   else:
       pi_t <- pi_{t-1}                                           # freeze prior under shift

2. Kernel construction:
   K_theta <- sample_MPCA_transition(F, s_t, a_t, pi_t, n_samples=256)  # attention-induced kernel
   K_pi    <- pushforward(pi_t, learned_action_flow, n_samples=256)     # prior-implied kernel (diagnostic)

3. Certificate computation:
   delta_t <- Sinkhorn_Wasserstein(K_theta, K_ref, eps=0.05)    # bounded transport divergence
   cert_t  <- 1[delta_t <= tau]                               # binary certificate

4. Certificate-conditioned reweighting:
   for each of 4 flow modes m in {1..4}:
       w_m <- exp(-lambda * Sinkhorn_Wasserstein(K_theta^m, K_ref, eps=0.05))  # lambda=2.0
   normalize w_m; resample mode m* ~ Categorical(w)
   plan <- complete_trajectory(F, s_t, goal, mode=m*, horizon=H)

5. Invariant check and fallback:
   if delta_t > tau:
       trigger targeted transition-kernel correction:
           update MPCA attention parameters on (s_t, a_t) with
           consistency loss L_cons = Sinkhorn_Wasserstein(K_theta, K_ref, eps=0.05)
       if correction does not reduce delta_t below tau within K=3 steps:
           fallback <- conservative_plan(s_t, goal, horizon=H)  # shortest certified prefix
   else:
       fallback <- False

6. Outcome verification:
   predicted <- F(plan); certify if predicted matches goal within tolerance
return plan, fallback
```

**Why this design.** We chose a Sinkhorn-regularized Wasserstein transport budget over a KL divergence because the two kernels are defined on continuous latent state-action supports where KL can be infinite or support-mismatched; the transport formulation yields a finite, geometry-aware budget, accepting the cost of an entropic regularization bias controlled by $\epsilon=0.05$. We chose to reweight the four Masked Rectified Flow modes rather than discard all completions when the certificate degrades, because mode-level reweighting preserves useful partial plans while down-weighting inconsistent modes, accepting the risk that a single high-weight mode can still be locally wrong. We chose a targeted transition-kernel correction (updating only MPCA attention on the offending state-action pair) over full model retraining, because the certificate localizes inconsistency to the action-conditioned kernel rather than the representation, accepting that repeated corrections may drift the attention parameters. We anchor the reference in a frozen replay buffer and normalize $\tau$ per environment because the prior-implied kernel alone is a self-consistency residual between two functions of the same learned parameters, not an external reference; the empirical anchor and per-environment scale make the certificate testable against genuine dynamics shift rather than prior-update noise. Unlike DreamerV3 or TD-MPC2, which absorb shift through latent representation updates, and unlike DCWM's discrete codebook planning, KPCC never treats representation quality as the control lever; a domain expert would not describe it as a variant of those methods because the certificate is a kernel-level transport invariant, not a latent-space regularizer.

**Why it measures what we claim.** The Sinkhorn-Wasserstein divergence $\delta_t$ measures transition-kernel consistency because it compares the attention-induced kernel to the empirically anchored reference kernel $K_{\text{ref}}$ under the assumption that the frozen replay buffer is a stationary reference and prior updates are uncorrupted; this assumption fails when the replay buffer is itself non-stationary or the prior update is corrupted by non-stationary latent batches, in which case $\delta_t$ reflects prior-update noise rather than dynamics shift. The certificate-conditioned mode weight $w_m$ measures per-mode dynamical faithfulness because it assumes each flow mode's kernel divergence is independent of the others; this fails when modes share a common latent bias, in which case $w_m$ reflects shared bias rather than mode-specific inconsistency. The fallback trigger measures the severity of dynamics shift because it assumes the per-environment normalized threshold $\tau$ is calibrated to the transport scale of the environment; this fails when environment scales vary, in which case the trigger reflects scale mismatch rather than shift magnitude. The prior-implied kernel $K_\pi$ is retained as a diagnostic quantity: it measures the self-consistency residual between the prior-implied and attention-induced kernels, and because SIGReg enforces an isotropic, coordinate-axis-free prior carrying no action-conditioned dynamics information, $K_\pi$ reflects the flow's inductive bias rather than the environment; this is why $K_{\text{ref}}$ rather than $K_\pi$ is the primary reference in the certificate.

## Contribution

(1) Kernel-Prior Consistency Certificates (KPCC), an online invariant that computes a bounded Sinkhorn-Wasserstein transport divergence between the attention-induced and prior-implied action-conditioned transition kernels and uses it to reweight 4-mode Masked Rectified Flow completions. (2) A certificate-conditioned correction and conservative fallback mechanism that localizes dynamics shift to the transition kernel rather than absorbing it through latent geometry, with a threshold-calibrated trigger. (3) An evaluation protocol and ablation suite for kernel-level consistency certificates in visual world-model control.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | SunyaWM six-environment goal-reaching suite | Matches the base model's reported control settings. |
| Primary metric | Mean goal-reaching success rate | Directly measures whether certified plans reach goals. |
| Secondary metric | Detection latency (steps from shift onset to certificate trigger) and false-positive rate on stationary episodes | Tests whether the certificate tracks shift rather than noise. |
| Baseline | SunyaWM (uncertified) | Isolates the effect of the certificate itself. |
| Baseline | SunyaWM + KL consistency penalty | Tests whether Sinkhorn transport beats divergence matching. |
| Baseline | SunyaWM + scalar uncertainty gating | Tests whether kernel-level certificates beat generic gating. |
| Baseline | SunyaWM + MMD/energy-distance kernel consistency | Tests whether transport is more than a re-branded divergence. |
| Ablation-of-ours | KPCC without mode reweighting | Isolates the contribution of per-mode weighting. |
| Ablation-of-ours | KPCC with prior-implied $K_\pi$ instead of empirical $K_{\text{ref}}$ | Tests the load-bearing reference assumption directly. |
| Ablation-of-ours | KPCC without prior-update gating | Tests whether freezing SIGReg under shift matters. |

### Why this setup validates the claim

The central claim is that a transport-based kernel consistency certificate improves control under dynamics shift by detecting and correcting inconsistent action-conditioned transitions rather than relying on representation quality alone. The SunyaWM suite is the right substrate because it already reports strong goal-reaching success without horizon knowledge, so any gain must come from the certificate rather than a stronger backbone. Uncertified SunyaWM tests whether the certificate adds value at all; the KL-penalty variant tests the specific transport-over-divergence design choice; the scalar-uncertainty gate tests whether kernel-level structure matters beyond generic confidence; the MMD/energy-distance baseline tests whether the transport formulation is more than a re-branded divergence. The no-reweighting ablation isolates whether mode-level weighting, rather than correction alone, drives the predicted pattern. The $K_\pi$-vs-$K_{\text{ref}}$ ablation directly tests the load-bearing assumption that the prior-implied kernel is a valid dynamics reference, and the no-gating ablation tests whether prior-update corruption is a real failure mode. Mean success rate is the right primary metric because the claim is about completed control outcomes, not about the certificate's internal calibration; detection latency and false-positive rate are the right secondary metrics because a certificate that triggers on stationary episodes or late after shift is not measuring dynamics shift. A certificate that improves success only on shift-heavy settings and not on stationary ones is exactly the predicted signature.

### Expected outcome and causal chain

**vs. SunyaWM (uncertified)** — On a case where dynamics shift mid-episode, uncertified SunyaWM completes trajectories using stale action-conditioned transitions because it has no mechanism to flag kernel inconsistency. Our method instead computes the Sinkhorn transport between the attention-induced kernel and the empirically anchored reference kernel, reweights the four flow modes, and triggers targeted MPCA correction when the budget is exceeded. We expect a noticeable success gap concentrated on shift-heavy settings, with near-parity on stationary settings where no correction is triggered.

**vs. SunyaWM + KL consistency penalty** — On a case where the two kernels have mismatched supports, the KL-penalty baseline produces unstable or uninformative consistency signals because KL can be infinite or support-mismatched on continuous latent supports. Our method instead uses entropic Sinkhorn transport, which yields a finite geometry-aware budget and a usable per-mode weight. We expect our method to show a larger gain specifically on high-shift, high-dimensional settings where support mismatch is common, and parity where supports overlap.

**vs. SunyaWM + scalar uncertainty gating** — On a case where only one flow mode is dynamically inconsistent, scalar gating produces overly conservative plans because it collapses all mode-level information into one confidence value. Our method instead reweights each mode by its own transport divergence, preserving useful partial plans while down-weighting the inconsistent mode. We expect our method to retain more successful plans on mixed-consistency instances, visible as a success advantage on episodes where modes disagree rather than on uniformly easy ones.

**vs. SunyaWM + MMD/energy-distance kernel consistency** — On a case where the two kernels differ by a small latent reparameterization, MMD and energy distance are sensitive to the choice of kernel bandwidth and can flag harmless reparameterization as inconsistency. Our method instead uses a transport budget with per-environment normalization, which is invariant to invertible affine transforms of the latent space. We expect our method to show fewer false positives on stationary episodes and a larger success advantage on shift-heavy settings where the transport budget is informative.

**vs. KPCC with prior-implied $K_\pi$ instead of empirical $K_{\text{ref}}$** — On a case where the prior update is corrupted by non-stationary latent batches, the $K_\pi$ variant computes a self-consistency residual between two functions of the same learned parameters, so $\delta_t$ reflects prior-update noise rather than dynamics shift. Our method instead anchors the reference in a frozen replay buffer and gates prior updates when $\delta_t > \tau$. We expect the $K_{\text{ref}}$ variant to show higher detection latency and higher false-positive rate on stationary episodes, and lower success on shift-heavy settings, directly testing the load-bearing assumption.

**vs. KPCC without prior-update gating** — On a case where the prior is re-estimated on non-stationary latent batches, ungated SIGReg updates corrupt the reference and inflate $\delta_t$ even without true dynamics shift. Our method instead freezes prior updates when $\delta_t > \tau$. We expect the gated variant to show lower false-positive rate on stationary episodes and higher success on shift-heavy settings.

### What would falsify this idea

If KPCC's gain over uncertified SunyaWM is uniform across stationary and shift-heavy settings rather than concentrated where kernel inconsistency is predicted to occur, the certificate is not measuring dynamics shift. If the no-reweighting ablation matches full KPCC, then mode-level transport weighting is not the causal lever and the central mechanism claim is wrong. If the $K_{\text{ref}}$ variant does not outperform the $K_\pi$ variant on shift-heavy settings, the load-bearing reference assumption is false and the certificate is measuring prior-update noise rather than dynamics shift.

## References

1. SunyaWM: Dissolving Platonic Forms into Co-Arising State-Action Flow
