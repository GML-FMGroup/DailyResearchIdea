# Noise-Aware Quality-Diversity Selection with Calibrated Stochastic Paired Rollouts for Evolved Robot Controllers

## Motivation

Evolutionary robot-controller search as implemented in GigaEvo-Robotics evaluates each offspring and its parent on identical deterministic task configurations, so the paired comparison that drives selection cannot distinguish a genuine capability improvement from an improvement that exists only because the evaluation omitted actuator jitter, sensor dropout, and latency. The root cause is structural: a deterministic paired rollout produces a single scalar Q-score per controller, and a scalar comparison has no representation of execution variance, so any controller that trades mean performance for robustness is invisible to selection and is discarded as a tie or a regression. The same gap recurs across the evolutionary-robotics literature: endoskeletal robot generation (Generating Freeform Endoskeletal Robots) optimizes sensorimotor coordination with model-free RL and navigates the latent manifold with evolutionary strategies, but its fitness signal likewise carries no execution-noise model, and diffusion-based evolutionary search (Diffusion Models are Evolutionary Algorithms) treats selection as a denoising step over a deterministic objective. The result is that evolved controllers are tuned to the noise-free configuration they were scored on, and their robustness under stochastic real-world execution remains unestablished.

## Key Insight

If each paired rollout is executed under a shared, seed-pinned noise realization, the parent-offspring Q-score difference becomes a paired random variable whose variance is dominated by controller-specific noise sensitivity rather than by task sampling, so a lower-confidence-bound comparison of that difference selects for controllers whose advantage survives execution noise rather than for controllers that merely won a low-variance draw.

## Method

**What it is.** NASP-QD (Noise-Aware Stochastic Paired Quality-Diversity selection) is a drop-in replacement for the selection kernel of GigaEvo-Robotics. Its inputs are an offspring controller program, its parent program, a task configuration, and a noise profile; its outputs are a selection verdict (accept / reject / re-evaluate) plus a robustness statistic that is written back into the persistent skill library as a per-controller noise-sensitivity tag. It changes only how paired rollouts are produced and compared; the coding-agent refinement loop and the quality-diversity archive are inherited unchanged.

**Load-bearing assumption (stated explicitly).** The method assumes that under a shared, seed-pinned noise realization, the paired Q-score difference d[k] = q_off[k] − q_par[k] is dominated by a stable, controller-specific robustness gap rather than by state-dependent noise–controller interactions. In closed-loop control the noise realization enters the state trajectory, so a shared realization is not a common additive shift that cancels but a shared perturbation whose effect is multiplied by each controller's feedback gain; a latency spike amplified by the offspring's loop produces a difference that is an interaction term, not a robustness gap. This is the known variance-reduction failure of common-random-numbers (CRN) schemes when the two systems are nonlinear and dynamically coupled: CRN reduces variance only under monotonicity/synchronization conditions, and closed-loop robot controllers with different feedback gains are precisely non-monotone responders. The method therefore does not assume cancellation; it estimates the interaction term explicitly (step 3b) and computes the LCB on the interaction-corrected difference.

**How it works.**

```pseudocode
NASP_QD_SELECT(offspring, parent, task_config, noise_profile, K=20, alpha=0.10):
  # 1. Shared noise realization: one seed per paired comparison
  seed <- hash(task_config.id, offspring.id, parent.id)
  rng  <- SeededRNG(seed)
  noise_batch <- SAMPLE_NOISE(noise_profile, rng, K)   # K realizations, shared by both

  # 2. Calibrated stochastic paired rollouts
  for k in 1..K:
    n_k <- noise_batch[k]                              # actuator jitter, sensor dropout, latency
    q_off[k] <- ROLLOUT(offspring, task_config, n_k)   # same task_config for both
    q_par[k] <- ROLLOUT(parent,    task_config, n_k)   # same n_k for both -> paired

  # 2b. Independent realizations for interaction estimation
  for k in 1..K:
    n_off_k <- SAMPLE_NOISE(noise_profile, rng, 1)     # offspring-specific draw
    n_par_k <- SAMPLE_NOISE(noise_profile, rng, 1)     # parent-specific draw
    q_off_ind[k] <- ROLLOUT(offspring, task_config, n_off_k)
    q_par_ind[k] <- ROLLOUT(parent,    task_config, n_par_k)

  # 3. Paired differences and distributional comparison
  d[k] <- q_off[k] - q_par[k]
  mean_d <- MEAN(d)
  se_d   <- SD(d) / sqrt(K)
  lcb    <- mean_d - T_QUANTILE(1 - alpha, K - 1) * se_d   # lower confidence bound, alpha=0.10
  cvar_d <- MEAN_OF_LOWEST_CEIL(K * alpha) of d               # tail-robust secondary statistic (K*alpha >= 2)

  # 3b. Interaction-corrected difference (two-way controller x noise-realization ANOVA)
  #     additive effect: mean over shared-realization scores
  #     interaction term: difference between shared-realization mean and independent-realization mean
  mu_shared_off <- MEAN(q_off)
  mu_shared_par <- MEAN(q_par)
  mu_ind_off    <- MEAN(q_off_ind)
  mu_ind_par    <- MEAN(q_par_ind)
  interaction   <- (mu_shared_off - mu_shared_par) - (mu_ind_off - mu_ind_par)
  d_corrected[k] <- d[k] - interaction
  mean_dc <- MEAN(d_corrected)
  se_dc   <- SD(d_corrected) / sqrt(K)
  lcb_c   <- mean_dc - T_QUANTILE(1 - alpha, K - 1) * se_dc
  cvar_dc <- MEAN_OF_LOWEST_CEIL(K * alpha) of d_corrected

  # 4. Noise-calibration gate: is the noise profile faithful?
  #     compare parent against a held-out reference controller under the same noise profile
  q_ref_det <- ROLLOUT(reference_controller, task_config, deterministic)
  q_ref_sto <- MEAN(ROLLOUT(reference_controller, task_config, noise_batch))
  gap <- |q_ref_sto - q_ref_det|
  tau <- CALIBRATION_TOLERANCE(noise_profile)   # derived from noise profile variance, see below
  if gap > tau:
      return RE_EVALUATE(noise_profile)          # noise mis-specified; do not select

  # 5. Verdict and robustness tag
  if lcb_c > 0 and cvar_dc > 0: verdict <- ACCEPT
  elif lcb_c < 0 and cvar_dc < 0: verdict <- REJECT
  else: verdict <- RE_EVALUATE(K <- 2 * K)       # underpowered; escalate K
  tag <- NOISE_SENSITIVITY(SD(d_corrected), mean_dc)
  return (verdict, tag, lcb_c, cvar_dc)
```

**Calibration tolerance derivation.** The tolerance tau is not fixed at 0.05; it is set to three standard errors of the reference controller's stochastic mean Q-score under the noise profile: tau = 3 * SD(q_ref_sto) / sqrt(K). This makes the gate sensitive to the noise profile's own variance rather than to an arbitrary constant.

**Why this design.** We chose a shared, seed-pinned noise realization across the parent and offspring rollouts over independent noise draws because independent draws inflate the variance of the paired difference by the sum of both controllers' noise sensitivities, which destroys the statistical power of the comparison when K is small; the cost is that a shared realization can correlate the two rollouts in a way that hides controller-specific failure modes, which we mitigate by estimating the interaction term explicitly (step 3b) and by also reporting the CVaR of the interaction-corrected paired differences over the same batch. We chose a lower-confidence-bound criterion over a simple mean-difference threshold because a mean threshold rewards a controller that is better on average but occasionally catastrophic, whereas the LCB is monotone in the standard error and thus explicitly penalizes high-variance offspring; the cost is that the LCB is conservative and will reject some genuinely better controllers when K is small, which is why the underpowered case escalates K rather than silently rejecting. We chose to gate selection on a noise-calibration check that compares a held-out reference controller's stochastic mean Q-score against its deterministic Q-score over a tolerance derived from the noise profile's variance, rather than trusting the noise profile unconditionally, because a mis-specified noise profile (e.g., latency sampled from the wrong distribution) would make the LCB measure the wrong variance and could accept a controller that is robust to the wrong noise; the cost is that the gate occasionally forces re-evaluation and slows the search. We retained the existing quality-diversity archive and coding-agent refinement unchanged rather than redesigning them, because the archive's diversity pressure and the agent's program refinement are orthogonal to the selection statistic, and modifying them would confound the ablation; the cost is that the method inherits the archive's descriptor choices, which we do not tune. A domain expert would not describe this as a variant of standard paired-rollout evaluation or of CVaR-constrained RL, because those treat the noise realization as either absent or adversarially optimized, whereas NASP-QD treats the shared realization as a variance-reduction device, explicitly estimates the interaction term, and uses the LCB as a robustness filter, and the calibration gate has no counterpart in either.

**Why it measures what we claim.** The interaction-corrected paired difference d_corrected[k] = d[k] − interaction measures the controller-specific robustness advantage of the offspring over the parent because the interaction term estimated from independent realizations removes the state-dependent noise–controller interaction that would otherwise contaminate the shared-realization difference; this assumption fails when the interaction term is not stable across the K realizations (e.g., when the noise realization interacts non-additively with the controller's closed-loop state in a way that varies with the seed), in which case d_corrected[k] reflects a state-dependent interaction rather than a stable robustness gap. The lower confidence bound lcb_c measures the probability that the offspring is genuinely better under the noise distribution because the paired-difference standard error is an unbiased estimate of the sampling variance of mean_dc under the assumption that the K realizations are exchangeable draws from the noise profile; this assumption fails when the noise profile is mis-specified or when the K realizations are not independent (e.g., seeded from a low-entropy hash), in which case lcb_c reflects the variance of the seed schedule rather than of execution noise. The CVaR of the interaction-corrected paired differences measures tail robustness because it averages the worst alpha fraction of the observed differences, under the assumption that the empirical tail of K=20 samples (with K*alpha >= 2) is representative of the true tail; this assumption fails when the tail is heavy and K is small, in which case cvar_dc reflects the few worst draws rather than a stable tail expectation. The calibration gap measures the faithfulness of the noise profile because it compares a held-out reference controller's stochastic mean against its deterministic score, under the assumption that the reference controller's deterministic score is a stable noise-free reference; this assumption fails when the reference controller itself was selected under a different noise profile, in which case the gap reflects profile drift rather than mis-calibration.

## Contribution

(1) A noise-aware quality-diversity selection kernel (NASP-QD) that replaces deterministic paired rollouts with shared-seed stochastic paired rollouts and a lower-confidence-bound plus CVaR comparison, providing a concrete mechanism for evolving controllers against execution noise. (2) A noise-calibration gate that detects mis-specified noise profiles by comparing a reference controller's stochastic and deterministic Q-scores, converting an unstated assumption of stochastic evaluation into an explicit, checkable condition. (3) A per-controller noise-sensitivity tag written into the persistent skill library, enabling downstream searches to condition on robustness rather than only on mean Q-score.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | BEHAVIOR-1K long-horizon tasks | Matches GigaEvo's reported evaluation regime |
| Primary metric | Mean task-level Q-score gain per selection | Directly reflects selection verdict quality |
| Baseline | GigaEvo-Robotics paired-rollout selection | Tests whether shared-noise pairing beats default pairing |
| Baseline | Mean-difference threshold selection | Tests whether LCB robustness filter beats naive mean |
| Baseline | Independent-noise paired evaluation | Tests whether shared realization reduces variance |
| Baseline | Cost-matched GigaEvo (8x deterministic rollouts) | Isolates statistical mechanism from extra rollout budget |
| Ablation-of-ours | NASP-QD without calibration gate | Tests whether the calibration gate carries the gain |
| Ablation-of-ours | NASP-QD without interaction correction (shared-only) | Tests whether interaction correction carries the gain |

### Why this setup validates the claim

The central claim is that NASP-QD's shared-noise pairing plus interaction-corrected lower-confidence-bound verdict produces more reliable accept/reject decisions than the selection kernels it replaces, and that this reliability shows up as better evolved controllers on long-horizon manipulation. GigaEvo-Robotics' paired-rollout kernel is the right primary baseline because it isolates the pairing change: same archive, same coding agent, same tasks, only the noise handling differs. The mean-difference baseline isolates the LCB contribution, and the independent-noise baseline isolates the variance-reduction contribution of the shared realization; together they decompose the method into its two stated mechanisms. The cost-matched GigaEvo baseline (8x deterministic rollouts) controls for the extra rollout budget so the claimed gain is attributable to the statistical mechanism rather than to more evaluations. The no-calibration-gate ablation is the falsification lever: if the gate is doing nothing, removing it should leave performance unchanged. The no-interaction-correction ablation tests whether the interaction term is load-bearing. Mean task-level Q-score is the correct metric because it aggregates over the 14 BEHAVIOR-1K tasks and is exactly the quantity GigaEvo already reports, so a gain is directly interpretable as selection quality rather than an artifact of a new score. The design is falsifiable because each baseline targets a distinct sub-claim, so a uniform gain across all baselines would indicate the effect is not coming from the mechanism we named.

### Expected outcome and causal chain

**vs. GigaEvo-Robotics paired-rollout selection** — On a case where an offspring controller is marginally better on average but occasionally catastrophic under actuator jitter, the baseline's paired-rollout comparison produces an ACCEPT because a mean-difference verdict rewards the average and ignores the tail. Our method instead computes the interaction-corrected lower confidence bound and the CVaR of paired differences, so the catastrophic draws drag the LCB below zero and the verdict becomes REJECT or RE-EVALUATE. We expect a noticeable Q-score gap on the high-noise subset of BEHAVIOR-1K tasks and rough parity on the low-noise subset, because the mechanism only bites where execution noise is large.

**vs. Mean-difference threshold selection** — On a case where K is small and the offspring's advantage is real but noisy, the baseline produces an ACCEPT on a lucky draw and the archive fills with fragile controllers, so later searches build on brittle parents. Our method instead requires lcb_c > 0 and cvar_dc > 0, escalating K when underpowered rather than committing on a thin sample, so fragile offspring are filtered before they enter the skill library. We expect the gain to appear as fewer regressions in later generations and a higher final Q-score, concentrated in tasks where the archive is deep and compounding matters.

**vs. Independent-noise paired evaluation** — On a case where both controllers are individually noisy, the baseline's independent draws inflate the variance of the paired difference by the sum of both controllers' noise sensitivities, so the comparison is underpowered and the verdict is essentially a coin flip. Our method instead pins one seed per paired comparison so the shared realization cancels the task-sampling component, leaving the difference dominated by controller-specific sensitivity, and then corrects for the residual interaction term. We expect a clear separation on tasks with high execution noise and near-identical verdicts on deterministic tasks, since the variance-reduction device only matters when noise is present.

**vs. Cost-matched GigaEvo (8x deterministic rollouts)** — On a case where the baseline is given 8x more deterministic rollouts, it can reduce task-sampling variance but still cannot represent execution variance, so it remains blind to robustness. Our method instead uses the same rollout budget but allocates it to stochastic paired evaluations and interaction estimation, so the gain over this baseline isolates the statistical mechanism from the extra budget. We expect our method to outperform the cost-matched baseline on high-noise tasks and to match it on low-noise tasks.

**vs. NASP-QD without calibration gate** — On a case where the noise profile is deliberately mis-specified (e.g., latency sampled from the wrong distribution), the no-gate ablation will select controllers that are robust to the wrong noise, leading to a drop in final Q-score. Our method's calibration gate detects the mis-specification via the held-out reference controller and forces re-evaluation, preserving selection quality. We expect the gate to show a clear benefit only on the mis-specified-noise subset.

**vs. NASP-QD without interaction correction (shared-only)** — On a case where the offspring and parent have different feedback gains, the shared-only ablation will misattribute interaction effects to robustness, leading to incorrect verdicts. Our method estimates and subtracts the interaction term, yielding more accurate verdicts. We expect the interaction correction to improve selection accuracy on tasks with strong closed-loop coupling.

### What would falsify this idea

If the gain over all three baselines is uniform across high-noise and low-noise task subsets rather than concentrated where execution noise is large, then the shared-realization and LCB mechanisms are not the cause and the central claim is wrong. Equivalently, if removing the calibration gate leaves performance unchanged on tasks with a deliberately mis-specified noise profile, the gate is inert and the robustness-tag claim fails; and if removing the interaction correction leaves performance unchanged, the load-bearing assumption is not repaired and the method's core claim is unsupported.

## References

1. GigaEvo-Robotics: From Failed Rollouts to Reusable Skills for Long-Horizon Tasks in Simulation and on Real Robots
