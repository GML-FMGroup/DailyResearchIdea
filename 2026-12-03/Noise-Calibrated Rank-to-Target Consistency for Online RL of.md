# Noise-Calibrated Rank-to-Target Consistency for Online RL of Few-Step Diffusion Generators

## Motivation

Rank-based online RL for few-step diffusion generators, as instantiated by DiffusionPOND, partitions rollouts into positive and negative sets purely by reward order and then matches a mixture of the online and negative distributions to the positive target. Because the partition is an order statistic of a noisy black-box reward, the positive target is a biased estimate of the reward-optimal generator: reward noise that is correlated with rollout identity (e.g., prompt difficulty or decoder stochasticity) can flip ranks, so the matched mixture converges to a distribution that reproduces the ranker's noise pattern rather than the true reward optimum. This is a meta-level failure shared by rank/advantage-based RL fine-tuning of diffusion models (DiffusionPOND, and the discrete-time RLHF formulation critiqued by Score-as-Action), namely that the reward signal is assumed to be a sufficient statistic for the desired generator distribution without any check that the induced distributional shift is identifiable from the ranking.

## Key Insight

A rank partition is only a valid reward-optimal target when the reward-induced ordering is identifiable up to the noise scale, so a noise-aware consistency condition between the matched mixture and a reweighted target — estimated from paired/repeated reward evaluations of the same rollout — is what makes the rank-to-target map well-posed rather than noise-fitting.

## Method

**What it is.** NCRT (Noise-Calibrated Rank-to-Target) is a drop-in calibration layer around DiffusionPOND's distribution-matching step. Inputs: a batch of N=64 rollouts from the evolving few-step generator (NFE=4), each with K=3 repeated black-box reward evaluations, and the current generator. Outputs: a calibrated positive target distribution, a consistency-regularized matching loss, and a scalar identifiability statistic that gates whether the batch is used for a generator update.

**Load-bearing assumption (stated explicitly).** NCRT assumes that the per-rollout reward variance s2_i estimated from K=3 repeated evaluations of the same rollout is a valid, unbiased estimate of the reward noise that actually flips ranks, so that inverse-variance shrinkage and the kappa-vs-sigma_pool gate correctly separate signal from noise. This assumption is load-bearing: if it fails (e.g., noise is correlated across rollouts sharing a prompt), the calibration layer can amplify the noise it claims to remove. The method below includes a concrete calibration/verification story for this assumption inside the existing structure: a between-rollout variance component is added to s2_i via prompt-perturbation replicates, and the gate is redefined on a held-out paired comparison whose sign-flip rate directly measures rank reliability.

**How it works.**

```pseudocode
# Per training step, batch of N=64 rollouts x_i ~ G_theta (NFE=4)
# K=3 repeated reward evaluations per rollout (fixed budget)
# Additionally, for each rollout x_i, evaluate under M=2 prompt-perturbation replicates
#   (same prompt, small paraphrase) to capture between-rollout/between-prompt noise component.
for i in 1..N:
    r_i[1..K] = black_box_reward(x_i)          # repeated evals, same rollout
    mu_i  = mean(r_i)
    s2_within_i = var(r_i)                     # within-rollout (aleatoric) variance
    # Between-rollout variance component from prompt-perturbation replicates:
    r_pert_i[1..M] = black_box_reward(x_i under prompt paraphrase m)  # M=2
    s2_between_i = var(r_pert_i)               # captures prompt-level/systematic noise
    s2_i = s2_within_i + s2_between_i          # total variance estimate (random-effects)

# (1) Noise-aware rank score: shrink toward batch mean by noise precision
w_i = mu_i / (s2_i + lambda)                   # lambda = 1e-2, noise floor
rank rollouts by w_i -> positive set P (top p=0.5, i.e., 32 rollouts), negative set M (rest)

# (2) Calibrated target: reweight positive rollouts by inverse noise variance
alpha_i = (1/(s2_i + lambda)) / sum_{j in P}(1/(s2_j + lambda))
q_pos(x) = sum_{i in P} alpha_i * delta(x_i)   # calibrated positive target
q_neg(x) = uniform over M
q_mix(x) = (1-beta) * q_theta(x) + beta * q_neg(x)   # beta = 0.5, as in DiffusionPOND

# (3) Consistency regularizer: matched mixture must agree with q_pos
#     under the generator's own score, weighted by rank reliability
rho_i = 1 - s2_i / (s2_i + lambda)             # reliability in [0,1)
L_match = D_KL(q_pos || q_mix)                  # DiffusionPOND matching term
L_cons  = sum_i rho_i * || score_G(x_i) - score_{q_pos}(x_i) ||^2
L = L_match + gamma * L_cons                    # gamma = 0.1

# (4) Identifiability gate: skip update if rank signal is noise-dominated
#     Redefined on a held-out paired comparison (same prompt, two rollouts)
#     whose sign-flip rate directly measures rank reliability.
#     For each of B=16 held-out prompt pairs (same prompt, two rollouts x_a, x_b):
#         evaluate r_a, r_b (single eval each)
#         flip_count += 1 if sign(r_a - r_b) != sign(true_reward_a - true_reward_b)
#     where true_reward is approximated by the noise-free reward (known in toy setting;
#     in real setting, use the mean of K=3 repeated evals as proxy).
#     flip_rate = flip_count / B
#     if flip_rate > tau_flip:  # tau_flip = 0.2 (20% sign flips)
#         skip generator update, keep collecting rollouts
#     else:
#         update G_theta with grad L
```

**Why this design.** We chose inverse-variance reweighting of the positive target over plain top-p selection because the rank order alone discards the magnitude of reward noise, accepting the cost that we need K=3 repeated reward evaluations per rollout plus M=2 prompt-perturbation replicates (total 5 reward queries per rollout) which raises reward-query cost by 5x. We chose a per-rollout noise estimate from repeated evaluations plus prompt-perturbation replicates over a learned reward-noise head because repeated evaluation requires no auxiliary model and its variance is directly the quantity that flips ranks, and the perturbation replicates add the between-rollout component that captures correlated noise, accepting the cost that the perturbation replicates require a paraphrase model (e.g., a fixed T5-based paraphraser) and may not capture all prompt-level bias. We chose a score-matching consistency regularizer over an explicit KL-to-target term because the generator's score is already available in the few-step diffusion parameterization, accepting the cost that the regularizer is only as good as the score estimate at NFE=4. We chose a hard identifiability gate (skip update when sign-flip rate > 0.2) over soft downweighting because a skipped update is auditable and prevents the failure mode where DiffusionPOND's matching term silently fits noise; the cost is slower wall-clock progress on noisy-reward batches. A domain expert would not describe this as a variant of DiffusionPOND because DiffusionPOND has no notion of reward noise at all: it treats the rank partition as ground truth, whereas NCRT makes the partition itself a calibrated, gated estimate and adds a consistency condition that can veto the update — the matched mixture is no longer trusted by construction.

**Why it measures what we claim (block D).** The rank fidelity of the positive set measures the purity of the positive target because we assume that a purer positive set (higher fraction of true-reward-above-median rollouts) yields a generator closer to the reward optimum; this assumption fails when a purer but lower-diversity positive set collapses the generator or when score_G at NFE=4 is too inaccurate for L_cons to track q_pos, in which case rank fidelity reflects only the ranking quality and not downstream generator improvement. The identifiability statistic (sign-flip rate on held-out pairs) measures rank reliability because we assume that the held-out paired comparison is representative of the batch's rank noise; this assumption fails when the held-out pairs are drawn from a different prompt distribution, in which case the gate may fire incorrectly. The consistency regularizer L_cons measures the agreement between the matched mixture and the calibrated target because we assume that the generator's score at NFE=4 is a faithful estimate of the score of q_mix; this assumption fails when the few-step generator's score is biased, in which case L_cons may penalize correct updates.

## Contribution

["A noise-calibrated rank-to-target layer (NCRT) that converts repeated black-box reward evaluations into an inverse-variance-reweighted positive target and a rank-margin identifiability gate, replacing DiffusionPOND's uncalibrated top-p partition.", "A score-matching consistency regularizer that ties the matched mixture to the calibrated target via the generator's own score, turning reward-noise reliability into a per-rollout weight on the matching gradient.", 'An empirical design principle: rank-based online RL for few-step diffusion generators should gate updates on a noise-normalized rank margin, since below that margin the matched mixture is not identifiable from the ranking.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Text-to-image RL with noisy black-box rewards (SD3.5-M-Turbo, NFE=4) | Matches DiffusionPOND's few-step regime where noise flips ranks. |
| Dataset (de-risking) | Toy 2D diffusion with analytic reward (known noise-free reward) | Validates rank-fidelity metric without proxy; de-risks core claim. |
| Primary metric | Reward-precision of top-ranked rollouts (rank fidelity) | Directly measures whether the positive set is signal, not noise. |
| Secondary metric | Downstream true reward (noise-free) on generated samples | Tests whether rank fidelity monotonic improves generator. |
| Baseline | DiffusionPOND (top-p rank, no noise handling) | Isolates the value of noise-aware ranking alone. |
| Baseline | DiffusionPOND + inverse-variance reweighting only | Tests calibration without the consistency regularizer or gate. |
| Baseline | DiffusionPOND + soft downweighting (no hard gate) | Tests whether the hard gate, not just soft weighting, matters. |
| Ablation-of-ours | NCRT without identifiability gate (always update) | Isolates the gate's contribution to avoiding noise-fitting. |
| Ablation-of-ours | NCRT with within-rollout variance only (no prompt-perturbation replicates) | Tests whether between-rollout variance component is necessary. |

### Why this setup validates the claim

The central claim is that DiffusionPOND's rank partition is treated as ground truth, so when reward noise is large enough to flip ranks, its matching term silently fits noise; NCRT's calibration, consistency regularizer, and gate should convert that failure into either a corrected update or an auditable skip. The dataset must therefore contain a controllable noise regime: we evaluate on SD3.5-M-Turbo at NFE=4 with black-box rewards whose per-rollout variance is injected (e.g., stochastic reward heads or subsampled human-preference proxies) so that some batches are noise-dominated and others are not. The primary metric — reward-precision of the top-ranked set, i.e., the fraction of rollouts in the positive partition whose true (noise-free) reward is actually above the batch median — is chosen because it is exactly the quantity DiffusionPOND assumes is 1.0 and NCRT explicitly estimates; downstream reward or VBench scores would confound ranking quality with generator capacity and reward-model bias. DiffusionPOND alone tests the sub-claim that noise-naive ranking degrades; reweighting-only tests whether calibration suffices without a consistency check; soft-downweighting tests whether the hard gate is necessary; and the no-gate ablation tests whether the gate itself, rather than the regularizer, drives the predicted gain. The toy 2D diffusion with analytic reward provides a ground-truth noise-free reward, allowing exact computation of rank fidelity and downstream true reward, de-risking the core claim before committing compute to SD3.5-M-Turbo. The ablation with within-rollout variance only tests whether the between-rollout variance component (from prompt-perturbation replicates) is necessary to capture correlated noise. Together these form a falsifiable test: if NCRT's advantage appears uniformly rather than concentrated on noise-dominated batches, the causal story is wrong.

### Expected outcome and causal chain

**vs. DiffusionPOND** — On a batch where per-rollout reward noise is comparable to the true reward gap between good and bad rollouts, DiffusionPOND's top-p partition selects rollouts whose high scores are noise artifacts, so its distribution-matching term pulls the generator toward mediocre outputs and reward-precision of the positive set collapses toward chance. NCRT instead shrinks each rollout's score by its estimated noise precision (including between-rollout variance from prompt-perturbation replicates) and reweights the positive target by inverse variance, so noise-inflated rollouts lose rank and target mass, and we expect a visible gap in rank fidelity concentrated on the high-noise batches with near-parity on low-noise batches. On the toy 2D diffusion with analytic reward, we expect NCRT to achieve higher downstream true reward than DiffusionPOND, confirming that rank fidelity improvement translates to generator improvement.

**vs. DiffusionPOND + inverse-variance reweighting only** — On a batch where a single rollout has a spuriously high mean but also high variance, reweighting-only still admits it to the positive set and assigns it non-trivial target mass, so the matched mixture is pulled toward a noisy sample with no mechanism to veto the update. NCRT's consistency regularizer downweights that sample via its reliability coefficient and its gate can skip the batch entirely when the sign-flip rate on held-out pairs exceeds 0.2, so we expect reweighting-only to improve rank fidelity over DiffusionPOND but still fit noise on the worst batches, while NCRT shows fewer update steps that move the generator in the wrong direction.

**vs. DiffusionPOND + soft downweighting (no hard gate)** — On a batch that is almost entirely noise (sign-flip rate near 0.5), soft downweighting still applies a small gradient from a partition that is essentially random, so over many such batches the generator drifts in a direction uncorrelated with true reward. NCRT's hard gate skips those updates and keeps collecting rollouts, so we expect soft downweighting to show slow but steady degradation of rank fidelity across consecutive noise-dominated batches, whereas NCRT's fidelity stays flat during skipped batches and improves once signal returns — the diagnostic signature is a divergence in trajectory shape, not a single-step difference.

**vs. NCRT without identifiability gate (always update)** — On noise-dominated batches, the no-gate ablation applies the calibrated matching loss even when the sign-flip rate is high, so it may still fit residual noise that survives inverse-variance reweighting. We expect the no-gate ablation to show lower rank fidelity than full NCRT on high-noise batches, with the gap concentrated where the gate would have fired, confirming the gate's contribution.

**vs. NCRT with within-rollout variance only (no prompt-perturbation replicates)** — On batches with prompt-level correlated noise, the within-rollout variance underestimates total noise, so the shrinkage weight w_i and reliability rho_i are too high for systematically biased rollouts, and the gate (if using within-rollout sigma_pool) may pass noise-dominated batches. We expect this ablation to perform worse than full NCRT on prompt-stratified noise, demonstrating the necessity of the between-rollout variance component.

### What would falsify this idea

If NCRT's rank-fidelity gain over DiffusionPOND is uniform across low-noise and high-noise batches rather than concentrated where rank flips are predicted, then the calibration is not doing what the causal story claims and the improvement comes from something else. Likewise, if the no-gate ablation matches NCRT on noise-dominated batches, the identifiability gate is not the mechanism preventing noise-fitting; and if downstream true reward does not improve despite rank-fidelity gains, the assumption that positive-set purity monotonically improves the generator is false.

## References

1. DiffusionPOND: Scalable and Online Reinforcement Learning for Few-step Diffusion Models
