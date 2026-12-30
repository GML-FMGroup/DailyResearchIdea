# Belief-Conditioned Change Matching for Goal Identification under Partial Observability

## Motivation

Change-space planners such as ChangeJEPA assume a goal image maps to a single desired change vector, and DINO-WM-style feature matching likewise treats the goal target as a deterministic point; when the goal is partially observed or ambiguous, this assumption silently produces an arbitrary target and the planner optimizes toward the wrong change. The root cause is structural: the goal-to-change map is a partial function of the observation, so any planner that commits to one change vector before planning discards the ambiguity instead of propagating it into the match score. This identifiability gap recurs across change-space and feature-space model-based planners, as seen in the reward-free JEPA planning study, where goal-conditioned comparisons are made without quantifying whether the latent goal is determined by the available observations.

## Key Insight

Because the goal-to-change map is many-to-one under partial observability, the correct planning objective is an expectation of the change-matching residual over a posterior over change vectors, and the entropy of that posterior is a direct, assumption-light signal of when the latent goal is identifiable in change space.

## Method

## Belief-Conditioned Change Matching (BCCM)

**What it is.** BCCM is a goal-identification and planning module that takes a goal image, a partial current observation, and a short observation history, and outputs a posterior distribution over desired change vectors together with a belief-conditioned match score used to rank candidate action sequences. It replaces the deterministic goal-image-to-change-vector map assumed by ChangeJEPA and the deterministic goal-feature target assumed by DINO-WM.

**Load-bearing assumption (stated explicitly).** BCCM assumes that the mixture posterior q_theta over desired change vectors is *calibrated* on held-out goal-observation pairs: its predictive intervals cover the true change vector at the nominal rate, and the goal encoder e_psi is injective on the goal set (distinct goal images do not collapse to the same embedding). Under this assumption, the posterior entropy H_belief is a monotone measure of true latent-goal identifiability, and the trace penalty tr(W Sigma_k^(m)) is a valid candidate-specific ambiguity cost. If the encoder collapses distinct goals into one embedding, H_belief reflects encoder aliasing rather than observational ambiguity; if the change predictor is systematically biased outside the training distribution, the score reflects bias rather than variance. Both failure modes are checked explicitly (Phase 0 and Phase 3 below) rather than assumed away.

**How it works.**

```pseudocode
# Inputs: goal image g, partial observation o_t, history h_t = [o_{t-k}, ..., o_t],
#         candidate action sequences {a^(1..M)}, learned change predictor f_theta,
#         learned change decoder d_phi, learned goal encoder e_psi
# Hyperparameters: d = 8 change coordinates, K = 4 mixture components,
#   diagonal Sigma_k, lambda_amb = 1.0, tau_H calibrated on 512 held-out ambiguous pairs,
#   calibration set size N_cal = 512, ensemble size E = 5 change predictors

# Phase 0: encoder-aliasing diagnostic (gates the interpretation of H_belief)
0.  for each held-out goal pair (g_i, g_j) with ||g_i - g_j||_1 > eps_pix:
0a.     aliasing_rate = fraction with ||e_psi(g_i) - e_psi(g_j)||_2 < eps_emb
0b.     # eps_pix = 0.05 (normalized pixel L1), eps_emb = 0.01 (normalized embedding L2)
0c.     # if aliasing_rate > 0.05, H_belief is reported as encoder-aliasing, not ambiguity

# Phase 1: infer the posterior over desired change vectors
1.  z_goal      = e_psi(g)                       # goal embedding, dim 256
2.  z_obs       = e_psi(o_t)                     # partial current embedding, dim 256
3.  c_obs       = d_phi(z_obs)                   # current observable change coordinates, d = 8
4.  q_theta(.)  = GoalChangePosterior(z_goal, h_t, c_obs)   # diagonal-Gaussian mixture, K = 4 components
5.  {mu_k, Sigma_k, pi_k}_{k=1..K} = q_theta(.)  # posterior over desired change vectors delta* in R^d
5a. # Sigma_k is diagonal, initialized from held-out residual variances and then
5b. # calibrated by split conformal prediction on N_cal = 512 held-out pairs so that
5c. # the per-coordinate predictive interval has nominal coverage 0.90

# Phase 2: belief-conditioned match score for each candidate
6.  for each candidate a^(m):
7.      delta_hat^(m) = f_theta(z_obs, a^(m))    # predicted cumulative change, d scalars
7a.     # f_theta is an ensemble of E = 5 predictors; delta_hat^(m) is the ensemble mean
7b.     # and Sigma_a^(m) is the ensemble covariance of the E predicted change vectors
8.      residual^(m)  = delta_hat^(m) - mu_k      # per-component residual
9.      score^(m)    = - sum_k pi_k * E_{delta* ~ N(mu_k, Sigma_k)}[ ||delta_hat^(m) - delta*||^2_W ]
10.     # closed form: - sum_k pi_k * ( ||delta_hat^(m) - mu_k||^2_W + tr(W Sigma_k) )
11.     # the trace term is the ambiguity penalty; it is constant across candidates
12.     # only if Sigma_k is candidate-independent, so we recompute Sigma_k conditioned
13.     # on the candidate's predicted change to keep the penalty candidate-specific
14.     Sigma_k^(m) = Sigma_k + Sigma_a^(m)   # propagate ensemble action-conditional uncertainty
15.     score^(m)    = - sum_k pi_k * ( ||delta_hat^(m) - mu_k||^2_W + lambda_amb * tr(W Sigma_k^(m)) )
15a.    # W = diag(1 / s_j^2) with s_j the held-out residual std of change coordinate j

# Phase 3: identifiability readout and graceful degradation
16. H_belief = entropy of the mixture q_theta(.)     # scalar identifiability score
16a. # H_belief is only interpreted as observational ambiguity when aliasing_rate <= 0.05
17. if H_belief > tau_H:                             # tau_H calibrated on 512 held-out ambiguous pairs
18.     plan with a short-horizon information-gathering rollout that maximizes
19.     expected reduction in H_belief (one-step lookahead over the same change predictor)
20. else:
21.     select a* = argmax_m score^(m)
22. return a*, H_belief, {score^(m)}
```

Training uses offline reward-free trajectories: the posterior head is trained with a Gaussian negative log-likelihood on observed goal-to-change pairs, where the target change is measured from RGB trajectories exactly as in ChangeJEPA (position, angle, apparent scale), and the change predictor f_theta is trained jointly on cumulative change prediction. The ambiguity penalty tr(W Sigma_k^(m)) is weighted by a scalar lambda_amb (default 1.0) that is tuned on a held-out set of deliberately occluded goals. After NLL training, Sigma_k is calibrated by split conformal prediction on N_cal = 512 held-out goal-observation pairs (nominal coverage 0.90 per coordinate), and the ensemble of E = 5 change predictors is trained with different random initializations and data orderings on the same offline trajectories. The posterior head is a 2-layer MLP (hidden = 256, GeLU) outputting K = 4 component means, diagonal log-variances, and mixture logits; the goal encoder e_psi and change decoder d_phi share the same 2-layer MLP trunk (hidden = 256, GeLU). Training uses Adam (lr = 3e-4, batch size = 256) for 200k gradient steps, with lambda_amb and tau_H selected by grid search over {0.1, 0.5, 1.0, 2.0} and {0.5, 1.0, 1.5, 2.0} nats respectively on the held-out occluded-goal set.

**Why this design.** We chose a mixture posterior over change vectors rather than a single regressed vector because the goal-to-change map is genuinely many-to-one under occlusion, accepting the cost that planning must now evaluate K components per candidate. We chose to propagate action-conditional uncertainty into Sigma_k^(m) rather than treat the ambiguity penalty as a constant, because a constant penalty cannot distinguish candidates that resolve ambiguity from those that do not, accepting the cost of an ensemble of E = 5 change predictors. We chose an entropy-triggered information-gathering rollout rather than always planning to the posterior mean, because committing to the mean under high entropy is exactly the failure mode of ChangeJEPA, accepting the cost that the planner occasionally spends steps on exploration. We chose split conformal calibration of Sigma_k and an explicit encoder-aliasing diagnostic rather than trusting the NLL-trained variances, because the ambiguity we claim to detect is precisely the case where the training pairs contain only one sampled realization per observation, so an uncalibrated NLL head cannot be assumed to recover the multimodal posterior. This is not a variant of ChangeJEPA or DINO-WM: those methods score candidates against a single deterministic target, whereas BCCM scores candidates against a candidate-conditioned posterior and exposes posterior entropy as an explicit identifiability readout; a domain expert would not describe it as a reweighted nearest-neighbor match because the match score is an expectation over a generative posterior whose covariance depends on the candidate itself.

**Why it measures what we claim.** The posterior entropy H_belief measures latent-goal identifiability because, under the assumption that the mixture posterior is calibrated on held-out goal-observation pairs (i.e., its conformal predictive intervals cover the true change vector at the nominal 0.90 rate) and that the goal encoder is injective on the goal set (aliasing_rate <= 0.05), entropy is a monotone function of the volume of the set of change vectors consistent with the observations; this assumption fails when the goal encoder collapses distinct goal images into the same embedding, in which case H_belief reflects encoder aliasing rather than true observational ambiguity. The belief-conditioned match score measures robustness to ambiguity because, under the assumption that the ensemble action-conditional covariance Sigma_a^(m) correctly propagates predictor uncertainty into change space, the expected squared residual equals the true expected planning error; this assumption fails when the change predictor is systematically biased outside the training distribution, in which case the score reflects bias rather than variance. The trace penalty tr(W Sigma_k^(m)) measures the candidate-specific ambiguity cost because, under the assumption that Sigma_k is independent of the candidate before propagation, the propagated covariance isolates the uncertainty the candidate fails to resolve; this assumption fails when the posterior components are strongly correlated across candidates, in which case the penalty double-counts shared ambiguity.

## Contribution

(1) A belief-conditioned change-matching planner that scores candidate action sequences against a candidate-conditioned posterior over desired change vectors rather than a single deterministic goal change, with a closed-form expected-residual score that includes a propagated ambiguity penalty. (2) An identifiability readout based on posterior entropy over change vectors, together with a one-step information-gathering fallback that triggers when the latent goal is not identifiable from partial observations. (3) An offline reward-free training procedure for the goal-change posterior that reuses measured RGB change targets and requires no reward model or expert demonstrations.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Occluded-goal navigation with offline reward-free trajectories (D4RL AntMaze + a 2D/3D occluded-goal navigation suite, 100k–1M transitions) | Tests many-to-one goal-to-change ambiguity directly |
| Dataset (cross-domain) | Robotic manipulation with occluded goals (Meta-World push/peg tasks, 200k transitions) | Checks ambiguity mechanism beyond navigation |
| Primary metric | Goal-reaching success under occlusion, reported separately on occluded vs. unambiguous goal subsets | Detects ambiguity-induced planning errors, not average returns |
| Secondary metric | Posterior calibration: empirical coverage of 90% conformal predictive intervals on 512 held-out pairs; reliability diagram | Validates the load-bearing calibration assumption |
| Secondary metric | Encoder-aliasing rate on held-out goal pairs (fraction with embedding L2 < 0.01) | Gates interpretation of H_belief |
| Baseline | ChangeJEPA | Deterministic goal-to-change map; direct comparison |
| Baseline | DINO-WM | Deterministic goal-feature target; deterministic target comparison |
| Baseline | JEPA-based latent dynamics planner (reward-free offline) | Model-based planning reference under offline data |
| Ablation-of-ours | BCCM without entropy-triggered information gathering | Isolates the identifiability readout mechanism |
| Ablation-of-ours | BCCM with uncalibrated NLL Sigma_k (no conformal calibration) | Isolates the calibration repair |
| Ablation-of-ours | BCCM with single change predictor (no E = 5 ensemble) | Isolates candidate-specific uncertainty propagation |
| Ablation-of-ours | BCCM with constant trace penalty (candidate-independent Sigma_k) | Isolates the candidate-conditioned penalty |

### Why this setup validates the claim

The central claim is that scoring candidates against a candidate-conditioned posterior over desired change vectors, plus exposing posterior entropy as an identifiability readout, yields better plans than scoring against a single deterministic goal target when the goal-to-change map is genuinely many-to-one. ChangeJEPA tests exactly this sub-claim: it is the deterministic-change baseline whose assumed map BCCM replaces, so any advantage must appear on occluded goals rather than on unambiguous ones. DINO-WM tests a second deterministic-target variant, checking that the gain is not specific to one encoder or one change representation. The reward-free JEPA latent-dynamics planner tests whether the gain survives against a strong model-based planning reference that does not use change vectors at all. The ablation removing entropy-triggered information gathering while keeping the mixture posterior isolates whether the identifiability readout, not merely the mixture, drives the gain. The calibration ablation (uncalibrated NLL Sigma_k) and the ensemble ablation directly test the load-bearing assumption: if the gain disappears without conformal calibration or without the E = 5 ensemble, then the claimed ambiguity signal is not doing the work. The encoder-aliasing diagnostic and the reliability diagram make the calibration assumption empirically checkable rather than asserted. Goal-reaching success under occlusion is the right primary metric because the predicted failure mode is a wrong committed action under ambiguity, which success rate detects directly and average return can mask. A uniform gain across occluded and unambiguous subsets would not support the mechanism claim; a gain concentrated on occluded goals would.

### Expected outcome and causal chain

**vs. ChangeJEPA** — On a case where two goal images are consistent with the same partial observation and history but require different change vectors, ChangeJEPA regresses a single change vector and commits to its mean, producing a plan that satisfies neither goal. Our method instead infers a mixture posterior over desired changes, scores each candidate by its expected residual under that posterior, and when entropy is high spends a short rollout to reduce ambiguity. We expect a clear success gap concentrated on occluded-goal episodes, with near-parity on unambiguous goals where the posterior collapses to a single mode. We also expect the calibration ablation to show that removing conformal calibration reduces the occluded-goal gain, and the reliability diagram to show empirical coverage near 0.90 for the calibrated posterior versus under-coverage for the uncalibrated NLL head.

**vs. DINO-WM** — On a case where the goal feature is a deterministic target and the current partial view admits several consistent futures, DINO-WM optimizes action sequences toward one goal-feature target and cannot represent that the target is underdetermined, so it commits to a single trajectory that may reach the wrong configuration. Our method treats the goal as a distribution over change vectors and propagates action-conditional uncertainty into the score, so candidates that resolve ambiguity are ranked above those that merely match the mean. We expect the gap to appear on tasks with visually similar but functionally distinct goals and to shrink where goal features are unambiguous.

**vs. JEPA-based latent dynamics planner** — On a case where offline data are limited and the latent dynamics model is uncertain about the effect of a candidate action, the reward-free JEPA planner optimizes toward a goal feature without an explicit ambiguity signal, so it can select actions whose predicted effect is confidently wrong. Our method conditions the match score on the posterior and adds a candidate-specific trace penalty, so uncertain candidates are down-weighted and information-gathering is triggered when the posterior entropy is high. We expect better data efficiency and a larger gain on low-quality or low-diversity offline data than on high-quality data.

### What would falsify this idea

If the gain over ChangeJEPA and DINO-WM is uniform across occluded and unambiguous goals rather than concentrated where the goal-to-change map is many-to-one, the posterior-ambiguity mechanism is not what produces the improvement. If removing entropy-triggered information gathering leaves performance unchanged on high-entropy episodes, or if the calibrated posterior's reliability diagram shows coverage far from 0.90 or the encoder-aliasing rate exceeds 0.05, the identifiability readout is not doing the work we claim.

## References

1. Learning from Reward-Free Offline Data: A Case for Planning with Latent Dynamics Models
2. ChangeJEPA: Learning and Planning in the Space of Changes
3. DINO-WM: World Models on Pre-trained Visual Features enable Zero-shot Planning
4. Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture
5. Dream to Control: Learning Behaviors by Latent Imagination
