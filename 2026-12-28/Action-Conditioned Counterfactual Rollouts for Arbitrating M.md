# Action-Conditioned Counterfactual Rollouts for Arbitrating Motion World Model Actions

## Motivation

Motion World Models (MWMs) predict rich RGB, motion, and depth futures from the current observation and language instruction, but the Motion Dreamer's imagined future is not a function of any candidate robot action; the Action Expert maps internal features to an action chunk ex post, so the world model cannot answer 'what happens if I do A versus B' and therefore cannot verify or rank its own proposals. This structural gap recurs across world-model-for-control work: ReViWo learns view-invariant representations and a policy through interaction with a world model, and DreMa uses a compositional digital twin to generate data, but neither exposes an action-conditioned counterfactual future as an arbitration signal at inference time.

## Key Insight

Because the Motion Dreamer's joint RGB-motion-depth predictor can be conditioned on candidate action chunks and trained so that distinct actions produce separated, observation-consistent futures, the predicted future becomes an identifiable function of the action and the action-conditioned consistency residual can rank Action Expert proposals without a separate value model.

## Method

## What it is

**ACRO** (Action-Conditioned Rollout Arbitration) extends the MWM Motion Dreamer with an action-conditioned counterfactual rollout head and uses the resulting action-conditioned futures to rank Action Expert proposals. Inputs: current RGB observation, language instruction, and a set of candidate action chunks proposed by the Action Expert. Outputs: a predicted joint RGB-motion-depth future for each candidate chunk, a counterfactual consistency score per candidate, and the selected action chunk.

**Load-bearing assumption (stated explicitly):** ACRO assumes that the counterfactual consistency residual computed from the action-conditioned Motion Dreamer is a calibrated, monotone proxy for action quality — i.e., a lower residual/separation score for candidate k implies candidate k would actually yield higher task success — so that argmin over predicted-future residuals is equivalent to selecting the best action chunk. This is the classic model-based policy-selection failure mode: learned dynamics models are systematically overconfident off the data manifold, so model-predicted rollouts can rank candidate actions poorly exactly where candidates diverge (contact-rich, precision subsets). Because the same diffusion predictor both generates the futures and scores them, a predictor bias toward one modality (e.g., smooth RGB futures that ignore contact) is rewarded rather than penalized, and the margin term L_sep actively rewards futures that are merely *different*, not *correct*. The calibration procedure in Phase 2b below is the concrete test of this assumption; if the calibrated residual does not rank held-out executed actions by realized outcome, the arbitration claim is dropped and the contribution is reduced to action-conditioned rollout prediction.

## How it works

```pseudocode
# Phase 1: action-conditioned Motion Dreamer
obs = current RGB frames (view-tiled)
lang = language instruction
K = number of Action Expert proposals (K=8; pilot K=4)
a_k = Action Expert(obs, lang) for k in 1..K   # candidate action chunks

# Action tokens: each chunk is embedded by a 2-layer MLP (hidden=256, GeLU)
# into T_a=8 tokens, injected into the diffusion U-Net cross-attention
# alongside language tokens; all K candidates are batched in one U-Net
# forward pass (batch dimension K) to bound inference cost.
for k in 1..K:
    future_k = MotionDreamer(obs, lang, action_tokens(a_k))
    # future_k = (RGB_hat_k, motion_hat_k, depth_hat_k) over horizon H

# Phase 2: counterfactual consistency objective (training)
# Given observed next state s' and executed action a*:
L_obs   = ||future(a*) - s'||_1 over RGB, motion, depth
L_sep   = mean_{k != j} max(0, margin - d(future_k, future_j))
         # d = normalized L1 on motion+depth; margin = 0.1
L_cons  = L_obs + lambda_sep * L_sep   # lambda_sep = 0.5

# Phase 2b: calibration of the arbitration signal (held-out transitions)
# Hold out N_cal = 512 executed transitions (obs, lang, a*, s') from the
# training set; for each, compute raw score r_k = L_obs_like(future_k, obs)
# + lambda_sep * separation_penalty(future_k, {future_j}) for all K candidates
# and record realized outcome y_k (success / progress of executing a_k).
# Fit a monotone calibration map g: R -> R (isotonic regression, 1-D,
# non-decreasing) minimizing squared error between g(r_k) and y_k.
# Gate arbitration on g(r_k) rather than raw r_k; if the Spearman rank
# correlation between r_k and y_k on the held-out set is below rho_min = 0.3,
# arbitration is disabled and the method falls back to the Action Expert's
# top-likelihood proposal (contribution reduced to action-conditioned rollout
# prediction).

# Phase 3: arbitration at inference
# L_obs_like(future_k, obs): normalized L1 between predicted next-frame
#   motion/depth statistics (mean and variance of motion_hat_k and depth_hat_k
#   over the first H/4 steps) and the observed transition statistics computed
#   from obs and the most recent observed frame pair; scale-normalized by the
#   running std of those statistics over the last 100 transitions.
# separation_penalty(future_k, {future_j}): mean_{j != k} max(0, margin -
#   d(future_k, future_j)) with the same d and margin=0.1 as in training,
#   computed only over candidates j whose L_obs_like(future_j, obs) is within
#   the top-50% of the batch (asymmetric: collapse is penalized only among
#   candidates whose futures are consistent with observed transition
#   statistics, so hallucinated divergence is not rewarded).
scores_k = g(L_obs_like(future_k, obs)
             + lambda_sep * separation_penalty(future_k, {future_j}))
selected = argmin_k scores_k
```

## Why this design

We chose to condition the existing Motion Dreamer via action tokens injected into cross-attention rather than training a separate action-conditioned world model, because MWM's pretrained diffusion backbone already carries the RGB-motion-depth joint prior and a separate model would discard that data efficiency, accepting the cost that action conditioning must be learned with limited fine-tuning data. We chose a margin-based separation term over a contrastive InfoNCE loss because the counterfactual objective must reward agreement with the observed next state for the executed action while only penalizing collapse among distinct candidates, and a margin term does not require a large negative batch that robot datasets rarely provide, accepting the cost that the margin is a hyperparameter. We chose to arbitrate by ranking Action Expert proposals with the action-conditioned consistency residual rather than training a separate value or reward model, because the residual is computed from the same joint RGB-motion-depth predictor that generated the futures and therefore stays coupled to the world model's own geometry and motion cues, accepting the cost that arbitration inherits any bias in the predictor. A domain expert would not describe this as a variant of standard model-predictive control with a learned dynamics model or of DreMa's digital-twin data generation, because the arbitration signal is an action-conditioned counterfactual separation residual produced by the same diffusion predictor that proposes futures, not a separately trained dynamics or value function.

## Why it measures what we claim

The counterfactual consistency residual `L_obs` measures action-conditioned future faithfulness because the assumption that the executed action chunk is a sufficient statistic for the observed next state makes agreement with s' equivalent to correct action conditioning; this assumption fails when unobserved disturbances or contact events dominate the transition, in which case the residual reflects observation noise rather than action effect. The separation term `L_sep` measures counterfactual discriminability because the assumption that distinct candidate chunks induce distinct motion-and-depth futures makes a positive margin equivalent to an identifiable action-to-future mapping; this assumption fails when candidates are near-duplicates or when the task is insensitive to the action difference, in which case the term penalizes harmless similarity. The ranking score `scores_k` measures action quality because the assumption that lower consistency residual and higher separation from alternatives indicate a more plausible executed action makes the argmin equivalent to selecting the action whose predicted consequences best match the observed dynamics; this assumption fails when the predictor is systematically biased toward one modality, in which case the score reflects predictor bias rather than action quality. The calibration map `g` measures the monotonicity of that ranking because the assumption that the residual rank correlates with realized outcome rank on held-out executed transitions makes g a valid arbitration gate; this assumption fails when the predictor's bias is action-dependent (e.g., systematically favoring one action region), in which case g flattens and the rho_min gate disables arbitration rather than selecting a biased action.

## Contribution

(1) An action-conditioned counterfactual rollout head for the Motion Dreamer that conditions joint RGB-motion-depth diffusion on candidate action chunks via action tokens and trains with a counterfactual consistency objective combining observed-next-state agreement and margin-based separation among distinct candidates. (2) A design principle for world-model-based action arbitration: using the action-conditioned consistency residual of the same generative predictor that proposes futures to rank Action Expert proposals, rather than a separately trained value model. (3) An analysis of when action-conditioned separation is identifiable from limited robot data, including the failure modes of near-duplicate candidates and unobserved disturbances.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | MWM robot learning benchmarks | Matches the backbone and reported success-rate comparison |
| Primary metric | Task success rate | Directly measures control quality, not prediction aesthetics |
| Secondary metric | Spearman rank correlation between calibrated residual and realized outcome on N_cal=512 held-out executed transitions | Directly tests the load-bearing calibration assumption |
| Baseline | MWM Motion Dreamer | Tests whether arbitration adds value over the base predictor |
| Baseline | RGB-only world model | Tests whether motion-depth futures drive the gain |
| Baseline | ReViWo view-invariant world model | Tests robustness under viewpoint disturbance |
| Baseline | Standard action-conditioned dynamics model + MPC-style rollout ranking (matched training data and parameter count) | Tests novelty over standard model-based policy selection |
| Ablation-of-ours | ACRO without separation term | Isolates the counterfactual discriminability contribution |
| Ablation-of-ours | ACRO with raw (uncalibrated) residual, no g map | Isolates the calibration contribution |
| Ablation-of-ours | ACRO with symmetric separation penalty | Tests the asymmetric-collapse specification |

### Why this setup validates the claim

The central claim is that ranking Action Expert proposals with an action-conditioned counterfactual consistency residual selects better action chunks than the proposal distribution alone, and that this depends on the joint RGB-motion-depth predictor. MWM Motion Dreamer is the right first baseline because it shares the same pretrained diffusion backbone and Action Expert but lacks action-conditioned rollouts and arbitration; any success-rate gap therefore isolates the arbitration mechanism rather than the backbone. The RGB-only world model tests the sub-claim that motion and depth make future scene changes explicit enough for the residual to discriminate candidates; if the gain persists without those modalities, the mechanism is not what we claim. ReViWo tests whether the gain is merely a viewpoint-robustness effect already captured by view-invariant representations. The matched action-conditioned dynamics model + MPC baseline tests whether the diffusion-based joint RGB-motion-depth residual provides anything beyond standard model-based policy selection at equal data and parameter budget. The no-separation ablation is the sharpest test of the discriminability term: it keeps action conditioning and the consistency residual but removes the term that penalizes collapsed futures, so if success rates are unchanged, the separation term is doing no work and the design rationale is wrong. The uncalibrated-residual ablation and the Spearman secondary metric directly test the load-bearing assumption that the residual is a calibrated, monotone proxy for action quality: if the raw residual ranks held-out executed actions no better than chance (rho < 0.3), the rho_min gate disables arbitration and the contribution reduces to action-conditioned rollout prediction. Task success rate is the correct primary metric because the claim is about action quality, not about prediction fidelity; a method could improve pixel error while selecting worse actions, so only downstream success falsifies or confirms the control claim.

### Expected outcome and causal chain

**vs. MWM Motion Dreamer** — On a case where two Action Expert proposals are close in likelihood but differ in contact timing, the baseline commits to the higher-likelihood proposal because it has no mechanism to roll out and compare consequences. Our method instead conditions the Motion Dreamer on each candidate chunk, producing distinct motion-and-depth futures, and selects the one whose calibrated future score is lowest. We expect a clear success-rate gap concentrated on contact-rich and precision-manipulation subsets, with near-parity on easy reaching tasks where proposals are already unambiguous. We also expect the Spearman correlation between the calibrated residual and realized outcome on the 512 held-out transitions to exceed rho_min=0.3 on contact-rich subsets and to be near zero on easy subsets, matching the concentration of the success-rate gap.

**vs. RGB-only world model** — On a case where a candidate chunk would cause an object to slip or a gripper to miss depth, the RGB-only baseline produces futures that look plausible in color but do not expose the geometric failure, so its ranking is near-random among candidates. Our method instead predicts joint motion and depth, making the slip or depth mismatch explicit in the residual and the separation penalty. We expect the gap to be largest on tasks requiring depth-sensitive placement and smallest on tasks solvable from color alone, with the RGB-only baseline degrading most when candidates differ mainly in approach depth.

**vs. ReViWo view-invariant world model** — On a case where the camera shakes or shifts to a novel position mid-episode, the baseline maintains a stable representation but still lacks action-conditioned counterfactual rollouts, so it cannot compare candidate consequences under the disturbance. Our method instead generates action-conditioned futures from the current view and ranks them by the calibrated consistency score, so viewpoint change affects the observation but not the arbitration logic. We expect a modest but consistent gap under viewpoint disturbance and parity on clean fixed-camera episodes, indicating the gain is not merely view invariance.

**vs. Standard action-conditioned dynamics model + MPC-style rollout ranking** — On a case where candidates diverge in contact timing, the matched dynamics-model baseline ranks candidates by its own predicted-state error, which is overconfident off the data manifold exactly where candidates diverge. Our method instead ranks by a calibrated residual from the pretrained diffusion backbone's joint RGB-motion-depth futures, and the calibration gate (rho_min=0.3) prevents arbitration when that residual is uninformative. We expect parity on easy subsets and a gap on contact-rich subsets, with the gap attributable to the pretrained backbone's data efficiency rather than to the arbitration principle itself; if the matched baseline matches ACRO, the novelty claim over standard MPC is not supported.

### What would falsify this idea

If ACRO's success-rate gain over MWM Motion Dreamer is uniform across easy and contact-rich subsets rather than concentrated where candidate futures diverge, or if removing the separation term leaves success rates unchanged, then the arbitration signal is not doing the claimed counterfactual work and the central claim is wrong. If the Spearman correlation between the calibrated residual and realized outcome on the 512 held-out transitions falls below rho_min=0.3, the load-bearing calibration assumption is falsified and the arbitration claim must be dropped, reducing the contribution to action-conditioned rollout prediction.

## References

1. Motion World Models for Robot Control
