# State-Conditioned Acceptance Testing for Asynchronous Vision-Language Robot Control

## Motivation

Asynchronous vision-language-action loops such as AsyncRUA (Keep Moving, Robot) overlap model decoding with robot motion, but they execute a forecast end-effector command before the observation that would justify it exists; the loop therefore has no per-command acceptance test under stale observations, and the paper explicitly leaves forecast-error handling and recovery unspecified. This is a structural gap rather than a tuning issue: speculative decoding in language models can verify a draft against the same distribution because the target model is fixed and fully observable, whereas in robot manipulation the 'target' is the environment's response to the command, which is only revealed after the robot has already moved.

## Key Insight

A forecast command is admissible exactly when the set of contact-consistent post-command states predicted from the refreshed observation contains the state the forecast assumed, so acceptance can be decided by a state-conditioned feasibility test rather than by the forecast model's own confidence.

## Method

**What it is.** State-Conditioned Acceptance Testing (SCAT) wraps an asynchronous vision-language-action loop with a per-command gate. Inputs are the forecast end-effector command `a_hat`, the observation `o_t` and proprioceptive state `s_t` captured at the moment the robot is about to start executing `a_hat`, and the short horizon `H`; the output is either `ACCEPT(a_hat)` or a substituted safe command `a_safe` drawn from a fixed fallback set `{hold, conservative_projection(a_hat)}`.

**Load-bearing assumption (stated explicitly).** SCAT assumes that the learned dynamics model's K=8 sampled contact-consistent rollouts under the refreshed observation reliably contain the true post-command state, so that the minimum SE(3) deviation `d_state` from the forecaster's assumed trace measures forecast staleness rather than dynamics-model error. This assumption is structural and can fail: learned action-conditioned dynamics models drift and hallucinate contact events over multi-step rollouts, and contact-rich manipulation with deformables, slip, or occlusion is precisely where a small sampled rollout set (K=8, H=3) will not cover the realized state. If the true state lies outside the sampled set, `d_state` is bounded below by model error, so a fixed tolerance `delta` would fire on clean commits (destroying the async speed advantage) or the FeasibilityHead trained on logged AsyncRUA trajectories would learn to accept the model's own biased rollouts, making the gate a self-consistency check rather than a staleness check. SCAT therefore replaces the point-set containment test with an uncertainty-aware one: acceptance requires that the assumed trace lies within a calibrated predictive interval of the refreshed-state rollout, so that `d_state` is normalized by the model's own predictive spread rather than compared to a fixed `delta`, and the FeasibilityHead is trained on residuals against realized outcomes with the rollout-ensemble spread as an input feature so it can learn to discount model error instead of treating it as staleness.

**How it works.**

```pseudocode
# Executed at the commit boundary of each speculative step
# a_hat: forecast EEF command drafted while previous command executed
# o_t, s_t: camera view + joint/EEF state refreshed at commit time
# H: prediction horizon (default 3 control steps)

1.  z_t      = Encoder(o_t, s_t)                      # shared visual-proprio embedding
2.  rollout  = Dynamics(z_t, a_hat, H)                 # K=8 sampled contact-consistent rollouts
3.  assumed  = ForecastTrace(a_hat)                    # state trajectory the forecaster implicitly assumed
4.  d_state  = min_k  max_{h<=H} || rollout_k[h] - assumed[h] ||_{SE(3)}
5.  spread   = max_k  max_{h<=H} || rollout_k[h] - mean_k rollout_k[h] ||_{SE(3)}   # ensemble disagreement
6.  q_hat    = ConformalQuantile(d_state / (spread + eps))   # calibrated on held-out split, alpha=0.02
7.  c_contact= ContactConsistency(rollout, o_t)        # predicted vs observed contact/occlusion mask
8.  f        = FeasibilityHead(concat(z_t, a_hat, d_state, spread, c_contact))  # scalar in [0,1]
9.  if f >= tau (tau=0.62) and d_state <= q_hat * (spread + eps):
10.     return ACCEPT(a_hat)
11. else if ProjectionFeasible(z_t, a_hat):
12.     return SUBSTITUTE(conservative_projection(a_hat))   # scale toward hold until f>=tau
13. else:
14.     return SUBSTITUTE(hold)                              # freeze EEF, request fresh decode
```

The feasibility head is a 2-layer MLP (hidden=256, GeLU) trained on paired (refreshed observation, forecast command, realized outcome) tuples collected by replaying logged asynchronous trajectories and labeling each forecast with whether the realized state stayed within the predicted contact-consistent set; the rollout-ensemble spread `spread` is an input feature so the head can learn to discount model error. The threshold `tau` and the conformal quantile `q_hat` are calibrated on a held-out split by choosing the operating point that maximizes accepted-command success at a fixed false-accept rate of 2%; `q_hat` is computed as the (1-alpha) empirical quantile of the normalized discrepancy `d_state / (spread + eps)` over 512 held-out commits, with `eps=1e-3` to avoid division by zero.

**Why this design.** We chose a state-conditioned dynamics rollout over a direct classifier on `(o_t, a_hat)` because the decision must depend on the *difference* between what the forecaster assumed and what the refreshed observation implies, and a direct classifier would have to relearn that difference from scratch, accepting the cost of running K=8 short rollouts per commit (roughly 3 ms on the target hardware). We chose a two-part acceptance rule (feasibility score plus an explicit SE(3) state-discrepancy tolerance) over a single learned score because the tolerance gives a hard geometric veto that the classifier cannot override, accepting the cost that `delta` must be set per embodiment. We chose a fixed, enumerable fallback set `{hold, conservative_projection}` over a learned recovery policy because the fallback must be safe by construction and auditable, accepting the cost that recovery is conservative and may forgo some task progress. We chose to gate only at the commit boundary rather than re-verifying every control step because the stale-observation hazard arises exactly when a forecast drafted under `o_{t-1}` is about to be executed under `o_t`, accepting the cost that intra-command drift is not caught. This differs from speculative decoding's exact acceptance test (Leviathan et al., 2023) and from AsyncRUA's unverified forecast execution: neither has a refreshed-state-conditioned criterion, and a domain expert would not describe SCAT as a variant of either because the acceptance set is defined by environment dynamics under a new observation, not by a fixed target distribution.

**Why it measures what we claim.** The computational quantity `d_state` (minimum over rollouts of the maximum SE(3) deviation from the forecaster's assumed trajectory) measures *forecast staleness* because the assumption that the dynamics model's contact-consistent rollout set contains the true post-command state makes deviation from the assumed trace equivalent to the forecast having been invalidated by the refreshed observation; this assumption fails when contact is unmodeled (e.g., a deformable object or a slip the dynamics model never samples), in which case `d_state` reflects model error rather than staleness. The quantity `c_contact` (predicted-versus-observed contact/occlusion mask agreement) measures *observational consistency* because the assumption that the refreshed camera view is a sufficient statistic for contact state makes mask disagreement equivalent to the observation contradicting the forecast's premise; this assumption fails under occlusion or motion blur, in which case `c_contact` reflects sensor noise rather than inconsistency. The quantity `f` (FeasibilityHead output) measures *admissibility under the refreshed state* because the assumption that the held-out calibration split is exchangeable with deployment makes the calibrated threshold `tau` equivalent to a bounded false-accept rate; this assumption fails under distribution shift (new objects, lighting), in which case `f` reflects in-distribution fit rather than admissibility. The fallback selection (projection vs hold) measures *recoverability* because the assumption that `ProjectionFeasible` is monotone in command magnitude makes the projection equivalent to the largest admissible command; this assumption fails for non-monotone contact geometry, in which case the projection reflects a heuristic rather than the true admissible set.

## Contribution

['A state-conditioned acceptance test (SCAT) for asynchronous vision-language robot control that decides per-command admissibility from a refreshed observation using a contact-consistent dynamics rollout, an explicit SE(3) staleness tolerance, and a calibrated feasibility head, together with a safe fallback rule that substitutes hold or conservative projection for rejected forecasts.', "A design principle for asynchronous vision-language-action loops: acceptance must be conditioned on the observation available at commit time rather than on the forecaster's own confidence, with the acceptance set defined by predicted post-command state rather than by model likelihood.", 'A calibration procedure and replay-based labeling scheme that turns logged asynchronous trajectories into (refreshed observation, forecast, realized outcome) tuples for training and threshold selection at a fixed false-accept rate.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | AsyncRUA logged manipulation trajectories | Provides refreshed observations paired with forecast commands |
| Primary metric | Task success rate at matched episode time | Detects safety loss and progress tradeoff together |
| Baseline | AsyncRUA unverified forecast execution | Isolates benefit of commit-boundary verification |
| Baseline | Synchronous VLM loop | Tests whether verification preserves asynchronous speed |
| Baseline | Direct classifier acceptance gate | Tests necessity of dynamics rollout and SE(3) veto |
| Ablation-of-ours | SCAT without SE(3) geometric veto | Isolates contribution of hard staleness check |
| Ablation-of-ours | SCAT with fixed delta instead of conformal interval | Isolates contribution of uncertainty-aware acceptance |
| Diagnostic | Controlled contact-perturbation injection (slip, deformable contact) | Separates forecast staleness from dynamics-model error |

### Why this setup validates the claim

The logged AsyncRUA trajectories are the right testbed because they contain the exact hazard SCAT targets: a forecast command drafted under an earlier observation and then executed after the robot has moved. Comparing against unverified AsyncRUA isolates whether the commit-boundary gate reduces harmful stale-command executions without simply slowing the loop; comparing against the synchronous VLM loop checks that any safety gain is not bought by reverting to wait-for-decode behavior. The direct classifier baseline is the key mechanistic control: if a simple score on `(o_t, a_hat)` matches SCAT, then the dynamics rollout and SE(3) discrepancy are unnecessary. The no-veto ablation tests whether the hard geometric tolerance adds anything beyond the learned feasibility score, and the fixed-delta ablation tests whether the conformal predictive interval is necessary to separate staleness from dynamics-model error. Success rate at matched episode time is the primary metric because it captures both the safety benefit (fewer failed or damaging commits) and the progress cost (conservative fallbacks), so a method that only freezes the robot cannot appear to win. The controlled perturbation diagnostic injects known contact perturbations (object slip, deformable contact) and measures whether `d_state` increases monotonically with injected staleness while remaining low under model error alone, thereby separating staleness from dynamics-model error; we also report the empirical distributions of `d_state`, `spread`, and `c_contact` on accepted versus rejected commits to show the quantities behave as claimed.

### Expected outcome and causal chain

**vs. AsyncRUA unverified forecast execution** — On a case where the robot is about to commit a forecast drafted before a contact or occlusion change, unverified AsyncRUA executes the stale command because it has no refreshed-state acceptance test. SCAT instead rolls out the candidate under the refreshed observation, detects the SE(3) or contact-mask discrepancy, and substitutes a conservative projection or hold. We expect a clear success-rate gain concentrated on episodes with contact/occlusion shifts, with near-parity on clean, low-discrepancy episodes.

**vs. Synchronous VLM loop** — On a case requiring many short commands, the synchronous loop stops at intermediate targets and waits for decode, so it is safe but slow. SCAT keeps the asynchronous schedule and only gates at commit boundaries, so it should retain most of AsyncRUA's episode-time advantage while recovering much of the synchronous loop's safety. We expect SCAT to sit between the two on success rate at matched time, closer to synchronous safety than unverified AsyncRUA.

**vs. Direct classifier acceptance gate** — On a case where the refreshed observation looks superficially similar to the forecast premise but the underlying contact geometry has shifted, a direct classifier must relearn the assumed-versus-refreshed difference from scratch and is more likely to false-accept. SCAT exposes that difference explicitly through `d_state` and `c_contact`, so we expect fewer false accepts and a larger gain specifically on high-discrepancy commits.

**vs. SCAT without SE(3) geometric veto** — On a case where the learned feasibility score is overconfident under distribution shift, the no-veto variant accepts a command that violates the geometric tolerance. SCAT's hard veto rejects it regardless of `f`, so we expect the ablation to show more false accepts and worse success on shifted-object or lighting subsets, with parity on in-distribution commits.

**vs. SCAT with fixed delta instead of conformal interval** — On a case where the dynamics model's own predictive spread is large (deformable contact, slip), a fixed `delta=0.04 m / 0.05 rad` fires on clean commits because `d_state` is bounded below by model error, destroying the async speed advantage. The conformal interval normalizes `d_state` by `spread`, so we expect the fixed-delta variant to show more false rejects on clean commits and lower success rate at matched episode time, with parity on low-spread commits.

**Controlled contact-perturbation diagnostic** — On injected slip or deformable-contact perturbations, we expect `d_state / (spread + eps)` to increase monotonically with injected staleness while remaining low under model error alone, and we expect the empirical `d_state` distribution on rejected commits to be shifted upward relative to accepted commits; if `d_state` does not separate these conditions, the central mechanism claim is not supported.

### What would falsify this idea

If SCAT's gain over unverified AsyncRUA is uniform across all subsets rather than concentrated on high-discrepancy or contact/occlusion-shift commits, then the gate is not detecting forecast staleness and the central mechanism claim is wrong. If the direct classifier or no-veto ablation matches SCAT on those same high-discrepancy commits, then the dynamics rollout and geometric veto are unnecessary and the design rationale fails. If the controlled perturbation diagnostic shows `d_state` does not increase monotonically with injected staleness while remaining low under model error alone, then `d_state` measures model error rather than staleness and the load-bearing assumption is false.

## References

1. Keep Moving, Robot
