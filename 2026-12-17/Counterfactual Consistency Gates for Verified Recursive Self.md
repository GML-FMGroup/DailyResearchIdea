# Counterfactual Consistency Gates for Verified Recursive Self-Improvement from Noisy Feedback

## Motivation

Across the DPO-to-RoVeRSI branch, verification of a persistent agent update is local to the feedback that motivated it: RoVeRSI's rolling check establishes only that a retained change does not merely reproduce the motivating feedback error, and rDPO-style de-biasing handles noise per example under symmetric-flip assumptions, so neither certifies that the change remains non-deleterious on the shifted tasks the agent will actually face next. The structural root cause is that the acceptance test is conditioned on the same batch that proposed the change, leaving the future action distribution unrepresented in the verification evidence; a change that is harmless on the observed batch can still degrade behavior once the stream's task mixture shifts. This gap recurs across the entire branch because every method in it treats feedback noise as a per-example corruption rather than as a property of a persistent configuration carried into subsequent batches.

## Key Insight

Because the candidate update is evaluated on a replay buffer sampled from the stream's predicted future task distribution rather than from the batch that proposed it, the acceptance test becomes a distribution-shift-robust non-deleteriousness check, and the pre/post regret difference on that buffer is the only quantity that can certify the closure property RoVeRSI's error-reproduction filter cannot express.

## Method

**What it is.** CC-Gate (Counterfactual Consistency Gate) wraps RoVeRSI's rolling-verification loop: given a proposed configuration update Δθ from batch feedback, a shadow-evaluation buffer B_shadow of counterfactual task instances, and a calibrated per-task regret estimator r̂, it outputs an accept/reject decision and, on accept, the updated configuration θ_{t+1}. Inputs: current configuration θ_t, proposal Δθ_t, stream statistics, and B_shadow. Outputs: retained configuration θ_{t+1} (or θ_t unchanged) plus a logged acceptance statistic.

**Load-bearing assumption (stated explicitly).** The gate's guarantee is conditional on the predicted future stratum distribution P̂_future being close to the true future stratum distribution and on the probe set used for isotonic calibration being stationary relative to the stream. Concretely: the EMA shift predictor P̂_future, fit only on past batches' task-feature strata, is assumed accurate enough that a 64-task stratified shadow buffer drawn from it yields a valid one-sided upper confidence bound on the candidate update's regret under the true future task distribution, so that UCB ≤ β certifies non-deleteriousness on the tasks the agent will actually face. This assumption fails when the stream shifts abruptly within a stratum or when P̂_future misestimates stratum weights; in that case the UCB bounds regret under P̂_future rather than under the true future distribution. To make the guarantee conditional on an explicit ambiguity radius rather than on P̂_future being correct, step 7 takes the worst case over a confidence set of future stratum weights (an ambiguity set around P̂_future with radius set by a DKW/chi-square bound on the EMA's estimation error, plus an explicit unseen-stratum mass floor so strata with zero observed count are not assigned zero future probability).

**How it works.**

```pseudocode
# State: θ_t, rolling evidence window W_t, shadow buffer B_shadow, shift predictor P̂_future
# Hyperparameters: K=64 shadow tasks, α=0.05 risk level, β=0.1 tolerance, m=4 strata, γ=0.9 decay
# Ambiguity set: radius ε from DKW/chi-square bound on EMA estimation error; unseen-stratum mass floor p_min=0.02

1. PROPOSE: Δθ_t ← RoVeRSI.propose(feedback_batch_t, W_t)
   θ_cand ← θ_t + Δθ_t

2. ERROR-REPRODUCTION FILTER (inherited, unchanged):
   if RoVeRSI.rolling_verify(Δθ_t, W_t) == REJECT: return θ_t

3. UPDATE SHIFT PREDICTOR:
   P̂_future ← update(P̂_future, batch_t)   # exponential moving average over task-feature strata, decay γ=0.9

4. DRAW COUNTERFACTUAL BATCH:
   B_shadow ← stratified_sample(P̂_future, K=64, m=4 strata)
   # B_shadow is drawn from tasks NOT in batch_t; task features from stream's feature extractor
   # Each stratum receives at least 4 tasks (unseen-stratum mass floor p_min=0.02 applied before sampling)

5. SHADOW EVALUATION (both configs, same B_shadow, fixed seeds):
   for each task x in B_shadow:
       r_pre(x)  ← regret(θ_t,     x)   # 1 - task_success, or normalized step cost
       r_post(x) ← regret(θ_cand,  x)
   d(x) ← r_post(x) - r_pre(x)          # positive = candidate is worse

6. CALIBRATED REGRET ESTIMATOR:
   r̂(x) ← calibrate(r_raw(x), held_out_probe_set)  # isotonic regression on 200 probe tasks
   d̂(x) ← r̂_post(x) - r̂_pre(x)
   # Probe set: 200 held-out tasks from the stream, refreshed on a fixed schedule (every 10 batches)

7. DISTRIBUTION-SHIFT-AWARE ACCEPTANCE TEST:
   for each stratum s in 1..m:
       μ̂_s ← weighted_mean(d̂(x), x in stratum s, weights ∝ P̂_future(s))
       se_s ← bootstrap_se(d̂, stratum s, B=200)
   # Ambiguity set A = {P : ||P - P̂_future||_1 ≤ ε, P(s) ≥ p_min for all s}
   UCB_robust ← max_{P in A} [ Σ_s P(s) · μ̂_s + z_{1-α} · sqrt(Σ_s P(s)^2 · se_s^2) ]   # z_{0.95}=1.645
   if UCB_robust > β:  # candidate increases calibrated regret beyond tolerance under worst-case future weights
       return θ_t, log(REJECT, UCB_robust)
   else:
       return θ_cand, log(ACCEPT, UCB_robust)

8. APPEND (θ_cand, B_shadow, decision) to audit log; W_t ← W_t ∪ batch_t
   # Diagnostic: log P̂_future(s) vs. realized stratum frequency in batch_t to detect when the assumption breaks
```

**Why this design.** We chose a stratified shadow buffer drawn from a predicted future distribution over the batch that proposed the update because the proposal batch is exactly the evidence the candidate was fit to, so reusing it would reproduce RoVeRSI's local-verification blind spot; the cost is that P̂_future can be misspecified and the gate then tests the wrong distribution, which we bound by keeping strata explicit, taking the worst case over an ambiguity set around P̂_future, and logging per-stratum statistics. We chose a one-sided upper confidence bound on the calibrated regret difference over a point estimate because a point estimate would accept candidates whose apparent improvement is within sampling noise, reintroducing the false-accept failure that RoVeRSI's error-reproduction filter was designed to prevent; the cost is conservative acceptance and slower adaptation, mitigated by the β tolerance and the α=0.05 level. We chose isotonic calibration on a held-out probe set over raw task-success deltas because raw deltas are not comparable across task difficulty strata, and the cost is a fixed probe-set maintenance burden. Unlike VinePPO-style Monte-Carlo prefix rollouts, which estimate per-step value within a single trajectory, CC-Gate evaluates a *persistent configuration change* on a counterfactual task distribution before retention; a domain expert would not describe it as a rollout-based value estimator because the object being tested is the agent's configuration, not its action.

**Why it measures what we claim.** The quantity `d̂(x) = r̂_post(x) - r̂_pre(x)` measures the non-deleteriousness of a persistent update because the counterfactual replay holds the task fixed and varies only the configuration, so any difference is attributable to the update under the assumption that the shadow task is drawn i.i.d. from the same future distribution as the stream; this assumption fails when the stream shifts abruptly within a stratum, in which case d̂ reflects performance on a stale distribution rather than the tasks the agent will face. The quantity `UCB_robust = max_{P in A} [Σ_s P(s) μ̂_s + z · sqrt(Σ_s P(s)^2 se_s^2)]` measures distribution-shift-aware risk because the stratified variance term weights each stratum by its predicted future mass and the maximization over the ambiguity set A penalizes candidates that are safe on frequent strata but harmful on a rising stratum; this assumption fails when P̂_future misestimates stratum weights beyond the ambiguity radius ε, in which case UCB_robust reflects risk under the predicted rather than the true future distribution. The isotonic calibration `r̂ = calibrate(r_raw)` measures calibrated regret because the probe set is disjoint from the stream and the calibration map is monotone, so r̂ is comparable across strata; this assumption fails when the probe set drifts from the stream, in which case r̂ reflects probe-set regret rather than stream regret.

## Contribution

["CC-Gate, a counterfactual consistency gate that augments RoVeRSI's rolling-verification loop with a stratified shadow-evaluation buffer and a distribution-shift-aware upper-confidence acceptance test on calibrated regret differences, shifting verification from error reproduction to future-task non-deleteriousness.", 'A design principle for verified recursive self-improvement: persistent configuration updates should be accepted only when a counterfactual replay on the predicted future task distribution shows no calibrated regret increase beyond a tolerance, with per-stratum statistics logged for auditability.', 'An audit-log schema pairing each retained or rejected update with its shadow-buffer evaluation, enabling post-hoc diagnosis of false accepts and shift-induced failures.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Batched-feedback agent stream with abrupt stratum shifts | Matches CC-Gate's shift-aware premise and RoVeRSI setting |
| Primary metric | Post-retention regret on future unseen batches | Directly measures non-deleterious persistent updates |
| Baseline | RoVeRSI rolling verification alone | Tests whether error-reproduction filter alone suffices |
| Baseline | Raw shadow-regret point estimate | Tests whether confidence bound is necessary |
| Baseline | No shift predictor (uniform strata) | Tests whether distribution-shift weighting matters |
| Baseline | Point-predicted P̂_future without ambiguity set | Tests whether worst-case reweighting matters |
| Ablation-of-ours | CC-Gate without isotonic calibration | Isolates calibration's role in cross-stratum comparability |
| Diagnostic | P̂_future vs. realized stratum frequency tracking | Detects when the load-bearing assumption breaks |

### Why this setup validates the claim

The central claim is that a distribution-shift-aware, uncertainty-bounded gate prevents deleterious persistent updates that rolling verification alone admits. RoVeRSI-alone tests the sub-claim that error-reproduction filtering is insufficient when feedback noise is batch-correlated; the raw point-estimate baseline tests the sub-claim that a one-sided confidence bound is necessary rather than a point improvement; the uniform-strata baseline tests the sub-claim that predicted future stratum mass matters; the point-predicted-P̂_future baseline tests the sub-claim that worst-case reweighting over an ambiguity set matters beyond a point estimate of the future distribution. The ablation isolates calibration as the mechanism making regret comparable across difficulty strata. Post-retention regret on future unseen batches is the right metric because it directly measures whether accepted updates helped or harmed the agent on the distribution it will actually face, rather than on the batch that proposed the update. The P̂_future-vs-realized-frequency diagnostic is included because the gate's guarantee is conditional on the load-bearing assumption that P̂_future is close to the true future stratum distribution; tracking the discrepancy lets us detect when that assumption breaks and attribute any gap to misspecification rather than to the gate mechanism.

### Expected outcome and causal chain

**vs. RoVeRSI rolling verification alone** — On a case where a noisy feedback batch induces a configuration change that reproduces the feedback error on the proposing batch, the baseline accepts it because its rolling check only confirms error reproduction within the window. Our method instead evaluates the candidate on counterfactual shadow tasks drawn from predicted future strata, so the same update shows elevated regret and is rejected. We expect a noticeable gap in post-retention regret concentrated on batches with correlated noise, with parity on clean-feedback batches.

**vs. Raw shadow-regret point estimate** — On a case where the shadow sample shows a small apparent improvement within sampling noise, the baseline accepts because its point estimate falls below tolerance. Our method instead computes a one-sided upper confidence bound over stratified variance, so the noisy apparent gain is not sufficient for acceptance. We expect fewer false accepts and lower post-retention regret on high-variance strata, at the cost of slightly slower acceptance on genuinely beneficial updates.

**vs. No shift predictor (uniform strata)** — On a case where a rising stratum carries most future risk but has low current mass, the baseline weights all strata equally and misses the rising risk. Our method instead weights strata by predicted future mass, so the harmful rising stratum dominates the UCB and triggers rejection. We expect a clear gap on streams with abrupt stratum shifts, with near-parity on stationary streams.

**vs. Point-predicted P̂_future without ambiguity set** — On a case where P̂_future misestimates stratum weights (e.g., an unseen stratum with zero observed count), the baseline assigns zero future probability to that stratum and misses its risk. Our method instead maximizes the UCB over an ambiguity set around P̂_future with an unseen-stratum mass floor, so the harmful stratum is not assigned zero probability and triggers rejection. We expect a gap concentrated on streams where the shift predictor is misspecified, with near-parity when P̂_future is accurate.

### What would falsify this idea

If CC-Gate's gain over RoVeRSI-alone is uniform across clean and noisy batches rather than concentrated where correlated feedback noise and stratum shifts occur, the claimed mechanism is not what produces the improvement. Likewise, if the confidence-bound, shift-weighting, and point-predicted-P̂_future baselines match CC-Gate on shifted streams, the distribution-shift-aware acceptance test adds nothing beyond rolling verification.

## References

1. RoVeRSI: Rolling-Verified Recursive Self-Improvement from Noisy Feedback in Batched Data Streams
