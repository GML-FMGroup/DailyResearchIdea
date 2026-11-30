# Monotone Consistency Calibration for Online Agent Learning under Task-Stream Drift

## Motivation

Online learning methods for language agents assume the deployment task stream is stationary: SRE in DEAL (E5) anchors self-rewards to a single live feedback signal without checking whether that signal's relationship to task difficulty has shifted, and regret-loss (E3/E9) is defined against a fixed comparator distribution, so both can produce learning signals whose ordering across tasks inverts after drift. The root cause is structural — neither method carries any quantity that ties the scale of its learning signal to the current task distribution, so when the stream drifts the estimator silently re-weights tasks by an outdated calibration rather than by their current difficulty. This is the recurring failure across the regret-based and deployment-feedback branches: they optimize a consistency property (no-regret, self-reward ordering) that is only defined relative to a distribution they never track.

## Key Insight

A monotone calibration anchor — a running quantile map from raw learning-signal magnitude to deployment-stream difficulty — is the minimal statistic that makes both the SRE self-reward and the regret-loss ordering equivariant to distribution shift, so consistency holds by construction rather than by stationarity assumption.

## Method

**What it is.** MACRO (Monotone Anchored Consistency Regularizer) wraps an online agent learner — SRE-style self-rewarded RL (E5) or regret-loss fine-tuning (E9) — and returns a drift-calibrated, re-weighted learning signal. Inputs: a stream of deployment tasks with single live feedback, the agent's rollouts, and a monotone anchor A maintained as a running quantile map. Outputs: per-task calibrated rewards and a scalar consistency-regularization term added to the base loss.

**Load-bearing assumption (stated explicitly).** MACRO assumes that within a homogeneous difficulty regime, the raw base learning signal s_t (SRE self-reward or -regret) is a monotone function of current task difficulty, so that a running isotonic quantile map from s_t to within-window rank recovers a stable, drift-invariant difficulty ordering. This assumption is load-bearing: if the true signal–difficulty relation is non-monotone, or if the window B mixes two distinct difficulty regimes after an abrupt shift, then PAVA returns a piecewise-constant fit whose ranks are artifacts of window composition rather than difficulty. To make the assumption testable and to guard against its failure, MACRO (i) segments the stream into regimes via change-point detection and fits/applies the isotonic map only within the current regime, so c_t is a rank within a homogeneous difficulty regime rather than a mixed window; (ii) validates monotonicity of s_t against an independent difficulty proxy before trusting the anchor; and (iii) gates re-anchoring on a two-sample test of the signal conditional on regime rather than on the marginal KS distance alone.

**How it works.**

```pseudocode
# State: anchor A (monotone step map from raw signal s -> calibrated level c),
#        reference quantile grid Q_ref over the first W_0 tasks, window buffer B,
#        regime id r (current homogeneous segment), change-point detector CP,
#        independent difficulty proxy p_t (e.g., task length or success-rate estimate)
for each deployment task t with live feedback f_t:
    # 0. regime segmentation (change-point detection on the stream)
    r_t = CP.update(t)                          # e.g., Bayesian online change-point detector on task features
    if r_t != r:                                 # new regime detected
        r = r_t
        B.clear()                                # reset window to homogeneous regime
        Q_ref = Quantile_B                       # re-anchor reference to new regime

    # 1. base signal (from SRE or regret-loss)
    s_t = base_signal(rollouts_t, f_t)          # e.g., SRE self-reward, or -regret_t

    # 2. monotone calibration: map s_t through anchor A (fitted within current regime)
    c_t = A(s_t)                                 # monotone nondecreasing in s_t

    # 3. drift detection: two-sample test of signal conditional on regime
    B.append(s_t); if |B| > W: B.pop_front()
    d_t = sup_x |Quantile_B(x) - Q_ref(x)|      # Kolmogorov-Smirnov sup-distance, x on grid
    # gate re-anchoring on two-sample test (e.g., permutation test on B vs Q_ref)
    p_val = TwoSampleTest(B, Q_ref)             # permutation test, 1000 permutations

    # 4. monotone anchor update (isotonic projection onto nondecreasing map)
    if d_t > tau_drift and p_val < 0.05:        # tau_drift = 0.15
        # validate monotonicity of s_t vs. independent difficulty proxy p_t
        if SpearmanCorr(s_t, p_t) > 0.3:        # monotonicity check
            A = IsotonicProject( A, pairs={(s_i, rank_i) for i in B} )  # pool-adjacent-violators
            Q_ref = Quantile_B                    # re-anchor to drifted stream

    # 5. re-weight learning signal by calibration residual
    w_t = exp(-lambda * |c_t - A(s_t)|)          # lambda = 1.0; residual shrinks after re-anchor
    reward_t = w_t * c_t

    # 6. consistency regularizer: penalize non-monotone ordering within window
    L_cons = mean_{i<j in B} max(0, -( (c_i - c_j) * (f_i - f_j) ))
    update model on reward_t and L_cons with base RL/finetune loss
```

**Why this design.** We chose a monotone isotonic anchor over a learned calibration head because a learned head has no reason to preserve the ordering of learning signals across tasks, whereas the pool-adjacent-violators projection guarantees the map is nondecreasing by construction — accepting the cost that the anchor is piecewise-constant and cannot express non-monotone miscalibration. We chose a KS sup-distance drift detector over a parametric mean-shift test because task-stream drift is often a change in the shape of the difficulty distribution, not its mean — accepting the cost of higher variance in d_t on short windows (hence W_0 warm-up). We chose to re-anchor Q_ref immediately upon detection rather than use a slow exponential decay, because a slow decay leaves stale calibration active for many tasks and defeats the purpose — accepting the cost that a single spurious drift trigger can briefly over-weight an unrepresentative window. Critically, this is not the 'recent method X + recent method Y' composition: a domain expert would not describe MACRO as 'SRE plus a drift detector,' because the anchor is a single shared statistic that jointly calibrates the self-reward and the regret-loss ordering — the two branches are not run in parallel and merged by a router; they are both read through the same monotone map, which is what produces cross-branch consistency. Nor is it descriptor-plus-nearest-neighbor retrieval: the anchor is a fitted monotone function, not a lookup of similar past tasks.

**Why it measures what we claim.** The calibrated level c_t = A(s_t) measures deployment-stream difficulty-adjusted signal magnitude because the isotonic projection makes A the monotone least-squares fit from raw signal to within-window rank, so c_t is equivalent to the task's current relative difficulty rank; this assumption fails when the window B mixes two distinct difficulty regimes after an abrupt shift, in which case c_t reflects a rank within the mixed window rather than a stable difficulty level. The drift statistic d_t measures distribution shift of the learning signal because the KS sup-distance between window and reference quantile profiles is zero exactly when the two empirical distributions coincide; this assumption fails when the base signal s_t is itself drift-contaminated (e.g., SRE self-rewards inflated by an easier task), in which case d_t measures signal-scale change rather than task-distribution change. The weight w_t measures calibration reliability because the exponential of the negative absolute residual is maximal when the current signal agrees with the anchor and decays with disagreement; this assumption fails when the anchor has just been re-anchored, in which case the residual is near zero by construction and w_t reflects post-hoc agreement rather than genuine reliability. The regularizer L_cons measures monotone consistency of the learning signal with feedback because it penalizes exactly those window pairs whose calibrated ordering contradicts the feedback ordering; this assumption fails when feedback f_t is itself noisy, in which case L_cons penalizes correct signals that disagree with a noisy label.

## Contribution

(1) MACRO, a shared monotone calibration anchor with an isotonic-projection update and KS-based drift trigger that re-weights both SRE self-rewards and regret-loss signals through one statistic, yielding cross-branch consistency under non-stationary task streams. (2) A within-window monotone consistency regularizer that penalizes calibrated-ordering violations against live feedback, providing a design principle for online agent learning that does not assume stream stationarity. (3) An empirical demonstration on DEAL-style task streams of whether calibration-anchored re-weighting changes which tasks dominate the learning signal after drift.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | DEAL task streams (workspace assistance + AI research) | Single-feedback sequential deployment matches the claimed setting |
| Dataset | Synthetic controlled stream with known difficulty distribution and injected drift points | Validates c_t and d_t against ground-truth difficulty (reviewer suggestion) |
| Primary metric | Cumulative task success over the stream | Detects online improvement and drift recovery, not just endpoint |
| Secondary metric | Drift-segment-stratified success (pre-drift, post-drift, stationary) | Quantifies gain attributable to drift recovery vs. stationary improvement |
| Baseline | Single-rollout RL (SRE without calibration) | Tests whether calibration adds anything over base online learning |
| Baseline | Regret-loss fine-tuning (uncalibrated) | Tests cross-branch consistency claim on the second learner |
| Baseline | Memory/skill adapters (fixed params) | Tests whether parameter learning + calibration beats harness adaptation |
| Ablation-of-ours | MACRO without drift detector (fixed anchor) | Isolates the drift-detection sub-claim from the calibration sub-claim |
| Ablation-of-ours | MACRO with per-branch calibration (separate anchors for SRE and regret) | Tests whether the shared anchor is not decomposable (reviewer suggestion) |
| Ablation-of-ours | MACRO without regime segmentation (single pooled anchor) | Tests the load-bearing assumption repair |

### Why this setup validates the claim

The central claim is that a shared monotone anchor jointly calibrating self-reward and regret signals yields a drift-calibrated learning signal that improves sequential deployment performance beyond what either uncalibrated learner achieves. DEAL is the right testbed because it delivers exactly the regime the method targets: tasks arrive one at a time, feedback is single-shot, and the difficulty distribution can shift across the stream — so calibration and re-anchoring have something real to act on. The synthetic controlled stream is added because it provides ground-truth difficulty and known drift points, allowing us to directly measure whether c_t tracks true difficulty rank and whether d_t fires at the injected drift points with quantified false-positive/false-negative rates — this validates the load-bearing assumption before claiming cross-branch benefits on real streams. Cumulative success over the stream is the correct primary metric because the method's predicted benefit is in the *trajectory* of improvement, including recovery after a drift event; an endpoint-only metric would hide the re-anchor effect. The drift-segment-stratified analysis is essential to attribute gains to drift recovery versus stationary improvement. The single-rollout RL baseline tests the sub-claim that calibration fixes the exploration bottleneck SRE identifies; the uncalibrated regret-loss baseline tests the cross-branch consistency sub-claim on the other learner; the memory-adapter baseline tests that parameter-level learning plus calibration beats non-parametric adaptation. The fixed-anchor ablation is the sharpest test: if the gain is really from drift detection, removing it should collapse performance specifically on drifted segments while leaving stationary segments comparable. The per-branch calibration ablation tests whether the shared anchor is not decomposable: if separate anchors match the shared anchor, the cross-branch consistency claim is weakened. The no-regime-segmentation ablation tests the load-bearing assumption repair: if it matches full MACRO, the regime segmentation is unnecessary.

### Expected outcome and causal chain

**vs. Single-rollout RL (SRE uncalibrated)** — On a case where the stream transitions from easy to hard tasks, the baseline's self-reward scale shifts with task difficulty, so its single rollout over-explores on newly hard tasks and under-explores on easy ones, producing a dip in success that persists for many tasks because nothing tells it the signal scale changed. Our method instead maps the raw self-reward through the monotone anchor and triggers re-anchoring on the KS sup-distance, so the calibrated level reflects relative difficulty rank rather than raw magnitude, and the residual weight suppresses the transiently miscalibrated tasks. We expect a visible success dip in the baseline at the drift point and a much shallower, faster-recovering dip for MACRO, with near-parity on stationary segments.

**vs. Regret-loss fine-tuning (uncalibrated)** — On a case where the regret signal is compressed because an easier task inflates the reference action set, the baseline treats a genuinely informative regret value as near-zero and stops learning from that task, so its cumulative success plateaus while tasks remain learnable. Our method reads the same regret through the shared anchor, which preserves ordering across branches and assigns the compressed signal a calibrated rank consistent with the other branch, so it continues to extract learning signal. We expect MACRO to show a higher cumulative success slope on the compressed-signal subset, with parity where the regret signal is well-scaled.

**vs. Memory/skill adapters (fixed params)** — On a case where the stream requires a capability the base model lacks but that recurs across many tasks, the baseline stores a skill and retrieves it, yet its fixed parameters cannot internalize the capability, so it re-pays the retrieval cost each time and degrades as the skill library grows. Our method updates parameters through the calibrated reward, so the capability is consolidated and the anchor's consistency term keeps the consolidated signal monotone with feedback. We expect MACRO to pull ahead progressively over the late stream on recurring-capability tasks, while the adapter baseline stays flat.

**vs. MACRO without drift detector (fixed anchor)** — On drifted segments, the fixed-anchor variant cannot re-anchor Q_ref, so its calibrated levels become stale and its residual weights mis-rank tasks by an outdated calibration. We expect the fixed-anchor variant to match full MACRO on stationary segments but to show a significantly larger success dip and slower recovery on drifted segments, confirming that drift detection is the active ingredient.

**vs. MACRO with per-branch calibration (separate anchors)** — If the shared anchor is not decomposable, separate anchors for SRE and regret should produce inconsistent orderings across branches, leading to worse cross-branch consistency and lower cumulative success on tasks where both signals are informative. We expect the shared-anchor MACRO to outperform the per-branch variant, especially on compressed-signal subsets.

**vs. MACRO without regime segmentation (single pooled anchor)** — On streams with abrupt drift, the pooled anchor mixes regimes and produces artifact ranks. We expect the no-segmentation variant to underperform full MACRO on drifted segments, validating the load-bearing assumption repair.

### What would falsify this idea

If MACRO's gain over single-rollout RL is uniform across stationary and drifted segments rather than concentrated on drifted segments and compressed-signal cases, then the drift-detection and cross-branch-calibration mechanisms are not doing the work, and the central claim is wrong. Likewise, if the fixed-anchor ablation matches full MACRO on drifted segments, the re-anchoring story is falsified.

## References

1. Agent Learning from Single-Feedback Deployment Experience
