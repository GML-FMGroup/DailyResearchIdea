# Posterior-Consistent Aggregation for Repetitive Action Counting

## Motivation

Repetitive action counting pipelines such as DiffRAC reduce each overlapping window to a single scalar rate (activity probability × frequency) and then average these scalars via coverage normalization, so the final count is a deterministic function of point estimates that discards the cycle-length posterior's shape. This structurally prevents the integrated count from being consistent under posterior refinement or from representing multimodal periodicity: a confident unimodal window and a diffuse multimodal window with the same mean rate contribute identically, and CountLLM similarly regresses a single counting value from its periodic prompts. The field therefore lacks an aggregation operator whose output is a calibrated count distribution that commutes with sharpening of the periodicity posterior, rather than a drift-prone scalar.

## Key Insight

If each window contributes its full cycle-length posterior as a measure on the timeline and overlap is resolved by a likelihood-ratio (Radon–Nikodym) reweighting rather than averaging of rates, the aggregated count becomes an expectation under a fused posterior that is invariant to how windows are partitioned and monotone under posterior sharpening — a property no scalar-rate averaging scheme can possess.

## Method

**What it is.** PCRA (Posterior-Consistent Rate Aggregation) takes as input, for each overlapping window $w$, DiffRAC's cycle-length posterior $p_w(\tau)$ over candidate periods $\tau$ together with the decoder's activity probability $a_w$ and frequency $f_w$, and outputs a full posterior over the total repetition count $N$ on the original timeline, from which a point count and calibrated interval are read off.

**Load-bearing assumption (stated explicitly).** PCRA treats each window's cycle-length score $p_w(\tau)$ as a conditionally independent likelihood of the same underlying global period given shared frames, so that the Radon–Nikodym ratio $p_w/\pi$ can be combined across windows. This assumption is false when overlapping windows share frames (stride $h=L/2$ means adjacent windows share half their frames); the tempered geometric-mean fusion with exponent $1/|\text{active}|$ is a consensus rule, not an exact Bayesian update, and the fused posterior is flatter than the true posterior under dense overlap. We make this explicit and report the fused posterior's calibration as a first-class result rather than assuming it.

**How it works.**

```pseudocode
INPUT: windows w=1..W with start s_w, length L_w, stride h=L/2
       per-window posterior p_w(tau) over tau in [tau_min, tau_max]
       activity a_w in [0,1], frequency f_w (cycles/sec)
       prior pi(tau) (uniform over [tau_min, tau_max])
       calibration set C of 512 held-out clips with known ground-truth period
OUTPUT: count posterior q(N), point estimate N_hat, 90% interval

# Phase 0: calibrate each p_w(tau) into a proper likelihood via held-out reliability diagrams
for each window w in calibration set C:
    bin p_w(tau) into 10 equal-frequency bins
    fit temperature T_w > 0 by minimizing NLL of ground-truth period on C
    p_w_cal(tau) = softmax( log(p_w(tau)) / T_w )   # temperature scaling
report reliability diagram (ECE) of p_w_cal on C as a first-class result

# Phase 1: lift each window's calibrated posterior onto the global timeline as a measure
for each window w:
    for each tau grid point:
        rate_w(tau) = a_w * f_w(tau)          # f_w(tau)=1/tau when activity>0
        mass_w(tau, t) = rate_w(tau) * 1[t in s_w .. s_w+L_w] / L_w
    M_w = sum_tau p_w_cal(tau) * mass_w(tau, .)    # a measure over timeline t

# Phase 2: Radon-Nikodym fusion of overlapping window measures
for each timeline point t:
    active = {w : t in [s_w, s_w+L_w]}
    # effective sample size from frame-overlap fraction
    n_eff(t) = 1 / sum_{w in active} (overlap_fraction(w, active))^2
    # likelihood ratio of each window's calibrated local posterior against the shared prior
    lr_w(tau) = p_w_cal(tau) / max(pi(tau), eps)
    fused_posterior_at_t(tau) = pi(tau) * prod_{w in active} lr_w(tau)^(1/n_eff(t))
    normalize fused_posterior_at_t over tau
    lambda(t) = E_{fused_posterior_at_t}[ rate(tau) ]   # posterior-mean local rate

# Phase 3: integrate the fused rate field to a count distribution
N_mean = integral_t lambda(t) dt
# propagate uncertainty: sample S=200 posterior draws per timeline point
for s in 1..S:
    N_s = integral_t rate(tau_s(t)) dt   with tau_s(t) ~ fused_posterior_at_t
q(N) = empirical distribution of {N_s}
N_hat = median(q); interval = quantile(q, 0.05), quantile(q, 0.95)
return q, N_hat, interval
```

Hyperparameters: $\tau\in[0.3,10]$ s on a log grid of 64 points; $\varepsilon=10^{-6}$; $S=200$ draws; windows follow DiffRAC's stride $h=L/2$; calibration set $C$ of 512 held-out clips; temperature $T_w$ fitted by 10-bin reliability diagram; effective sample size $n_{\text{eff}}(t)$ computed from frame-overlap fraction.

**Why this design.** We chose Radon–Nikodym reweighting of each window's posterior against a shared prior over averaging per-window scalar rates because scalar averaging (the DiffRAC coverage-normalization operator) is not invariant to window partition and silently discards posterior shape, accepting the cost that fusion requires a common prior and per-point normalization. We chose to fuse posteriors at each timeline point using the geometric mean of likelihood ratios with exponent $1/n_{\text{eff}}(t)$ derived from frame-overlap fraction rather than a naive product because overlapping windows are correlated through shared frames, and a full product would double-count evidence; the cost is that the operator is a tempered rather than exact Bayesian update, which we make explicit. We chose Monte-Carlo propagation of the fused posterior into a count distribution over a closed-form Gaussian approximation because multimodal periodograms produce genuinely multimodal count densities that a moment-matched Gaussian would erase, accepting higher inference cost ($S$ draws per point). A domain expert would not describe this as a variant of DiffRAC's coverage normalization, because the object being aggregated changes from a scalar rate to a measure-valued posterior and the combination rule changes from arithmetic mean to likelihood-ratio fusion.

**Why it measures what we claim.** The fused rate field $\lambda(t)$ measures posterior-consistent local counting intensity because the Radon–Nikodym ratio $p_w/\pi$ is, under the assumption that each window's calibrated posterior is a conditionally independent observation of the same underlying period given shared frames, proportional to the true likelihood of that period; this assumption fails when two overlapping windows are near-duplicates (shared frames dominate), in which case $\lambda(t)$ reflects a tempered consensus that is flatter than the true posterior rather than a sharpened one. The Monte-Carlo count distribution $q(N)$ measures calibrated count uncertainty because each draw propagates one sample of the fused period posterior through the same integration used for the point estimate, under the assumption that period uncertainty dominates count uncertainty relative to activity/frequency noise; this assumption fails for very short clips where activity-probability error dominates, in which case $q(N)$ understates variance. The partition-invariance of $N_{\text{mean}}$ measures the operator's consistency because the measure-theoretic integral over $t$ does not depend on window boundaries once fusion is applied, under the assumption that window coverage is complete; this fails at clip boundaries where only one window is active, in which case the count reflects the boundary window's posterior alone.

## Contribution

(1) A measure-valued aggregation operator, PCRA, that replaces DiffRAC's scalar coverage-normalized rate averaging with Radon–Nikodym posterior fusion across overlapping windows and Monte-Carlo propagation into a count posterior. (2) The design principle that aggregation in repetitive action counting should be partition-invariant and shape-preserving, yielding calibrated count intervals rather than point estimates, demonstrated by comparing interval calibration and partition-invariance across aggregation rules. (3) An analysis of how multimodal cycle-length posteriors (e.g., half-period harmonics) propagate into count uncertainty, which scalar-rate pipelines cannot express.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Repetitive action counting benchmarks (e.g., RepCount, UCFRep) | Standard RAC videos with varied periodicity and count ranges |
| Primary metric | Count error (MAE) with calibrated interval coverage | Tests both point accuracy and uncertainty calibration |
| Baseline | DiffRAC coverage normalization | Scalar-rate averaging baseline the idea replaces |
| Baseline | CountLLM | Strong generalizing LLM-based counter comparison |
| Baseline | Naive posterior-product fusion (full product, no tempering) | Tests whether tempered fusion matters |
| Ablation-of-ours | PCRA with scalar-rate fusion (no per-point posterior) | Isolates measure-valued fusion from MC propagation |
| Ablation-of-ours | PCRA with $S=20$ draws (vs. $S=200$) | Tests calibration gain saturation |
| Ablation-of-ours | PCRA without temperature calibration (raw $p_w$) | Tests whether calibration matters |
| Synthetic dataset | Synthetic videos with known ground-truth period and controlled frame overlap | Verifies fused posterior converges to true period as overlap decreases |

### Why this setup validates the claim

The central claim is that treating each window's cycle-length posterior as a measure on the timeline and fusing via tempered likelihood ratios yields counts that are partition-invariant, preserve multimodal period uncertainty, and come with calibrated intervals — properties a scalar coverage-normalization operator cannot provide. DiffRAC's coverage normalization is the direct target: it averages scalar rates, so it should lose on instances where windows disagree about period or where a single window is multimodal. CountLLM tests generalization to novel/out-of-domain actions, checking that our gains are not merely a reimplementation of a weaker baseline. The naive-product fusion baseline tests the specific sub-claim that untempered products double-count shared-frame evidence and over-sharpen; if tempering is unnecessary, that baseline should match or beat ours. The scalar-rate ablation isolates whether the measure-valued object itself (not just Monte-Carlo) drives any gain. The $S=20$ ablation tests whether the calibration gain saturates, making the 3-6 month scope credible. The no-calibration ablation tests whether temperature scaling of $p_w$ is necessary for the fused posterior to be calibrated. The synthetic dataset with known ground-truth period verifies that the fused posterior converges to the true period as overlap decreases, grounding the tempering exponent in a stated statistical model. MAE detects point-accuracy effects, while interval coverage is the right metric to detect miscalibration, since a method that is accurate but overconfident is failing the uncertainty claim even when MAE looks fine. Together these form a falsifiable test: the predicted effect is a gap concentrated where window posteriors disagree or are multimodal, not uniform improvement.

### Expected outcome and causal chain

**vs. DiffRAC coverage normalization** — On a case where overlapping windows disagree about the dominant period (e.g., a pause stretches one window's periodogram toward a longer lag), DiffRAC averages scalar rates across windows, so the disagreement is silently smoothed into a single rate that reflects neither window. Our method instead fuses the full calibrated posteriors at each timeline point against a shared prior, so multimodal or conflicting period beliefs are retained and integrated per point. We expect a noticeable MAE gap on clips with pauses or period drift, and near-parity on clean, steady-rhythm clips where all windows agree.

**vs. CountLLM** — On a case where a novel out-of-domain action has a period outside the training distribution, CountLLM's LLM regressor must extrapolate from learned periodic text prompts, and its standardized answer format tends to collapse to a single plausible count without a calibrated spread. Our method instead derives the count from an explicit period posterior and propagates it through integration, so the count follows whatever period the video evidence supports and carries an interval. We expect our advantage to concentrate on out-of-domain and long-count clips, with rough parity on in-domain short clips where CountLLM's priors are well matched.

**vs. Naive posterior-product fusion** — On a case with many heavily overlapping windows sharing most frames, the naive product multiplies near-duplicate likelihood ratios, double-counting evidence and sharpening the fused posterior into an overconfident spike, which then yields a confident but wrong count. Our method instead tempers by the geometric mean with exponent $1/n_{\text{eff}}(t)$ derived from frame-overlap fraction, so correlated windows contribute a consensus rather than compounded evidence. We expect the naive product to show overconfident intervals (poor coverage) and occasional large count errors on dense-overlap clips, while our tempered fusion keeps coverage near nominal and errors bounded.

**vs. PCRA with scalar-rate fusion (no per-point posterior)** — This ablation replaces the measure-valued fusion with a scalar-rate average, isolating whether the measure-valued object itself drives any gain. We expect it to match DiffRAC closely, confirming that the gain comes from posterior fusion, not from Monte-Carlo propagation alone.

**vs. PCRA with $S=20$ draws** — This ablation tests whether the calibration gain saturates at low sample counts. We expect interval coverage to be nearly identical to $S=200$, with slightly wider intervals due to Monte-Carlo noise, confirming that the method is feasible within a 3-6 month scope.

**vs. PCRA without temperature calibration** — This ablation uses raw $p_w$ instead of calibrated $p_w^{\text{cal}}$, testing whether temperature scaling is necessary for the fused posterior to be calibrated. We expect worse interval coverage and higher ECE, confirming that calibration is a necessary step.

**vs. Synthetic dataset with known ground-truth period** — On synthetic videos with controlled frame overlap, we expect the fused posterior to converge to the true period as overlap decreases, verifying that the tempering exponent $1/n_{\text{eff}}(t)$ is grounded in a stated statistical model rather than a chosen constant.

### What would falsify this idea

If our gain over DiffRAC is uniform across all clips rather than concentrated on subsets with window-disagreement, multimodality, or dense overlap — or if the naive-product baseline matches our interval coverage — then the measure-valued, tempered-fusion mechanism is not what drives performance and the central claim is wrong. Additionally, if the fused posterior does not converge to the true period on synthetic data as overlap decreases, the tempering exponent is not grounded in a valid statistical model.

## References

1. DiffRAC: Repetitive Action Counting with Video Diffusion Motion Priors
