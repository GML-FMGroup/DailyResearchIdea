# Calibrated Identifiable Periodicity Posterior for Video Action Counting

## Motivation

Existing repetitive action counting methods share two structural gaps that recur across both regression-based and diffusion/LLM-based branches: (1) they cannot distinguish true repetition from intra-cycle self-similarity, so the periodicity signal is not identifiable, and (2) they produce point estimates of cycle length and counting rate without calibrated uncertainty, so overlapping-window fusion cannot propagate periodicity ambiguity to the final count. DiffRAC illustrates the first gap concretely — it derives a cycle-length posterior from diffusion attention lag responses and averages local counting rates by coverage normalization, but visual/attention similarity can recur within a single cycle and the posterior is never tested for identifiability against aliased lags; CountLLM illustrates the second — it outputs a single counting value from an LLM with no distribution over periodicity, so novel out-of-domain actions receive overconfident counts. The root cause is that neither branch treats the cycle-length posterior as a quantity that must be both identifiable (separable from intra-cycle self-similarity) and calibrated (its uncertainty must survive aggregation), so patching either gap alone leaves the other intact.

## Key Insight

A cycle-length posterior is only useful for counting if it is identifiable against intra-cycle self-similarity and calibrated under a proper scoring rule, and once both hold, posterior-aware overlap fusion is the unique consistent aggregation operator that carries that uncertainty into a count distribution — a joint invariant neither DiffRAC nor CountLLM establishes.

## Method

**What it is.** We present CALIPSO (Calibrated Identifiable Periodicity Posterior with Consistent Overlap fusion), which takes a video and a query action phrase and outputs a full count distribution over nonnegative integers. Its mechanism is: (i) an identifiability-constrained lag descriptor built from frozen diffusion attention affinities, (ii) a calibrated posterior over cycle length, and (iii) posterior-aware overlap fusion that aggregates local counting-rate distributions into a global count distribution.

**How it works.**

```pseudocode
INPUT: video V (T frames), query text q, window length W=64, stride S=16
OUTPUT: count distribution P(N | V, q), point estimate N_hat = argmax

PHASE 1 — Identifiability-constrained lag descriptor
  for each window w_t = V[t : t+W]:
    A_l = mean over denoiser layers l in L={4,8,12,16} of
          query-key attention affinity between time steps, averaged along lag
    # lag response r(lag) for lag in 1..W/2
    r(lag) = mean_{i} A_l[i, i+lag]
    # identifiability constraint: suppress lags whose response is explained by
    # intra-cycle self-similarity. Fit a monotone envelope e(lag) = max_{k<=lag} r(k)
    # and require a candidate period p to satisfy a *valley* condition:
    #   r(p) - mean(r(p/2), r(3p/2)) > tau_valley  (tau_valley = 0.15 * std(r))
    #   AND r(p) is a local maximum of r within +/- 2 frames
    candidate set C = {p : valley condition holds}
    if C empty: mark window non-periodic (activity=0)
    else: descriptor d_t = [r(lag) for lag in 1..W/2] restricted to C, plus
          periodogram features and learned lag features (2-layer MLP, 128 hidden)

PHASE 2 — Calibrated cycle-length posterior
  p(p | d_t) = softmax_{p in C} ( f_theta(d_t)[p] / T_cal )
    where f_theta is a query-conditioned decoder (4-layer transformer, 256 hidden)
          and T_cal is a temperature fit on a held-out calibration split by
          minimizing the continuous ranked probability score (CRPS) of p(p|d_t)
          against ground-truth cycle length.
  activity a_t = sigmoid(g_theta(d_t))  # probability window is repeating
  frequency posterior: for each p in C, rate = a_t / p, giving
    P(rate_t = a_t/p) = p(p | d_t)

PHASE 3 — Posterior-aware overlap fusion
  For each frame index i, collect all windows t covering i with weight
  w_{t,i} = 1 / (number of windows covering i)  (coverage normalization)
  Local rate distributions are combined by a mixture with weights w_{t,i}:
    P(rate_i) = sum_t w_{t,i} * P(rate_t)
  Integrate over the timeline by Monte Carlo: draw M=200 samples of rate_i
  per frame from P(rate_i), sum over frames, round to integer, and form
  empirical histogram P(N). Report N_hat = argmax P(N) and 90% credible interval.
```

**Why this design.** We chose an explicit valley-condition identifiability filter over a learned disentanglement head because intra-cycle self-similarity and true repetition are coupled in the attention lag response — a learned independence head cannot manufacture separability the signal does not contain, whereas the valley condition enforces a structural requirement (a true period must be a local maximum with lower response at half and one-and-a-half periods) that prior retrieval-style or regression-style counters such as DiffRAC's coverage-normalized averaging do not impose; the cost is that very fast repetitions (period < 4 frames) fall below the valley resolution and are marked non-periodic. We chose CRPS-calibrated temperature scaling over raw softmax because the cycle-length posterior must be calibrated for downstream fusion to be consistent, accepting the cost that calibration requires a held-out split with cycle-length annotations. We chose Monte Carlo mixture fusion over DiffRAC's deterministic rate averaging because averaging point rates discards the posterior spread and produces overconfident counts; the trade-off is added sampling variance at M=200, which we control by reporting credible intervals rather than only point counts. A domain expert would not describe CALIPSO as 'DiffRAC plus calibration' because the identifiability filter changes which lags enter the posterior at all — DiffRAC's posterior is over all regularly spaced lag responses, while CALIPSO's support is restricted to valley-verified candidates, so the two methods produce different posteriors even before calibration.

**Why it measures what we claim.** The valley-condition candidate set measures identifiability of true repetition versus intra-cycle self-similarity because it assumes that a true cycle length produces a lag response that is a local maximum strictly above the responses at half and one-and-a-half periods; this assumption fails when a motion contains a strong sub-cycle pose recurrence (e.g., a wave with a wrist flick), in which case the valley filter admits the sub-cycle lag as a candidate and the posterior reflects sub-cycle periodicity rather than the annotated repetition. The CRPS-calibrated temperature measures calibration of the cycle-length posterior because it assumes the held-out calibration split is exchangeable with test videos; this assumption fails under domain shift to novel actions (the CountLLM generalization setting), in which case T_cal reflects the calibration split's periodicity statistics rather than the test video's. The Monte Carlo mixture over coverage-weighted local rate distributions measures propagation of periodicity uncertainty to the count because it assumes local windows are conditionally independent given the video; this assumption fails at window boundaries where adjacent windows share frames, in which case the count distribution's variance is underestimated and the credible interval is narrower than the true uncertainty.

## Contribution

['CALIPSO, a single counting framework in which an identifiability-constrained lag descriptor (valley-conditioned candidate set) feeds a CRPS-calibrated cycle-length posterior whose uncertainty is propagated by posterior-aware Monte Carlo overlap fusion into a count distribution.', "A design principle: restricting the cycle-length posterior's support to valley-verified lags and calibrating it under CRPS are jointly necessary for overlap fusion to produce well-calibrated count intervals, whereas either alone leaves the count overconfident.", 'A count-distribution output with credible intervals for repetitive action counting, enabling uncertainty-aware evaluation beyond point-count accuracy.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | Repetitive action counting benchmark with cycle-length annotations (e.g., UCFRep, Countix) | Needed for CRPS calibration and period ground truth |
| Primary metric | MAE of count plus count-distribution calibration (CRPS/PIT) | Tests both point accuracy and uncertainty propagation |
| Baseline | DiffRAC | Tests identifiability filter and calibrated fusion vs deterministic averaging |
| Baseline | CountLLM | Tests generalization to novel/out-of-domain periodic actions |
| Baseline | Deterministic rate-averaging counter | Tests whether posterior fusion beats point-rate fusion |
| Ablation-of-ours | CALIPSO without valley filter | Isolates the identifiability constraint |

### Why this setup validates the claim

The central claim is that restricting the cycle-length posterior to valley-verified candidates, calibrating it, and propagating it through overlap fusion yields both more accurate counts and honest count uncertainty. The dataset must carry cycle-length annotations, because without them neither CRPS calibration nor the valley-condition ablation can be diagnosed; the annotated benchmark is the only place where the period posterior is checkable against truth. DiffRAC is the right primary baseline because it shares the diffusion-attention motion prior but lacks the identifiability filter and posterior-aware fusion, so a gap against it isolates exactly our two added mechanisms rather than the backbone. CountLLM tests the second sub-claim, that calibration and structured periodicity survive domain shift to novel actions, since it is explicitly built for out-of-domain generalization. The deterministic rate-averaging baseline isolates the fusion choice from the descriptor choice. The no-valley ablation is the decisive control: if removing the valley filter does not hurt, the identifiability argument is empty. MAE alone would not falsify the uncertainty claim, so the distributional calibration metric (CRPS and PIT histograms) is required to detect overconfident count distributions, which is precisely the failure we attribute to point-rate averaging.

### Expected outcome and causal chain

**vs. DiffRAC** — On a case where a pose recurs within a single cycle (e.g., a wave with a wrist flick), DiffRAC's lag response shows regularly spaced peaks at both the sub-cycle and the true cycle, and its coverage-normalized averaging splits rate mass across both, inflating or deflating the count. Our method instead suppresses the sub-cycle lag because the valley condition rejects any candidate whose half-period response is not lower, so the posterior concentrates on the annotated cycle. We expect a noticeable MAE gap on videos with strong intra-cycle self-similarity and near-parity on clean, smooth repetitions.

**vs. CountLLM** — On a novel out-of-domain action whose period statistics differ from training (e.g., an unfamiliar exercise cadence), CountLLM's learned representational prior drifts toward training-set periodicity and its point answer carries no spread, so errors are large and silent. Our method instead re-derives the period per window from frozen attention affinities and calibrates temperature on held-out periodicity, so the posterior widens when the video is atypical. We expect a smaller degradation gap from in-domain to out-of-domain subsets, and PIT histograms that stay closer to uniform under shift.

**vs. Deterministic rate-averaging counter** — On a video with a brief pause or a partially occluded cycle, point-rate averaging commits to a single local rate per window and the final count is overconfident, with no credible interval covering the true count. Our method instead keeps the per-window rate distribution and mixes it with coverage weights before Monte Carlo integration, so uncertainty from ambiguous windows propagates into a wider, better-covering count histogram. We expect comparable point MAE but markedly better interval coverage and lower CRPS, especially on videos with pauses.

### What would falsify this idea

If the gain over DiffRAC is uniform across all subsets rather than concentrated on videos with strong intra-cycle self-similarity, the valley-condition identifiability claim is not the cause. If removing the valley filter leaves MAE and CRPS unchanged, or if the calibrated posterior's PIT histograms are no flatter than the uncalibrated softmax's, the central calibration-and-fusion claim is wrong.

## References

1. DiffRAC: Repetitive Action Counting with Video Diffusion Motion Priors
