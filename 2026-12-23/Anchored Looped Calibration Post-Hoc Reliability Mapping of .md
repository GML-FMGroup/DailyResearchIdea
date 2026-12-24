# Anchored Looped Calibration: Post-Hoc Reliability Mapping of Recurrent Self-Assessment Signals

## Motivation

Prior work on looped LLM self-assessment reports only aggregate confidence shifts (Δ percentage points) and treats the model's own emitted confidence as the calibration object, while calibration diagnostics from the broader literature (e.g., the confidence-histogram versus accuracy analysis of modern neural networks) show that aggregate agreement between mean confidence and accuracy can mask severe stratum-specific miscalibration. Because neither the looped self-assessment framework nor token-level uncertainty/deferral approaches introduce an external, labeled correctness anchor or evaluate conditional calibration across confidence bins, the field cannot tell whether recurrent-depth confidence gains are genuine reliability improvements or redistribution of miscalibration across strata. This is a structural gap: without a held-out correctness anchor and a conditional estimator, any claimed improvement is only identifiable in the marginal mean, not in the reliability function that downstream users actually condition on.

## Key Insight

Recurrent-depth confidence is a monotone refinement of the model's internal uncertainty signal, so mapping it through an externally fitted reliability function on held-out labeled correctness data yields a conditional-calibration estimator whose stratum-wise residuals are identifiable and can distinguish genuine reliability improvement from simple confidence redistribution.

## Method

## Anchored Looped Calibration (ALC)

**(A) What it is.** ALC takes a looped LLM's per-query confidence trajectory (query-level and response-level confidence at recurrent depths d = 1..D) and a small held-out labeled correctness set, fits a monotone post-hoc reliability map from looped confidence to calibrated correctness probability, and outputs calibrated confidence plus stratum-wise reliability diagnostics (adaptive ECE, per-bin reliability diagrams, and query- vs response-level decomposition).

**Load-bearing assumption (stated explicitly).** ALC assumes that the depth-aggregated looped confidence signal z(x) = 0.5*mean_d s_q(x,d) + 0.5*mean_d s_r(x,d) is a sufficient statistic for correctness whose reliability function is monotone in logit(z) and stable across the held-out anchor split H and the evaluation benchmark B, so that a single two-parameter logistic map fitted per depth can absorb all marginal rescaling and leave stratum-wise residuals that are identifiable as genuine conditional miscalibration. This assumption is checked, not presumed: (i) a rank-correlation precondition test on H (Spearman rho between z(x,d) and y at each depth d, reported per depth) is run before the anchor is fit and reported alongside results; (ii) a shift diagnostic comparing the confidence distributions of H and B (two-sample Kolmogorov-Smirnov statistic on z and on c_hat, plus a per-bin count comparison) is reported; (iii) the depth-ablation test is conditioned on correctness stratum (y=0 vs y=1) so that asymmetric depth effects on incorrect responses are separated from genuine conditional reliability improvement rather than averaged into adaptive ECE. If the precondition test fails (rho <= 0 at a depth) or the shift diagnostic rejects exchangeability (KS p < 0.05), the corresponding adaptive-ECE comparison is flagged as confounded rather than reported as a calibration result.

**(B) How it works.**

```pseudocode
INPUT: looped LLM M with depths d=1..D (D=4; checkpoints: Llama-3.1-8B-Instruct looped
       variant as primary, 7B open model as fallback); benchmark B; held-out labeled
       split H (n=500 queries with binary correctness y)
OUTPUT: calibrated confidence c_hat(x), adaptive ECE, per-bin reliability table,
        query/response decomposition, precondition and shift diagnostics

PHASE 0 — Precondition and shift diagnostics (run before any anchor fit)
  for each depth d in 1..D:
      rho(d) = Spearman rank correlation between z(x,d) and y on H
      # report rho(d); if rho(d) <= 0, flag depth d as non-monotone precondition failure
  KS_stat, KS_p = two-sample Kolmogorov-Smirnov test on z between H and B
  # report KS_stat, KS_p; if KS_p < 0.05, flag H/B exchangeability as rejected

PHASE 1 — Elicit looped confidence trajectories
  for each query x in B and H:
      for d in 1..D:
          s_q(x,d)  = query-level confidence emitted by M at recurrent depth d   # scalar in [0,1]
          s_r(x,d)  = response-level confidence emitted by M at depth d          # scalar in [0,1]
      aggregate across depths via last-depth value AND depth-mean:
          z_q(x) = mean_d s_q(x,d);  z_r(x) = mean_d s_r(x,d)
          z(x)   = 0.5*z_q(x) + 0.5*z_r(x)          # combined looped signal
      # length-normalized variant recorded alongside z(x) for the length-bias check:
      z_len(x) = z(x) / (1 + log(1 + L(x)))       # L(x) = response token length

PHASE 2 — Fit external calibration anchor on H (no test leakage)
  # Commit to ONE calibrator: temperature-scaled logistic map on logit(z)
  # (isotonic regression is used only as a robustness check, not the primary map)
  logit_z(x) = log(z(x)/(1-z(x)+eps))
  fit (a, b) by minimizing binary cross-entropy on H:  p_hat = sigmoid(a*logit_z + b)
  # monotonicity constraint: a > 0 enforced by projection
  # hyperparameter: L2 penalty lambda = 1e-2; 5-fold CV on H to select lambda
  # cross-fitting: 5-fold out-of-fold predictions on H; all stratum-wise gaps below
  # are computed on out-of-fold calibrated scores, never in-sample

PHASE 3 — Apply anchor and compute conditional calibration
  for each x in B:
      c_hat(x) = sigmoid(a*logit_z(x) + b)
  # Adaptive ECE: equal-mass bins (K=15) over c_hat, not equal-width
  adaptive_ECE = sum_k (|B_k|/N) * |mean_{x in B_k} c_hat(x) - mean_{x in B_k} y(x)|
  # Per-bin reliability table: for each bin k report (count, mean c_hat, empirical accuracy, gap)
  # Stratify by confidence stratum (low/mid/high tertiles of c_hat) and by correctness stratum (y=0 vs y=1)
  # Query- vs response-level decomposition: repeat Phases 2-3 separately on z_q and z_r
  # Report stratum-wise gaps and a bootstrap 95% CI (1000 resamples) on adaptive_ECE
  # Report the same adaptive_ECE on the length-normalized variant z_len(x) as a length-bias check

PHASE 4 — Depth ablation and anchoring test
  for each depth d in 1..D:
      refit anchor using z(x) = s(x,d) only; record adaptive_ECE(d)
      # condition on correctness stratum: record adaptive_ECE(d | y=0) and adaptive_ECE(d | y=1)
  # Test whether anchoring removes the depth effect: compare adaptive_ECE(d) vs adaptive_ECE(anchored, all depths)
  # Falsification: if anchoring flattens adaptive_ECE(d) across d, looped gains were a marginal rescaling, not conditional improvement
  # Asymmetry check: if adaptive_ECE(d | y=0) improves with d while adaptive_ECE(d | y=1) does not,
  # the depth effect is asymmetric across correctness strata and the aggregate comparison is confounded
```

**(C) Why this design.** We chose a temperature-scaled logistic map over isotonic regression as the primary anchor because isotonic regression is non-parametric and can overfit the small held-out split (n=500), producing step-function reliability maps whose bin-level gaps are artifacts of bin boundaries rather than genuine conditional miscalibration; the logistic map imposes a smooth monotone family that is identifiable from limited labeled data, accepting the cost that it cannot correct non-monotone miscalibration patterns. We chose adaptive equal-mass binning (K=15) over equal-width binning because looped confidence concentrates in the high-confidence region, so equal-width bins would leave most bins empty and yield unstable per-bin gaps; equal-mass binning guarantees each stratum has enough samples for a meaningful gap estimate, accepting the cost that bin edges vary across methods and complicate cross-method comparison. We chose to fit the anchor on a strictly held-out labeled split rather than the evaluation set because in-sample calibration fit would trivially zero the ECE and make the depth-ablation test uninformative; this design choice is what separates ALC from the standard practice in the looped self-assessment line (which reports only Δ pp on the same evaluation queries) and from the confidence-histogram diagnostics of modern neural networks (which compare mean confidence to accuracy without any external anchor). A domain expert would not describe ALC as a variant of temperature scaling applied to LLMs, because the load-bearing mechanism is the depth-indexed reliability-map test: the anchor is refit per recurrent depth to ask whether the looped signal's *conditional* reliability function improves with depth, which neither standard temperature scaling nor the looped self-assessment framework measures. We added the Phase 0 precondition and shift diagnostics and the correctness-stratified depth ablation because the load-bearing assumption above is testable on the same held-out split at negligible extra cost, and because the source looped-LLM result reports asymmetric depth effects on incorrect responses that an unconditioned aggregate adaptive ECE would average away.

**(D) Why it measures what we claim.** The adaptive ECE over equal-mass bins measures conditional calibration (reliability across confidence strata) because equal-mass binning ensures each stratum is populated and the gap between mean calibrated confidence and empirical accuracy within a stratum is the direct operationalization of the reliability diagram's diagonal deviation; this assumption fails when the held-out anchor split is distributionally shifted from the evaluation benchmark, in which case the gap reflects covariate shift rather than miscalibration — the Phase 0 KS diagnostic on z between H and B is the test of this assumption, and a rejection (KS p < 0.05) means the reported gap reflects shift rather than miscalibration. The depth-indexed anchor refit measures whether recurrent computation improves the reliability function rather than merely rescaling the marginal mean because refitting (a,b) per depth absorbs any monotone marginal transformation before the stratum-wise gaps are computed; this assumption fails when the depth effect is non-monotone in confidence (e.g., depth improves mid-confidence but degrades high-confidence), in which case the per-bin table rather than the aggregate adaptive ECE is the valid readout, and the correctness-stratified adaptive_ECE(d | y=0) vs adaptive_ECE(d | y=1) readout separates asymmetric depth effects from genuine conditional improvement. The query-level versus response-level decomposition measures whether calibration errors are uniform across estimation surfaces because the two signals are elicited from distinct prompts and aggregated separately through the same anchor; this assumption fails when the query-level and response-level prompts are not independent probes of the same underlying uncertainty, in which case the decomposition reflects prompt-format sensitivity rather than estimation-surface differences. The Spearman rho(d) precondition test measures whether z(x,d) is monotone in correctness likelihood, which is the assumption the logistic anchor's monotonicity constraint relies on; this assumption fails when rho(d) <= 0 at some depth, in which case the anchor's fitted slope a is not interpretable as a reliability correction at that depth.

## Contribution

(1) Anchored Looped Calibration (ALC), a post-hoc calibration framework that fits a depth-indexed monotone reliability map from a looped LLM's query- and response-level confidence trajectories to held-out labeled correctness, producing calibrated confidence and stratum-wise reliability diagnostics. (2) A design principle for evaluating self-assessment methods: conditional calibration must be measured with an external labeled anchor and equal-mass binning, because marginal Δ pp shifts are confounded with confidence redistribution across strata. (3) A depth-ablation protocol that refits the anchor per recurrent depth to test whether looped confidence gains reflect genuine conditional reliability improvement or only monotone rescaling of the marginal mean.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Six QA benchmarks (SimpleQA, NQ, HotpotQA, HLE-K, GPQA, HLE-R) | Knowledge- and reasoning-intensive tasks expose overconfidence. |
| Held-out anchor split | n=500 labeled queries per benchmark, disjoint from evaluation queries | Keeps anchor out of evaluation set. |
| Primary metric | Adaptive ECE (equal-mass, K=15) | Conditional reliability under high-confidence concentration. |
| Secondary metric | Per-bin reliability table (count, mean c_hat, accuracy, gap) and correctness-stratified adaptive ECE (y=0 vs y=1) | Separates asymmetric depth effects from conditional improvement. |
| Precondition diagnostic | Spearman rho between z(x,d) and y on H, per depth d | Tests monotonicity assumption of the logistic anchor. |
| Shift diagnostic | Two-sample KS test on z between H and B | Tests H/B exchangeability assumption. |
| Baseline | Unanchored looped self-assessment | Tests whether raw looped confidence is already calibrated. |
| Baseline | Temperature scaling on final-depth confidence | Tests whether depth-indexed anchoring adds beyond rescaling. |
| Baseline | Isotonic regression on final-depth confidence | Tests robustness against a flexible post-hoc map. |
| Ablation-of-ours | Single-depth anchor at d=1 | Isolates the contribution of depth-indexed reliability mapping. |
| Ablation-of-ours | Length-normalized signal z_len(x) in place of z(x) | Tests whether length bias drives the reported gaps. |
| Ablation-of-ours | Correctness-stratified depth ablation (adaptive_ECE(d \| y=0) vs adaptive_ECE(d \| y=1)) | Separates asymmetric depth effects from conditional improvement. |

### Why this setup validates the claim

The central claim is that a looped LLM's confidence trajectory carries conditional reliability information that a per-depth anchored map can extract, and that this is more than a marginal rescaling. The unanchored looped baseline directly tests whether raw looped confidence is already calibrated; if it is, ALC has no room to improve. Temperature scaling on final-depth confidence tests the marginal-rescaling hypothesis: if a single monotone map on the last depth matches ALC, the depth-indexed reliability function adds nothing. Isotonic regression tests whether any gain is an artifact of the logistic family's smoothness rather than a genuine conditional improvement. The d=1 ablation removes the trajectory and isolates the depth contribution. Adaptive ECE over equal-mass bins is the right metric because looped confidence concentrates in the high-confidence region, so equal-width bins would be empty and uninformative; equal-mass bins ensure each reliability stratum is populated and the gap between mean calibrated confidence and empirical accuracy is a direct readout of conditional miscalibration. The held-out labeled split keeps the anchor out of the evaluation set, so the depth-ablation comparison is not trivially zeroed by in-sample fitting. The precondition and shift diagnostics make the load-bearing assumption testable rather than presumed: Spearman rho(d) on H checks that z(x,d) is monotone in correctness likelihood before the logistic anchor is fit, and the KS test on z between H and B checks that the anchor's reliability function transfers to the evaluation benchmark. The correctness-stratified depth ablation and the length-normalized variant are included because the source looped-LLM result reports asymmetric depth effects on incorrect responses and the cascade literature reports length bias in sequence-level confidence aggregation; without these two ablations, an aggregate adaptive-ECE improvement could be produced by stratum composition or response length rather than by conditional reliability.

### Expected outcome and causal chain

**vs. Unanchored looped self-assessment** — On a case where the looped model answers a HotpotQA multi-hop question incorrectly but emits high confidence at every depth, the baseline reports that confidence directly because it has no external correctness anchor and no mechanism to map confidence to empirical accuracy. Our method instead fits a monotone map from the depth-aggregated looped signal to correctness on the held-out split, so the same high-confidence incorrect response is pulled toward the empirical accuracy of its confidence stratum. We expect a noticeable adaptive-ECE reduction concentrated in the high-confidence stratum, with parity on low-confidence queries where raw confidence is already close to accuracy.

**vs. Temperature scaling on final-depth confidence** — On a case where recurrent depth improves mid-confidence discrimination but the final-depth confidence is compressed toward the high end, the baseline can only apply one global temperature, so it flattens all strata together and leaves mid-confidence gaps. Our method instead refits the anchor per depth and aggregates the trajectory, so the mid-confidence stratum receives a different reliability correction than the high-confidence stratum. We expect ALC to show a larger adaptive-ECE gain on mid-confidence queries and a smaller but non-negative gain on high-confidence queries, with the per-bin reliability table showing the mid-bin gap narrowing while the final-depth baseline's gap persists.

**vs. Isotonic regression on final-depth confidence** — On a case where the held-out split is small and the confidence distribution has few distinct values, the baseline produces a step-function map whose bin gaps are artifacts of bin boundaries, so its apparent calibration gain does not transfer to the evaluation benchmark. Our method instead uses a smooth monotone logistic family that is identifiable from limited labeled data, so its reliability correction is stable across the confidence range. We expect ALC to match or slightly trail isotonic regression in-sample but to show a more uniform per-bin gap profile and a smaller gap between held-out and evaluation adaptive ECE, indicating the gain is not a bin-boundary artifact.

**vs. Single-depth anchor at d=1 (ablation-of-ours)** — On a case where depth-1 confidence is already near the marginal accuracy but the depth-mean trajectory separates correct from incorrect responses, the d=1 anchor can only rescale the depth-1 signal and leaves the stratum-wise gaps unchanged. Our method aggregates across depths and refits per depth, so the trajectory's conditional information enters the reliability map. We expect the d=1 ablation to recover most of the marginal adaptive-ECE reduction but to leave a larger mid-confidence per-bin gap than the full-depth anchor, and we expect the correctness-stratified readout to show whether the residual gap is concentrated in y=0 responses.

**vs. Length-normalized signal z_len(x) (ablation-of-ours)** — On a case where long incorrect responses accumulate low per-token confidence and short correct responses accumulate high per-token confidence, the unnormalized depth-mean z(x) conflates response length with correctness and the anchor's fitted slope absorbs the length effect. Our method's length-normalized variant divides z(x) by (1 + log(1 + L(x))) before fitting, so the reliability map is fit on a length-adjusted signal. We expect the two variants to agree on short responses and to diverge on the longest decile; if the unnormalized variant shows a larger adaptive-ECE gap in the longest decile, the reported calibration gain is partly a length artifact rather than a conditional reliability improvement.

### What would falsify this idea

If the depth-indexed anchor refit produces adaptive-ECE values that are flat across depths and indistinguishable from a single final-depth temperature scaling, then the looped trajectory carries no conditional reliability information beyond a marginal rescaling and the central claim fails. Similarly, if ALC's gain over the unanchored baseline is uniform across confidence strata rather than concentrated where the predicted high-confidence overconfidence occurs, or if the correctness-stratified depth ablation shows that the aggregate gain is produced entirely by the y=0 stratum while the y=1 stratum is unchanged, the mechanism is not doing what we claim.

## References

1. Looping Can Improve LLM Self-Assessment
2. On calibration of modern neural networks
