# Calibrated Gate Validity for Recursive Self-Improvement

## Motivation

Existing recursive self-improvement platforms treat scalar gate outputs as reliable proxies for descendant metaproductivity: Multivac-RSI's Unified Gate presents evaluation as 'reliable' without checking whether its scalar ordering matches the ordering that true CMP would induce over self-modification descendants, while HGM estimates CMP but leaves its accuracy and failure modes unspecified. This structural gap recurs across AgentEvolver and HGM because their search loops select rewrites using a raw scalar signal whose rank fidelity is never audited on held-out descendants, so a miscalibrated gate can steer the loop toward rewrites that improve the proxy while degrading true metaproductivity.

## Key Insight

A scalar gate signal preserves the ordering of true descendant metaproductivity only if its rank fidelity is measured on held-out descendants and propagated as an explicit confidence interval into rewrite selection, so misordered signals are down-weighted or halted before they can corrupt the recursive loop.

## Method

**What it is.** CalGate-RSI is a calibration layer attached to the Unified Gate of Multivac-RSI. It takes as input the gate's scalar evaluation scores for a set of candidate self-modification rewrites, a held-out descendant-performance proxy computed by executing each candidate's offspring for a fixed budget, and a target fidelity threshold; it outputs a calibrated ordering-fidelity estimate with a confidence interval, a per-rewrite calibrated score, and a halt/down-weight decision for the Unified Loop.

**How it works.**

```pseudocode
# Inputs: gate scores s_i for candidates i=1..n;
#         held-out descendant proxy y_i = mean performance of k=3 offspring
#            evaluated under a fixed rollout budget B=50 episodes
#         fidelity threshold tau=0.75, CI confidence 0.95, n_min=12
#         proxy-reliability floor r_min=0.80 (split-half reliability of y)
#         sequential-regret check: m=4 fully evaluated descendants
#            (k=10 offspring, B=500 episodes) per refresh

1. Collect calibration set C = {(s_i, y_i)} from n_min candidates
   whose descendants have been evaluated (held-out, never used for
   the same rewrite selection).
   - For each i, also record the k=3 per-offspring scores y_i^(1..3)
     and the per-seed rollout scores, to estimate proxy noise.
2. Estimate rank fidelity:
   - Compute Spearman rho(s, y) on C.
   - Estimate proxy reliability r = split-half correlation of y_i
     across the k=3 offspring (Spearman-Brown corrected), with a
     bootstrap 95% CI [r_lo, r_hi].
   - Disattenuate: rho_dis = rho / sqrt(r) (clipped to [-1, 1]);
     report rho_dis with a bootstrap 95% CI [rho_lo, rho_hi] that
     propagates both the n_min sampling variance and the proxy-noise
     variance (1000 resamples of C, resampling offspring within i).
   - If r_lo < r_min, flag the calibration as proxy-limited and
     raise k (3 -> 6 -> 10) and B (50 -> 100 -> 200) before using
     the CI for a halt decision.
   - Fit isotonic regression f: s -> y on C (monotone, nonparametric).
3. For each new candidate j with gate score s_j:
   - calibrated score c_j = f(s_j)
   - uncertainty weight w_j = clip((rho_lo - tau) / (1 - tau), 0, 1)
4. Decision rule for the Unified Loop:
   - If rho_lo >= tau: select rewrites by c_j (calibrated), not s_j.
   - If rho_lo < tau <= rho_hi: down-weight selection probability
     proportional to w_j; log a warning.
   - If rho_hi < tau: HALT rewrite selection and return the current
     improvement algorithm unchanged.
   - Sequential-regret check: after each refresh, compare the
     cumulative regret of the last m=4 accepted rewrites against
     their fully evaluated descendants (k=10, B=500); if the
     one-sided 95% bootstrap lower bound on mean regret exceeds 0,
     HALT regardless of rho_hi.
5. Periodically (every 10 accepted rewrites) refresh C with newly
   evaluated descendants and recompute rho, r, rho_dis, CI, and f.
```

**Why this design.** We chose a nonparametric isotonic regression over a parametric linear or neural calibrator because the gate's scalar-to-descendant relationship is not assumed monotone-linear and isotonic regression preserves rank order while remaining interpretable, accepting the cost that it requires a minimum calibration set of n_min=12 candidates and cannot extrapolate beyond observed score ranges. We chose bootstrap confidence intervals over a single point estimate of Spearman rho because the loop's halt decision must distinguish a genuinely miscalibrated gate from sampling noise, accepting the cost of 1000 resamples per refresh. We chose a hard halt rule (rho_hi < tau) over continuous soft down-weighting alone because recursive self-improvement can amplify a misordered signal across generations, accepting the cost of occasionally halting when the gate is actually adequate but under-sampled. We added a split-half proxy-reliability estimate and a disattenuated rho because the held-out proxy is itself noisy at k=3, B=50, and an un-disattenuated rho would conflate gate miscalibration with evaluation noise; we added a sequential-regret check on m=4 fully evaluated descendants because a one-shot rho threshold on n_min=12 pairs cannot by itself distinguish downstream harm from sampling error. This is not a variant of HGM's CMP estimation: HGM estimates descendant performance to guide tree search, whereas CalGate-RSI audits whether the gate's scalar preserves the CMP-induced ordering and gates the loop on that audit's confidence interval.

**Why it measures what we claim.** The bootstrap lower bound rho_lo measures ordering fidelity of the gate signal because Spearman rank correlation equals the probability that a randomly chosen pair of candidates is ordered consistently by the gate and by the held-out descendant proxy under the assumption that the held-out proxy is an unbiased sample of true descendant metaproductivity; this assumption fails when the rollout budget B=50 is too small to rank near-tied candidates, in which case rho_lo reflects evaluation noise rather than gate miscalibration. The disattenuated rho_dis measures the gate's ordering fidelity corrected for proxy noise because it divides rho by sqrt(r), the split-half reliability of the k=3 offspring proxy, under the assumption that proxy noise is independent across candidates; this assumption fails when offspring share a common seed or environment, in which case r is overestimated and rho_dis is under-corrected. The isotonic calibrated score c_j measures the expected descendant performance of a rewrite because isotonic regression is the monotone projection of the empirical score-descendant relationship under the assumption that the gate is at least weakly monotone in true quality; this assumption fails when the gate is anti-correlated or non-monotone, in which case c_j collapses toward a constant and the CI correctly signals low fidelity. The uncertainty weight w_j measures the trustworthiness of a rewrite's calibrated score because it is a linear rescaling of the lower confidence bound above threshold under the assumption that the bootstrap distribution approximates the sampling distribution of rho; this assumption fails under small n_min or heavy ties, in which case w_j is conservative rather than optimistic. The sequential-regret lower bound measures downstream harm because it compares accepted rewrites against fully evaluated descendants (k=10, B=500) under the assumption that the m=4 fully evaluated descendants are representative of the accepted rewrites' true metaproductivity; this assumption fails when the m=4 are selected non-randomly, in which case the regret check reflects selection bias rather than true harm.

## Contribution

(1) CalGate-RSI, a calibration layer for a self-improvement gate that estimates rank fidelity of the gate's scalar signal against a held-out descendant-performance proxy and exposes a bootstrap confidence interval used to select, down-weight, or halt rewrites. (2) A design principle for recursive self-improvement loops: gate signals should be consumed through a calibrated ordering-fidelity estimate rather than raw scalars, with a confidence-interval-based halt rule to prevent amplification of misordered signals across generations. (3) An evaluation protocol comparing raw-gate, calibrated-gate, and halted-gate rewrite selection on descendant performance.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | Multivac-RSI rewrite traces | Native setting for Unified Gate and Unified Loop |
| Dataset (transfer) | HGM-style coding-agent self-modification traces (SWE-bench Verified, Polyglot) | Tests architecture-agnostic calibration layer |
| Dataset (transfer) | AgentEvolver self-evolving agent traces | Tests calibration on a second RSI loop |
| Primary metric | Regret vs. true descendant performance (k=10, B=500) | Detects misordering amplification, not raw accuracy |
| Secondary metric | Proxy fidelity: Spearman rho(y_proxy, y_ground_truth) | Quantifies whether k=3, B=50 preserves ordering |
| Secondary metric | Halt precision / recall vs. ground-truth miscalibration | Tests whether CI halt fires on truly bad gates |
| Baseline | Uncalibrated Unified Gate | Tests whether calibration alone reduces ordering errors |
| Baseline | HGM-style CMP selection | Tests whether descendant-proxy guidance alone suffices |
| Baseline | Gate-score selection with no halt | Tests whether confidence-gated halting prevents harm |
| Ablation-of-ours | CalGate-RSI without bootstrap halt | Isolates the confidence-interval halt decision |
| Ablation-of-ours | CalGate-RSI without disattenuation (raw rho) | Isolates proxy-noise correction |
| Ablation-of-ours | CalGate-RSI without sequential-regret check | Isolates the downstream-harm halt |
| Sensitivity sweep | k in {1, 3, 6, 10}, B in {10, 50, 100, 200, 500} | Quantifies when proxy ordering diverges from ground truth |
| Low-budget variant | k=1, B=10 | Shows feasibility under constrained resources |
| Compute budget | Calibration collection: n_min=12 x k=3 x B=50 = 1,800 episodes per refresh; refresh every 10 accepted rewrites; ground-truth check: m=4 x k=10 x B=500 = 20,000 episodes per refresh; low-budget variant: 12 x 1 x 10 = 120 episodes per refresh | Makes cost explicit and comparable |

### Why this setup validates the claim

The central claim is that CalGate-RSI reduces downstream regret by auditing whether the Unified Gate's scalar preserves descendant-performance ordering, and by halting or down-weighting when that ordering fidelity is not confidently above threshold. The uncalibrated-gate baseline tests the sub-claim that isotonic calibration improves selection when the gate is monotone but distorted. The HGM-style CMP baseline tests the sub-claim that estimating descendant performance and using it for search is not equivalent to auditing the gate's ordering fidelity; if our method beats it, the gain comes from gating on confidence, not merely from using descendant proxies. The no-halt baseline tests the sub-claim that the confidence-interval halt prevents amplification of misordered signals. The ablation isolates the halt rule itself. Regret against true descendant performance is the right primary metric because a misordered gate can still look good on average gate scores while selecting descendants that degrade actual performance; regret directly measures the cost of that misordering across generations. The proxy-fidelity measurement (Spearman rho between k=3, B=50 proxy and k=10, B=500 ground truth) directly tests the load-bearing assumption that the held-out proxy is an unbiased, sufficiently low-variance estimator of true descendant metaproductivity; if this correlation is low, the calibration CI is proxy-limited and the halt rule is dominated by evaluation noise. The disattenuation ablation isolates whether correcting for proxy noise changes halt decisions, and the sequential-regret ablation isolates whether the downstream-harm check adds protection beyond the one-shot rho threshold. The transfer datasets test whether the same fidelity threshold tau=0.75 transfers across RSI platforms, and the sensitivity sweep over k and B quantifies the regime in which proxy ordering diverges from ground-truth ordering.

### Expected outcome and causal chain

**vs. Uncalibrated Unified Gate** — On a case where the gate's scalar is monotone but compressed, so it ranks near-tied rewrites incorrectly, the baseline produces wrong selections because it trusts raw scores without projecting them onto the empirical score–descendant relationship. Our method instead fits isotonic calibration on held-out descendants and selects by calibrated scores, so we expect lower regret specifically on near-tied candidate subsets, with parity on widely separated scores where raw ordering is already correct.

**vs. HGM-style CMP selection** — On a case where the descendant proxy is noisy under a small rollout budget and the gate is anti-correlated with true quality, the baseline produces confident but wrong self-modifications because it uses the proxy to guide search without auditing gate ordering fidelity. Our method instead computes a bootstrap lower bound on rank fidelity and halts when it falls below threshold, so we expect fewer harmful accepted rewrites and lower regret on miscalibrated-gate traces, with similar performance when the gate is already well ordered. We also expect a measurable divergence in selection outcome between HGM-style CMP search and CalGate-RSI on traces where the gate is miscalibrated but the proxy is reliable, and we will report the fraction of divergent selections attributable to the rank-fidelity audit rather than to proxy use alone.

**vs. Gate-score selection with no halt** — On a case where early misordering is amplified across generations, the baseline produces compounding degradation because it never checks whether the gate signal is trustworthy before accepting rewrites. Our method instead down-weights or halts when the lower confidence bound falls below threshold, so we expect a visible divergence in regret trajectory after the first few generations on noisy-gate traces, while matching the baseline on clean-gate traces where no halt is triggered.

**vs. CalGate-RSI without bootstrap halt** — On miscalibrated-gate traces, the no-halt ablation should match the uncalibrated baseline's regret trajectory after the first few generations, while CalGate-RSI should diverge upward in regret only after the halt fires; this isolates the halt rule as the causal driver.

**vs. CalGate-RSI without disattenuation** — On traces where the k=3, B=50 proxy has low split-half reliability (r_lo < 0.80), the raw-rho variant should produce wider CIs and more false halts than the disattenuated variant; we expect the disattenuated variant to reduce false-halt rate while preserving true-halt recall.

**vs. CalGate-RSI without sequential-regret check** — On traces where the one-shot rho CI is inconclusive (rho_lo < tau <= rho_hi) but accepted rewrites are genuinely harmful, the no-regret-check variant should miss the harm; we expect the sequential-regret check to catch these cases and lower regret.

**Proxy-fidelity sensitivity** — We expect Spearman rho(y_proxy, y_ground_truth) to increase monotonically with k and B, to fall below 0.80 when k=1, B=10, and to exceed 0.90 at k=10, B=500; the halt-decision agreement between proxy-based and ground-truth-based CIs should track this fidelity curve.

### What would falsify this idea

If CalGate-RSI's gain over the uncalibrated gate is uniform across both well-ordered and miscalibrated traces, rather than concentrated where the predicted ordering-fidelity failure occurs, then the mechanism is not doing what we claim. Likewise, if the no-halt ablation matches CalGate-RSI everywhere, the confidence-interval halt is not the causal driver and the central claim is wrong. If the proxy-fidelity measurement shows Spearman rho(y_proxy, y_ground_truth) below 0.80 even at k=10, B=500, then the held-out proxy cannot support the calibration claim and the method's load-bearing assumption is false.

## References

1. Multivac-RSI: Enabling General Recursive Self-Improvement with a Unified Loop and Gate
2. AgentEvolver: Towards Efficient Self-Evolving Agent System
3. AlphaEvolve: A coding agent for scientific and algorithmic discovery
