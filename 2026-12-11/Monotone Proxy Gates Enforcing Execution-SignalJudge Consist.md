# Monotone Proxy Gates: Enforcing Execution-Signal/Judge Consistency in Harness Evolution for Web Search Agents

## Motivation

Harness-level self-improvement for web search agents (SearchEvo, arXiv:2612.15230) diagnoses and accepts candidates using judge-independent execution signals to avoid noisy judge scores, but it never checks that gains in those execution signals actually track gains in the locked judge's score; a candidate that improves, say, evidence-memory hit rate while degrading answer quality can still pass SearchEvo's three-state acceptance gate. The same structural gap recurs across the web-agent literature: AgentOccam (ICLR 2025) tunes observation/action spaces against a scalar success-rate proxy and reports large WebArena gains without any monotonicity check against held-out judge quality, and WebRL (ICLR 2025) optimizes an outcome-supervised reward model whose agreement with the true success criterion is assumed, not enforced. In both branches a single scalar proxy is treated as sufficient, so proxy–target divergence is an unmodeled risk rather than an enforced invariant.

## Key Insight

If the rank correlation between a candidate's execution-signal delta and its locked-judge delta is estimated on a calibration split and required to be non-negative with bounded divergence before the candidate can pass the acceptance gate, then proxy–target divergence becomes a measurable, rejectable property of each candidate rather than a latent failure mode of the whole evolution loop.

## Method

**A. What it is.** We introduce **MPG (Monotone Proxy Gates)**, a wrapper around SearchEvo's three-state acceptance gate. Inputs: a candidate harness edit `e` that already passed SearchEvo's diagnosis and single-layer edit stage, a practice-task set `P` with `|P| = n_p`, a disjoint calibration set `C` with `|C| = n_c`, the locked judge `J`, and the judge-independent execution-signal vector `s(h)` produced by harness `h`. Output: a decision in {accept, down-weight, reject} plus a monotonicity report `(rho_lb, D_ub, slope, rho_gap)` attached to the ledger entry for `e`.

**Load-bearing assumption (stated explicitly).** MPG assumes that the paired per-task deltas `ds[p]` and `dj[c]` on the disjoint calibration split `C` are a valid, low-noise estimate of the candidate's proxy–target monotonicity on the practice distribution `P`, i.e. that Spearman `rho` and sign-divergence `D` computed on `n_c` calibration tasks reflect the edit's true signal/judge agreement rather than judge sampling noise and P/C difficulty-composition mismatch. This assumption is load-bearing because the entire gate decision and the ledger credit `w` are functions of `rho` and `D`; if it fails, the gate is dominated by noise or by split composition rather than by the candidate's monotonicity. MPG therefore does not apply fixed thresholds to point estimates; it applies them to noise-aware lower/upper confidence bounds and explicitly measures the P-vs-C composition gap.

**B. How it works.**

```pseudocode
MPG(e, P, C, J, s):
  h0 = current_harness
  h1 = apply_single_layer_edit(h0, e)          # inherits SearchEvo edit operator
  # Phase 0: stratify C to match P's difficulty composition
  #   difficulty proxy d(p) = number of retrieval hops required (from task metadata)
  #   build C_strat by reweighting calibration tasks so that the histogram of d(c)
  #   matches the histogram of d(p) over P; weights w_c >= 0, sum_c w_c = n_c
  # Phase 1: execution-signal deltas on practice tasks (judge-free, as in SearchEvo)
  for p in P:
      ds[p] = s(h1, p) - s(h0, p)              # scalar per task: normalized signal vector
  # Phase 2: judge deltas on the DISJOINT calibration split C
  for c in C:
      dj[c] = J(h1, c) - J(h0, c)              # scalar judge score in [0,1]
  # Phase 3: consistency statistics with noise-aware bounds
  #   point estimates
  rho   = spearman(ds, dj)                     # rank correlation, n_c pairs
  D     = weighted_mean( 1[sign(ds) != sign(dj)], w_c )   # divergence rate
  slope = weighted_ols_slope(dj ~ ds, w_c)     # judge gain per unit signal gain
  #   bootstrap confidence bounds (B = 1000 resamples of task ids in C, stratified)
  rho_lb = quantile_0.05( {spearman(ds_b, dj_b)}_{b=1..B} )
  D_ub   = quantile_0.95( {weighted_mean(1[sign(ds_b)!=sign(dj_b)], w_c_b)}_{b=1..B} )
  #   P-vs-C composition gap: rho computed on P (using judge only for this diagnostic)
  rho_P  = spearman(ds[P], dj[P])              # judge calls on P used ONLY for this gap, not for gate
  rho_gap = |rho - rho_P|
  # Phase 4: three-state decision, thresholds fixed a priori, applied to LOWER bounds
  if rho_lb >= 0.30 and D_ub <= 0.25 and slope > 0 and rho_gap <= 0.20:
      return ACCEPT, (rho_lb, D_ub, slope, rho_gap)
  elif rho_lb >= 0.00 and slope > 0 and rho_gap <= 0.20:
      return DOWN_WEIGHT(w = clip(rho_lb / 0.30, 0, 1)), (rho_lb, D_ub, slope, rho_gap)
  else:
      return REJECT, (rho_lb, D_ub, slope, rho_gap)
```

Hyperparameters: `n_p = 40`, `n_c = 40` (disjoint task ids, same benchmark), `rho` threshold `0.30`, divergence threshold `D = 0.25`, composition-gap threshold `0.20`, bootstrap resamples `B = 1000`, down-weight `w = clip(rho_lb/0.30, 0, 1)`. Down-weighted candidates are re-inserted into the evolution pool with their edit-effect ledger entry scaled by `w`, so SearchEvo's ledger-guided diagnosis sees an attenuated credit for that edit on subsequent rounds. The locked judge `J` is never used for diagnosis, only for the calibration statistic and the P-vs-C gap diagnostic, preserving SearchEvo's separation between evaluation and execution layers.

**C. Why this design.** We chose a *paired* calibration split disjoint from the practice set over reusing the practice set for both signal and judge measurements because reusing it would let silent retrieval failures (the failure mode SearchEvo's abstract names) leak into the calibration statistic and inflate `rho`; the cost is that calibration consumes `n_c` additional judge calls per candidate, which we accept because it is bounded by candidate count, not by evolution rounds. We chose Spearman rank correlation over Pearson because execution signals and judge scores live on different scales and we care about ordinal monotonicity, not linearity; the cost is that a candidate with a real but non-monotone judge gain is rejected, which we accept because non-monotone gains are exactly the proxy–target divergence the motivation targets. We chose a three-state accept/down-weight/reject decision over a binary gate because SearchEvo's own gate is three-state and a binary gate would discard candidates whose signal is directionally correct but weak; the cost is that `w` must be calibrated, which we fix by tying it to the same `rho` threshold rather than learning it. We chose to attach `(rho_lb, D_ub, slope, rho_gap)` to the ledger entry rather than to the candidate score alone because SearchEvo's ledger-guided diagnosis is the mechanism that decides which layer to edit next, and a reviewer would otherwise see MPG as an external filter bolted onto SearchEvo — the ledger attachment is what makes the consistency statistic part of the search signal. We chose noise-aware lower bounds over point estimates because with `n_c = 40` the standard error of Spearman `rho` is roughly `1/sqrt(n_c-1) ≈ 0.16`, so a point-estimate threshold at `0.30` sits under two standard errors from zero and would be dominated by sampling noise; the bootstrap lower bound makes the accept boundary conservative with respect to that noise. We chose to stratify `C` to match `P`'s difficulty composition and to report `rho_gap` as an explicit gate input because the method's own Section D concedes that `rho` fails under P/C composition mismatch; making the gap a rejection criterion converts that acknowledged confound from a silent bias into a measured, rejectable property. This is not a variant of Toolformer/Gorilla-style retrieval or of a learned independence head: MPG computes a *paired rank statistic between two measured deltas on the same task ids*, which neither retrieval nor a learned head can produce, and it does not assume the two signals are independent — it measures their dependence and gates on its sign.

**D. Why it measures what we claim.** `rho_lb` (bootstrap 5th-percentile Spearman rank correlation between `ds` and `dj` on the stratified calibration split `C`) measures *proxy–target monotonicity* because the assumption that `C` is drawn from the same task distribution as `P` (enforced by stratification) and that `J` is a fixed, uncontaminated judge makes the rank ordering of `ds` and `dj` on `C` an unbiased estimate of the ordering on `P`, and the bootstrap lower bound accounts for finite-`n_c` sampling noise; this assumption fails when `C` and `P` differ in difficulty composition even after stratification (e.g., `C` contains more multi-hop tasks where silent retrieval failures dominate), in which case `rho_lb` reflects the residual difficulty-composition mismatch rather than the candidate's monotonicity — which is why `rho_gap` is a separate gate input. `D_ub` (bootstrap 95th-percentile sign-divergence rate) measures *directional reliability* because the assumption that a sign flip between `ds` and `dj` on the same task id is attributable to the edit rather than to task-level noise makes `D_ub` a conservative estimate of the fraction of tasks on which the execution signal misleads; this assumption fails when task-level judge variance is high (e.g., judge scores near 0.5 with wide sampling), in which case `D_ub` reflects judge noise rather than signal unreliability, and the upper bound makes the gate conservative under that noise. `slope` (weighted OLS slope of `dj` on `ds`) measures *gain transfer* because the assumption that the relationship between signal gain and judge gain is locally linear over the range of edits considered makes the slope a per-unit conversion rate; this assumption fails when the relationship saturates (e.g., signal already at ceiling), in which case `slope` reflects ceiling effects rather than transfer efficiency. `w` (down-weight) measures *credit attenuation for a candidate* because the assumption that `rho_lb` is a sufficient and monotone statistic for how much a candidate's ledger entry should count makes `w` a monotone map from consistency to credit; this assumption fails when a candidate has high `rho_lb` on `C` but low `rho_P` on `P` (distribution shift, captured by `rho_gap`), or when `rho_lb` saturates near 1 for trivially easy edits, in which case `w` reflects calibration-split fit or task triviality rather than true credit. `rho_gap` (absolute difference between `rho` on `C` and `rho_P` on `P`) measures *distribution-shift severity* because the assumption that the same monotonicity holds on both splits makes a small gap evidence of transfer; this assumption fails when `P` and `C` are drawn from different difficulty strata, in which case `rho_gap` reflects composition mismatch rather than candidate instability.

**E. Why this is not obvious composition.** The shortest accurate summary is *not* "SearchEvo + a correlation check": SearchEvo's gate already uses execution signals, and a correlation check alone would be a filter. MPG's structural contribution is that it *re-enters* the consistency statistic into the ledger as a scaled credit signal, so the evolution loop's next diagnosis is conditioned on proxy–target agreement — a coupling between the diagnosis signal and the acceptance signal that SearchEvo treats as independent layers. Retrieval baselines (Toolformer, Gorilla) and learned independence heads cannot produce this coupling because they do not have a ledger-guided single-layer edit loop to attach it to.

## Contribution

['MPG, a calibration-gated acceptance wrapper for harness evolution that computes paired Spearman rank correlation, sign-divergence rate, and OLS slope between execution-signal deltas and locked-judge deltas on a disjoint calibration split, and returns a three-state accept/down-weight/reject decision with the statistic attached to the edit ledger.', 'A design principle: proxy–target consistency must be enforced as a per-candidate invariant on a disjoint split and fed back into ledger-guided diagnosis as attenuated credit, rather than assumed at the level of the whole evolution loop.', "An ablation protocol that isolates the effect of ledger re-entry (MPG with and without down-weight re-insertion) from the effect of the gate itself, on SearchEvo's four benchmarks and three frozen backbones."]

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | BrowseComp + WideSearch, disjoint P/C splits, C stratified to match P's difficulty histogram | Open-web search where silent retrieval failures arise; stratification addresses the load-bearing P/C composition assumption |
| Primary metric | Judge-scored task success on held-out eval split | Direct target; calibration judge stays uncontaminated |
| Baseline 1 | SearchEvo unmodified three-state gate | Tests whether MPG's coupling adds beyond native gate |
| Baseline 2 | SearchEvo + binary correlation filter (no ledger re-entry) | Isolates ledger-coupling from mere filtering |
| Baseline 3 | SearchEvo + Pearson gate on same splits | Tests rank-vs-linear choice for proxy–target monotonicity |
| Baseline 4 | SearchEvo + point-estimate Spearman gate (no bootstrap bounds, no stratification, no rho_gap) | Isolates the noise-aware/stratification repair from the rest of MPG |
| Ablation-of-ours | MPG without ledger re-entry (accept/reject only) | Isolates credit-attenuation contribution |
| Ablation-of-ours | MPG with n_c in {20, 40, 80} | Sensitivity of the gate to calibration budget |

### Why this setup validates the claim

The central claim is that re-entering a paired proxy–target consistency statistic into SearchEvo's ledger changes *which harness edits get diagnosed next*, and that this coupling — not filtering per se — produces better harnesses. The design isolates this in four steps. SearchEvo unmodified tests whether any gate improvement exists at all: if MPG does not beat it on held-out judge success, the coupling claim is dead on arrival. The binary-filter baseline tests the *filtering* sub-claim in isolation: it uses the same `rho_lb`/`D_ub` statistics but discards down-weighted candidates instead of re-inserting them with scaled credit, so any gap between it and MPG is attributable specifically to ledger re-entry. The Pearson baseline tests the *rank* sub-claim: if Pearson matches Spearman, the ordinal-monotonicity argument is unnecessary and the simpler statistic suffices. The point-estimate Spearman baseline tests the *noise-aware* sub-claim: it uses the same statistic and ledger re-entry but fixed-threshold point estimates without bootstrap bounds, stratification, or `rho_gap`, so any gap between it and MPG is attributable to the load-bearing-assumption repair. The ablation (MPG minus ledger re-entry) is the tightest control — it holds the statistic, thresholds, and calibration split fixed and varies only the coupling, which is exactly the mechanism the idea claims is novel. Held-out judge-scored success is the right primary metric because every candidate is *selected* using the calibration judge; evaluating on that same judge would be circular, so the eval split must be disjoint from both P and C. This combination forms a falsifiable test: the predicted effect is a gain concentrated on tasks where silent retrieval failures dominate, and each baseline removes exactly one mechanism that should produce that concentration.

### Expected outcome and causal chain

**vs. SearchEvo unmodified** — On a case where a retrieval tool edit improves execution signals (fewer empty-result loops) but silently degrades evidence quality on multi-hop tasks, the baseline accepts the edit because its gate reads only judge-independent signals, so the failure compounds over rounds. Our method instead measures `dj` on a disjoint, stratified calibration split and sees `rho_lb` near zero with `D_ub` above 0.25, so the edit is down-weighted or rejected before it enters the ledger as a full-credit success. We expect a noticeable gap on multi-hop-heavy subsets of BrowseComp and WideSearch, with near-parity on single-hop subsets where signal and judge agree.

**vs. SearchEvo + binary correlation filter** — On a case where an edit is directionally correct but weak (positive `rho_lb` below 0.30, positive slope), the binary filter discards it, so the ledger never records the partial signal and the next diagnosis round re-proposes the same layer. Our method instead re-inserts the candidate with `w = rho_lb/0.30`, so the ledger carries an attenuated but nonzero credit that steers diagnosis toward adjacent layers. We expect MPG to reach a given held-out success level in fewer evolution rounds, with the gap visible as a round-count-to-plateau difference rather than a final-score difference.

**vs. SearchEvo + Pearson gate** — On a case where execution-signal and judge deltas are ordinally consistent but nonlinearly scaled (e.g. many small positive signal gains mapping to one saturated judge gain), Pearson is dragged toward zero by the nonlinearity, so the candidate is rejected despite genuinely transferring. Our method's Spearman statistic is invariant to that monotone rescaling and accepts it. We expect MPG to accept a higher fraction of genuinely useful edits, showing up as a higher acceptance rate with no drop in held-out success — i.e. more accepted candidates at equal quality.

**vs. SearchEvo + point-estimate Spearman gate** — On a case where the true `rho` is near the 0.30 threshold and `n_c = 40`, the point-estimate gate flips accept/reject across bootstrap resamples, admitting noisy candidates on some rounds and rejecting stable ones on others. Our method's bootstrap lower bound makes the accept boundary conservative, and the `rho_gap` criterion rejects candidates whose calibration-split monotonicity does not transfer to `P`. We expect MPG to show lower variance in held-out success across evolution seeds and a smaller fraction of accepted candidates that later regress, with the gap largest on the multi-hop subsets where judge variance is highest.

### What would falsify this idea

If MPG's held-out gain over unmodified SearchEvo is uniform across task subsets rather than concentrated where silent retrieval failures dominate (multi-hop, low-cache-hit tasks), then the ledger-coupling mechanism is not what is producing the improvement and the central claim is wrong. Equally fatal: if the binary-filter baseline matches MPG, the credit-attenuation coupling contributes nothing and the idea reduces to a correlation filter; and if the point-estimate Spearman baseline matches MPG, the noise-aware/stratification repair is unnecessary and the load-bearing assumption was not actually load-bearing.

## References

1. Rethinking Search Agents Beyond Weights: Harness Evolution via Recursive Self-Improvement
