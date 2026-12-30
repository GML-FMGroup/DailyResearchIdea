# Dependence-Aware Shift-Calibrated Sequential Validation for Language-Agent Self-Improvement

## Motivation

Adaptive validation methods such as Ruler-SI decide whether to accept a self-modified language agent by comparing observed score differences against an evaluation-noise estimate that treats validation items as independent draws from a fixed benchmark. That structural assumption fails precisely where self-improvement matters: evaluation items are clustered by task template, prompt family, or shared generated subproblems, candidate quality is multi-metric, and the deployment distribution differs from the validation benchmark. The result is that early acceptance or rejection can be driven by effective sample size overestimation and shift-induced optimism rather than by a benefit that transfers, so validation cost savings are purchased at the price of uncertifiable decisions.

## Key Insight

If validation evidence is accumulated as a test martingale over clusters with a pre-registered betting rule and its wealth is reweighted by a shift-likelihood ratio calibrated on unlabeled deployment inputs, then the optional-stopping validity of the sequential decision and the deployment-coverage of the accepted benefit are properties of the betting construction itself rather than of an i.i.d. variance estimate.

## Method

**What it is.** DASC (Dependence-Aware Shift-Calibrated validation) is a plug-in validator that takes a stream of candidate self-modifications from an optimizer, a clustered validation benchmark, and a small unlabeled sample of deployment inputs, and returns an accept/reject/continue decision for each candidate together with a deployment-calibrated lower confidence bound on its multi-metric benefit. Its outputs are the decision, the interval, and the cluster-level evidence consumed so far.

**Load-bearing assumption (stated explicitly).** The shift-reweighted e-process E_t^shift is a valid test martingale under the deployment distribution only if three conditions hold: (i) the density-ratio weights w(x) are estimated once on validation items disjoint from the clusters later tested and frozen before any candidate is evaluated, so that each reweighted factor is predictable given the past; (ii) the frozen task embedding is a sufficient statistic for the validation-to-deployment shift, so that the density ratio w(x) equals the true deployment-to-validation likelihood ratio; and (iii) clusters are exchangeable and capture all shared variation. Condition (ii) fails when the shift lies in a property the embedding does not encode (e.g., a new tool schema); in that case E_t^shift is a test martingale for the embedding-projected null, not the true deployment null, and the e-value can grow without bound under the true null. DASC therefore treats (ii) as an audited assumption rather than a free guarantee: it reports the e-process under both the unshifted null and the shift-reweighted null and accepts only when both cross the threshold (an intersection-union gate), and it flags decisions as uncertified when the embedding-sufficiency diagnostic fails.

**How it works.**

```pseudocode
INPUT: candidates C from optimizer; validation items grouped into clusters g=1..G
       (cluster = shared template / prompt family / generated subproblem);
       deployment input sample D_u (unlabeled, size n_u = 200); metrics m=1..M;
       family-wise error alpha = 0.05; minimum practical benefit delta_min.

PHASE 0  Split and freeze (predictability precondition)
  Split the clustered validation benchmark into a calibration split V_cal
  (clusters disjoint from the test stream; 20% of clusters, at least 20 clusters)
  and a test stream V_test (remaining 80%).  Fit the density-ratio classifier and
  the pilot covariance ONLY on V_cal; freeze h(x), w(x), Sigma_g, v, lambda grid,
  and the cluster draw order before any candidate in C is evaluated.  No item in
  V_test is used to fit any quantity that enters a betting factor.

PHASE 1  Cluster structure and dependence audit
  Fit a cluster-level covariance estimate Sigma_g from pilot evaluations on V_cal
  (pilot = 2 items per cluster, capped at 5% of budget).
  Compute design effect deff = 1 + (n_bar - 1) * rho_hat, where rho_hat is the
  intra-cluster correlation of paired score differences; set the effective
  sample size n_eff = n / deff.  Report deff per cluster stratum.

PHASE 2  Shift calibration layer (no labels required; fit on V_cal only)
  Train a logistic density-ratio classifier h(x) on {V_cal items} vs D_u
  (n_u = 200) using frozen task embeddings (L2-normalized, 1024-d); L2-regularized
  logistic regression, C = 1.0, 5-fold CV on V_cal.  Clip weights
  w(x) = clip(h(x)/(1-h(x)), 0, W_max) with W_max = 20.  Freeze w(x) before
  Phase 3.  Compute the sufficiency diagnostic on a held-out 20% of V_cal:
  classifier AUC and expected calibration error (ECE, 10 bins); flag
  embedding_sufficient = (AUC >= 0.70 AND ECE <= 0.10).  If flagged false, all
  decisions in Phase 4 are marked uncertified and the confidence sequence is
  widened by a factor of 1/(1 - ECE) before comparison to delta_min.

PHASE 3  Sequential betting test per candidate (anytime-valid)
  For candidate c, draw clusters from V_test without replacement in the
  pre-registered order.  For each cluster g, form the paired metric vector d_g
  in R^M.  Reduce to a scalar betting score using a fixed linear preference
  vector v (v = normalized inverse-covariance-weighted metric weights, fixed on
  V_cal before seeing c) and the cluster-level standardized difference
      z_g = v^T d_g / sqrt(v^T Sigma_g v / n_g).
  Update the unshifted e-process
      E_t = prod_{g<=t} (1 + lambda_g * (z_g - delta_0)),  lambda_g in [0, 0.5]
  with lambda_g set by the pre-registered grid (11 points in [0, 0.5]) that
  maximizes worst-case expected log-growth under the null on V_cal (a fixed
  grid, not tuned per candidate).  Reweight each factor by the frozen shift
  weight w_bar_g = mean_{i in g} w(x_i), clipped to [1/W_max, W_max], giving
  the shift-robust e-process
      E_t^shift = prod_{g<=t} (1 + lambda_g * w_bar_g * (z_g - delta_0)).
  Because w_bar_g depends only on frozen cluster covariates, each factor is
  predictable given the past; E_t^shift is a test martingale for the
  embedding-projected null.

PHASE 4  Decision rule (closed form, no learned controller)
  Reject c when E_t^shift <= 1/alpha_reject (alpha_reject = alpha/2).
  Accept c when BOTH E_t^shift >= 1/alpha_accept AND E_t >= 1/alpha_accept
  (intersection-union gate: the shift-reweighted and unshifted nulls must both
  be rejected) AND the lower endpoint of the shift-reweighted cluster-robust
  confidence sequence on v^T d exceeds delta_min.  Otherwise continue until the
  cluster budget B_c is exhausted, then reject.  Budget allocation across
  candidates follows Ruler-SI's early-rejection rule, but the stopping gate is
  replaced by Phases 3-4.

PHASE 5  Multi-metric reporting
  For each metric m, report the cluster-robust, shift-reweighted confidence
  sequence endpoint alongside the scalar decision, so a candidate accepted on
  the scalar preference is not silently accepted on a metric that regressed.
  Report the sufficiency diagnostic (AUC, ECE, embedding_sufficient flag) and
  the unshifted vs shift-reweighted e-values side by side.

OUTPUT: decision per candidate; deployment-calibrated benefit interval per
        metric; cluster-level evidence log; sufficiency diagnostic and
        certification flag.
```

**Why this design.** We chose a betting-based e-process over a Wald or bootstrap confidence interval because only the former remains valid under optional stopping and adaptive cluster ordering, accepting the cost that the e-process is conservative and can require more clusters than a fixed-horizon test when the true effect is small. We chose to reduce the multi-metric vector with a preference vector fixed before candidate evaluation rather than a learned scalarization because a learned scalarization would re-introduce the very selection bias the validator is meant to remove, accepting the cost that a candidate which is strong on an unweighted metric but weak on the preference-weighted one will be rejected. We chose a density-ratio shift reweighting calibrated on unlabeled deployment inputs rather than a labeled deployment pilot because labeled deployment feedback is usually unavailable at validation time, accepting the cost that the weights are only as good as the frozen embedding's ability to separate validation from deployment inputs. We chose cluster-level standardized differences with an explicit design-effect audit rather than item-level differences because item-level variance estimates are exactly the failure mode in Ruler-SI and in the super-population i.i.d. framing of Adding Error Bars to Evals, accepting the cost that cluster boundaries must be supplied. We chose to fit the density ratio on a held-out calibration split and to require both the unshifted and shift-reweighted e-processes to cross the threshold because a density ratio fit on the tested stream or trusted without audit would break the predictability and sufficiency conditions on which the optional-stopping guarantee rests, accepting the cost that the intersection-union gate is more conservative and that a misspecified embedding yields an uncertified decision rather than a silent false accept. A domain expert would not describe this as a variant of Ruler-SI: Ruler-SI's gate is a learned stopping rule on observed score differences, whereas here the stopping rule is a closed-form threshold on a shift-reweighted test martingale whose validity does not depend on a learned gate or on an i.i.d. variance estimate.

**Why it measures what we claim.** The shift-robust e-process E_t^shift measures deployment-relevant evidence for a candidate benefit because the density-ratio weights make the reweighted cluster distribution equal the deployment distribution under the assumption that the frozen embedding is a sufficient statistic for the validation-to-deployment shift; this assumption fails when the shift is in a property the embedding does not encode (e.g., a new tool schema), in which case E_t^shift reflects evidence under the embedding-projected shift rather than the true deployment shift, and the sufficiency diagnostic (AUC, ECE) flags this case as uncertified. The cluster-level standardized difference z_g measures dependence-aware candidate quality because clustering by template and standardizing by Sigma_g makes the effective sample size equal the number of independent clusters under the assumption that clusters are exchangeable and capture all shared variation; this assumption fails when clusters share latent structure across templates (e.g., a shared retrieval corpus), in which case z_g reflects an optimistic effective sample size. The design-effect audit deff measures the degree to which i.i.d. variance estimates would be misleading because rho_hat estimates intra-cluster correlation under the assumption that the pilot is representative of the candidate stream; this assumption fails when the optimizer later targets clusters with different correlation, in which case deff reflects the pilot's correlation rather than the evaluated candidate's. The fixed preference vector v measures multi-metric candidate quality because v is fixed before candidate evaluation under the assumption that the metric trade-off is a property of the deployment objective rather than of the candidate; this assumption fails when the deployment objective is itself candidate-dependent, in which case v reflects a stale preference rather than the true objective. The intersection-union gate (both E_t and E_t^shift must cross) measures evidence that survives both the unshifted and the shift-reweighted nulls because it requires rejection under both, under the assumption that the unshifted null is a valid fallback when the embedding is insufficient; this assumption fails when the true deployment shift is large and the unshifted null is too conservative, in which case the gate reflects a power loss rather than a validity failure.

## Contribution

(1) A dependence-aware, shift-calibrated sequential validator (DASC) that replaces Ruler-SI's i.i.d. fixed-benchmark variance estimate with a cluster-level betting e-process reweighted by a density-ratio shift layer calibrated on unlabeled deployment inputs. (2) A closed-form accept/reject/continue decision rule whose validity under optional stopping and adaptive cluster ordering follows from the test-martingale construction rather than from a learned gate, together with a multi-metric reporting protocol that exposes per-metric regressions. (3) A cluster-structure and design-effect audit procedure that quantifies when item-level variance estimates would overstate effective sample size, and a reusable evaluation harness for clustered, shift-shifted language-agent validation.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Two template-clustered agent-validation suites (one prompt-family-clustered, one generated-subproblem-clustered) plus an unlabeled deployment sample of 200 inputs per suite | Supplies template clusters plus realistic shift |
| Optimizer | One self-improvement loop (GEPA-style prompt evolution) producing 50 candidate modifications per suite | Real self-improvement stream, bounded compute |
| Primary metric | Deployment-relevant acceptance precision at matched evaluation budget (tokens) | Directly measures validator's accept/reject quality |
| Secondary metric | Downstream task performance of accepted agents on a held-out deployment set | Shows certification translates into practical gains |
| Diagnostic metric | Density-ratio classifier AUC and ECE on held-out V_cal vs D_u; design-effect deff per stratum | Audits embedding-sufficiency and dependence assumptions |
| Baseline | Ruler-SI adaptive validation | Learned-gate, noise-calibrated adaptive baseline |
| Baseline | Fixed-budget cluster-robust testing | Tests value of anytime stopping and shift handling |
| Baseline | I.i.d. item-level sequential testing | Tests dependence-aware effective sample size claim |
| Ablation-of-ours | DASC without shift reweighting (unshifted e-process only) | Isolates contribution of deployment calibration |
| Ablation-of-ours | DASC without the intersection-union gate (shift-reweighted e-process only) | Isolates contribution of the sufficiency audit |

### Why this setup validates the claim

The design is a falsifiable test because each baseline isolates one sub-claim of DASC. Ruler-SI tests whether a learned stopping gate on observed score differences suffices when evaluation noise varies across candidates; fixed-budget cluster-robust testing tests whether anytime-valid stopping and shift calibration add value beyond a well-specified but non-sequential test; i.i.d. item-level sequential testing tests whether dependence-aware cluster standardization is necessary. The ablation without shift reweighting separates the contribution of deployment calibration from the betting and cluster machinery, and the ablation without the intersection-union gate separates the contribution of the sufficiency audit from the shift weights themselves. Acceptance precision at matched budget is the right primary metric because the central claim is that DASC makes better accept/reject decisions per unit of evaluation cost, not merely that it produces wider intervals; downstream task performance of accepted agents checks that the certification is not merely a statistical artifact. The diagnostic metrics (AUC, ECE, deff) make the load-bearing assumptions observable: if AUC is high and ECE low on a suite, the embedding-sufficiency assumption is plausible there, and if deff is near 1 the dependence assumption is not doing work. If DASC's gains appear on shifted suites and clustered suites but not on i.i.d. unshifted suites, the causal story is supported; if gains are uniform everywhere, the mechanism claim is weakened.

### Expected outcome and causal chain

**vs. Ruler-SI adaptive validation** — On a case where a candidate's score difference is small but evaluation noise differs sharply across benchmarks, Ruler-SI produces a stopping decision driven by its learned gate on observed differences, which can accept a noisy candidate or spend budget on a clearly inferior one because its gate is calibrated to average noise. Our method instead uses a closed-form betting threshold whose validity holds under optional stopping and cluster dependence, so it rejects unpromising candidates early and reserves clusters for close comparisons. We expect DASC to show a noticeable acceptance-precision gap on high-noise, shifted suites, with near-parity on low-noise suites.

**vs. Fixed-budget cluster-robust testing** — On a case where most candidates are clearly inferior and only a few are close, fixed-budget testing produces the same cluster allocation for every candidate because its horizon is pre-set, wasting budget on obvious rejects and under-evaluating close calls. Our method instead stops early on strong evidence and continues only where the e-process and confidence sequence remain inconclusive, so the same budget yields more resolved decisions. We expect DASC to accept more truly beneficial candidates at matched budget, with the gap concentrated among candidates near the decision boundary rather than among obvious wins or losses.

**vs. I.i.d. item-level sequential testing** — On a case where validation items share templates and the optimizer later targets a high-correlation cluster, item-level testing produces an optimistic effective sample size and accepts a candidate whose apparent gain is shared template variation rather than genuine improvement. Our method instead standardizes by cluster-level covariance and audits the design effect, so the evidence reflects independent clusters. We expect DASC to show fewer false accepts on clustered suites, with the gap largest where intra-cluster correlation is high and shrinking toward parity on i.i.d. suites.

**vs. DASC without shift reweighting** — On a shifted deployment sample, the unshifted e-process tests the validation null rather than the deployment null, so a candidate that improves on validation but not on deployment can cross the unshifted threshold. We expect the shift-reweighted DASC to show higher acceptance precision on shifted suites, with the gap shrinking to near zero on unshifted suites; if the gap does not appear, the shift-calibration layer is not doing the work claimed.

**vs. DASC without the intersection-union gate** — When the embedding is insufficient for the shift (diagnostic AUC < 0.70 or ECE > 0.10), the shift-reweighted e-process alone can grow under the true null and produce a false accept. We expect the intersection-union gate to reduce false accepts on the low-AUC suite while costing some power on the high-AUC suite; if the gate changes nothing on the low-AUC suite, the sufficiency audit is not doing the work claimed.

### What would falsify this idea

If DASC's acceptance-precision gain over Ruler-SI and fixed-budget testing is uniform across shifted and unshifted, clustered and i.i.d. suites rather than concentrated where the predicted failure modes occur, the mechanism claim is wrong. Likewise, if removing shift reweighting leaves performance unchanged on the shifted deployment sample, or if removing the intersection-union gate leaves false accepts unchanged on the low-AUC suite, the corresponding layer is not doing the work claimed.

## References

1. Ruler-SI: Noise-Calibrated Adaptive Validation for Agent Self-Improvement
2. Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations
3. GEPA: Reflective Prompt Evolution Can Outperform Reinforcement Learning
