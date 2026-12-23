# Capability-Stratified Saturation and Headroom Auditing for World-Generation Benchmarks

## Motivation

Fixed benchmark aggregates compress near the ceiling exactly where the field needs them most: WorldAtlas audits its metrics for discriminative power, robustness, redundancy, and human agreement across 44 models/variants, yet reports these properties pooled over all capability levels, so a metric can look discriminative overall while being flat among frontier models. The same structural blind spot recurs across the benchmark trees this work builds on — Goku reports a single 84.85 VBench aggregate and Video-Bench reports dimension-level MLLM scores, both without any saturation check — meaning reported gains near the top of the scale may reflect ceiling compression rather than capability, and no existing audit can distinguish the two.

## Key Insight

Because a bounded metric's remaining headroom is a property of the capability stratum rather than of the metric alone, conditioning the saturation diagnosis on an ordinal capability stratum estimated from the benchmark's own score matrix separates genuine metric ceiling from model-level saturation and yields a headroom-normalized score whose discrimination is preserved among frontier models.

## Method

**What it is.** Headroom-Aware Stratified Saturation auditing (HASS) takes a benchmark score matrix (models × items × metrics, here 44 models/variants over WorldAtlas's 5,000 core specifications, 960 memory inputs, and four metric families) and outputs, per metric and per capability stratum, a saturation profile (ceiling compression, discrimination loss, headroom remaining) plus a headroom-normalized score and a dynamic difficulty subset that keeps frontier models separated.

**Load-bearing assumption (stated explicitly).** HASS conditions every saturation diagnosis on an ordinal capability stratum, so the diagnosis is only as valid as the stratum ordering. We assume that the capability index used to define strata is a valid ordinal ordering of models *within* each stratum, and that it is not mechanically dominated by the metric k being audited. Because the index is built from the same score matrix, this assumption is not free: a mean-of-z composite lets whichever metric family has the largest variance or the most items dominate the ordering, which would make `rho[g,k]` reflect metric redundancy rather than ceiling compression. We therefore (i) compute the index leave-one-metric-out for every audited metric, (ii) calibrate the saturation gate against a within-stratum permutation null rather than a fixed constant, (iii) report stratum-assignment stability under bootstrap as a first-class output, and (iv) validate the index against held-out human judgments on a disjoint item set.

**How it works.**

```pseudocode
INPUT: S[m, i, k]  # score of model m on item i under metric k (bounded [lo_k, hi_k])
       M = 44 models/variants, K metrics, I items
       H[m, i]     # held-out human judgment (pairwise preference / rating) on a
                   # disjoint item set I_human, |I_human| = 500 items, not used in S
HYPERPARAMS: n_strata = 4, min_stratum = 5, bootstrap_B = 1000,
             headroom_floor = 0.05, subset_size_frac = 0.30, alpha = 0.5,
             perm_B = 1000, rho_gate_quantile = 0.95, stability_B = 200

PHASE 1 — Capability index (unsupervised, metric-agnostic, leave-one-metric-out)
  Z[m,k] = ( S[m, :, k] - mean_k ) / std_k          # per-metric z-score
  z[m]   = mean_k Z[m,k]                            # full capability index (one scalar per model)
  # leave-one-metric-out index: never contains the metric being audited
  for each audited metric k:
    z_minus_k[m] = mean_{k' != k} Z[m,k']
  strata      = quantile_bins(z, n_strata, min_stratum)        # ordinal strata G_1..G_4
  strata_minus_k = quantile_bins(z_minus_k, n_strata, min_stratum)  # per-metric strata
  # stratum-assignment stability: fraction of models whose stratum label is unchanged
  # across stability_B bootstrap resamples of the item set
  stab[m] = mean_{b=1..stability_B} 1[ stratum_b(m) == stratum(m) ]
  REPORT stab[m] and the per-stratum mean of stab as a first-class output
  # external validation of the index against held-out human judgments
  rho_human = spearman( {z[m]}, {mean_i H[m,i]}_{m=1..M} )
  REPORT rho_human and its bootstrap CI (B = bootstrap_B)

PHASE 2 — Stratified saturation profile (per metric k, per stratum g)
  for each (k, g):
    mu[g,k]  = mean_{m in g} mean_i S[m,i,k]
    sd[g,k]  = std_{m in g} mean_i S[m,i,k]
    head[g,k]= (hi_k - max_{m in g} mean_i S[m,i,k]) / (hi_k - lo_k)
    # ceiling compression: fraction of stratum mass within headroom_floor of hi_k
    comp[g,k]= mean_{m in g} 1[ mean_i S[m,i,k] >= hi_k - headroom_floor*(hi_k-lo_k) ]
    # discrimination loss: rank-separation lost relative to the stratum below
    sep[g,k] = sd[g,k] / (sd[g-1,k] + eps)            # <1 means compression vs lower stratum
    # within-stratum discriminative power, computed against the leave-one-metric-out
    # index so that metric k is never correlated with an index containing k
    rho[g,k]= spearman( {mean_i S[m,i,k]}_{m in g}, {z_minus_k[m]}_{m in g} )
    # permutation null for rho: shuffle model labels within stratum, perm_B times
    rho_null[g,k] = { spearman( {mean_i S[m,i,k]}_{m in g}, {z_minus_k[pi(m)]}_{m in g} )
                      for pi in perm_B within-stratum permutations }
    rho_crit[g,k] = quantile(rho_null[g,k], rho_gate_quantile)
    # bootstrap CI over B resamples of models within stratum
    CI[g,k]= percentile_bootstrap(comp, sep, rho, B=bootstrap_B)
  SATURATED[k,g] = (comp[g,k] > 0.5) AND (sep[g,k] < 1.0) AND (rho[g,k] < rho_crit[g,k])
  # note: the rho gate is now calibrated to the within-stratum small-n null
  # (top stratum has ~11 models), not to a fixed 0.3 constant

PHASE 3 — Headroom-normalized score (ceiling-compression correction)
  for each m, k:
    g = stratum(m)
    raw[m,k]   = mean_i S[m,i,k]
    norm[m,k]  = (raw[m,k] - lo_k) / max(hi_k - lo_k - (hi_k - mu[g,k]), eps)
    # blend raw and normalized by stratum headroom: frontier strata lean on norm
    w[g]       = 1 - head[g,k]                         # low headroom -> high weight on norm
    HASS[m,k]  = alpha*w[g]*norm[m,k] + (1 - alpha*w[g])*raw[m,k]

PHASE 4 — Dynamic difficulty subset (retain frontier discrimination)
  # item difficulty d[i,k] = 1 - mean_m S[m,i,k]; select items whose
  # stratum-wise score variance is highest among frontier strata
  for each frontier stratum g* (top stratum):
    var_item[i,k] = var_{m in g*} S[m,i,k]
  subset[k] = top subset_size_frac * I items by var_item[i,k], subject to
              coverage of all four metric families (stratified sampling)
  REPORT: saturation profile, HASS scores, subset[k], per-stratum
          discriminative power before/after subsetting, stab[m], rho_human,
          and the permutation-calibrated rho_crit per (k, g)
```

**Why this design.** We chose an unsupervised capability index derived from the score matrix itself over an external capability label (e.g., parameter count or training compute) because the benchmark must be auditable on models whose capability labels are unavailable or contested, accepting the cost that the index is circular with the metrics being audited and therefore must be validated against held-out human judgments. We chose quantile strata with a minimum stratum size of 5 over fixed score thresholds because fixed thresholds break when a new model family shifts the distribution, accepting the cost that strata are not comparable across benchmark versions. We chose a bootstrap-CI-gated saturation flag over a point-estimate flag because WorldAtlas's 44-model pool is small enough that a single outlier can manufacture apparent compression, accepting the cost of 1000 resamples per metric-stratum cell. We chose a blended raw/normalized score weighted by remaining headroom over pure normalization because pure normalization inflates noise when headroom approaches zero, accepting the cost that the blend reintroduces some ceiling compression at the very top. Crucially, this is not a variant of standard IRT or item-response difficulty modeling: IRT fits a latent ability and item difficulty jointly under a logistic link and outputs ability estimates, whereas HASS treats capability strata as a conditioning variable for a non-parametric saturation diagnosis and never assumes a parametric response curve — a domain expert would not describe it as IRT because the object of inference is the metric's headroom, not the model's ability.

**Why it measures what we claim.** `head[g,k]` measures remaining metric headroom for a capability stratum because the assumption that the metric's upper bound `hi_k` is a meaningful attainable ceiling holds; this assumption fails when the metric is unbounded or when `hi_k` is a nominal maximum no model can reach, in which case `head` reflects distance to an arbitrary constant rather than true headroom. `comp[g,k]` measures ceiling compression because the assumption that scores within `headroom_floor` of `hi_k` are indistinguishable under the metric's resolution holds; this assumption fails when the metric is continuous and finely resolved near the top, in which case `comp` flags high-but-still-discriminative scores as compressed. `sep[g,k]` measures discrimination loss because the assumption that a lower stratum's score spread is the reference for what discrimination should look like holds; this assumption fails when the lower stratum is itself noisy or bimodal, in which case `sep` reflects lower-stratum variance rather than upper-stratum compression. `rho[g,k]` measures within-stratum discriminative power because the assumption that the leave-one-metric-out capability index `z_minus_k` is a valid ordering of models within a stratum holds; this assumption fails when `z_minus_k` is dominated by a metric correlated with `k`, in which case `rho` reflects metric redundancy rather than discrimination — which is why the gate is calibrated against the within-stratum permutation null `rho_crit` and why `rho_human` is reported as an external check. `HASS[m,k]` measures ceiling-compression-corrected capability because the assumption that headroom-normalization is monotone in true capability holds; this assumption fails when normalization amplifies measurement noise at near-zero headroom, in which case `HASS` reflects noise rather than corrected capability.

## Contribution

(1) A capability-stratified saturation and headroom diagnostic (HASS) that conditions metric auditing on an unsupervised capability index and outputs per-stratum ceiling compression, discrimination loss, and remaining headroom with bootstrap confidence intervals. (2) A headroom-normalized score and a dynamic difficulty subset selection rule that retain discriminative power among frontier models where fixed aggregates compress. (3) A reusable audit protocol and analysis over WorldAtlas's 44 models/variants and four metric families, identifying which metrics saturate at which capability strata.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | WorldAtlas | 44 models, 5,000 specs, four metric families |
| Held-out validation signal | Human judgments on 500 disjoint items | Validates capability index against external ordering |
| Primary metric | Frontier-stratum Spearman separation | Directly measures discrimination retained among top models |
| Baseline | Raw mean score | No saturation correction, tests headroom claim |
| Baseline | Pure headroom normalization | Tests blend against noise amplification |
| Baseline | Non-stratified global audit | Tests whether strata are necessary |
| Baseline | Full-index (non-leave-one-out) z | Tests whether circularity drives the saturation flag |
| Ablation-of-ours | HASS without dynamic subset | Isolates subsetting contribution |
| Calibration | Synthetic score matrices with injected saturation | Quantifies false-positive/negative rates of SATURATED flag |

### Why this setup validates the claim

The central claim is that benchmark scores compress near metric ceilings in the frontier stratum, and that a stratified, headroom-aware audit recovers discrimination that raw scores and unstratified audits miss. WorldAtlas is the right testbed because it already spans 44 models and four metric families, so ceiling compression can be observed within a single benchmark rather than inferred across incomparable ones. Raw mean score tests the headroom sub-claim: if compression is real, raw scores should show near-zero spread among top models while lower strata spread normally. Pure headroom normalization tests the blend sub-claim: if pure normalization inflates noise at near-zero headroom, the blend should beat it specifically where headroom is smallest. The non-stratified audit tests whether conditioning on capability strata is necessary, and the no-subset ablation isolates whether the dynamic difficulty subset adds discrimination beyond the saturation profile alone. The full-index baseline tests the load-bearing assumption directly: if the leave-one-metric-out index changes which cells are flagged SATURATED, the flag was partly a function of metric redundancy in the composite rather than ceiling compression. The held-out human-judgment signal supplies an ordering that is not a mean of the audited metrics, so `rho_human` and the re-run of the primary metric against the human ordering test whether the strata are a valid capability ordering at all. The synthetic calibration fixes ground-truth saturation at controlled headroom levels, so the false-positive and false-negative rates of the SATURATED flag can be read off rather than assumed. Frontier-stratum Spearman separation is the right primary metric because it directly operationalizes "keeps frontier models separated" — the exact property saturation destroys — rather than a proxy like mean score that can rise while discrimination falls.

### Expected outcome and causal chain

**vs. Raw mean score** — On a case where several frontier models all score within a few points of the metric ceiling on spatiotemporal consistency, the raw mean score produces a near-tied frontier ranking because it treats ceiling-adjacent values as genuinely equivalent. Our method instead computes per-stratum headroom and compression, flags the cell as saturated, and re-weights toward headroom-normalized scores, so we expect a noticeable separation gain concentrated in the top stratum and near-parity in the bottom stratum, where headroom is large and raw scores already discriminate.

**vs. Pure headroom normalization** — On a case where the top stratum's remaining headroom is very small, pure normalization produces unstable, noise-dominated scores because dividing by near-zero headroom amplifies measurement jitter. Our method instead blends raw and normalized scores with a weight that shrinks as headroom shrinks, so we expect the blend to match pure normalization where headroom is moderate and to outperform it specifically in the lowest-headroom cells, showing lower rank instability rather than higher apparent spread.

**vs. Non-stratified global audit** — On a case where a metric is compressed only among frontier models but well-spread among weaker ones, a global audit produces a middling, unremarkable compression estimate because the two populations average out. Our method instead conditions on capability strata and flags saturation per stratum, so we expect the global audit to under-detect saturation in exactly the frontier cells where our stratified profile flags it, with the gap largest for metrics whose overall spread is dominated by weak models.

**vs. Full-index (non-leave-one-out) z** — On a case where one metric family has the largest variance and therefore dominates the mean-of-z composite, the full-index audit produces a high `rho` for that family and a low `rho` for the others, so the SATURATED flag tracks which metric dominates the composite rather than which metric is compressed. Our method instead computes `rho[g,k]` against `z_minus_k`, so we expect the flagged cell set to change for the dominant metric family and to stabilize for the others, with the permutation-calibrated `rho_crit` absorbing the small-n noise that a fixed 0.3 threshold would misclassify.

**vs. HASS without dynamic subset** — On a case where the full item set is saturated in the frontier stratum but a minority of hard items still separate models, the no-subset ablation produces a diluted frontier separation because easy items dominate the average. Our method instead selects items by frontier-stratum variance, so we expect the subset to show higher frontier separation than the full set while preserving coverage across all four metric families, with the gain concentrated on the hardest items.

**Calibration against synthetic ground truth** — On synthetic score matrices where ceiling compression is injected at controlled headroom levels (headroom ∈ {0.01, 0.05, 0.10, 0.20}) and known true rankings, we expect the SATURATED flag to recover the injected compression with false-positive and false-negative rates reported per headroom level, and HASS to recover the true ranking better than raw mean score specifically at the lowest headroom levels.

### What would falsify this idea

If the frontier-stratum separation gain is uniform across all strata and metric families rather than concentrated in cells our saturation profile flags as compressed, or if the blend fails to beat pure normalization specifically in the lowest-headroom cells, then the headroom-and-stratification mechanism is not what produces the effect and the central claim is wrong. Additionally, if the leave-one-metric-out index does not change the flagged cell set relative to the full index, or if `rho_human` shows the capability index is uncorrelated with held-out human judgments, then the stratum conditioning is not a valid capability ordering and the saturation diagnosis is not interpretable.

## References

1. WorldAtlas: A Unified Large-Scale Benchmark for World Generation toward World Intelligence
