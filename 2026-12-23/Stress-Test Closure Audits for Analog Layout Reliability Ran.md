# Stress-Test Closure Audits for Analog Layout Reliability Rankings

## Motivation

Analog layout benchmarks such as BeyondDRC reduce reliability to a fixed set of five first-order stress proxies (via redundancy, electromigration, resistive substrate coupling, process gradient, and well proximity effect) and report Stress-Win% as if that ordering were final. This is structurally fragile because layout-dependent effects are coupled through shared geometry, shared current paths, and shared process gradients, so a layout can win every first-order test while failing an unmodeled interaction; the benchmark's own held-out stress evaluation already shows 94.5% of verified agent layouts fall behind human experts on at least one test, indicating the ordering is sensitive to which stresses are included. The missing property is closure: no existing work quantifies whether the stress set is complete enough that adding coupled or second-order tests preserves the human-versus-agent ranking.

## Key Insight

Because a coupled stress test is a deterministic function of the same extracted layout geometry and netlist that the first-order tests use, the ranking of layouts under an expanded coupled suite is reproducible without new silicon, so the stability of the human-versus-agent ordering across nested stress suites is an auditable, falsifiable property of the benchmark rather than an assumption.

## Method

**What it is.** Stress-Test Closure Audit (STCA) takes a set of verified layouts (human-expert references plus agent layouts) on SkyWater SKY130A circuits and outputs (i) a coupled hierarchical stress suite, (ii) a per-layout Stress-Win% under each suite level, and (iii) a closure verdict with a ranking-instability certificate identifying which layouts' apparent advantages are not robust. Inputs are the BeyondDRC circuits, the human reference layouts, and the agent layouts; outputs are suite-level scores, a closure metric, and per-layout fragility flags.

**Load-bearing assumption (stated explicitly).** STCA assumes that each coupled score s2_ij, computed deterministically from the same extracted geometry and netlist G(l) that the first-order tests use, is a faithful surrogate of the true coupled layout-dependent physics, so that any flip in the human-versus-agent Stress-Win% ordering between S0 and S1 is attributable to genuine unmodeled coupling rather than to the arbitrary construction of the proxies. This assumption is made explicit because it is the single point on which the closure verdict rests; the calibration and null-control steps in PHASE 2 and PHASE 4 are the concrete checks on it.

**How it works.**

```pseudocode
INPUT: circuits C (30 SKY130A), human refs H, agent layouts A,
       extracted geometry+netlist G(l) for every layout l
HYPERPARAMS: kappa = 0.5 (order-2 coupling weight),
             delta = 0.05 (rank-stability tolerance),
             B = 200 (bootstrap resamples),
             N_perm = 200 (null-control permutations),
             R_cal = 5 (calibration circuits for proxy validation)

PHASE 1 - Base suite reproduction
  For each layout l, compute the five first-order stress scores
  s1(l) = {via_redundancy, electromigration, resistive_substrate_coupling,
           process_gradient, well_proximity} from G(l).
  Verify reproduction of published Stress-Win% within tolerance
  (reproduce on a 5-circuit subset first; expand to all 30 only after
  the subset matches within delta = 0.05).

PHASE 2 - Coupled stress construction (calibration-anchored)
  For each unordered pair (i,j) of the five effects, define a coupled
  stress score s2_ij(l) as a deterministic function of G(l) derived from
  an independently checkable physical model, not an ad hoc heuristic:
    - EM + substrate coupling: solve the extracted-resistance network
      for current-density-weighted substrate potential at shared taps
      (units: mV; dynamic range reported per circuit).
    - process gradient + well proximity: well-edge gradient integral
      over the extracted well geometry (units: mV/um; dynamic range
      reported).
    - via redundancy + EM: series via-chain current capacity under the
      extracted current path (units: mA; dynamic range reported).
    - substrate coupling + well proximity: well-tap distance to
      substrate-coupled nodes (units: um; dynamic range reported).
    - process gradient + substrate coupling: gradient-direction
      alignment with substrate-coupled current paths (dimensionless
      cosine; dynamic range reported).
  Each s2_ij is reported in its physical units and dynamic range; it is
  normalized to [0,1] on the same scale as s1 using a fixed reference
  set of layouts (the human references H plus a fixed 10-layout
  calibration set), NOT min-max normalized per circuit, so added
  dimensions cannot mechanically shift win rates.
  Proxy validation: on R_cal = 5 SKY130A circuits, compare each s2_ij
  against a full TCAD or reliability simulation (or a published
  analytical model) and report the correlation between the geometric
  proxy and the simulated degradation; report the correlation and its
  confidence interval alongside the proxy.

PHASE 3 - Hierarchical suite scoring
  Suite S0 = first-order five tests.
  Suite S1 = S0 plus all ten pairwise coupled tests.
  For each layout l and suite S in {S0, S1}:
    StressWin_S(l) = strict Pareto win rate of l against H over S.
  Also report per-test Pareto dominance (which individual tests l wins
  or loses) so that added dimensions cannot mechanically shift win
  rates without attribution.

PHASE 4 - Closure audit
  For each circuit c and suite S:
    rank_S = ordering of agent layouts by StressWin_S.
  Ranking instability:
    I(c) = fraction of bootstrap resamples (B=200, resampling
           circuits) in which the human-vs-agent ordering flips
           between S0 and S1.
  Null control:
    Run the identical pipeline with kappa=0.5 applied to randomly
    permuted/decoupled geometric features (N_perm=200 permutations),
    producing I_null(c).
  Closure verdict:
    CLOSED(c) iff I(c) <= delta AND I(c) exceeds I_null(c) AND no
    agent layout gains a StressWin advantage under S1 that it lacked
    under S0.
  Fragility certificate:
    For each layout l with StressWin_S0(l) > StressWin_S1(l),
    report the coupled test(s) s2_ij responsible and the geometric
    quantity driving the drop.

OUTPUT: StressWin_S0, StressWin_S1, I(c), I_null(c), CLOSED(c),
        fragility certificates, proxy-validation correlations.
```

**Why this design.** We chose to reuse the exact extracted geometry and netlist already used by BeyondDRC's first-order tests rather than introduce new physical simulation, because coupled effects must be comparable on the same scale and provenance as the base suite; the cost is that second-order physics is approximated by deterministic geometric functions rather than full TCAD or reliability simulation, which is why PHASE 2 validates each proxy against simulation on a 5-circuit calibration set and reports its units and dynamic range. We chose a hierarchical nested suite (S0 ⊂ S1) over a single expanded suite because nesting lets the closure metric isolate the marginal effect of coupling rather than confounding it with a changed baseline; the cost is that we cannot audit higher-order (triple) couplings in this version. We chose bootstrap ranking-instability over a single rank-correlation statistic because the audit must flag which individual layouts are fragile, not just whether the aggregate ordering moved; the cost is additional variance in I(c) at small circuit counts, mitigated by resampling circuits rather than layouts. We chose to weight all ten pairwise couplings equally at kappa = 0.5 rather than learn weights, because learned weights would require reliability labels the benchmark does not provide and would make the audit circular; the cost is that some physically weak couplings may be over-weighted, which is why the null control (kappa=0.5 on permuted features) is required before declaring CLOSED(c). A domain expert would not describe STCA as a variant of BeyondDRC's Stress-Win% because BeyondDRC fixes the stress set and reports a score, whereas STCA treats the stress set itself as the object under audit and produces a falsifiable closure verdict and fragility certificates.

**Why it measures what we claim.** Ranking instability I(c) measures stress-set closure because the assumption is that if the first-order suite were a sufficient statistic for the human-versus-agent reliability ordering, then adding deterministic coupled tests computed from the same layout geometry would not flip that ordering; this assumption fails when a coupled effect depends on a geometric interaction not represented in any first-order test, in which case I(c) reflects genuine unmodeled coupling rather than noise. The coupled stress score s2_ij measures second-order layout-dependent degradation because the assumption is that the deterministic geometric function captures the dominant interaction between effects i and j on the same extracted layout; this assumption fails when the true interaction requires physics beyond the geometric proxy (e.g., transient thermal coupling or frequency-dependent substrate effects not representable by static geometry), in which case s2_ij reflects a first-order surrogate of the coupling rather than the coupling itself. The fragility certificate measures non-robust Stress-Win% advantage because the assumption is that a layout whose advantage disappears under S1 is relying on an incomplete stress set; this assumption fails when the drop is caused by a normalization artifact in s2_ij, in which case the certificate flags a measurement artifact rather than a real reliability fragility. CLOSED(c) measures completeness of the stress set because the assumption is that ranking stability under the expanded suite is evidence of closure; this assumption fails when a higher-order coupling outside S1 would still flip the ordering, in which case CLOSED(c) reflects closure with respect to pairwise couplings only. The null control I_null(c) measures whether observed instability exceeds what the proxy construction alone would produce because the assumption is that permuted features carry no real coupling; this assumption fails when the permutation preserves some geometric correlation, in which case I_null(c) is an upper bound on construction-induced instability rather than a clean null.

## Contribution

(1) A coupled hierarchical stress suite and Stress-Test Closure Audit (STCA) that extends BeyondDRC's five first-order tests with ten deterministic pairwise coupled layout-dependent stress tests and outputs a closure verdict with per-layout fragility certificates. (2) A ranking-instability metric and bootstrap procedure that quantifies whether the human-versus-agent reliability ordering is preserved when the stress set is expanded, together with a design principle that stress benchmarks should report closure status rather than a single fixed-suite score. (3) An open audit protocol and fragility-certificate format applicable to any verified analog layout set with extracted geometry and netlist.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | BeyondDRC SKY130A set (30 circuits; 5-circuit reproduction subset first) | Same circuits, human refs, agent layouts as anchor |
| Primary metric | Bootstrap ranking instability I(c) | Directly tests whether coupling flips ordering |
| Baseline | Fixed Stress-Win% (BeyondDRC S0) | Tests whether first-order suite is sufficient |
| Baseline | Rank correlation (Spearman) | Tests whether aggregate movement hides per-layout fragility |
| Baseline | Uniform-weight S1 without certificates | Tests whether fragility attribution adds signal |
| Baseline | Null-control S1 (kappa=0.5 on permuted features) | Tests whether instability exceeds proxy-construction noise |
| Baseline | Per-test Pareto dominance | Tests whether added dimensions mechanically shift win rates |
| Ablation-of-ours | S1 with kappa=0 (no coupled tests) | Isolates marginal effect of pairwise coupling |
| Ablation-of-ours | S1 with per-circuit min-max normalization | Tests whether normalization choice drives instability |

### Why this setup validates the claim

The design forms a falsifiable test because the central claim is not "our score is higher" but "the first-order stress set is not closed under coupling." The fixed Stress-Win% baseline operationalizes the null hypothesis: if S0 were a sufficient statistic for the human-versus-agent reliability ordering, adding deterministic coupled tests computed from the same extracted geometry should leave that ordering unchanged. The rank-correlation baseline tests a weaker sub-claim—that aggregate ordering movement captures the phenomenon—and the uniform-weight S1 baseline tests whether fragility attribution is doing real work beyond a raw expanded score. The null-control baseline is the load-bearing check on the proxy-construction assumption: it runs the identical pipeline with kappa=0.5 applied to randomly permuted/decoupled geometric features, so CLOSED(c) is declared only if observed instability exceeds this null, separating genuine coupling from the mechanical effect of adding ten dimensions. The per-test Pareto dominance baseline reports which individual tests each layout wins or loses, so a win-rate shift can be attributed to specific tests rather than to dimension count. The ablation with kappa=0 removes the coupling term while keeping the pipeline identical, so any difference between it and full STCA is attributable to coupling rather than to normalization or resampling; the per-circuit min-max ablation tests whether the normalization choice itself drives instability. Bootstrap ranking instability I(c) is the right primary metric because it is defined on the ordering that the closure claim is about, it is computed per circuit rather than pooled, and it detects the predicted effect (order flips concentrated on layouts with strong geometric interactions) rather than a generic score shift. Together these choices make the prediction specific: coupling should flip orderings on a subset of circuits where first-order tests are blind, and that instability should exceed the permuted-feature null, not appear uniformly everywhere.

### Expected outcome and causal chain

**vs. Fixed Stress-Win% (BeyondDRC S0)** — On a circuit where an agent layout achieves high via redundancy but places via chains near a current-carrying substrate tap, the baseline produces a favorable Stress-Win% because each first-order test passes in isolation. Our method instead evaluates the via-redundancy-plus-EM and EM-plus-substrate coupled tests on the same extracted geometry, exposing the series via-chain capacity and tap-potential interaction, so we expect I(c) to be elevated on circuits with dense current paths and near-zero on circuits whose geometry decouples the effects.

**vs. Rank correlation (Spearman)** — On a circuit where one fragile agent layout drops under S1 while the rest of the ordering is stable, the baseline produces a near-unity rank correlation and therefore reports no problem, because a single-layout move barely perturbs an aggregate statistic. Our method instead computes per-layout fragility certificates and flags that specific layout's advantage as non-robust, so we expect the correlation baseline to miss exactly the circuits where STCA's fragility flags fire, with the gap concentrated on circuits containing one or two outlier layouts.

**vs. Uniform-weight S1 without certificates** — On a circuit where a coupled test drops a layout because of a normalization artifact rather than a real interaction, the baseline produces a lower Stress-Win% with no attribution, leaving the drop indistinguishable from genuine fragility. Our method instead reports which coupled test and which geometric quantity drove the drop, so we expect the certificate-bearing version to separate artifact-driven drops from interaction-driven drops, showing agreement with the baseline on aggregate scores but divergence on which layouts are flagged fragile.

**vs. Null-control S1 (kappa=0.5 on permuted features)** — On a circuit where the ten coupled tests are added, the null-control baseline produces I_null(c) from permuted features, capturing the instability that dimension count and normalization alone would generate. Our method declares CLOSED(c) only when I(c) exceeds I_null(c) and no agent layout gains an advantage under S1 that it lacked under S0, so we expect I(c) > I_null(c) on circuits with the predicted geometric interactions and I(c) ≈ I_null(c) on circuits where the first-order suite is already closed.

**vs. Per-test Pareto dominance** — On a circuit where an agent layout wins the aggregate Stress-Win% but loses a specific coupled test, the baseline reports only the aggregate win rate and cannot attribute the shift. Our method reports per-test dominance alongside the certificates, so we expect the aggregate win-rate change to be traceable to named coupled tests rather than to the number of added dimensions.

### What would falsify this idea

If I(c) is uniformly low across all 30 circuits—or if the fragility flags fire equally on circuits with and without the predicted geometric interactions—then the coupled suite is not detecting unmodeled coupling and the closure claim fails. Likewise, if the kappa=0 ablation produces the same instability pattern as full STCA, or if I(c) does not exceed the permuted-feature null I_null(c), the marginal effect attributed to coupling is an artifact of the pipeline or proxy construction rather than the physics.

## References

1. BeyondDRC: Stress-Testing LLM Agents Against Human Experts in Analog IC Layout
