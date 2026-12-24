# Closure-Certified Code Retrieval Evaluation via Corpus-Wide LLM Judging and Stratified Audit

## Motivation

Existing code retrieval benchmarks treat unjudged repository snippets as negatives, so a model can be penalized for retrieving a valid function that no annotator happened to inspect; Hidden Positives partially repairs this with an LLM-as-a-judge re-annotation, but its judged set is bounded by the top-10 candidates of the evaluated models, making the positive set structurally model-relative and leaving the corpus-wide positive mass unestimated. The same closure failure propagates to CodeSearchNet Challenge's small expert-labeled candidate pools and CoSQA's crowd-labeled query-code pairs, where valid but unjudged code is scored as irrelevant and metric differences can reflect window coverage rather than retrieval quality. The root cause is that relevance labels are defined over a finite candidate list rather than closed over the corpus, so no re-annotation procedure confined to per-model top-k windows can certify that remaining unjudged items are truly negative.

## Key Insight

A positive set is only well-defined relative to an explicit candidate universe and an audited residual mass, so expanding the judged universe to a model-diverse union and bounding the unjudged-relevant mass with a design-based stratified audit converts an open, model-relative label set into a recall-certified one whose metrics are valid lower bounds.

## Method

**What it is.** Closure-Certified Code Retrieval Evaluation (CCRE) is an evaluation protocol that takes a code corpus, a query set, and a pool of retrieval systems, and outputs per-query judged relevance labels over a wide candidate union plus recall-certified nDCG@k / precision@k with confidence intervals that account for unjudged positives outside the judged set. The certification is conditional on a measured judge error rate: the protocol states explicitly that the LLM judge J is assumed to be a consistent relevance oracle, and it verifies that assumption on a human-annotated calibration subsample before any metric is reported as a bound.

**How it works.**
```pseudocode
INPUT: corpus C, queries Q, systems S = {s_1..s_m} (dense + BM25 + AST-similarity),
       judge J (instruction-tuned LLM with fixed rubric), budget B_judge, audit strata H,
       calibration budget B_cal = 150 human-annotated items per query set

PHASE 1 — Candidate universe expansion (per query q in Q):
  U_q = union over s in S of top_K(s, q, C)        # K = 1000
      ∪ BM25_top100(q, C)
      ∪ AST_similarity_top100(q, C)                # normalized AST n-gram overlap
  dedupe(U_q); record provenance per candidate

PHASE 2 — Exhaustive judging within budget:
  order U_q by (retrieval rank, provenance diversity)  # round-robin across systems
  for candidate c in order until |judged_q| == B_judge:
      label[q,c] = J(q, c) in {relevant, not_relevant, uncertain}
  # uncertain treated as relevant for lower-bound metrics (conservative)
  # record the per-query uncertain rate u_q = |uncertain| / |judged_q|

PHASE 3 — Stratified audit of unjudged mass:
  partition U_q \ judged_q into strata by (system provenance, rank bucket,
      AST-similarity decile) -> strata h = 1..H
  sample n_h candidates per stratum (n_h proportional to stratum size, min 30)
  judge sampled candidates with same J -> observed positive rate p_h
  # p_h counts {relevant, uncertain} as positive, matching Phase 2's rule
  estimate residual positive mass  R_q = sum_h N_h * p_h
  variance V_q = sum_h N_h^2 * p_h(1-p_h)/n_h * (1 - n_h/N_h)  # finite-pop correction

PHASE 3b — Judge calibration (load-bearing assumption check):
  # Assumption stated in plain language: J is a consistent relevance oracle whose
  # per-stratum positive rates p_h are accurate enough that R_q bounds the true
  # unjudged positive contribution. This is verified, not assumed.
  draw a human-annotated calibration subsample of B_cal = 150 items per query set,
      stratified by the same strata h (n_h^cal >= 10 per stratum where N_h >= 10)
  for each stratum h estimate:
      sens_h = P(J=relevant | human=relevant)
      spec_h = P(J=not_relevant | human=not_relevant)
  bias-corrected stratum rate:
      p_h^corr = clip( (p_h - (1 - spec_h)) / max(sens_h, 0.05), 0, 1 )
  judge-uncertainty variance added to V_q:
      V_q^judge = sum_h N_h^2 * p_h^corr(1-p_h^corr)/n_h^cal * (1 - n_h^cal/N_h)
  V_q <- V_q + V_q^judge
  # report certified metrics only if min_h sens_h >= 0.80; otherwise report
  # 'bound conditional on measured judge error' and flag the failing strata

PHASE 4 — Recall-certified metrics:
  for each system s and cutoff k:
      rel_judged = {c in top_k(s,q) ∩ judged_q : label=relevant}
      rel_audit_est = expected relevant in top_k(s,q) ∩ unjudged  # from p_h^corr
      nDCG_lb(s,q,k) = nDCG computed with judged positives only
      nDCG_cert(s,q,k) = nDCG_lb - z_{0.95} * sqrt(V_q) / IDCG_k
  aggregate over Q with bootstrap CIs (1000 resamples); report both lb and cert per system

OUTPUT: per-query label table, residual-mass estimates R_q, per-stratum sens_h/spec_h,
        certified metric table, and a calibration pass/fail flag per stratum
```

**Why this design.** We chose a model-diverse union (dense systems plus BM25 plus AST-similarity seeds) over a single-system top-k window because Hidden Positives' top-10 re-annotation makes the judged set a function of the evaluated model's own ranking, so a system that retrieves a valid snippet outside every system's window is still penalized; the union trades a larger judging budget for a universe that is at least approximately model-independent. We chose exhaustive judging within a fixed budget B_judge plus a stratified audit over judging the entire union because full corpus judging is infeasible at repository scale, and the audit converts the unjudged remainder from an implicit negative assumption into an explicit, variance-bounded positive mass; the cost is that certified metrics carry wider intervals when strata are heterogeneous. We chose a finite-population stratified estimator over a uniform random sample of the unjudged remainder because unjudged candidates are concentrated in low-rank, low-AST-similarity strata where positive rates differ sharply, and stratification reduces variance at the price of requiring provenance and similarity features for every candidate. We chose to treat judge 'uncertain' labels as relevant in the lower bound because the certification claim is a lower bound on true recall, and this conservative choice accepts slightly inflated judged-positive counts in exchange for not understating residual positives. We added the Phase 3b calibration subsample because the whole certification chain is computed from the same LLM judge, and a lower bound is only valid if the judge's false-negative rate on the audited sample is bounded; the calibration set of 150 human-annotated items per query set measures per-stratum sensitivity and specificity so that p_h is bias-corrected and V_q includes judge-uncertainty variance. This is not a variant of Hidden Positives' top-10 LLM re-annotation: that method re-labels a fixed small window and reports point metrics, whereas CCRE defines a candidate universe, estimates the unjudged positive mass, and reports recall-certified intervals, which is a different evaluation object rather than a larger annotation pass.

**Why it measures what we claim.** The judged-positive count within top-k measures observed relevant retrieval because the judge rubric is assumed to be a consistent relevance oracle on the judged candidates; this assumption fails when the judge systematically mislabels domain-specific code (e.g., obfuscated or generated code), in which case the metric reflects judge bias rather than retrieval quality. The stratified residual estimate R_q measures the unjudged positive mass because stratification by provenance and AST-similarity is assumed to capture the main axes along which positive rate varies; this assumption fails when an unmodeled feature (e.g., repository-specific naming conventions) drives relevance, in which case R_q reflects stratum-average rates rather than the true residual. The certified nDCG@k lower bound measures worst-case retrieval quality under unjudged positives because the audit variance, the calibration-derived judge-uncertainty variance, and the conservative uncertain-as-relevant rule are assumed to bound the true unjudged contribution; this assumption fails when the audit sample is too small in a high-variance stratum or when a stratum's measured sensitivity falls below 0.80, in which case the interval reflects sampling noise or judge bias rather than a valid bound. The union coverage of U_q measures corpus-wide positive-set closure because the union of diverse retrievers plus lexical and AST seeds is assumed to cover the reachable relevant set; this assumption fails when relevant snippets are unreachable by all seeders, in which case the certified metric reflects closure over the reachable universe rather than the full corpus.

## Contribution

(1) A closure-certified evaluation protocol (CCRE) that defines a model-diverse candidate universe per query, performs budgeted exhaustive LLM judging, and estimates residual unjudged-positive mass via a finite-population stratified audit to produce recall-certified nDCG@k and precision@k with confidence intervals. (2) A design principle for code retrieval evaluation: metrics computed over a judged subset are only interpretable when paired with an explicit residual-mass estimate and a conservative lower-bound rule, which makes cross-system comparisons invariant to which system's window defined the judged set. (3) A reusable audit-estimator specification (strata definition, sample allocation, variance formula) and a provenance schema for candidate unions that can be applied to existing benchmarks such as CodeSearchNet Challenge and CoSQA without re-collecting queries.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | CoSQA plus CodeSearchNet Challenge queries | Human-labeled code search; realistic semantic gap |
| Primary metric | Certified nDCG@10 with audit interval | Detects unjudged-positive bias at retrieval cutoff |
| Baseline | Top-10 LLM re-annotation | Isolates effect of fixed judging window |
| Baseline | Single-system top-K union | Isolates effect of model-diverse candidate universe |
| Baseline | Uniform random unjudged audit | Isolates effect of stratified residual estimation |
| Ablation-of-ours | CCRE without AST-similarity strata | Tests whether AST strata reduce residual variance |
| Calibration check | 150 human-annotated items per query set, stratified by the same strata; report per-stratum Cohen's kappa, sensitivity, specificity | Validates the load-bearing judge-oracle assumption before any metric is called a bound |
| Coverage check | Inject known positives into unjudged strata at controlled rates and measure empirical coverage of the certified intervals | Grounds the stratification and interval assumptions in data |
| Budget sweep | K in {100, 300, 1000}; report total judge calls as a function of |Q|, K, H | Shows the certified bound stabilizes at a tractable budget |

### Why this setup validates the claim

The central claim is that code retrieval metrics are biased when the judged set is a small, model-dependent window and when unjudged candidates are implicitly treated as negatives. CoSQA and CodeSearchNet Challenge provide human-annotated query-code pairs with realistic vocabulary mismatch, so the protocol can be tested where semantic code search is known to be hard. The top-10 LLM re-annotation baseline tests whether a fixed small window already captures the relevant set; the single-system union baseline tests whether model diversity in the candidate universe matters; and the uniform-audit baseline tests whether stratification actually reduces residual-mass variance. The ablation removes AST-similarity strata, so any gain concentrated in heterogeneous strata is attributable to the stratification mechanism rather than to extra judging budget. Certified nDCG@10 is the right primary metric because it directly exposes the gap between observed positives and unjudged positive mass at the cutoff where systems are compared, rather than hiding that gap in an aggregate point estimate. The calibration check is load-bearing: because the entire certification chain is computed from the same LLM judge, per-stratum sensitivity and specificity against human labels are measured on 150 stratified items per query set, and the certified metric is reported as a bound only if minimum per-stratum sensitivity is at least 0.80; otherwise it is reported as a bound conditional on the measured judge error rate. The coverage check injects known positives into unjudged strata and measures whether the certified intervals actually cover the true value, so the interval claim is tested rather than asserted.

### Expected outcome and causal chain

**vs. Top-10 LLM re-annotation** — On a query where a correct snippet ranks 15th for one system but is absent from every system's top-10 window, the baseline produces a point nDCG that treats that snippet as a negative because its judged set is defined by the evaluated model's own top-10. Our method instead builds a model-diverse union from dense, BM25, and AST seeds, so the snippet enters the judged universe and its relevance is recorded. We expect the baseline to show a systematic downward bias on queries whose relevant code is lexically distant, while CCRE's lower-bound and certified metrics reveal a positive residual mass concentrated outside rank 10. We also expect at least one pair of systems whose ranking flips between point nDCG@10 and certified nDCG@10, and we will report how many CoSQA and CodeSearchNet leaderboard comparisons are affected.

**vs. Single-system top-K union** — On a query where the evaluated dense retriever misses a relevant function but BM25 or AST similarity surfaces it at rank 40, the baseline produces a candidate universe that never contains the positive, so its certified metric cannot detect the miss. Our method instead unions multiple retrievers and lexical/AST seeds before judging, so the same function is judged and counted in the residual estimate. We expect a noticeable certified-metric gap on queries with strong lexical or structural cues but weak embedding similarity, with near-parity on queries where the dense system already ranks the positive highly.

**vs. Uniform random unjudged audit** — On a query where unjudged positives cluster in low-rank, low-AST-similarity strata, the baseline produces a residual estimate with high variance because its uniform sample rarely lands in the sparse high-positive strata. Our method instead partitions the unjudged mass by provenance, rank bucket, and AST-similarity decile, so sampling is allocated to the strata where positive rates differ. We expect the uniform audit to yield wider certified intervals and unstable residual estimates on heterogeneous queries, while CCRE's stratified audit yields tighter intervals without changing the point estimate of judged positives. We will report total judge calls for both audits at K in {100, 300, 1000} to show the interval tightening is not bought with an unbounded budget.

### What would falsify this idea

If CCRE's certified nDCG@10 shows no systematic gap from the top-10 re-annotation baseline on queries where relevant snippets fall outside the top-10 window, or if the stratified audit produces wider intervals than uniform sampling on the strata it was designed for, then the central claim that unjudged positive mass biases code retrieval evaluation would not be supported. A gain that is uniform across easy and hard queries, rather than concentrated where the predicted failure mode occurs, would also indicate the mechanism is not doing the claimed work. If the calibration subsample shows per-stratum sensitivity below 0.80 in the low-rank, low-AST-similarity strata, or if empirical coverage of the certified intervals on injected positives falls below the nominal 95%, then the bound is a judge-bias artifact rather than a valid lower bound.

## References

1. Hidden Positives: Why Code Retrieval Benchmarks Underestimate Model Quality
2. Codesearchnet challenge: Evaluating the state of semantic code search
