# Graded Multiplicity–Calibrated Evaluation for Code Retrieval

## Motivation

Existing code-retrieval evaluations treat relevance as a binary, query-local property of a single (query, code) pair: CoSQA provides crowd-sourced binary labels for 20,604 pairs (E10), and the unified LLM-judge protocol of Hidden Positives re-annotates benchmarks only to recover additional unlabeled positives (E7). This structural flattening forces graded matches (exact vs. partial implementations) into one score and scores valid alternative implementations outside the top-10 window as false negatives, so reported model quality conflates ranking ability with annotation completeness and cannot distinguish a judge's calibration from its coverage.

## Key Insight

A per-query graded relevance distribution and positive-multiplicity profile estimated by an LLM judge is evaluable only when the judge's agreement with human calibration labels is measured per relevance level and per multiplicity stratum, because multiplicity-aware metrics are otherwise dominated by the judge's own positive-enumeration behavior rather than by retriever quality.

## Method

**What it is.** GMCE (Graded Multiplicity–Calibrated Evaluation) takes a code-retrieval benchmark (queries, candidate code pool, existing binary labels) and a retriever's ranked list, and outputs (i) a per-query graded relevance vector over a candidate pool, (ii) a per-query positive-multiplicity estimate, (iii) judge–human and judge–judge agreement statistics stratified by grade and multiplicity, and (iv) multiplicity-aware metrics (graded nDCG, positive-set recall, multiplicity-normalized MRR).

**Load-bearing assumption (stated explicitly).** GMCE assumes that a judge-to-human grade confusion matrix estimated on the ~300-query human calibration set H transfers to the benchmark pool, i.e. that the grade prior over the benchmark's 100-item BM25+dense pool matches the grade prior over H. This assumption is expected to fail under grade-prior shift (benchmark queries harder or more repository-specific than calibration queries; pool composition differing from H's candidate composition), in which case calibrated gains reflect the calibration set's grade distribution rather than the benchmark's. GMCE therefore does not silently absorb this failure: Phase 3 fits the confusion matrix conditionally on multiplicity stratum and query-type cluster, and reports every calibrated metric alongside a prior-shift diagnostic computed under both the source (H) and target (benchmark) grade priors.

**How it works.**
```pseudocode
INPUT: Q (queries), C_q (candidate code pool per query, |C_q| up to 100),
       H (human calibration set: 300 queries x 30 candidates, 3 annotators,
          graded 0/1/2, majority grade = mode of 3),
       J1, J2 (two instruction-tuned LLM judges, temperature=0)

PHASE 1 — Graded judging rubric (fixed, not learned)
  rubric(q, c): 2 = exact functional match (implements the queried behavior)
                1 = partial match (correct sub-behavior, or correct behavior
                    with different interface/edge-case coverage)
                0 = non-relevant
  For each (q, c) in H and in the benchmark pool:
     y1 = J1.judge(q, c, rubric, temperature=0)   # returns grade + 1-sentence rationale
     y2 = J2.judge(q, c, rubric, temperature=0)
  grade(q, c) = round(mean(y1, y2))                # ties resolved to lower grade

PHASE 2 — Positive enumeration with bounded pool
  For each q: expand C_q with top-50 BM25 + top-50 dense candidates from a
  fixed retriever (frozen, judge-independent) to form C_q^+ (<=100 items).
  Enumerate all c in C_q^+ with grade(q,c) >= 1 as P_q (multiplicity m_q = |P_q|).
  IMPORTANT: enumeration is restricted to C_q^+; positives outside the pool
  are explicitly marked out-of-scope and excluded from recall denominators.

PHASE 3 — Judge calibration (the load-bearing step)
  On H, compute per-grade Cohen's kappa (J1 vs human majority, J2 vs human
  majority, J1 vs J2), plus grade-conditional precision/recall of the
  'positive' decision (grade>=1) and of the 'exact' decision (grade==2).
  Fit a 3x3 confusion matrix M_judge->human on H.
  Stratum-conditional calibration: fit M separately per multiplicity stratum
  (m_q in {1, 2-3, 4-7, >=8}) and per query-type cluster (clusters defined by
  k-means, k=4, over query length + identifier-token ratio + presence of
  repository-specific identifiers); fall back to the global M when a stratum
  has <30 labeled pairs. For the grade-1 vs grade-2 boundary, additionally fit
  a 1-D logistic (Platt) calibration on the judge's grade-2-vs-grade-1 decision
  margin (mean of y1,y2 minus 1.5) on H, and apply it to the boundary decision.
  Report multiplicity calibration: for each m_q stratum (1, 2-3, 4-7, >=8),
  report |m_q^judge - m_q^human| / m_q^human and Spearman rho across queries.
  Apply M (stratum-conditional where available) to judge grades to produce
  calibrated grades y_hat for benchmark use; metrics are reported BOTH
  uncalibrated and M-calibrated.
  Prior-shift diagnostic: estimate the benchmark grade prior p_bench(g) from
  the judge grades over C_q^+ and the calibration prior p_H(g) from H; report
  (a) total-variation distance TV(p_bench, p_H), (b) calibrated metrics under
  the source prior (M fitted on H as-is) and under a target-prior reweighting
  of H (importance weights w(g) = p_bench(g)/p_H(g), clipped to [0.1, 10]),
  and (c) the rank correlation (Spearman) between the two calibrated metric
  vectors. A large TV or low rank correlation flags transfer failure.

PHASE 4 — Multiplicity-aware metrics
  For retriever ranking r_1..r_k over C_q^+:
    graded nDCG@k = DCG(gains = 2^{y_hat}-1) / IDCG(sorted y_hat desc)
    positive-set recall@k = |{r_1..r_k} intersect P_q| / m_q
    multiplicity-normalized MRR = (1/m_q) * sum_{c in P_q} 1/rank(c)
  Aggregate: macro-average over queries, with bootstrap 95% CIs over queries
  (1,000 resamples).

OUTPUT: per-query graded vectors, m_q, agreement table, stratum-conditional
        calibration matrices, prior-shift diagnostic, calibrated metrics.
```

**Why this design.** We chose a fixed three-level rubric over a learned grader because the evaluation target is the benchmark's relevance semantics, not a new classifier, accepting the cost that the rubric cannot adapt to domain-specific notions of partiality. We chose two judges with a tie-to-lower-grade rule over a single judge because inter-judge agreement is itself a reported quantity and a single judge cannot expose its own variance, accepting roughly double the judging cost. We chose to bound the candidate pool C_q^+ at 100 items rather than enumerate positives over the whole corpus because unrestricted enumeration makes m_q unbounded and recall denominators incomparable across queries, accepting that positives outside the pool are unmeasured and must be declared out of scope. We chose to apply the human-fitted confusion matrix M to judge grades rather than report raw judge grades because raw grades confound judge bias with retriever quality, accepting the cost that M is only as good as the ~300-query calibration set; to reduce the cost of that assumption we fit M per multiplicity stratum and query-type cluster and report a prior-shift diagnostic rather than a single global matrix. This is not a variant of the Hidden Positives unified LLM-judge protocol (E7), which re-annotates benchmarks to recover unlabeled positives under a binary relevance decision; GMCE's contribution is the graded level set plus the per-multiplicity-stratum calibration of the judge against human labels, which the binary protocol neither defines nor measures.

**Why it measures what we claim.** Per-grade Cohen's kappa between judge and human majority measures the judge's relevance-level fidelity because the assumption is that the human calibration set is drawn from the same query distribution and rubric interpretation as the benchmark; this assumption fails when benchmark queries are systematically harder or more repository-specific than calibration queries, in which case kappa reflects distribution shift rather than judge quality. The multiplicity discrepancy |m_q^judge - m_q^human|/m_q^human measures positive-enumeration calibration because the assumption is that the bounded pool C_q^+ contains the same fraction of true positives for judge and human; this assumption fails when the judge's candidate expansion is biased toward code it can parse, in which case the discrepancy reflects pool construction rather than enumeration accuracy. Graded nDCG with M-calibrated gains measures retrieval quality under graded relevance because the assumption is that the 3x3 confusion matrix M estimated on H transfers to the benchmark pool; this assumption fails under grade-prior shift, in which case calibrated nDCG reflects the calibration set's grade distribution rather than the benchmark's — which is why the prior-shift diagnostic (TV distance between p_bench and p_H, and rank correlation between source-prior and target-prior calibrated metrics) is reported alongside every calibrated number. Positive-set recall@k measures coverage of the valid alternative implementations because the assumption is that P_q is complete within C_q^+; this assumption fails when valid implementations exist outside the 100-item pool, in which case recall reflects pool recall rather than retriever recall.

## Contribution

(1) GMCE, a graded relevance and per-query positive-multiplicity evaluation protocol for code retrieval that pairs a fixed three-level judging rubric with per-grade and per-multiplicity-stratum judge–human calibration. (2) A design principle: multiplicity-aware retrieval metrics are only interpretable when reported jointly with judge–human agreement stratified by multiplicity stratum, because otherwise metric differences are confounded with the judge's positive-enumeration behavior. (3) A calibration artifact: a human-annotated graded calibration set (~300 queries, 3 annotators) and a reusable judge confusion-matrix transfer procedure for code-retrieval benchmarks.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | CoSQA + CodeSearchNet | Human-labeled query–code pairs, multiple valid answers |
| Primary metric | Multiplicity-normalized MRR | Detects gains from recovering alternative valid implementations |
| Baseline 1 | Binary LLM-judge protocol | Tests whether grading and calibration add value |
| Baseline 2 | Raw LLM-judge grades | Tests whether human-fitted calibration corrects judge bias |
| Baseline 3 | Original benchmark labels | Tests whether hidden positives distort evaluation |
| Ablation-of-ours | Uncalibrated GMCE | Isolates contribution of confusion-matrix calibration |
| Ablation-of-ours | Global-M GMCE (no stratum conditioning) | Isolates contribution of per-stratum calibration |
| Diagnostic | Prior-shift diagnostic (TV distance, source vs target prior) | Makes transfer failure visible rather than absorbed |

### Why this setup validates the claim

The central claim is that code-retrieval evaluation is distorted by unlabeled valid alternatives and by judge bias, and that graded, multiplicity-calibrated judging recovers a more faithful ranking signal. CoSQA and CodeSearchNet are the right testbeds because they contain human relevance labels and many queries have several functionally valid code candidates, so multiplicity is real rather than simulated. The binary LLM-judge baseline tests the sub-claim that graded relevance plus multiplicity calibration adds information beyond a unified binary re-annotation protocol: if GMCE only matches it, the graded level set is decorative. The raw-judge baseline tests the calibration sub-claim: if applying the human-fitted confusion matrix does not change rankings or agreement, calibration is unnecessary. The original-label baseline tests the hidden-positive sub-claim directly, since it is exactly the evaluation that undercounts valid alternatives. The uncalibrated GMCE ablation separates the graded-rubric effect from the calibration effect, and the global-M ablation separates the stratum-conditioning effect from the calibration effect, so a gain cannot be attributed to the wrong mechanism. The prior-shift diagnostic is reported for every calibrated metric so that a failure of the load-bearing transfer assumption (M estimated on H transfers to the benchmark pool) is visible in the results table rather than silently absorbed into nDCG. Multiplicity-normalized MRR is the right primary metric because it rewards retrieving any valid implementation in proportion to how many exist, which is precisely where binary-label evaluation and single-positive MRR are blind; graded nDCG and positive-set recall are supporting diagnostics, not the primary signal.

### Expected outcome and causal chain

**vs. Binary LLM-judge protocol** — On a query with several functionally equivalent implementations, the binary protocol collapses all valid code into one positive decision and cannot distinguish an exact match from a partial one, so its re-annotation recovers positives but leaves multiplicity and grade structure unmeasured. Our method instead assigns a three-level grade per candidate and estimates m_q over the bounded pool, then normalizes MRR by that multiplicity. We expect a noticeable gap on high-multiplicity queries (m_q ≥ 4) and near-parity on single-positive queries, with the gap concentrated exactly where the binary protocol discards information.

**vs. Raw LLM-judge grades** — On a case where the judge systematically over-grades partial matches (the grade-1/grade-2 boundary), raw grades inflate the gain of 2^{y}-1 and reward retrievers that return loosely related code, because judge bias is confounded with retriever quality. Our method instead fits a 3×3 judge-to-human confusion matrix on the calibration set (conditionally per multiplicity stratum and query-type cluster, with a Platt-calibrated grade-1/grade-2 boundary) and applies it before computing gains, so grade-boundary bias is corrected rather than propagated. We expect calibrated and uncalibrated metrics to diverge most on queries whose retrieved candidates sit at the grade-1/grade-2 boundary, and the calibrated ranking to align better with human-majority ordering there.

**vs. Original benchmark labels** — On a query whose labeled positive is one implementation but whose pool contains several unlabeled valid alternatives, the original labels treat the other valid implementations as negatives, so a retriever that returns a correct but unlabeled implementation is penalized despite being right. Our method instead enumerates positives within the bounded pool and computes recall and multiplicity-normalized MRR over the full positive set. We expect the largest gains on queries with high judge–human multiplicity agreement and near-zero gains where the original labels are already complete, which is the predicted hidden-positive signature.

**vs. Global-M GMCE (ablation)** — If the grade-1/grade-2 boundary error rate varies by multiplicity stratum or query type, a single global 3×3 matrix will over-correct low-multiplicity queries and under-correct high-multiplicity ones. We expect stratum-conditional calibration to change rankings most on the m_q ≥ 4 stratum and on repository-specific query clusters, and the prior-shift diagnostic to show TV(p_bench, p_H) > 0.1 on those strata; if TV is small and the two calibrated metric vectors have Spearman rho > 0.95, the global matrix is sufficient and the stratum conditioning is unnecessary.

### What would falsify this idea

If GMCE's advantage over the binary LLM-judge protocol and original labels is uniform across multiplicity strata rather than concentrated on high-multiplicity queries, or if applying the human-fitted confusion matrix leaves rankings and agreement statistics essentially unchanged, then the graded level set and multiplicity calibration are not doing the work claimed and the central claim is wrong. Additionally, if the prior-shift diagnostic shows TV(p_bench, p_H) > 0.1 and source-prior vs target-prior calibrated metrics have Spearman rho < 0.8, the load-bearing transfer assumption fails and the calibrated metrics cannot be interpreted as benchmark-level retrieval quality.

## References

1. Hidden Positives: Why Code Retrieval Benchmarks Underestimate Model Quality
2. Codesearchnet challenge: Evaluating the state of semantic code search
