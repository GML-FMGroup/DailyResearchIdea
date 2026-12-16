# Distribution-Free Persistence Certification for Key-Selective Attention Erasure

## Motivation

Delta-Softmax Attention introduces a thresholded cosine erasure kernel whose selectivity depends on an unverified assumption about key distributions: the abstract reports strong LongBench v2 and state-compression results, but it provides no invariant certifying that persistent facts survive erasure while overwritten states are removed when keys are non-Gaussian or the cosine threshold is fixed. The same selectivity gap recurs across the long-context attention literature—Scale-invariant attention constrains total attention mass and sparsity under a Gaussian assumption rather than per-key erasure decisions, and MoBA and hybrid sparse/full designs choose where to attend without certifying persistent-fact retention—so no single branch establishes distribution-free, recall-preserving erasure. The root cause is structural: a scalar cosine threshold conflates directional similarity with persistence, so when key distributions shift, the same threshold either erases persistent keys or retains stale ones.

## Key Insight

A per-key bounded survival-confidence statistic computed from the empirical distribution of cosine similarities to the current query—rather than a fixed threshold or Gaussian logit model—yields a distribution-free margin that certifies persistence or overwriting, because the decision depends only on the empirical rank of the key's similarity among its competitors, not on the shape of the underlying key distribution.

## Method

## Persistence-Certified Erasure (PCE)

**(A) What it is.** PCE is a per-key certification layer for Delta-Softmax's thresholded cosine erasure kernel. Given a query q, a set of cached keys K with their cosine similarities s_i = cos(q, k_i), and a candidate erasure threshold τ, PCE outputs for each key a decision d_i ∈ {PERSIST, ERASE, ABSTAIN} together with a survival-confidence score c_i ∈ [0,1] and a margin m_i, so that page-aligned erasure acts only on certified ERASE keys and persistent-fact retention is audited token-by-token.

**Explicit load-bearing assumption (stated in plain language).** PCE's distribution-free certificate is a certificate about the *similarity distribution*, not about persistence. The step from a rank in the similarity distribution to a persistence decision is valid only under the assumption A: that factual persistence is monotone in query-key cosine similarity, i.e., that a key carrying a persistent fact has a higher cosine similarity to the current query than a key carrying an overwritten state. The DKW margin bounds the deviation of the empirical CDF of similarities from the true CDF; it does not bound P(persistent | s_i). Assumption A fails under failure mode F: a paraphrased query gives a persistent fact lower cosine similarity than several stale distractors, so the rank statistic reflects topical similarity rather than factual persistence. PCE therefore (i) states A explicitly, (ii) calibrates the PERSIST/ERASE boundary against an external persistence label using conformal prediction so the guarantee is P(persistent | s_i, rank_i) ≥ 1 − δ rather than P(similarity ≥ s_i) ≥ 1 − δ, and (iii) uses the empirical rank only as a covariate in the conformal nonconformity function, not as the certificate itself.

**(B) How it works.**

```pseudocode
# Inputs: query q, cached keys K = {k_1..k_n}, cosine sims s_i = cos(q, k_i),
#         candidate threshold tau, confidence level delta (default 0.05),
#         block size B (page-aligned, default 64),
#         calibration set C = {(s_j, rank_j, y_j)} of size n_cal = 512
#           where y_j in {persistent, overwritten} is an external persistence label
#           (from a held-out needle/entity probe set, disjoint from evaluation probes),
#         nonconformity function A(s, rank) = 1 - sigmoid(w1*s + w2*(1 - rank/n) + b)
#           with (w1, w2, b) fit by logistic regression on C (3 parameters, L2=1e-2),
#         delta_margin (default 0.10), audit_floor (default 0.95), tau_step (default 0.02)

1. COMPUTE empirical similarity distribution
   s_sorted = sort(s_1..s_n)
   For each key i:
       r_i = rank of s_i in s_sorted           # 1 = most similar
       p_i = (r_i - 0.5) / n                    # empirical survival rank

2. COMPUTE conformal persistence confidence (replaces raw DKW-on-similarity)
   # Nonconformity score uses rank as a covariate, not as the certificate.
   a_i = A(s_i, r_i)                            # in (0,1), lower = more persistent
   # Split-conformal quantile on the calibration set C:
   q_hat = the ceil((n_cal + 1) * (1 - delta))-th smallest a_j over j in C
   # Distribution-free, finite-sample, no Gaussian assumption on keys:
   c_i = clip(1 - a_i / max(q_hat, 1e-6), 0, 1) # lower confidence that key i is persistent
   m_i = c_i - (1 - c_i)                        # signed margin in [-1, 1]
   # Diagnostic (logged, not used for decisions): Spearman rho between r_i and y_i on C.

3. DECIDE per key
   if m_i >= +delta_margin (default 0.10):  d_i = PERSIST
   elif m_i <= -delta_margin:               d_i = ERASE
   else:                                    d_i = ABSTAIN

4. PAGE-ALIGNED AGGREGATION
   For each block b of size B:
       n_persist_b = count(d_i == PERSIST for i in b)
       n_erase_b   = count(d_i == ERASE   for i in b)
       if n_persist_b == 0 and n_erase_b >= B/2:
           mark block b for physical erasure
       else:
           keep block b; erasure deferred to next step

5. TOKEN-LEVEL RECALL AUDIT (per sequence, online)
   For each persistent fact token t flagged by the task's needle/entity probe:
       record (t, d_t, c_t, m_t)
   Compute audit = fraction of persistent-fact tokens with d_t == PERSIST
   If audit < audit_floor (default 0.95):
       raise tau by tau_step (default 0.02) and recompute steps 1-4
       for the current block only; log the adjustment.

6. OUTPUT decisions d_i, confidences c_i, margins m_i, block erasure mask,
   and audit record.
```

**(C) Why this design.** We chose a conformal persistence confidence calibrated on an external persistence label over a Gaussian logit model because the motivation's failure mode is precisely distribution shift in key similarities, and a conformal quantile over a rank-covariate nonconformity score is distribution-free with respect to the key distribution while certifying the quantity actually claimed (persistence), accepting the cost that the guarantee is conditional on the calibration set's coverage of the query distribution and that a 512-example calibration set yields a quantile resolution of about 1/513. We chose a DKW-style finite-sample margin ε_i = sqrt(log(2/δ)/(2n)) as a fallback when no calibration set is available, accepting the cost that in that fallback the certificate is about the similarity distribution rather than persistence and the monotonicity assumption A is doing all the work. We chose page-aligned aggregation with a PERSIST-count veto over per-key erasure because Delta-Softmax's page-aligned kernels and Survival-Time RoPE physically remove pages, so a single falsely erased persistent key inside a page would be unrecoverable; the veto accepts the cost that some stale pages are retained until their persistent count drops. We chose an online token-level recall audit that raises τ rather than a learned gate because the audit is a direct measurement of the claimed invariant, accepting the cost of a small per-block recomputation. This is not a variant of MoBA's MoE-style block routing or LongGen's fixed 1/3-full-attention hybrid: those methods choose where to attend by learned or predefined structure, whereas PCE certifies each key's persistence from a calibrated score and vetoes page erasure on a recall audit.

**(D) Why it measures what we claim.** The survival confidence c_i = clip(1 − a_i / q_hat, 0, 1) measures persistence certification because the split-conformal quantile q_hat makes c_i a distribution-free lower confidence bound on P(persistent | s_i, rank_i) under assumption A (persistence is monotone in query-key cosine similarity) and exchangeability of the calibration set with the evaluation queries; this assumption fails when a persistent fact is queried with a paraphrase whose cosine similarity falls below that of stale distractors (failure mode F), in which case c_i reflects topical similarity rather than factual persistence. The signed margin m_i measures decisiveness of the erase/persist boundary because the ±δ_margin band converts confidence into a three-way decision, under the assumption that abstention is preferable to a wrong erasure; this assumption fails when the abstain band is wide enough that stale pages are never erased, in which case m_i reflects conservatism rather than selectivity. The page-level PERSIST-count veto measures recall preservation because a page is erased only when no key in it is certified persistent, under the assumption that persistent facts are localized to individual keys rather than distributed across a page; this assumption fails when a fact is encoded across multiple keys with individually low confidence, in which case the veto reflects block-level caution rather than token-level recall. The token-level audit measures the motivation's recall-preservation claim because it directly counts persistent-fact tokens surviving erasure, under the assumption that the task's needle/entity probe identifies persistent tokens; this assumption fails when the probe misses implicit facts, in which case the audit reflects probe coverage rather than true recall. The Spearman rho diagnostic between rank r_i and label y_i on the calibration set measures assumption A directly: rho near 1 supports monotonicity, rho near 0 indicates that rank is not a persistence proxy and that the conformal covariate is carrying the decision.

## Contribution

(1) Persistence-Certified Erasure (PCE), a distribution-free per-key certification layer that replaces Delta-Softmax's fixed cosine threshold with an empirical-rank survival-confidence statistic and a signed margin yielding PERSIST/ERASE/ABSTAIN decisions. (2) A page-aligned erasure rule with a PERSIST-count veto and an online token-level recall audit that raises the erasure threshold when persistent-fact retention falls below a floor, coupling erasure aggressiveness to measured recall. (3) A diagnostic protocol that reports per-key certification margins alongside token-level recall across long-context retrieval and reasoning benchmarks, exposing where similarity-based persistence certification breaks down.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | LongBench v2 | Long-context reasoning benchmark used by Delta-Softmax |
| Dataset | RULER (4K–128K) | Second benchmark for memory-accuracy Pareto curve |
| Dataset | Synthetic paraphrase-gap probe (4K context, 1B model) | Directly tests assumption A and failure mode F |
| Primary metric | Task accuracy at fixed memory budget | Directly tests recall retention under erasure |
| Secondary metric | False-erasure rate vs. similarity gap | Measures whether rank separates persistent from stale |
| Secondary metric | Spearman rho(rank, persistence label) on calibration set | Diagnostic for monotonicity assumption A |
| Secondary metric | Wall-clock overhead per block (ms) | Shows certification layer is negligible |
| Baseline | Delta-Softmax (thresholded cosine erasure) | Tests whether certification improves on raw erasure |
| Baseline | Full memory | Tests whether erasure preserves full-memory recall |
| Baseline | MoBA | Tests whether block routing differs from key certification |
| Baseline | Learned gate erasure kernel | Tests mechanism-agnosticism of the certification layer |
| Ablation-of-ours | PCE without recall audit | Isolates the audit's contribution to retention |
| Ablation-of-ours | PCE with DKW-on-similarity fallback (no conformal calibration) | Isolates the conformal calibration's contribution |
| Ablation-of-ours | PCE without page-level PERSIST veto | Isolates the veto's contribution |

### Why this setup validates the claim

The central claim is that certifying persistence per key, with a page-level veto and an online recall audit, lets Delta-Softmax erase stale pages without losing persistent facts, and that this improves long-context reasoning at a fixed memory budget. LongBench v2 is the right primary testbed because it was already used to evaluate Delta-Softmax's erasure kernel, so any gain over Delta-Softmax is attributable to certification rather than to the underlying kernel; RULER adds a second benchmark and a length sweep so the memory-accuracy Pareto curve can be traced across erasure aggressiveness levels. The synthetic paraphrase-gap probe is the direct test of the load-bearing assumption A: persistent facts are queried with paraphrases whose cosine similarity is deliberately lower than stale distractors, and the false-erasure rate is reported as a function of the similarity gap, together with the Spearman rho between rank and persistence label on the calibration set. The Delta-Softmax baseline tests the first sub-claim: that raw thresholded erasure misclassifies persistent keys under similarity shift, and that PCE's calibrated margin and abstain band reduce those errors. The full-memory baseline tests the second sub-claim: that PCE approaches full-memory accuracy while still erasing pages, which is what makes the memory savings meaningful. MoBA tests the third sub-claim: that key-level certification is a different and complementary mechanism from learned block routing, so PCE should win specifically on retrieval-heavy subsets where routing misses a small persistent key. The learned-gate baseline tests whether the certification layer is mechanism-agnostic rather than a single-kernel patch. The ablations isolate the recall audit, the conformal calibration (versus the DKW-on-similarity fallback), and the page-level veto. Accuracy at a fixed memory budget is the right primary metric because it forces a trade-off: a method can always improve recall by erasing less, so only accuracy at matched memory distinguishes a better erasure policy from a more conservative one.

### Expected outcome and causal chain

**vs. Delta-Softmax (thresholded cosine erasure)** — On a case where a persistent fact is queried with a paraphrase whose cosine similarity falls below several stale distractors (failure mode F), the baseline erases the fact's page because its thresholded kernel treats low similarity as staleness. Our method instead flags that key as ABSTAIN or PERSIST because the conformal persistence confidence and the ±δ_margin band widen the uncertain region, and the page-level PERSIST-count veto blocks erasure when any key on the page is certified persistent. We expect a noticeable accuracy gap on retrieval-heavy LongBench v2 subsets, with parity on subsets that do not depend on low-similarity persistent facts, and a lower false-erasure rate on the synthetic paraphrase-gap probe at every similarity gap.

**vs. Full memory** — On a case where the context contains many overwritten drafts alongside a few persistent facts, full memory retains everything and therefore never loses the facts, but it also pays the full KV-cache cost and can be distracted by stale content. Our method erases the stale pages while the audit keeps persistent-fact tokens above the recall floor, so we expect accuracy close to full memory on persistent-fact subsets and a clear memory reduction, with the residual gap concentrated on facts the needle/entity probe fails to flag.

**vs. MoBA** — On a case where a persistent fact sits in a block that MoBA's learned routing does not select for the current query, the baseline misses the fact because its block-level routing is query-driven and has no per-key persistence certificate. Our method instead certifies each key's persistence score and vetoes page erasure whenever a persistent key is present, so we expect PCE to outperform MoBA specifically on retrieval and reasoning subsets requiring access to isolated facts, while MoBA may remain competitive on tasks dominated by broad topical context.

**vs. Learned gate erasure kernel** — On a case where the learned gate's training distribution does not cover the paraphrase query, the gate's erasure decision is extrapolated and may erase the persistent key. Our method applies the same conformal calibration and page veto on top of the gate's scores, so we expect PCE to improve the gate's false-erasure rate on the synthetic probe and to show a similar accuracy gain on LongBench v2 retrieval subsets, which is the evidence that the certification layer is mechanism-agnostic.

### What would falsify this idea

If PCE's gain over Delta-Softmax is uniform across all LongBench v2 subsets rather than concentrated on retrieval-heavy cases where low-similarity persistent facts occur, then the certification layer is not acting through the claimed failure mode and the central claim is wrong. Likewise, if removing the recall audit leaves accuracy unchanged while erasure aggressiveness also stays unchanged, the audit is not measuring or protecting the claimed invariant; and if the Spearman rho between rank and persistence label on the calibration set is near zero while the conformal calibration still improves accuracy, then the gain comes from the covariate and not from the rank-based certificate, which falsifies the stated mechanism.

## References

1. Delta-Softmax Attention: Unbounded Recall with Key-Selective Erasure and Constant-Memory Scaling
