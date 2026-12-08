# Certified Acceptance-Length Bounds for Shallow-Depth Drafting in Looped Transformers

## Motivation

Across the speculative-decoding lineage — from token-alignment fixes (GRIFFIN) and harmonized sampling (HASS) to parallel drafting (PEARL) and polybasic frameworks — acceptance length is treated as an empirically measured quantity, never as a certified property of the draft-verify mechanism. LoopMax inherits this gap directly: its speedup is reported as a mean acceptance length (9.9x over autoregressive decoding, 1.9x over DFla) but the abstract provides no control over the tail of the acceptance distribution, so a deployment that needs a low-variance latency guarantee cannot use the reported number to choose draft depth or block size. The root cause is structural: shallow-depth drafting in a looped Transformer produces a draft distribution that depends on the recurrent-depth contraction rate, and without a bound on that dependence no acceptance tail can be certified.

## Key Insight

In a looped Transformer the shallow-depth draft distribution converges geometrically to the full-depth target distribution at a rate set by the recurrent block's contraction, so the acceptance tail of a shallow-depth draft block is controlled by a quantity that can be estimated from the target's own pretrained weights before any decoding, making acceptance length a certified rather than measured property.

## Method

**A. What it is.** CALB (Certified Acceptance-Length Bound) is a pre-decoding planner for LoopMax-style shallow-depth speculative decoding. Its inputs are the target looped Transformer's pretrained recurrent block, a calibration set of 512 prompts drawn from the deployment prompt distribution, and a target tail probability δ (default δ=0.05); its output is a certified lower bound Ā(δ) on the mean acceptance length together with the draft depth d* and block size k* that maximize certified speedup under that bound.

**Load-bearing assumption (stated explicitly).** CALB's certificate is valid under the assumption that the per-token acceptance rate of the shallow-depth drafter against the full-depth target is lower-bounded by a quantity estimated directly on the calibration set, and that per-token acceptances within a draft block are independent enough that block acceptance is at least the product of per-token lower bounds. The scalar contraction rate ρ is used only as a feature for ranking candidate (d, k) pairs, not as the source of validity; the certificate itself is a distribution-free concentration bound on realized per-token acceptance measured on calibration prompts. This assumption fails when draft errors are positively correlated within a block (e.g., one bad shallow token poisons the rest), in which case the product lower bound overestimates block acceptance; we measure this correlation empirically (see experiment) and report it as a diagnostic.

**B. How it works.**

```pseudocode
# Phase 1: contraction-rate estimation (offline, once per model)
for each recurrent depth t in 1..T:
    sample B=512 calibration prompts x ~ D_cal
    compute per-layer Jacobian spectral norm of the shared block at depth t
    on the final-loop hidden state for x, using a power-iteration estimator
    with 20 iterations and a stated variance bound (Hutchinson trace estimator
    with Rademacher probes, variance ≤ 2||J||_F^2 / 20)
    L_hat[t] = empirical mean of spectral norms
    fit L_hat[t] = c * rho^t by least squares  # rho in (0,1) is the contraction rate
    rho_hat = argmin residual; c_hat = fitted constant
    # rho_hat is used ONLY as a ranking feature for d*, not for certificate validity

# Phase 2: certified acceptance tail per (d, k)
for each candidate draft depth d in 1..T-1:
    for each block size k in 1..K_max:
        # Direct empirical per-token acceptance on calibration set
        for each calibration prompt x in D_cal:
            run shallow-depth drafter at depth d to propose k tokens
            run full-depth target to verify; record per-token acceptance indicator
            a_i(x) = 1 if token i accepted, else 0, for i=1..k
        alpha_hat(d) = mean over prompts and positions of a_i(x)
        # Distribution-free lower confidence bound (Clopper-Pearson, one-sided, level δ)
        alpha_lb(d) = ClopperPearsonLower(alpha_hat(d), n = B*k, delta)
        # Block acceptance: product of per-token lower bounds under independence
        A_lb(d, k) = alpha_lb(d)^k
        # Certified mean acceptance length over a verification pass
        A_bar_lb(d, k) = (1 - A_lb(d, k)^(k+1)) / (1 - A_lb(d, k))
        # Empirical block-acceptance correlation diagnostic
        rho_block(d, k) = empirical correlation of acceptance indicators within blocks

# Phase 3: certified speedup selection
for each (d, k):
    cost(d, k) = k * cost_draft(d) + cost_verify(d, k)   # measured wall-clock per op
    certified_speedup(d, k) = A_bar_lb(d, k) / cost(d, k)
select (d*, k*) = argmax certified_speedup
return (d*, k*, A_bar_lb(d*, k*), rho_block(d*, k*))
```

At decode time, CALB fixes draft depth d* and block size k* for the whole request; no per-token adaptation is performed, so the certificate is a property of the configuration, not of a stochastic controller. δ enters through the Clopper-Pearson lower bound on the empirical per-token acceptance rate, which is valid for any number of calibration samples B=512 and block size k up to K_max=8. The contraction rate ρ̂ is computed but used only to order candidate d values during the search; it does not enter the certificate formula.

**C. Why this design.** We chose a direct empirical acceptance estimator over a learned acceptance predictor because the latter would be a log-prob-calibration proxy with no structural tie to the target distribution, accepting the cost that our bound is looser than a fitted predictor when the calibration set is small. We chose a fixed (d*, k*) per request over PEARL-style adaptive draft length because an adaptive controller makes the certificate configuration-dependent and therefore unverifiable at plan time, accepting the cost of leaving speed on the table for prompts whose local contraction is unusually fast. We chose a distribution-free Clopper-Pearson bound on realized per-token acceptance over the standard speculative-sampling acceptance identity because the latter requires the draft and target to share support exactly, which shallow-depth drafting does not guarantee, accepting a conservative bound in exchange for validity. We chose to use ρ̂ only as a ranking feature rather than as the source of the certificate because the product of per-layer Jacobians along the recurrent depth is not controlled by the spectral norm of any single layer for non-normal Jacobians, accepting that the certificate is empirical rather than purely analytical. A domain expert would not describe CALB as a variant of LoopMax: LoopMax reports mean acceptance length as a measured output, whereas CALB computes a pre-decoding tail bound that constrains which (d, k) LoopMax is even allowed to run with.

**D. Why it measures what we claim.** The empirical per-token acceptance rate alpha_hat(d) measures the probability that a shallow-depth draft token is accepted by the full-depth target because it is computed by running the actual drafter and verifier on calibration prompts; this assumption fails when the calibration prompts are not representative of the deployment distribution, in which case alpha_hat reflects a biased estimate and the certificate may be invalid. The Clopper-Pearson lower bound alpha_lb(d) measures a certified lower confidence limit on per-token acceptance because it is a distribution-free concentration bound valid for any number of samples; this assumption fails when the acceptance indicators are not independent across positions within a block, in which case the bound on the mean still holds but the product A_lb(d,k) = alpha_lb(d)^k overestimates block acceptance. The quantity A_lb(d,k) = alpha_lb(d)^k measures certified block acceptance because acceptance of all k tokens is the intersection event under the verification rule; this assumption fails when verification accepts non-prefix subsets or when draft errors are positively correlated, in which case A_lb reflects prefix acceptance under an independence approximation rather than the block statistic LoopMax actually uses. The contraction rate rho_hat measures the recurrent-depth contraction of the shared block because it is fitted to the empirical spectral norms across depths; this assumption fails when the block's Jacobian is non-normal (transient growth before contraction), in which case rho_hat reflects a local linearization rather than a global contraction, but it is used only for ranking and does not affect certificate validity.

## Contribution

['CALB, a pre-decoding planner that converts the recurrent-depth contraction rate of a looped Transformer into a certified lower bound on mean acceptance length and selects draft depth and block size by maximizing certified speedup.', "A distributional control principle for shallow-depth speculative decoding: acceptance length is treated as a tail-controlled quantity tied to the target's full-depth output via a TV coupling, rather than as a measured mean.", "A calibration procedure that estimates the contraction rate from the target's own pretrained weights on a held-out prompt set, requiring no separate draft model and no additional training."]

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Seven looped-Transformer benchmarks (LoopMax suite) | Matches the regime where shallow-depth drafting applies. |
| Primary metric | Realized mean acceptance length vs. certified Ā(δ) | Directly tests certificate validity, not just speed. |
| Baseline | LoopMax (measured acceptance, fixed config) | Tests whether certification costs speed versus the unchecked planner. |
| Baseline | DFla | Tests whether our planner beats a strong non-loop-aware drafter. |
| Baseline | PEARL-style adaptive draft length | Tests whether fixed certified (d*,k*) loses to adaptivity. |
| Ablation-of-ours | CALB without Clopper-Pearson correction (α̂ only) | Isolates whether the certificate, not just the heuristic, matters. |
| Diagnostic | Empirical block-acceptance correlation ρ_block(d,k) | Tests the independence assumption in A_lb(d,k)=α_lb^k. |

### Why this setup validates the claim

The central claim is that a pre-decoding empirical acceptance certificate yields a (d*, k*) whose realized mean acceptance length never falls below the certified bound Ā(δ), while still delivering speedup competitive with the best uncertified planner. The primary metric is deliberately not wall-clock alone: wall-clock speedup can be large while the certificate is silently violated, so we measure realized acceptance length against the certified bound on every benchmark, treating any violation as a direct refutation. LoopMax tests the sub-claim that a certified fixed configuration does not pay a large speed penalty relative to an aggressively tuned but uncertified one; DFla tests that the gain is not merely an artifact of loop-awareness but beats a strong generic drafter; PEARL tests the sub-claim that per-request adaptivity is not strictly necessary when the planner is contraction-aware. The ablation is the diagnostic hinge: if the α̂-only variant matches the certified variant on both validity and speed, the Clopper-Pearson correction—and hence the certificate framing—is doing no work, and the idea collapses to an ordinary heuristic planner. The block-acceptance correlation diagnostic directly tests the independence assumption: if ρ_block(d,k) is large and positive, the product bound A_lb(d,k)=α_lb^k is optimistic and we report the violation rate.

### Expected outcome and causal chain

**vs. LoopMax** — On a benchmark where the recurrent block contracts quickly (small ρ̂, shallow depth already near full-depth output), LoopMax's fixed aggressive draft depth over-drafts past the point of useful acceptance, so its measured acceptance length saturates while draft cost keeps rising. Our method instead selects a shallower d* because the certified bound already saturates there, so we expect near-parity in realized acceptance length but a visible wall-clock advantage concentrated on the fast-contraction benchmarks, and no certificate violations anywhere.

**vs. DFla** — On a case where the looped target's full-depth output diverges sharply from a single-pass draft (large transient growth before contraction), DFla's non-loop-aware draft proposes tokens the full-depth target rejects, collapsing the accepted prefix early in each verification pass. Our method instead lowers d* under the empirical acceptance bound, trading draft aggressiveness for higher per-token acceptance, so we expect a clear acceptance-length gap on the high-ρ̂ benchmarks and rough parity on the low-ρ̂ ones—the gap should track the estimated contraction rate.

**vs. PEARL-style adaptive draft length** — On a mixed benchmark where some prompts contract unusually fast and others slowly, PEARL's per-request adaptivity extracts extra speed on the fast subset, whereas our fixed certified (d*, k*) leaves that speed on the table by design. We expect PEARL to edge us on wall-clock for the fast-contraction subset, but our method to remain within a modest margin overall while never violating Ā(δ)—whereas PEARL, having no certificate, should show occasional realized-acceptance dips below our bound on the slow subset.

### What would falsify this idea

If realized mean acceptance length falls below the certified bound Ā(δ) on any benchmark—i.e., the certificate is invalid rather than merely loose—the central claim is wrong. Likewise, if the α̂-only ablation matches the certified variant on both validity and speed, the Clopper-Pearson correction and certificate framing add nothing, and CALB reduces to an ordinary heuristic planner. Additionally, if the empirical block-acceptance correlation ρ_block(d,k) is large and positive (e.g., >0.3) and the certificate is violated on benchmarks with high correlation, the independence assumption is falsified and the product bound must be replaced.

## References

1. LoopMax: Aggressive Speculative Decoding for Looped Transformers
