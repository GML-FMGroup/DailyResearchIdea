# Certified Shallow-Depth Drafting for Looped Transformers via Recurrent-State Contraction

## Motivation

LoopMax and related looped-transformer speculative decoders draft tokens at shallow recurrent depth using the target's own weights, but their acceptance-length gains are empirical: nothing ties a shallow-depth proposal to the full-depth target distribution when the recurrent state has not converged (E5, E10). This is the same structural gap visible across the speculative-decoding tree — GRIFFIN patches train/decode token misalignment with a learned alignable drafter (E9), HASS patches train/decode context misalignment with distilled representations (E4), and PEARL patches mutual waiting with adaptive draft length (E3, E8) — every branch repairs the draft-verify mismatch empirically rather than certifying, per proposal, whether the draft state actually lies in the target's basin. For looped transformers the root cause is concrete: the shared recurrent stack is a fixed-point iteration, and a shallow-depth block is only distributionally faithful when the residual of that iteration is small.

## Key Insight

A looped transformer's recurrent stack is a fixed-point iteration, so the residual norm of the shallow-depth recurrent state relative to the full-depth state is a contraction measure that bounds how far the shallow-depth predictive distribution can drift from the verified full-depth distribution along that trajectory — making per-proposal acceptance a monotone function of a computable state quantity rather than a benchmark statistic.

## Method

**What it is.** CRED (Certified Recurrent-depth Drafting) is a wrapper around LoopMax's shallow-depth drafter. Given a looped transformer with shared block f, a prefix context, and a maximum draft budget K, CRED decides, before emitting each draft block, how many tokens (0..K) may be proposed at shallow depth d_shallow, by computing a residual/contraction statistic on the recurrent state and comparing it to a tolerance calibrated once per model.

**How it works.**

```pseudocode
# one-time calibration (per looped model, held-out calibration set of 512 prompts)
# calibration set: 512 prompts sampled from the same distribution as the evaluation suite
# (mix of long-context, code, non-English, and general text; held-out split: 80% fit / 20% coverage check)
for each calibration prompt p:
    run full-depth decoding; record per-position residual r_full = ||h_D(x) - h_{D-1}(x)||
    record accepted-prefix length under standard LoopMax verification
fit tolerance tau such that positions with r <= tau have acceptance >= 1 - delta   # delta=0.05
fit scalar c by least squares: accepted_len ~= c * (tau / r) clipped to [0, K]
# refit tau and c per model family (LLaMA, Vicuna, Qwen, Mixtral) on the same 512-prompt protocol

# per-step drafting (inside LoopMax's draft phase)
input: prefix h_0 (final-loop KV cache), shallow depth d_s, budget K, tolerance tau
h <- h_0
for depth j = 1 .. d_s:
    h_prev <- h
    h <- f(h)                                  # shared recurrent block
    r_j <- ||h - h_prev||                       # per-depth residual increment
r_state <- ||h - h_0|| / d_s                    # mean residual per applied block
# contraction gate
if r_state > tau:
    emit 0 draft tokens; fall through to full-depth drafting for this step
else:
    m <- floor( c * (tau / r_state) )           # certified draft length
    m <- min(m, K)
    emit m tokens by decoding from h at depth d_s
# verification is unchanged: LoopMax's cross-depth full-depth pass
```

Hyperparameters: d_s (shallow depth, fixed per model from calibration), K (max draft block, default 5; sensitivity sweep over K in {3, 5, 8}), tau (residual tolerance, fit at 95% acceptance; sensitivity sweep over delta in {0.01, 0.05, 0.10}), c (acceptance-length slope, fit at calibration), delta=0.05.

**Why this design.** We gate on the residual norm of the recurrent state rather than on the drafter's token log-probabilities because log-prob calibration for correctness is an open problem (Kadavath et al.; Tian et al.), whereas the residual is a direct measurement of the iteration LoopMax already performs; the cost is that we must calibrate tau and c per model, which we accept because it is a one-time held-out fit. We choose a hard threshold-with-fallback (emit 0 tokens when r_state > tau) over a soft reweighting of draft tokens because LoopMax's verification pass is unchanged under a hard gate — the accepted-prefix guarantee is inherited, not re-derived — accepting the cost that some borderline steps lose all draft parallelism. We choose a per-step block-length m = floor(c*tau/r_state) over a fixed draft length because PEARL (E3, E8) shows fixed draft length is exactly the mutual-waiting pathology; the cost is that m is a coarse integer and can under-draft when r_state is small. We reuse LoopMax's pretrained weights and final-loop KV cache rather than training a separate alignable drafter as GRIFFIN does (E9), because the certificate is only meaningful if the shallow and full-depth states live in the same parameterization; the cost is that CRED inherits LoopMax's architectural assumption of a looped transformer with a shared recurrent stack. A domain expert would not describe CRED as a variant of PEARL or GRIFFIN: PEARL changes when drafting and verification overlap, GRIFFIN changes the drafter's training objective, whereas CRED changes the *decision of whether to draft at all* based on a state-space contraction statistic that neither method computes.

**Why this measures what we claim.** The mean residual r_state = ||h_d_s - h_0|| / d_s measures the contraction margin of the recurrent stack because the assumption that f is a contraction on the reachable state manifold makes the residual a monotone proxy for distance-to-fixed-point; this assumption fails when the looped transformer operates in a regime where f is expansive (e.g., long-context states with growing norms), in which case r_state reflects state magnitude rather than convergence and the gate becomes conservative — it falls back to full-depth drafting, which is safe but slower. The calibrated tolerance tau measures the acceptance-length guarantee because the assumption that acceptance probability is monotone decreasing in residual (verified on the calibration set) makes the threshold tau equivalent to a 1-delta acceptance floor; this assumption fails when the verification rule's acceptance depends on token identity rather than state distance (e.g., rare-token positions), in which case the fitted tau under-covers those positions and the realized acceptance falls below 1-delta. The slope c measures the exchange rate between contraction margin and draftable length because the assumption that accepted length scales as tau/r_state (a first-order ratio) holds on the calibration distribution; this assumption fails off-distribution (code, non-English), in which case m is mis-sized and CRED either under-drafts (safe) or over-drafts (caught by verification, so distribution is preserved but speedup degrades).

**Named equivalences and failure modes (diagnostic sub-block).**

(D1) *Contraction assumption A*: f is a contraction (Lipschitz constant L < 1) on the reachable state manifold, so r_state is monotone in distance-to-fixed-point. Failure mode F: expansive long-context states where r_state reflects magnitude not convergence. Diagnostic: estimate empirical L across depths and contexts on held-out data (plot ||f(h1)-f(h2)||/||h1-h2|| vs. depth and context length).

(D2) *Monotone acceptance assumption*: acceptance probability is monotone decreasing in r_state. Failure mode: token-identity effects dominate (rare-token positions). Diagnostic: plot acceptance probability vs. r_state and report Spearman rank correlation on held-out data.

(D3) *Length-scaling assumption*: accepted length scales as tau/r_state. Failure mode: off-distribution prompts (code, non-English) where the ratio is mis-sized. Diagnostic: regress accepted length on tau/r_state and report R^2 and residuals per subset.

These diagnostics are run once per model family on the held-out 20% of the calibration set and reported alongside the main results; they do not alter the drafting procedure.

## Contribution

["A per-proposal contraction certificate for looped-transformer speculative decoding that converts the recurrent residual into a certified draft-length budget, replacing LoopMax's fixed shallow-depth block with a state-dependent gate.", 'A calibration procedure that maps a residual tolerance to a target acceptance floor and a residual-to-length slope, making accepted prefix length a function of a computable state statistic rather than a benchmark artifact.', "A fallback rule (zero-token draft when the residual exceeds tolerance) that preserves LoopMax's verification semantics while exposing the speedup/acceptance trade-off as a single interpretable knob tau."]

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Seven-benchmark suite from LoopMax (incl. long-context, code, non-English subsets) | Matches LoopMax's own evaluation; spans in- and off-distribution regimes |
| Primary metric | Mean accepted draft length per verification pass | Directly measures the quantity CRED's gate and slope predict |
| Baseline | LoopMax (fixed aggressive drafting) | Tests whether gating beats unconditional shallow-depth drafting |
| Baseline | PEARL-style adaptive draft length | Tests whether residual gating beats heuristic length adaptation |
| Baseline | GRIFFIN-style token-aligned drafter | Tests whether state-space certificate beats training-objective fixes |
| Ablation-of-ours | CRED with constant m = K (gate disabled) | Isolates the contribution of the residual gate and fitted slope |
| Ablation-of-ours | CRED with heuristic gate (r_state > tau only, no slope c) | Isolates the contribution of the fitted slope from the gate |
| Diagnostic | Empirical Lipschitz constant L of f across depths/contexts | Tests assumption A (contraction) on held-out data |
| Diagnostic | Acceptance probability vs. r_state (Spearman rank correlation) | Tests monotonicity assumption on held-out data |
| Diagnostic | Regression of accepted length on tau/r_state (R^2, residuals) | Tests length-scaling assumption on held-out data |
| Sensitivity | delta in {0.01, 0.05, 0.10}, K in {3, 5, 8} | Confirms fit is not fragile to hyperparameter choice |

### Why this setup validates the claim

The central claim is that a residual-contraction statistic computed on the recurrent state predicts accepted draft length well enough to gate drafting before it is emitted. The metric—mean accepted draft length per verification pass—is precisely the quantity the calibration fits (tau at 95% acceptance, c as the acceptance-length slope), so a claim that the gate and slope are well-calibrated is either confirmed or refuted by this metric, not by wall-clock alone. LoopMax as baseline tests the sub-claim that unconditional aggressive drafting wastes parallelism on non-contracting states; PEARL tests the sub-claim that residual-based adaptation outperforms a length heuristic that ignores the state; GRIFFIN tests the sub-claim that the certificate—not a better-trained drafter—is doing the work. The gate-disabled ablation is the decisive control: if CRED's gain survives with the gate removed, the residual statistic is doing nothing and the claim collapses. The heuristic-gate ablation isolates whether the fitted slope c adds value beyond the binary gate. The three diagnostic experiments directly measure the linking assumptions (contraction, monotone acceptance, length scaling) on held-out data, so each assumption is either supported or refuted rather than asserted. The sensitivity sweep over delta and K confirms the calibration is not fragile to hyperparameter choice. Together these comparisons form a falsifiable test in which each baseline and diagnostic isolates one mechanism the design claims to supersede.

### Expected outcome and causal chain

**vs. LoopMax** — On a long-context instance where the recurrent state norm grows and f becomes expansive, LoopMax still emits K shallow-depth tokens because its draft length is fixed; verification then rejects most of them, so the accepted prefix is short and the verification pass is spent on tokens that were never going to survive. CRED computes r_state = ||h_d_s - h_0||/d_s, sees it exceed tau, and emits zero draft tokens, falling through to full-depth drafting. We expect the gap to be concentrated on long-context and high-norm subsets, with near-parity on short-prompt subsets where r_state stays below tau.

**vs. PEARL** — On a step where the state is strongly contracting but PEARL's heuristic—tuned to average behavior—sets a moderate draft length, PEARL under-drafts relative to what the contraction margin would allow, leaving speedup on the table; on a weakly contracting step it over-drafts and pays verification cost for rejected tokens. CRED instead reads the same state and sets m = floor(c*tau/r_state), which is large when r_state is small and zero when it exceeds tau. We expect CRED to show a wider spread of per-step draft lengths and a higher mean accepted length specifically on the contracting subset, with parity where the heuristic happens to coincide.

**vs. GRIFFIN** — On a rare-token or code position where token-identity effects dominate acceptance, a GRIFFIN-style aligned drafter still proposes tokens whose acceptance depends on token identity rather than state distance; the aligned drafter improves average alignment but cannot know per-step whether this state is draftable. CRED's gate does not fix token-identity effects either, so we expect parity on those positions—but on the bulk of steps where contraction predicts acceptance, CRED's zero-cost gate should match or exceed GRIFFIN's accepted length without a separate trained drafter, signaling that the certificate, not the training objective, carries the gain.

**vs. CRED with constant m = K (gate disabled)** — If the gate is inert, this ablation matches CRED's accepted length on all subsets. We expect the gate-disabled ablation to underperform CRED on high-residual and long-context subsets, confirming the gate is doing the work.

**vs. CRED with heuristic gate (no slope c)** — If the fitted slope c adds no value beyond the binary gate, this ablation matches CRED. We expect the full CRED to outperform the heuristic gate on strongly contracting steps where m > 1 is allowed, confirming the slope contributes.

**Diagnostic expectations** — We expect (i) empirical L < 1 on short-context states but L >= 1 on long-context states, (ii) Spearman rank correlation between acceptance and r_state to be negative and significant on in-distribution subsets but weaker on code/non-English, and (iii) R^2 of the accepted-length regression to be moderate (0.3–0.6) on in-distribution and lower off-distribution, consistent with the stated failure modes.

### What would falsify this idea

If CRED's gain over LoopMax is uniform across subsets rather than concentrated on the high-residual, long-context, and weakly-contracting subsets where the gate is predicted to fire, the residual statistic is not the causal mechanism. Equally fatal: if the gate-disabled ablation (constant m = K) matches CRED's accepted length, the calibration and gate are inert and the central claim is wrong. Additionally, if the diagnostic experiments show no monotonic relation between r_state and acceptance (Spearman correlation near zero) or empirical L >= 1 on the majority of states, the contraction premise is refuted.

## References

1. LoopMax: Aggressive Speculative Decoding for Looped Transformers
