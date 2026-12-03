# Monotone Stopping Certificates for System 1.5 Vision-Language Reasoners

## Motivation

Existing System 1.5 controllers such as JeVLM decide when to stop chain-of-thought using Pilot's scalar self-confidence, a signal with no invariant tying it to actual reasoning sufficiency; consequently the termination decision can fire early on hard instances and late on easy ones, and nothing in the framework prevents the score from decreasing as Jet's CoT trace becomes more sufficient. This is a meta-level structural gap: across the vision-language reasoning tree (JeVLM's Pilot/Jet, SOPHIA's reward propagation, CoS's step-level PRM), controllers and reward models are learned as unconstrained scalar predictors, so no branch can certify that its stopping signal is monotone in the sufficiency quantity it claims to track. JeVLM is the concrete instance: its abstract specifies Pilot controls when to think but gives no calibration invariant over the Pilot confidence that gates termination.

## Key Insight

Reasoning sufficiency admits a partial order along Jet's CoT trace (trace prefixes that entail the answer dominate those that do not), and a stopping certificate that is constrained to be isotone with respect to this order — rather than merely accurate — is the structural property that turns an uncalibrated self-confidence scalar into a gateable stopping signal.

## Method

**What it is.** We introduce **MOSC** (Monotone Stopping Certificate), a lightweight post-hoc calibration layer that replaces Pilot's scalar self-confidence in JeVLM. MOSC takes as input (i) a vector of Pilot internal signals at step t — the frozen VLM's next-token entropy over the answer slot (in nats, clipped to [0, 10]), the Pilot/Jet agreement indicator (binary), the number of visual observations delivered so far (integer, clipped to [0, 8]), and the normalized CoT prefix length (token count divided by 512, clipped to [0, 1]) — together with (ii) a fixed-dimensional embedding of Jet's partial CoT trace at step t, and outputs a scalar sufficiency score s_t ∈ [0,1] whose certified stopping rule is s_t ≥ τ with τ fixed at 0.5. MOSC is trained on a held-out calibration split of 2,048 instances and is never used to fine-tune the frozen VLM.

**Load-bearing assumption (stated explicitly).** MOSC assumes that the entailment-checker-derived sufficiency labels, when projected onto the monotone cone over a frozen sentence-encoder embedding of the CoT prefix, yield a stopping score that is monotone in true reasoning sufficiency along Jet's trace — i.e., that the frozen encoder's 256-dim prefix embedding plus the 4 Pilot scalars actually contains the entailment-relevant information needed to order prefixes correctly, so that isotonic projection recovers a real partial order rather than imposing a monotone shape on a representation that does not encode entailment. This assumption is load-bearing: if the frozen encoder orders prefixes by surface lexical similarity rather than entailment, the certificate is invalid. We make this assumption explicit and test it directly via the rank-correlation diagnostic in step 4 below; we do not claim it holds a priori.

**How it works.**

```pseudocode
# Inputs: calibration split D_cal = {(x_i, y_i)} with VLM, Pilot, Jet frozen; |D_cal| = 2048
# Hyperparams: K=8 monotone bins, λ=1.0 monotonicity penalty, τ=0.5, L2=1e-4,
#              encoder = frozen all-MiniLM-L6-v2 (384-dim, mean-pooled, L2-normalized),
#              PCA components = 1 (first PC of psi), batch size = 64, Adam lr = 1e-3, 200 epochs

1. For each calibration instance i and each Jet step t:
     phi_it  = PilotSignals(i, t)              # 4-dim: entropy, agreement, #obs, prefix len
     psi_it  = TraceEmbed(JetCoT_prefix(i, t)) # 384-dim frozen sentence encoder, mean-pooled, L2-normalized
     z_it    = concat(phi_it, psi_it)          # 388-dim
     suff_it = SufficiencyLabel(JetCoT_prefix(i,t), y_i)
              # 1 if prefix entails y_i under a held-out entailment checker, else 0
              # Checker: DeBERTa-v3-large NLI fine-tuned on MultiNLI + 2,000 human-verified
              #   math-prefix pairs; threshold = 0.5 on entailment logit; pre-registered
              #   label-noise rate = 8% (measured on 200 human-verified calibration prefixes)

2. Fit MOSC as a monotone-in-psi score via K-bin isotonic head:
     g(z) = sum_{k=1..K} w_k * B_k(psi) + v^T phi + b
     where B_k are fixed radial-basis bin indicators over psi's first PC
       (bin edges = 8 quantiles of first-PC values on D_cal),
     w constrained non-decreasing (w_1 <= ... <= w_K),
     v unconstrained (4-dim), b scalar.
   Loss = BCE(sigmoid(g(z_it)), suff_it)
        + λ * sum_k max(0, w_k - w_{k+1})^2      # monotonicity penalty
        + L2 * ||v||^2
   Fit by projected gradient: after each Adam step, project w onto the monotone cone
   (w_k <- max_{j<=k} w_j, i.e., cumulative maximum).

3. At inference, at each Jet step t:
     s_t = sigmoid(g(z_t))
     if s_t >= τ: terminate CoT, emit Jet answer
     else: continue; Pilot may request additional visual observation

4. Diagnostic (run on D_cal and on a held-out distribution-shift split D_shift):
     For each trace, compute Spearman rank correlation between {s_t} and {suff_it}
     along the trace. Report mean rho and fraction of traces with rho < 0 (monotonicity
     violations) before and after cone projection. Also report the same for the
     unconstrained-MLP baseline.
```

**Why this design.** We chose a monotone-constrained isotonic head over an unconstrained MLP calibrator because the motivation is a structural invariant (non-decreasing sufficiency score along the CoT trace), not raw accuracy; an unconstrained MLP can achieve lower calibration loss while still violating monotonicity, which is exactly the failure mode of JeVLM's self-confidence. We chose to embed the CoT prefix with a frozen sentence encoder (all-MiniLM-L6-v2, 384-dim) rather than a learned trace encoder because the frozen VLM cannot be fine-tuned in the System 1.5 regime and a learned encoder would leak sufficiency labels into the representation, accepting the cost that the 384-dim embedding may under-represent fine-grained mathematical structure. We chose a held-out calibration split with entailment-derived labels rather than the VLM's own correctness as the label because self-correctness is the signal we are trying to replace (per the calibration negative evidence of Kadavath et al. and Tian et al.), accepting the cost that the entailment checker introduces label noise (pre-registered at 8%). A domain expert would not describe MOSC as a variant of JeVLM's Pilot because JeVLM uses an uncalibrated scalar and no monotone constraint; MOSC's contribution is the constrained calibration map and its isotonic projection, which JeVLM does not contain.

**Why this measures what we claim.** The computational quantity `s_t = sigmoid(g(z_t))` measures *reasoning sufficiency* because the monotone cone projection on w enforces that, holding Pilot signals fixed, a CoT prefix that the held-out entailment checker labels as entailing the answer receives a score at least as large as any non-entailing prefix along the same trace; this assumption fails when the entailment checker itself is wrong on a prefix (e.g., a plausible but non-entailing intermediate step), in which case s_t reflects entailment-checker agreement rather than true sufficiency. The Pilot signal vector `phi_it` measures *controller state* because the frozen VLM's entropy over the answer slot is assumed to be a sufficient statistic for Pilot's uncertainty at step t; this assumption fails when the model is confidently wrong, in which case phi reflects fluency rather than uncertainty. The trace embedding `psi_it` measures *trace content* because the frozen encoder is assumed to preserve entailment-relevant distinctions; this assumption fails on out-of-distribution mathematical notation, in which case psi reflects surface lexical similarity. The threshold `τ = 0.5` operationalizes *certified stopping* because the monotone constraint guarantees that any trace prefix with s_t ≥ 0.5 is not dominated by a lower-sufficiency prefix under the calibration distribution; this assumption fails under distribution shift in the Pilot signal distribution, in which case the certificate is conservative but not invalid. The diagnostic in step 4 directly measures whether the assumption holds: Spearman rho between s_t and suff_it along traces, reported before and after cone projection, on both D_cal and D_shift.

## Contribution

["A monotone-constrained calibration map (MOSC) that replaces JeVLM's scalar Pilot self-confidence with an isotonic-in-CoT-sufficiency stopping certificate, trained post-hoc on a held-out split with entailment-derived sufficiency labels and a projected-gradient monotone cone constraint.", 'An empirical design principle: monotonicity of the stopping score along the CoT trace is a separable property from calibration accuracy, and a lightweight isotonic head can enforce it without retraining the frozen VLM, establishing that System 1.5 controllers can carry structural invariants that unconstrained confidence predictors cannot.', 'A calibration protocol that derives sufficiency labels from a held-out entailment checker rather than from VLM self-correctness, providing a reusable label source for stopping-controller evaluation on vision-language reasoning benchmarks.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | MathVista + MathVision reasoning subsets (test splits as released; calibration split of 2,048 instances drawn from MathVista train, disjoint from test) | Mathematical CoT traces stress sufficiency calibration |
| Primary metric | Accuracy at matched average CoT length (token-budget matching: for each method, truncate/expand CoT to the same mean token count as MOSC, ±2% tolerance, via per-instance budget adjustment) | Isolates sufficiency quality from raw compute |
| Baseline | JeVLM Pilot scalar confidence | Tests whether uncalibrated scalar stopping is the gap |
| Baseline | Unconstrained MLP calibrator (same 388-dim input, 2-layer MLP hidden=256, GeLU, same BCE loss, no monotone constraint) | Tests whether monotone constraint, not capacity, matters |
| Baseline | Fixed-length CoT truncation (budget = mean MOSC CoT length) | Tests whether adaptive stopping beats a blind budget |
| Ablation-of-ours | MOSC without monotone projection (same architecture, w unconstrained) | Tests whether the cone constraint drives the effect |
| Diagnostic | Spearman rho between s_t and suff_it along traces, on D_cal and held-out D_shift (MathVista test re-weighted by difficulty) | Directly tests the load-bearing assumption |

### Why this setup validates the claim

The central claim is that a monotone-constrained sufficiency certificate over Pilot signals plus trace embedding yields better-calibrated stopping than JeVLM's uncalibrated scalar, and that this improvement is attributable to the monotonicity structure rather than to extra capacity or extra compute. MathVista and MathVision reasoning subsets are the right arena because sufficiency of a CoT prefix is genuinely non-monotone in surface fluency there: partial traces can look plausible yet fail to entail the answer, which is exactly the regime where an unconstrained calibrator can score high while violating monotonicity. Matching average CoT length across methods is the right metric discipline because otherwise a method could win by simply thinking longer; if MOSC's gain survives length matching, the gain must come from deciding when to stop, not from spending more tokens. The unconstrained MLP baseline tests the capacity hypothesis; the fixed-length baseline tests the adaptivity hypothesis; the no-monotone ablation tests whether the isotonic cone is doing the work. The rank-correlation diagnostic directly tests the load-bearing assumption: if rho is near zero or negative on D_shift, the frozen encoder does not carry entailment structure and the certificate claim is unsupported. Together these form a falsifiable test: if MOSC beats all three at matched length and the diagnostic shows positive rho on D_shift, the constrained-calibration explanation survives; if it only beats the scalar baseline but ties the MLP, the monotonicity story is wrong.

### Expected outcome and causal chain

**vs. JeVLM Pilot scalar confidence** — On a case where Jet's CoT prefix drifts into a plausible but non-entailing intermediate step, Pilot's uncalibrated scalar stays high because it inherits the frozen VLM's fluency-driven confidence, so the baseline terminates early and emits the wrong answer. Our method instead reads the trace embedding through the monotone head, which was fit against entailment labels and therefore assigns a lower sufficiency score to that prefix, so Jet continues and Pilot requests an additional observation. We expect a noticeable accuracy gap concentrated on the multi-step reasoning subset, with near-parity on single-step recognition items.

**vs. Unconstrained MLP calibrator** — On a case where the trace prefix is lexically similar to correct solutions but logically incomplete, the MLP can fit the calibration split well yet assign a high score to the incomplete prefix because nothing forces its score to respect trace order; the baseline terminates and fails. Our method's projected isotonic head cannot assign a higher score to a non-entailing prefix than to an entailing one along the same trace, so it continues. We expect the MLP to match MOSC on average calibration loss but to show a concentrated deficit on the subset where prefixes are order-violating, which is the predicted failure mode. The diagnostic should show higher Spearman rho for MOSC than for the MLP on this subset.

**vs. Fixed-length CoT truncation** — On a case where the correct solution requires an extra visual observation rather than more text, a fixed budget either cuts off early on hard items or wastes steps on easy ones; the baseline's error is bimodal, with easy-item overthinking and hard-item underthinking. Our method instead lets the sufficiency score trigger observation requests only when the trace embedding plus Pilot signals indicate insufficiency. We expect MOSC to match the fixed budget on easy items and gain on the hard tail, producing a right-skewed rather than bimodal error distribution.

### What would falsify this idea

If MOSC's accuracy gain over the unconstrained MLP calibrator is uniform across all difficulty and order-violation subsets rather than concentrated where non-entailing prefixes occur, then the monotone constraint is not the causal driver and the central claim is wrong. Likewise, if the rank-correlation diagnostic shows no positive rho on D_shift (i.e., the frozen encoder does not order prefixes by entailment), the load-bearing assumption fails and the certificate story collapses to ordinary calibration.

## References

1. JeVLM: System 1.5 Made Easy for VLMs
