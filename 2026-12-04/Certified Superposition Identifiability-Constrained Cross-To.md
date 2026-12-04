# Certified Superposition: Identifiability-Constrained Cross-Token Feedback for Recurloop Transformers

## Motivation

Parameter-efficient architectures that reuse weights — Recurloop's depth/token superposition, MoE sparsity, and recurrent routers — all assign hidden computation to implicit routing decisions (which carried-history state fuses with which token, which expert a token reaches) without any guarantee that the efficiency-optimal assignment is uniquely determined by the parameter-budget objective rather than by initialization or the training schedule. Recurloop specifically reports that naive single-stream composition trails a plain Looped baseline at matched compute and is rescued only by hand-designed components (asymmetric two-stream multiplexing, gated RMS-rescaled feedback, periodic multi-pass schedule), which is the signature of an under-determined assignment: the optimizer finds *a* superposition, not *the* budget-optimal one. The same unidentifiability recurs in the MoE branch, where RMoE's layerwise recurrent router learns cross-layer routing dependencies with no certificate that the learned assignment is the constrained optimum. The field therefore cannot tell whether reported efficiency gains reflect the parameter-budget objective or incidental optimization artifacts.

## Key Insight

The cross-token feedback state in Recurloop is mathematically an implicit routing assignment whose budget-optimal value is unique precisely when the superposition operator's Jacobian with respect to the feedback state satisfies a rank/curvature condition, so that condition can be imposed as a training-time constraint and checked at inference rather than left to initialization.

## Method

**What it is.** Certified Superposition (CS-Recurloop) augments the Recurloop Transformer with a constrained-optimization objective over its cross-token feedback pathway: the carried-history state `h_t` is treated as an implicit routing assignment `R(h_t)` over the token's fused representation, and training enforces a certificate — a strict rank/curvature condition on the superposition Jacobian — that the assignment is the unique minimizer of the parameter-budget objective at the current scale.

**Load-bearing assumption (stated explicitly).** The certificate is valid under the assumption that the task loss is locally strongly convex in the feedback state `h_t` with modulus bounded below by `eps`, and that the evaluated point is near-stationary. Under this assumption, `sigma_min(J_t) >= r_min` implies local uniqueness of the budget-optimal assignment. This assumption fails when the feedback state lies in a near-degenerate region (early training or saturated gate `g`), in which case `sigma_min(J_t)` reflects local flatness rather than genuine non-uniqueness. We therefore report the fraction of tokens in this failure regime per training step as a diagnostic (see step 7).

**How it works.**

```pseudocode
Inputs: Recurloop backbone with shared layers W, feedback gate g, two-stream multiplexer M
        parameter budget B (non-embedding params), token batch, periodic multi-pass schedule S
Hyperparams: lambda_cert = 0.1, rank floor r_min = d/4, curvature eps = 1e-3, warmup = 5k steps
             probe batch = 256 tokens, certificate interval = 50 steps
             Hessian estimator = Hutchinson with 8 Rademacher probes
             failure-regime threshold: gate saturation g > 0.99 or training step < warmup

for each training step:
  # 1. Forward through Recurloop with cross-token feedback
  h_t   = M(token_stream_t, carried_history_{t-1})       # two-stream fusion
  f_t   = g * RMS_rescale(W_loop(h_t))                    # gated RMS feedback
  y_t   = head(f_t)

  # 2. Extract the implicit routing assignment and its Jacobian
  R_t   = softmax(W_route @ h_t)                          # assignment over fusion slots
  J_t   = d f_t / d h_t                                   # superposition Jacobian (per token)

  # 3. Certificate terms (computed on a 256-token probe batch every 50 steps)
  L_rank  = relu(r_min - sigma_min(J_t))                 # rank floor on smallest singular value
  L_curv  = relu(eps - lambda_min(Hessian_{h}(L_task)))  # strict convexity in feedback state
  L_cert  = L_rank + L_curv

  # 4. Budget-constrained task loss
  L_task  = cross_entropy(y_t, target)
  L_budget= relu(param_count(active) - B)                # hard parameter-budget penalty
  L       = L_task + L_budget + lambda_cert * L_cert

  # 5. Periodic multi-pass schedule S applied as in Recurloop baseline
  if step % S.interval == 0: apply multi-pass over shared layers

  # 6. Inference-time certificate check
  if sigma_min(J_t) < r_min: flag assignment as non-identifiable (fall back to single-pass)

  # 7. Failure-regime diagnostic (reported every step, no gradient)
  frac_fail = mean( (g > 0.99) OR (step < warmup) ) over probe batch
  log frac_fail alongside L_cert
```

**Why this design.** We chose a *hard singular-value floor* on the superposition Jacobian over a learned regularizer head because the identifiability question is about the geometry of the superposition operator itself, not about a statistical property a head could learn; the cost is that sigma_min computation is expensive and we subsample to a 256-token probe batch every 50 steps, accepting noisier certificate estimates. We chose to bind the certificate to the *parameter budget B* explicitly rather than to a generic sparsity penalty because the research question is whether the efficiency-optimal assignment is determined by the budget — a generic L1 penalty (as in standard MoE load-balancing, e.g. the routers studied by RMoE) does not tie the assignment to B and would not answer it; the cost is that B must be specified per scale, so cross-scale transfer requires re-certification. We chose to keep Recurloop's asymmetric two-stream multiplexing and gated RMS feedback *unchanged* rather than replacing them, because those components define the superposition operator whose identifiability we are certifying — replacing them would change the object of study; the cost is that our method inherits Recurloop's 1.3B-scale empirical envelope. A domain expert would not describe this as "Recurloop + a regularizer": Recurloop's own ablations show that naive composition *trails* a plain Looped baseline and is rescued only by hand-tuned components, which is exactly the symptom of an under-determined assignment — our contribution is a certificate that *diagnoses and constrains* that under-determination, not another component in the same hand-tuning loop.

**Why it measures what we claim.** The quantity `sigma_min(J_t)`, the smallest singular value of the superposition Jacobian, measures *identifiability of the budget-optimal routing assignment* because the assumption that the task loss is locally strongly convex in the feedback state with modulus bounded below by `eps` makes the assignment a unique minimizer; this assumption fails when the feedback state lies in a near-degenerate region of the loss landscape (e.g. early training or saturated gate `g`), in which case `sigma_min(J_t)` reflects local flatness rather than genuine non-uniqueness. The quantity `L_budget = relu(param_count(active) - B)` measures *adherence to the parameter-budget objective* because the assumption that active parameter count is a faithful proxy for the budget constraint makes the penalty equivalent to the constraint; this assumption fails when the periodic multi-pass schedule `S` activates extra shared-layer passes not counted in `param_count`, in which case the penalty reflects nominal rather than effective budget. The quantity `L_curv`, the smallest Hessian eigenvalue of the task loss in the feedback state, measures *strict convexity of the superposition objective* because the assumption that the Hessian is evaluated at a stationary point makes local curvature equivalent to global uniqueness on the basin; this assumption fails away from stationarity, in which case `L_curv` reflects transient optimization geometry rather than the certified optimum. The quantity `frac_fail`, the fraction of probe tokens in the failure regime (gate saturation `g > 0.99` or step < warmup), measures *the prevalence of the assumption-violating regime* because the assumption that the certificate is valid only outside this regime makes `frac_fail` a direct index of where the certificate's guarantee does not apply; this assumption fails when the gate saturates transiently but recovers, in which case `frac_fail` overcounts tokens that are not persistently non-identifiable.

## Contribution

(1) A constrained-optimization formulation, Certified Superposition, that treats Recurloop's cross-token feedback state as an implicit routing assignment and imposes a rank/curvature certificate (singular-value floor plus local strong-convexity floor) tying the assignment to the parameter budget. (2) An inference-time certificate check that flags non-identifiable assignments and falls back to single-pass computation, turning the identifiability question into an operational diagnostic rather than a post-hoc analysis. (3) A design principle: the efficiency gains reported by weight-reuse architectures are attributable to the budget-optimal assignment only when the superposition Jacobian's smallest singular value exceeds a scale-dependent floor, which we operationalize as a measurable per-token quantity.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Long-context autoregressive LM corpus, fixed token budget | Cross-token feedback only matters over carried history |
| Primary metric | FLOPs-to-target-loss ratio at matched params | Directly measures efficiency-optimality of the assignment |
| Baseline | Standard Transformer, matched params/FLOPs | Isolates whether superposition helps at all |
| Baseline | Plain Looped baseline, matched compute | Tests whether naive superposition suffers under-determination |
| Baseline | Recurloop Transformer (uncertified) | Isolates the certificate's contribution over the backbone |
| Ablation-of-ours | CS-Recurloop without L_rank certificate term | Tests whether the rank floor drives identifiability gains |
| Ablation-of-ours | CS-Recurloop without L_curv term | Tests whether curvature term contributes beyond rank floor |
| Diagnostic | `frac_fail` per training step (gate saturation or warmup) | Tests predicted gain concentration on failure regime |

### Why this setup validates the claim

The central claim is that the budget-optimal cross-token routing assignment is *under-determined* in Recurloop and that a Jacobian certificate makes it identifiable, yielding efficiency gains concentrated where under-determination bites. The Standard Transformer baseline tests the weak sub-claim that superposition helps at all; if we do not beat it, the certificate is moot. The Plain Looped baseline tests the diagnostic sub-claim: Recurloop's own ablations show naive composition *trails* plain Looped, which we attribute to under-determination, so CS-Recurloop must beat plain Looped where Recurloop does not. The uncertified Recurloop baseline is the decisive comparison — it shares every architectural component (two-stream multiplexer, gated RMS feedback, multi-pass schedule) and differs only in the certificate, so any gap isolates the certificate's causal contribution. The L_rank ablation tests whether the singular-value floor, rather than the budget penalty or curvature term, is the operative mechanism; the L_curv ablation tests whether the curvature term adds anything beyond the rank floor. The `frac_fail` diagnostic directly tests the predicted concentration: if the certificate's gain is causal, it should be larger on steps with high `frac_fail`. FLOPs-to-target-loss at matched parameters is the right metric because the claim is about *efficiency-optimality of the assignment under a fixed budget*; raw loss or raw FLOPs alone cannot detect whether the assignment is budget-optimal, whereas their ratio directly indexes it. Together these form a falsifiable test: the claim predicts a specific ordering (CS-Recurloop > Recurloop > Plain Looped ≈ Standard on efficiency) plus concentration of gains on the predicted failure subsets.

### Expected outcome and causal chain

**vs. Plain Looped baseline** — On a case requiring long carried-history fusion across many tokens, the plain Looped baseline produces a representational conflict between token identity and carried history, collapsing the two streams into one and trailing at matched compute because it has no mechanism to keep the token pathway unperturbed. Our method instead preserves Recurloop's asymmetric two-stream multiplexing unchanged and adds a rank floor on the superposition Jacobian, so the carried-history assignment stays well-conditioned and the fusion does not degenerate. We expect a clear efficiency gap on long-history subsets and near-parity on short-history subsets, consistent with Recurloop's reported matched-compute advantage but amplified where the assignment would otherwise be under-determined.

**vs. Recurloop Transformer (uncertified)** — On a case where the gated feedback saturates early in training, the uncertified Recurloop produces a near-degenerate superposition Jacobian, so the routing assignment drifts toward a suboptimal token-expert combination and the model needs hand-tuned components to recover, because nothing constrains the geometry of the superposition operator. Our method instead penalizes small singular values of `J_t` via `L_rank`, forcing the assignment into the identifiable region, so the same instance converges to the budget-optimal fusion. We expect a modest but consistent efficiency gain over uncertified Recurloop, concentrated on the saturated-gate and early-training subsets (high `frac_fail`), with parity on well-conditioned subsets (low `frac_fail`).

**vs. Standard Transformer, matched params/FLOPs** — On a case at fixed parameter budget, the Standard Transformer produces no superposition at all, so it cannot reuse shared weights across depth or tokens and its efficiency is capped by the parameter count, because it has no cross-token feedback pathway to exploit. Our method instead certifies that the shared-weight reuse is budget-optimal, so it extracts more effective capacity per parameter. We expect CS-Recurloop to dominate the Standard Transformer on FLOPs-to-target-loss across the 113M–1.3B range, with the gap widening at larger scales where the budget constraint binds harder.

### What would falsify this idea

If CS-Recurloop's gain over uncertified Recurloop is uniform across subsets rather than concentrated on the predicted under-determination regimes (saturated gate, early training, long-history fusion), or if the `frac_fail` diagnostic does not correlate with the per-step certificate gain, then the certificate is not doing what we claim and the central identifiability mechanism is wrong. Likewise, if the L_rank ablation matches full CS-Recurloop, the singular-value floor is not the operative cause and the claim collapses to a generic regularizer.

## References

1. Recurloop Transformer: Superposition Across Depth and Tokens
