# Shift-Calibrated Routing for Fast-Slow GUI Agents

## Motivation

SkyCUA's fast-slow collaboration reduces latency by routing difficult steps to a frozen slow model, but the abstract leaves the routing decision unspecified and provides no calibrated correctness signal for the fast action slot, so fast-path acceptance is not guaranteed to track true action correctness under unseen platforms or dynamic interfaces. The root cause is structural: distilling the slow teacher's pre-action hidden state transfers a representation, not a calibrated probability that the fast click is correct, and raw hidden-state magnitude is not invariant to distribution shift. Across GUI-agent work such as SpiritSight and OS-Atlas, grounding and generalization are the dominant bottlenecks, making an uncalibrated fast-path gate a direct threat to reliability exactly where the agent is least familiar.

## Key Insight

A held-out cross-platform and dynamic-interface calibration set, combined with a distribution-shift-aware calibration loss and threshold selection that maximizes monotone acceptance on those slices, turns the fast action slot's correctness probability into a gateable signal whose acceptance is monotone in true correctness even under platform shift, because the calibration objective explicitly penalizes shift-induced overconfidence rather than trusting raw hidden-state magnitude.

## Method

## FARA: Fast-Action Reliability-Aware Routing

**(A) What it is.** FARA augments SkyCUA's fast action slot with a dedicated correctness-calibration head `c_theta(h_fast, x_shift)` that maps the distilled fast-slot hidden state plus a shift descriptor to a scalar probability that the fast click is correct; its output gates whether the frozen slow model is invoked. Inputs: screenshot, task instruction, fast-slot hidden state, platform/interface metadata. Outputs: fast click action, calibrated correctness probability `p_cal`, and a binary route decision `accept_fast`.

**Load-bearing assumption (stated explicitly).** FARA assumes that a correctness-calibration head trained on labeled `(h_fast, deterministic shift-descriptor)` pairs from held-out cross-platform and dynamic-interface slices yields a probability that remains calibrated and monotone in true click correctness on unseen deployment platforms whose shift-descriptor values and interface dynamics were not represented in the calibration set. This assumption is load-bearing because the gate's acceptance decision is only trustworthy if `p_cal` tracks true correctness under shift; it is unverified because the shift descriptor is a fixed, coarse vector (platform one-hot, UI-density bucket, temporal-delta bucket), so an unseen platform maps to an out-of-vocabulary one-hot and the head must extrapolate. The method therefore treats the calibrated probability as valid only inside the calibrated support and falls back to escalation outside it (see step 7 below).

**(B) How it works.**

```pseudocode
# Training (after SkyCUA distillation has produced the fast action slot)
1. Collect calibration pairs (screenshot s, instruction u, fast click a_f, label y in {0,1})
   where y = 1 iff a_f matches the ground-truth click on the benchmark's success criterion.
   Include in-distribution (ID) and held-out cross-platform / dynamic-interface slices (OOD).
   Pre-registered calibration budget: 200 tasks per slice (ID, macOSWorld, GUI-World),
   ~600 tasks total; each task contributes one labeled pair per step.
2. Fit shift descriptor d(s) = [platform one-hot (vocabulary = platforms seen in calibration),
   UI-density bucket (5 quantile bins of element count per screenshot),
   temporal-delta bucket (4 quantile bins of screenshot-to-screenshot change magnitude)]
   (fixed, deterministic; no learned encoder). Unseen platforms map to an all-zero one-hot
   plus an explicit out-of-vocabulary flag bit.
3. Train calibration head c_theta(h_fast, d) — 2-layer MLP, hidden=256, GeLU, dropout=0.1,
   input dim = dim(h_fast) + dim(d) — with loss:
   L = BCE(c_theta(h_fast, d), y)
       + lambda_shift * E_OOD[ (c_theta(h_fast, d) - y)^2 * w_shift(s) ]   # w_shift = 1 / (1 + density_ratio_estimate)
       + lambda_mono * max(0, margin - (c_theta(h_fast, d) - c_theta(h_fast', d)) * (y - y'))  # pairwise monotonicity hinge
   with lambda_shift = 0.5, lambda_mono = 0.25, margin = 0.1.
   Density-ratio estimate: logistic classifier on (screenshot embedding, d) trained to separate
   ID vs OOD calibration pairs, 5-fold cross-fit; w_shift clipped to [0.1, 1.0].
   Optimizer: AdamW, lr=1e-4, weight decay=0.01, batch size=64, 20 epochs, early stop on
   held-out OOD BCE. Head has ~0.3M parameters; training cost ~2 GPU-hours on one A100.
4. Threshold selection on held-out cross-platform and dynamic-interface slices:
   tau* = argmax_tau  AUROC_monotone(tau)  s.t.  FPR_OOD(tau) <= 0.10
   where AUROC_monotone(tau) = P(c_theta(h_fast, d) > tau | y=1) - P(c_theta(h_fast, d) > tau | y=0)
   evaluated on the held-out OOD slices only; tie-break by lowest expected slow-model invocation rate.
   tau* is selected on a 50/50 split of the OOD slices (selection half) and reported on the
   held-out half; FPR_OOD is estimated with a Wilson 95% interval and the constraint is applied
   to the upper bound.

# Inference (per step)
5. h_fast, a_f = fast_slot(s, u)                      # SkyCUA fast policy, one forward pass
6. p_cal = c_theta(h_fast, d(s))
7. if p_cal >= tau* and d(s) is within calibrated support:  return a_f   # fast path accepted
   else:              return slow_model(s, u)       # frozen slow model acts and leaves short plan
   # 'within calibrated support' = platform one-hot is in the calibration vocabulary AND
   # UI-density and temporal-delta buckets are within the calibration quantile range;
   # otherwise the gate degrades to 'always escalate' rather than to silent overconfidence.
```

**(C) Why this design.** We chose a dedicated correctness head over reusing the fast slot's action logits because the distilled hidden state was optimized to predict clicks, not to encode correctness probability, and reusing logits would conflate action likelihood with correctness; the cost is a small extra head and a labeled correctness set. We chose a deterministic shift descriptor over a learned domain classifier because a learned classifier can overfit to the calibration platforms and produce spurious shift estimates; the cost is coarser shift resolution. We chose a pairwise monotonicity hinge over a pure post-hoc temperature-scaling calibration because temperature scaling cannot enforce that acceptance is monotone in correctness across slices; the cost is a non-convex training objective requiring careful margin selection. We chose threshold selection constrained by OOD false-positive rate over maximizing overall accuracy because the routing decision must be conservative on unseen platforms; the cost is a higher slow-model invocation rate on familiar platforms. This is not a variant of standard confidence-thresholded cascades (e.g., logit-based abstention) because the gate is trained and thresholded explicitly on held-out shift slices with a monotonicity constraint, rather than derived from raw model confidence.

**(D) Why it measures what we claim.** The calibrated probability `p_cal = c_theta(h_fast, d)` measures the probability that the fast click is correct because the BCE term on labeled correctness pairs makes `c_theta` an estimator of `P(y=1 | h_fast, d)` under the assumption that the calibration distribution covers the deployment shift; this assumption fails when an unseen platform induces a shift descriptor value not represented in calibration, in which case `p_cal` reflects extrapolated head behavior rather than true correctness probability. The shift-weighted OOD term measures distribution-shift-aware calibration because `w_shift` down-weights slices with high density ratio, under the assumption that density-ratio estimation identifies the shift; this assumption fails when the density ratio is misestimated on small OOD slices, in which case the loss reflects noisy reweighting rather than true shift severity. The monotonicity hinge measures the invariant that fast-path acceptance is monotone in true action correctness because pairwise labels `(y - y')` directly encode correctness ordering, under the assumption that labeled pairs span the correctness range; this assumption fails when calibration pairs are dominated by easy correct clicks, in which case the hinge enforces monotonicity only on a narrow correctness band. The threshold `tau*` measures a shift-robust acceptance rule because it is selected on held-out OOD slices with an FPR constraint, under the assumption that held-out OOD slices are representative of deployment shift; this assumption fails when deployment shift is qualitatively different from the held-out slices, in which case `tau*` reflects calibration-slice difficulty rather than deployment reliability. The calibrated-support check in step 7 measures whether the deployment input lies inside the region where the calibration assumption holds, because it compares the deterministic shift descriptor against the calibration vocabulary and quantile range, under the assumption that the descriptor captures the relevant shift axes; this assumption fails when an unseen platform shares descriptor values with calibration platforms despite different GUI patterns, in which case the check passes and the gate relies on the extrapolated `p_cal` rather than escalating.

**Proxy-to-concept validation (diagnostics).** To check that `w_shift` measures deployment shift severity, we compute the Spearman correlation between `w_shift` and the observed OOD success-rate degradation across platform slices; to check that the monotonicity hinge measures correctness ordering, we compute the Spearman correlation between the hinge value and empirical AUROC on held-out slices. These are reported as diagnostics, not as guarantees.

## Contribution

["FARA, a calibrated correctness-routing head for SkyCUA's fast action slot that combines a shift descriptor, a distribution-shift-aware calibration loss, and a pairwise monotonicity hinge to produce a gateable correctness probability.", 'A threshold-selection procedure on held-out cross-platform and dynamic-interface slices that enforces an OOD false-positive constraint and maximizes monotone acceptance, yielding a design principle for shift-robust fast-slow routing in GUI agents.', 'A calibration protocol and evaluation slices (cross-platform and dynamic-interface held-out sets) for measuring monotonicity of fast-path acceptance with respect to true action correctness.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | SkyCUA task suite plus held-out macOSWorld and GUI-World slices, pre-registered at 200 tasks per slice | Matches baseline tasks and adds shift slices |
| Primary metric | Success rate at matched slow-model invocation budget | Separates reliability gains from extra compute |
| Secondary metric | False-accept rate on held-out OOD slices at matched invocation budget | Directly measures the gate's shift failure mode |
| Baseline | SkyCUA native reasoning | Tests whether explicit reasoning is needed for reliability |
| Baseline | SkyCUA fast-only | Tests whether routing recovers reliability lost by speed |
| Baseline | Logit-confidence threshold cascade | Tests whether calibration and shift-awareness matter |
| Baseline | Post-hoc temperature-scaled logit cascade | Isolates calibration from shift-aware gating |
| Baseline | Learned domain-classifier gate | Isolates deterministic descriptor from learned shift estimate |
| Ablation-of-ours | FARA without shift descriptor and OOD threshold constraint | Isolates the contribution of shift-aware gating |
| Ablation-of-ours | FARA without monotonicity hinge | Isolates the contribution of the pairwise ordering constraint |
| Ablation-of-ours | FARA without calibrated-support check | Isolates the contribution of the fallback-to-escalate rule |

**Power analysis.** With 200 tasks per slice and a baseline OOD false-accept rate of 0.20, detecting a reduction to 0.10 at α=0.05 and power 0.80 requires ~200 labeled steps per slice (two-proportion test); the pre-registered 200-task budget is therefore the minimum defensible slice size, and we report the achieved Wilson 95% interval on every FPR estimate.

### Why this setup validates the claim

The central claim is that a dedicated, shift-aware correctness head can route fast clicks more reliably than either always reasoning, always acting fast, or thresholding raw action confidence. SkyCUA native reasoning tests the accuracy ceiling that routing must approach; SkyCUA fast-only tests the latency-oriented failure mode that routing must repair; the logit-confidence cascade tests whether our calibration and OOD-constrained threshold add anything beyond ordinary confidence abstention. The post-hoc temperature-scaled cascade and the learned domain-classifier gate are added head-to-head comparisons on the same held-out OOD slices, so the exact delta in false-accept rate at matched invocation budget isolates what the monotonicity hinge and deterministic shift descriptor uniquely contribute beyond standard selective prediction. The ablation removes the shift descriptor and OOD threshold constraint, so any advantage it loses is attributable to shift-aware gating rather than to the extra head alone; the hinge and support-check ablations isolate the remaining two components. Success rate at a matched slow-model invocation budget is the right primary metric because it prevents the method from winning merely by escalating more often; the predicted effect is a reliability gain concentrated on shifted or dynamic-interface slices, not a uniform improvement. The secondary false-accept metric is the direct operationalization of the gate's shift failure mode, and the pre-registered slice size bounds the experimental budget.

### Expected outcome and causal chain

**vs. SkyCUA native reasoning** — On a case where a dynamic interface changes between screenshot and click, native reasoning produces a correct click but pays a full rationale-generation delay before every action. Our method instead accepts the distilled fast click when the calibration head is confident, reserving the slow model for genuinely uncertain steps. Because the fast slot was trained to predict actions while the calibration head separately estimates correctness, we expect comparable task success on these cases with a large reduction in per-step latency, and parity or a small advantage on multi-step tasks where the slow model is still invoked for hard steps.

**vs. SkyCUA fast-only** — On a case where a cross-platform interface has unfamiliar widget density, the fast-only policy produces a misgrounded click because its distilled action slot was optimized for click prediction, not correctness estimation, and has no mechanism to abstain. Our method instead detects low calibrated correctness for that hidden state and shift descriptor, routes to the frozen slow model, and lets it act and leave a short plan. We expect a noticeable success-rate gap on held-out cross-platform and dynamic-interface slices, with near-parity on familiar in-distribution slices where the fast path is accepted.

**vs. Logit-confidence threshold cascade** — On a case where the fast policy is confidently wrong on an unseen platform, the logit-threshold cascade accepts the wrong click because raw action likelihood conflates fluency with correctness and its threshold is tuned on in-distribution data. Our method instead uses a correctness-trained head plus an OOD-constrained threshold, so it rejects that click and escalates. We expect fewer false accepts on shifted slices and a higher success rate at the same invocation budget, while the two methods behave similarly on in-distribution slices.

**vs. Post-hoc temperature-scaled logit cascade** — On a case where the fast policy is confidently wrong on an unseen platform, temperature scaling fitted on in-distribution data leaves the shifted logit overconfident because the scaling factor does not transfer under covariate shift. Our method instead trains the correctness head on labeled OOD pairs and selects `tau*` under an OOD FPR constraint, so the shifted click is rejected. We expect a lower false-accept rate on held-out OOD slices at matched invocation budget, with similar behavior on in-distribution slices; the delta isolates the contribution of shift-aware calibration over post-hoc scaling.

**vs. Learned domain-classifier gate** — On a case where the calibration platforms are few, a learned domain classifier can overfit to them and assign spurious shift estimates to unseen platforms. Our method instead uses a fixed deterministic descriptor with an explicit out-of-vocabulary flag and a calibrated-support check that forces escalation outside the calibration vocabulary. We expect the learned-classifier gate to show higher variance in false-accept rate across OOD slices and our method to be more stable, with the delta isolating the deterministic descriptor's contribution.

### What would falsify this idea

If FARA's gain over the logit-confidence cascade is uniform across in-distribution and shifted slices rather than concentrated on the cross-platform and dynamic-interface slices where the predicted failure mode occurs, then the calibration head is not providing shift-aware reliability and the central claim is wrong. Likewise, if the ablation without the shift descriptor and OOD threshold constraint matches FARA on those slices, the proposed mechanism is not doing the work; and if the diagnostic correlations between `w_shift` and observed OOD degradation, or between the hinge value and empirical AUROC, are near zero, the proxy-to-concept links are unsupported.

## References

1. SkyCUA: Towards Real-Time Computer-Use Agents
