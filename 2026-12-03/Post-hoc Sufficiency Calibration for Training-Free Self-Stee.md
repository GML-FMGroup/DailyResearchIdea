# Post-hoc Sufficiency Calibration for Training-Free Self-Steering VLMs

## Motivation

Training-free self-steering controllers such as JeVLM's Pilot assume a frozen VLM can reliably decide when to stop chain-of-thought and how much visual evidence suffices, yet the abstract reports no verifier, no calibrated confidence, and no failure analysis, so premature truncation is undetectable and uncorrectable. This is a meta-level problem: across training-free System-1.5 controllers (JeVLM) and even trained slow-thinking pipelines (SOPHIA, CoS), the controller's stopping and evidence-selection decisions are never coupled to any post-hoc sufficiency signal, so 'enough reasoning' remains an unvalidated self-report rather than a measurable property of the delivered trace.

## Key Insight

A frozen VLM's Pilot decisions become externally checkable without retraining because truncation-induced answer flips under minimal evidence re-exposure form a monotone, per-instance sufficiency statistic that a held-out threshold calibration can act on, turning an unverifiable self-report into a measurable stopping invariant.

## Method

**What it is.** We introduce **POSE** (Post-hoc Outcome-and-process Sufficiency Estimator), a training-free calibration wrapper around a frozen JeVLM-style System-1.5 VLM. Inputs: the Pilot's stopping decision at step *t*, the Jet CoT prefix and selected visual evidence, and the final answer. Outputs: a per-instance sufficiency score *s*, a binary flag `premature`, and an updated Pilot stopping threshold τ that is persisted across queries without touching VLM weights.

**Load-bearing assumption (stated explicitly).** POSE assumes that an answer flip induced by minimal evidence re-exposure (one extra visual crop, or removing k=2 CoT steps) is a monotone, per-instance sufficiency statistic — i.e., that the frozen VLM's answer is stable under such perturbations exactly when the delivered trace was sufficient, so that flip counts can be thresholded into a valid 'premature' flag. This assumption is load-bearing and is tested empirically via the prior-driven-flip control probe (Phase 1b) and the weight-sensitivity grid (Phase 4b).

**How it works.**

```pseudocode
# Called once per query after Pilot halts Jet at step t
POSE(query q, cot_prefix C_t, evidence E_t, answer a, frozen VLM M, threshold tau):
    # Phase 1: outcome probe (cheap, black-box)
    a_plus  = M.answer(q, C_t, E_t + delta_evidence)   # delta = 1 extra visual crop, no extra CoT
    a_minus = M.answer(q, C_t[: t - k], E_t)           # k = 2 CoT steps removed
    outcome_flip = 1[ a_plus != a ] + 1[ a_minus != a ] # in {0,1,2}

    # Phase 1b: prior-driven-flip control probe (semantically irrelevant perturbation)
    #   delta_irrelevant = a random crop of the same size as delta_evidence, drawn from a
    #   region outside the question's bounding box (e.g., image border), applied to E_t
    a_irrelevant = M.answer(q, C_t, E_t + delta_irrelevant)
    prior_flip = 1[ a_irrelevant != a ]                # in {0,1}
    outcome_flip_adj = max(0, outcome_flip - prior_flip) # subtract prior-driven instability

    # Phase 2: process probe (step-level, no PRM training)
    #   logit-margin drop at each CoT step under evidence ablation
    #   E_crit = evidence chunk with largest attention mass in Pilot's last decision
    margins = [ M.margin(q, C_t[:i], E_t) - M.margin(q, C_t[:i], E_t \\ E_crit) for i in 1..t ]
    process_drop = max(0, margins[t] - min(margins))

    # Phase 3: sufficiency score + flag
    s = w_o * (1 - outcome_flip_adj/2) - w_p * process_drop      # w_o=0.7, w_p=0.3 fixed
    premature = (s < tau)

    # Phase 4: threshold calibration (online, held-out buffer)
    buffer.push(s, a, gold_if_available)   # gold only on a 5% held-out slice
    if buffer.full():
        tau = quantile(buffer.s | buffer.correct, 0.10)     # 10th pct of correct-answer scores

    # Phase 4b: weight-sensitivity grid (offline, once per evaluation run)
    #   For w_o in {0.5, 0.6, 0.7, 0.8, 0.9} and w_p = 1 - w_o, recompute s and report
    #   flagged/non-flagged accuracy separation; the default (0.7, 0.3) is retained
    #   only if separation is stable (max-min separation < 2 points) across the grid.

    return s, premature, tau
```

If `premature`, the wrapper re-invokes Jet for up to `r=2` additional reasoning steps with the extra evidence, then re-scores once; the persisted τ is updated only from the held-out buffer, never from the current query's own outcome.

**Why this design.** We chose a black-box evidence-ablation probe over a trained process reward model (as in CoS) because the frozen-VLM constraint forbids gradient updates, accepting that the probe is noisier and requires a held-out calibration slice. We chose a monotone sufficiency score combining outcome-flip and process-drop over a learned independence head because outcome and process signals are operationally coupled on the same trace and a learned head would be unidentifiable; the additive score instead makes the coupling explicit and auditable. We chose an online quantile threshold over a fixed confidence cutoff because log-prob calibration for task correctness is known to be unreliable (the anti-pattern that sinks confidence-gated controllers), accepting that τ drifts with distribution shift and needs periodic refresh. Crucially, a domain expert would not describe POSE as a variant of JeVLM: JeVLM supplies the Pilot/Jet interleaving but no sufficiency signal, whereas POSE adds an external post-hoc invariant that JeVLM lacks by construction.

**Why it measures what we claim.** The outcome-flip count measures *answer sufficiency* because it assumes that if the truncated trace were sufficient, minimal evidence re-exposure would not change the answer; this assumption fails when the answer is guessable from priors, in which case the flip reflects answer instability rather than reasoning sufficiency. The prior-driven-flip control probe (Phase 1b) measures *prior-driven answer instability* because it assumes that a semantically irrelevant perturbation (a random crop outside the question's bounding box) should not change the answer if the trace is sufficient; this fails when the model is unstable to any visual change, in which case the control flip rate estimates the base rate of non-diagnostic flips and is subtracted from the outcome-flip count. The process-drop quantity measures *reasoning-step necessity* because it assumes that a CoT step whose logit margin collapses under critical-evidence ablation was load-bearing; this fails when the critical evidence is redundant with the question text, in which case the drop reflects ablation nuisance rather than step necessity. The calibrated τ measures *population-level sufficiency* because it assumes the held-out correct-answer score distribution is representative; this fails under label shift, in which case τ reflects the buffer's class balance rather than a true sufficiency boundary.

## Contribution

['POSE, a training-free post-hoc sufficiency calibration wrapper that equips any frozen System-1.5 VLM controller with an external outcome-and-process sufficiency score and a persisted stopping threshold.', 'A monotone sufficiency statistic built from paired evidence-ablation and CoT-truncation probes that is auditable per instance, in contrast to unverified self-reported stopping in training-free controllers.', 'An empirical design principle: sufficiency can be operationalized as a held-out quantile of a coupled outcome/process score without any process-reward-model training, enabling detection of premature truncation in frozen VLMs.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | MathVista + MathVision (hard subset) | Reasoning-heavy, answer-checkable, known VLM failure zone |
| Primary metric | Accuracy on premature-flagged vs. non-flagged split | Directly isolates whether sufficiency signal is diagnostic |
| Baseline | Frozen JeVLM (no POSE) | Tests whether the wrapper adds anything to the base interleaving |
| Baseline | Fixed-threshold confidence gate on Pilot | Tests whether online quantile beats a fixed cutoff |
| Baseline | Always-extend Jet (r=2 forced) | Tests whether selective extension beats blanket extension |
| Baseline | JeVLM Pilot internal confidence (no POSE) | Tests whether POSE captures signal Pilot confidence misses |
| Baseline | CoS-style trained PRM (frozen VLM, PRM scores trace) | Tests whether training-free probe matches trained process reward |
| Ablation-of-ours | POSE with process_drop term removed (outcome-only) | Tests whether process signal contributes beyond outcome flip |
| Ablation-of-ours | POSE with prior-driven-flip control probe removed | Tests whether control probe reduces false flags |
| Ablation-of-ours | POSE with weight grid (w_o, w_p) sensitivity | Tests whether flagged/non-flagged separation is stable across weights |

### Why this setup validates the claim

The central claim is that POSE's post-hoc sufficiency score is diagnostic of premature Pilot halting, and that acting on it recovers accuracy on instances where Jet stopped too early. The frozen JeVLM baseline tests the base rate: if POSE's flagged subset shows no accuracy deficit relative to the non-flagged subset under this baseline, the sufficiency signal is measuring nothing. The fixed-threshold baseline tests the calibration sub-claim: a fixed confidence cutoff should over-extend on easy items and under-extend on hard ones, so POSE's online quantile should show a wider flagged/non-flagged accuracy gap precisely on the hard MathVision subset. The always-extend baseline tests the selectivity sub-claim: if blanket extension matches POSE's accuracy, POSE's value is not in deciding *when* to extend. The JeVLM Pilot internal confidence baseline tests whether POSE's evidence-ablation flips capture signal that the Pilot's own confidence misses, directly addressing the load-bearing assumption that confidence is an unreliable sufficiency proxy. The CoS-style trained PRM baseline tests whether the training-free probe matches a trained process reward model, establishing that POSE is not merely re-deriving PRM signal. The outcome-only ablation tests whether the process-drop term carries independent signal or is decorative. The prior-driven-flip control probe ablation tests whether subtracting the base rate of semantically irrelevant flips reduces false flags, directly validating the load-bearing assumption. The weight-sensitivity grid tests whether the flagged/non-flagged separation is stable across (w_o, w_p) values, ensuring the fixed weights are not cherry-picked. Accuracy on the flagged-vs-non-flagged split is the right metric because it is the only one that directly measures whether the score partitions instances by reasoning sufficiency rather than by difficulty or answer priors.

### Expected outcome and causal chain

**vs. Frozen JeVLM (no POSE)** — On a case where Pilot halts after two CoT steps on a multi-step geometry problem whose diagram requires a second visual crop, the baseline commits to an answer derived from the first crop and a truncated trace, producing a wrong numeric answer with high confidence because it has no post-hoc check that the trace was sufficient. Our method runs the outcome probe, sees the answer flip under one extra crop, sets `premature=True`, and re-invokes Jet with the additional evidence. We expect a noticeable accuracy gap on the flagged subset (roughly a several-point deficit for the baseline versus POSE) and near-parity on the non-flagged subset, with the gap concentrated on MathVision-style multi-step items.

**vs. Fixed-threshold confidence gate** — On a case where the model's log-prob is poorly calibrated for the task (e.g., an easy-looking arithmetic word problem where the model is confidently wrong), the fixed cutoff fails to flag the instance because the confidence is above threshold despite the trace being insufficient, so the wrong answer passes through. Our method instead ignores raw confidence and scores via evidence-ablation flips, which are sensitive to answer instability rather than surface confidence. We expect POSE to flag a larger fraction of the baseline's confidently-wrong items on the hard subset, yielding a wider flagged/non-flagged accuracy separation and fewer false extensions on the easy subset.

**vs. Always-extend Jet (r=2 forced)** — On a case where Pilot correctly halted early on a simple recognition question, the always-extend baseline burns two extra reasoning steps, occasionally introducing a distractor-driven drift that flips a correct answer to incorrect, because it has no signal for when extension is unnecessary. Our method instead leaves non-flagged instances untouched and extends only flagged ones, so we expect parity on the easy subset and a modest accuracy advantage on the hard subset, with the always-extend baseline showing a small but visible degradation on items where extra CoT invites hallucinated intermediate steps.

**vs. JeVLM Pilot internal confidence (no POSE)** — On a case where the Pilot's internal confidence is high but the trace is truncated (e.g., a multi-step problem where the first crop suffices for a superficial answer), the Pilot confidence baseline fails to flag the instance because its confidence is not calibrated to trace sufficiency. Our method's evidence-ablation flips are sensitive to answer instability under minimal re-exposure, so we expect POSE to flag a larger fraction of the Pilot-confidence baseline's confidently-wrong items, yielding a wider flagged/non-flagged accuracy separation on the hard subset.

**vs. CoS-style trained PRM (frozen VLM, PRM scores trace)** — On a case where the trained PRM assigns high step-level reward to a truncated trace because it was trained on similar patterns, the PRM baseline fails to flag the instance, whereas POSE's black-box evidence-ablation probe detects the answer flip. We expect POSE to achieve comparable or slightly lower flagged/non-flagged separation than the trained PRM on in-distribution items, but to match or exceed it on out-of-distribution hard MathVision items where the PRM's training distribution is less representative, demonstrating that the training-free probe captures signal without gradient updates.

**vs. POSE with process_drop term removed (outcome-only)** — On a case where the outcome probe is noisy (e.g., the answer flips under irrelevant perturbation), the outcome-only ablation produces a false flag, whereas the full POSE's process-drop term provides a second signal that reduces false flags. We expect the full POSE to show a wider flagged/non-flagged accuracy separation than the outcome-only ablation, particularly on items where the prior-driven-flip control probe indicates high instability.

**vs. POSE with prior-driven-flip control probe removed** — On a case where the model is unstable to any visual perturbation (high prior-driven flip rate), the version without the control probe over-flags instances, leading to unnecessary extensions and potential accuracy degradation on easy items. We expect the full POSE with the control probe to reduce false extensions and improve accuracy on the easy subset while maintaining the flagged/non-flagged separation on the hard subset.

**vs. POSE with weight grid (w_o, w_p) sensitivity** — On a case where the default weights (0.7, 0.3) are suboptimal, the weight grid reveals whether the flagged/non-flagged separation is stable across a range of weights. We expect the separation to be stable (max-min separation < 2 points) across the grid, confirming that the fixed weights are not cherry-picked and that the additive score is robust.

### What would falsify this idea

If the flagged and non-flagged subsets show statistically indistinguishable accuracy under the frozen JeVLM baseline — i.e., POSE's sufficiency score does not partition instances by correctness — then the central diagnostic claim is wrong, regardless of any downstream accuracy gain from extension. A second falsifier: if the outcome-only ablation matches the full POSE score's flagged/non-flagged separation, the process-drop term is not carrying independent signal and the two-signal design is unjustified. A third falsifier: if the prior-driven-flip control probe does not reduce false flags (i.e., the control-probe ablation shows no difference in flagged/non-flagged separation), then the load-bearing assumption that prior-driven instability can be subtracted is not supported.

## References

1. JeVLM: System 1.5 Made Easy for VLMs
