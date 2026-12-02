# Closed-Loop State-Edit Consistency for Multi-Turn Instruction Image Editing via Residual Verification

## Motivation

Multi-turn instruction-based image editors such as DOMINO translate a reviewed physical plan into spatial guidance for a frozen editor but never check whether the pixels actually realize the planned state deltas, so any divergence between predicted and realized physical state propagates silently and compounds across turns. The same structural gap recurs across the field: BPM measures modification-versus-preservation fidelity only post hoc, CAMILA filters infeasible instructions only pre hoc, and InsightEdit/AnyEdit improve instruction following only through data and conditioning, leaving no in-loop invariant tying a planned change to the realized change. The root cause is that planning, execution, and evaluation are separate stages with no shared quantity that both the planner's predicted deltas and the editor's actual deltas are compared against.

## Key Insight

Because the scene graph already predicts per-attribute physical state deltas in a space where the frozen editor's pixel output can be independently re-estimated, the residual between predicted and realized deltas is an observable, editor-agnostic signal that is zero exactly when the plan is faithfully executed, so it can drive CRA re-guidance without unfreezing or retraining the editor.

## Method

**What it is.** We introduce SECV (State-Edit Consistency Verifier), a training-free closed-loop wrapper around DOMINO's plan-then-execute pipeline. Its inputs are the reviewed plan (attribute update/preserve set), the current scene graph, and the editor output image; its output is either an accept decision or a corrected Consequence-to-Region Attention (CRA) spatial guidance map fed back to the frozen editor, iterated until the residual falls below a tolerance or a budget is exhausted.

**Load-bearing assumption (stated explicitly).** SECV assumes that a frozen, training-free attribute re-estimator (MLLM probe + segmentation) reading pixels can recover the same per-attribute physical state variables that the scene graph encodes, accurately enough that the residual between predicted and re-estimated deltas is dominated by true execution divergence rather than re-estimator noise, and that this residual is a usable directional gradient for CorrectCRA. This assumption is load-bearing: if the re-estimator is systematically biased on the physical/dependent attributes DOMINO targets (contact, support, occlusion, pose-dependent state), then the signed residual r becomes a biased control signal, and CorrectCRA can push guidance in the wrong direction, causing the loop to converge to a low residual that reflects the re-estimator's blind spots rather than faithful execution. We therefore calibrate the re-estimator and gate corrections by its measured noise floor, and we validate residual reduction against an independent physical-plausibility judge.

**How it works.**

```pseudocode
# Per turn t; frozen editor E; scene graph G_t; plan P_t from Forecaster+Sentinel
# Calibration (offline, once): on a held-out split of DOMINO-Bench with ground-truth
# scene-graph attribute states, measure per-attribute re-estimator noise floor sigma_a
# (std of ReEstimate error on unchanged attributes) and sign-confidence c_a in [0,1]
# (agreement of ensemble members on the sign of the delta).
SECV(G_t, P_t, E, tau=0.05, K=3, sigma_a, c_a):
    R_t = CRA(P_t)                       # spatial guidance map from reviewed plan
    I_t = E(I_{t-1}, instruction_t, R_t) # frozen editor output
    for k in 1..K:
        G_hat = ReEstimate(I_t)          # attribute-level state re-estimator on pixels
        d_pred = Delta(G_t, P_t)         # predicted delta per attribute in plan
        d_real = Delta(G_t, G_hat)       # realized delta per attribute
        r = Residual(d_pred, d_real)     # signed per-attribute mismatch vector
        # Gate: only correct attributes whose |r_a| exceeds the calibrated noise floor
        # and whose sign is confident; weight by sign-confidence.
        r_gated = [ r_a * c_a if |r_a| > 2*sigma_a else 0 for a in attributes ]
        if norm(r_gated) < tau: break
        R_t = CorrectCRA(R_t, r_gated)   # shift/rescale regions for mismatched attrs
        I_t = E(I_{t-1}, instruction_t, R_t)
    # preservation check on attributes marked 'preserve' in P_t, gated by sigma_a
    p = PreserveMismatch(G_t, G_hat, P_t, sigma_a)
    return I_t, G_hat, r, p
```

`ReEstimate` is a fixed, training-free attribute classifier/segmenter (frozen MLLM probe plus segmentation) that reads each attribute listed in the scene graph off the pixels. To obtain `sigma_a` and `c_a`, we run `ReEstimate` on a calibration split of DOMINO-Bench (see experiment) where ground-truth scene-graph attribute states are available; `sigma_a` is the standard deviation of the re-estimator's error on attributes that did not change between turns, and `c_a` is the fraction of an ensemble of three frozen MLLM probes (different prompts/temperatures) that agree on the sign of the delta. `Residual` is the L2 norm of the signed per-attribute difference vector between predicted and realized deltas. `CorrectCRA` inflates the CRA attention weight on regions whose realized delta undershoots the predicted delta and suppresses regions where a 'preserve' attribute drifted, using only the gated residual `r_gated` so that corrections are applied only where the residual exceeds the re-estimator's measured noise floor for that attribute, with sign-confidence weighting. K=3 and tau=0.05 are the iteration cap and acceptance tolerance.

**Why this design.** We chose a training-free re-estimator over a learned verifier because the frozen-editor constraint in DOMINO is the whole point of the setup, and a learned head would need editor-specific supervision that breaks the training-free guarantee; the cost is that re-estimation noise sets a floor on achievable residual, which we address by calibrating per-attribute noise floors `sigma_a` and gating corrections by them. We chose per-attribute signed residuals over a single scalar image-similarity score because BPM-style holistic scores cannot localize which attribute under- or over-shot, so they cannot drive directional CRA corrections; the cost is dependence on scene-graph attribute coverage. We chose iterative CRA re-guidance over re-planning because re-planning would change the reviewed physical plan and reintroduce Sentinel conflicts, whereas re-guidance keeps the plan fixed and only corrects execution; the cost is that a genuinely infeasible plan cannot be rescued by SECV. A domain expert would not describe SECV as a variant of DOMINO's Sentinel review or of BPM: Sentinel checks the plan before execution, BPM scores the output after execution, and SECV is the only component that compares predicted deltas against realized deltas *during* execution and feeds the mismatch back into the same spatial guidance surface that produced the edit.

**Why it measures what we claim.** The per-attribute residual `r` measures edit-execution alignment because it assumes the re-estimator's attribute readings are a sufficient statistic for the physical state the scene graph encodes; this assumption fails when an attribute is visually ambiguous (e.g., partial occlusion) or when the re-estimator is systematically biased on physical/dependent attributes, in which case `r` reflects re-estimator uncertainty or bias rather than true execution divergence. The gating by `sigma_a` and sign-confidence `c_a` is designed to suppress corrections where the residual is within the re-estimator's noise floor, but it cannot remove bias that exceeds the floor; we therefore pair residual reduction with an independent physical-plausibility judge (human or held-out model) on the dependent-attribute subset to check that residual reduction corresponds to true state fidelity. The `PreserveMismatch` term measures preservation fidelity because it assumes attributes not in the plan's update set are invariant under a correct edit; this fails when the editor legitimately changes an unlisted attribute as a physical consequence, in which case the term reports a false preservation violation. The iteration count to convergence measures plan feasibility because it assumes a feasible plan admits a CRA guidance that drives residual below tau; this fails for physically impossible plans, in which case the count reflects plan infeasibility rather than verifier weakness.

## Contribution

['A training-free closed-loop verifier (SECV) that introduces a per-attribute predicted-versus-realized state-delta residual as an in-loop invariant for multi-turn instruction-based image editing, feeding corrections back through Consequence-to-Region Attention without unfreezing the editor.', "A design principle showing that edit-execution alignment can be operationalized as a directional, attribute-localized feedback signal rather than a post-hoc scalar score, converting DOMINO's open-loop plan-then-execute pipeline into a closed-loop state-edit consistency system.", 'An analysis of when re-estimator noise and physical-consequence side effects cause the residual to misreport alignment, yielding guidance on scene-graph attribute granularity for closed-loop editing.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | DOMINO-Bench multi-turn editing set (full set; stratified 150-case subset for minimal viable experiment) | Real-world, physically grounded, matches wrapper's premise |
| Primary metric | Per-attribute residual (norm r) at convergence, gated by calibrated noise floor | Directly measures predicted-vs-realized execution gap |
| Secondary metric | Independent physical-plausibility rating (human or held-out judge) on dependent-attribute subset | Breaks metric circularity: checks residual reduction transfers to true state fidelity |
| Calibration split | 512 examples from DOMINO-Bench with ground-truth scene-graph attribute states | Measures per-attribute re-estimator noise floor sigma_a and sign-confidence c_a |
| Baseline | DOMINO (frozen editor, single-pass CRA) | Tests whether feedback loop beats open-loop guidance |
| Baseline | DOMINO + Sentinel re-review loop | Tests whether plan-level re-checking substitutes for execution feedback |
| Baseline | BPM-guided CRA reweighting | Tests whether holistic post-hoc scoring can drive correction |
| Ablation-of-ours | SECV without CorrectCRA (re-estimate only) | Isolates whether feedback must act on spatial guidance |
| Ablation-of-ours | SECV without noise-floor gating (ungated residual) | Tests whether calibration/gating is necessary to avoid re-estimator bias |

### Why this setup validates the claim

The central claim is that comparing predicted deltas against realized deltas *during* execution, and routing that mismatch back into the same CRA guidance surface, produces edits whose physical consequences match the reviewed plan better than open-loop execution or plan-level re-checking. DOMINO-Bench is the right dataset because it is the only one in the evidence where plans carry explicit update/preserve attribute sets tied to physical consequences across turns — the exact structure SECV consumes. The primary metric, per-attribute residual at convergence, is chosen because it is the quantity SECV directly minimizes and the quantity the baselines do not explicitly target; a metric like FID or CLIP similarity would be insensitive to which attribute under-shot. To address the load-bearing assumption that the residual reflects true execution divergence rather than re-estimator noise, we add a calibration split of 512 examples with ground-truth scene-graph attribute states to measure per-attribute noise floor sigma_a and sign-confidence c_a, and we pair the residual metric with an independent physical-plausibility rating on the dependent-attribute subset. The single-pass DOMINO baseline tests the core sub-claim that iteration is necessary; the Sentinel re-review baseline tests whether the gain is merely from more planning, isolating execution-level feedback as the causal ingredient; the BPM-guided baseline tests whether a holistic post-hoc score can substitute for localized signed residuals. The no-CorrectCRA ablation is decisive: if re-estimation alone closes the gap, the feedback-into-CRA mechanism is doing no work and the design claim collapses. The no-gating ablation tests whether the calibration step is necessary to prevent the loop from exploiting re-estimator bias.

### Expected outcome and causal chain

**vs. DOMINO (single-pass CRA)** — On a case where an edit changes an object's pose so that its contact state with a surface should also update, single-pass CRA produces an image where the instructed attribute moved but the dependent physical attribute is inconsistent, because it never reads the output back against the plan. SECV re-estimates the dependent attribute, sees a signed residual on it that exceeds the calibrated noise floor sigma_a, and inflates CRA weight on that region for a second pass. We expect a clear residual gap concentrated on dependent-attribute cases, with near-parity on single-attribute edits that have no physical consequences. We also expect the independent physical-plausibility rating to improve on the dependent-attribute subset, confirming the residual gap reflects true state fidelity rather than probe bias.

**vs. DOMINO + Sentinel re-review** — On a case where the plan is feasible but CRA's spatial extent is too small for the requested change, Sentinel re-review re-approves the same plan because the plan itself is physically sound; the failure is in execution, not planning. SECV instead observes undershoot on the target attribute and rescales the guidance region, correcting the actual defect. We expect the Sentinel baseline to reduce plan-conflict errors but leave execution-undershoot errors essentially unchanged, while SECV reduces the latter specifically.

**vs. BPM-guided CRA reweighting** — On a multi-attribute edit where one attribute over-shoots and another under-shoots simultaneously, a BPM-style holistic score gives one scalar that cannot say which direction to correct which region, so reweighting is undirected and may worsen the over-shooting attribute. SECV's signed per-attribute residual vector separates the two and corrects each region in its own direction. We expect SECV to win on multi-attribute edits with opposing errors while tying BPM on single-error edits, where a scalar is sufficient.

**vs. SECV without noise-floor gating** — On an attribute where the re-estimator is systematically biased (e.g., partial occlusion causes it to under-report contact), the ungated residual will be non-zero even when execution is faithful, and CorrectCRA will inflate the region incorrectly, potentially increasing true execution divergence. We expect the gated SECV to match or outperform the ungated version on the independent physical-plausibility rating, with the largest gap on attributes with high measured sigma_a, demonstrating that calibration is necessary to avoid the loop converging to re-estimator blind spots.

### What would falsify this idea

If SECV's residual reduction is uniform across all edit subsets rather than concentrated on dependent-attribute and multi-attribute cases where the predicted execution gap occurs, the feedback loop is not doing what the causal story claims. Likewise, if the no-CorrectCRA ablation matches full SECV, then re-estimation alone explains the gain and the guidance-correction mechanism is unnecessary. Additionally, if residual reduction does not transfer to the independent physical-plausibility rating on the dependent-attribute subset, the residual is measuring re-estimator bias rather than true execution divergence, falsifying the load-bearing assumption.

## References

1. DOMINO: A Cause-and-Effect-Aware Graph-based Agent and Real-World Benchmark for Physically Plausible Multi-Turn Image Editing
