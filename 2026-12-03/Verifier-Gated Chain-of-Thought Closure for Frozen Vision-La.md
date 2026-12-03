# Verifier-Gated Chain-of-Thought Closure for Frozen Vision-Language Models

## Motivation

Across the current vision-language reasoning literature, every controller that decides when deliberation is 'enough' relies on the model's own uncalibrated judgment: JeVLM's Pilot terminates chain-of-thought from raw self-confidence, SOPHIA's off-policy RL policy stops when its learned value estimate saturates, MindOmni's RGPO policy halts on multimodal reward feedback, and CoS relies on a process reward model whose step scores are never coupled to a monotone stopping criterion. The shared structural failure is that none of these controllers exposes a calibration invariant tying its stopping signal to actual reasoning sufficiency, so premature termination silently truncates needed deliberation while late termination wastes compute — the root assumption that a frozen VLM's internal judgment is a trustworthy stopping proxy has never been tested or repaired.

## Key Insight

A stopping decision is only as trustworthy as the calibration curve of the signal that authorizes it, so if a lightweight scoring head is trained to be monotone in step-level sufficiency labels and is the sole authority for closure, then Pilot's raw confidence becomes a mere proposal whose acceptance is governed by a monotone invariant that premature termination cannot satisfy.

## Method

**What it is.** We introduce **CAGE** (Calibrated Acceptance Gate for Early-exit), a verifier-gated closure wrapper around JeVLM's Pilot/Jet loop. Inputs: the frozen base VLM, the current CoT trace $\tau_{1:t}$ produced by Jet, the visual evidence set $V$, and Pilot's raw stop-confidence $c_t$. Output: a binary closure decision $a_t \in \{\text{continue}, \text{stop}\}$ and, on stop, the answer extracted from $\tau_{1:t}$. CAGE is training-free at the base-VLM level: only a small scoring head $g_\phi$ (a 2-layer MLP over frozen hidden states, hidden dim 256, GeLU activation, $\sim$2M params) is trained, on step-level sufficiency labels, and is external to the frozen VLM.

**How it works.**

```pseudocode
# Phase 1: offline training of the sufficiency head g_phi
# Labels: step-level sufficiency y_s in [0,1] derived from prefix-answer accuracy
# (for each step s, y_s = fraction of 8 sampled answers from prefix tau_{1:s} that are correct)
# Training set: 5,000 traces from MathVista training split (not used in evaluation)
for each training example (image, question, step-level CoT, y_s):
    h_s = frozen_VLM.hidden_state_at_step_s(question, image, CoT_prefix)   # frozen, no grad
    f_s = [h_s ; step_embedding(s) ; visual_coverage(V_s)]                  # concat features
    train g_phi(f_s) -> y_s with monotone pairwise loss:
        L = sum over pairs (s, s') with y_s > y_s' of max(0, g_phi(f_s') - g_phi(f_s) + margin)
        margin = 0.1
    # After training, fit an isotonic regression calibrator on a held-out calibration set
    # of 1,000 traces (from MathVista dev split) to map raw g_phi scores to calibrated
    # sufficiency probabilities p_s = Cal(g_phi(f_s)).
    # The rising threshold tau_suff(t) is then set as the 90th percentile of calibrated
    # scores for traces of length t in the calibration set, smoothed by a linear fit
    # in log(1+t): tau_suff(t) = a + b * log(1+t), with a,b fit by least squares.
# Phase 2: inference-time verifier-gated closure
initialize tau = [], V_delivered = initial evidence from Pilot
t = 0
while not done:
    # Pilot proposes (unchanged JeVLM):
    c_t, new_evidence = Pilot(tau, V_delivered)
    if new_evidence: V_delivered = V_delivered + new_evidence
    # Jet extends CoT by one step:
    tau = tau + Jet.step(tau, V_delivered)
    t += 1
    # CAGE verifies sufficiency of the accumulated trace:
    s_hat_t = Cal(g_phi(f_t))                         # calibrated sufficiency score in [0,1]
    # Monotone sufficiency threshold: tau_suff(t) = a + b * log(1+t), with a,b fit on calibration set
    # (initial values from calibration: a=0.5, b=0.1)
    # Closure rule: BOTH Pilot proposes stop AND verifier certifies sufficiency
    if c_t > 0.5 and s_hat_t >= tau_suff(t):
        a_t = stop; break
    # Safety valve: hard cap on deliberation length
    if t >= T_max:  # T_max = 32 steps
        a_t = stop; break
answer = Jet.decode_answer(tau)
```

The monotone rising threshold $\tau_{\text{suff}}(t) = a + b\log(1+t)$ encodes that longer traces must clear a higher bar, preventing the verifier from being trivially satisfied by short, low-content traces. The parameters $a,b$ are fit on a held-out calibration set (1,000 traces) by isotonic regression on calibrated scores, not hand-set.

**Why this design.** We chose a trained monotone pairwise-loss scoring head over a threshold on Pilot's raw confidence because the latter has no calibration invariant — the log-prob-as-gate pattern is known to fail for task correctness (Kadavath et al.), so we train $g_\phi$ with a pairwise ranking loss that directly enforces monotonicity in sufficiency labels, accepting the cost of a small offline labeling effort. We chose a slowly rising threshold $\tau_{\text{suff}}(t)$ over a constant threshold because a constant threshold is satisfiable by early, shallow traces, accepting the cost that some long but genuinely sufficient traces must clear a higher bar and may hit the $T_{\max}$ cap. We chose to keep Pilot's proposal as a necessary but not sufficient condition (AND-gate) over replacing Pilot entirely, because Pilot's fast System-1 judgment is the mechanism JeVLM already provides and removing it would collapse the System 1.5 efficiency advantage, accepting the cost that Pilot can still veto a verifier-approved stop and force extra deliberation. A domain expert would not describe CAGE as a variant of Process Reward Models (Lightman 2023) because CAGE does not score intermediate steps for RL credit assignment; it consumes step-level labels only to fit a monotone closure certificate, and its decision rule is an AND-gate between a frozen VLM's proposal and a calibrated verifier, not a PRM-guided policy.

**Why this measures what we claim.** The scalar $\hat s_t = \text{Cal}(g_\phi(f_t))$ measures *reasoning sufficiency of the accumulated trace* because the pairwise monotone training loss enforces that $g_\phi$ ranks traces by their human/auto sufficiency labels, and the isotonic calibrator maps these rankings to calibrated probabilities, so $\hat s_t \ge \tau_{\text{suff}}(t)$ is equivalent to 'the trace is at least as sufficient as the labeled traces at this length'; this assumption fails when the label distribution is length-confounded (longer traces receive higher labels regardless of content), in which case $\hat s_t$ reflects trace length instead of sufficiency, and the rising threshold partially but not fully corrects this. The AND-gate $c_t > 0.5 \land \hat s_t \ge \tau_{\text{suff}}(t)$ measures *authorized closure* because the calibration assumption is that the verifier's monotone ranking transfers from the labeling distribution to test-time traces; this assumption fails under distribution shift (e.g., a new visual domain where the frozen hidden states occupy a different region), in which case the gate reflects the verifier's in-distribution ranking rather than true sufficiency. The hard cap $T_{\max}$ measures *bounded deliberation* because it is a literal step count, and it fails to reflect sufficiency only in the pathological case where a genuinely sufficient trace exceeds 32 steps, in which case the cap truncates rather than certifies.

**Contribution.** (1) CAGE, a verifier-gated closure rule that converts JeVLM's uncalibrated Pilot stopping heuristic into an AND-gate between a proposal and a monotone-calibrated sufficiency certificate, keeping the base VLM frozen. (2) A step-level sufficiency labeling scheme and a monotone pairwise-loss scoring head that provides a calibration invariant (monotone ranking in sufficiency labels) absent from prior VLM stopping controllers. (3) An empirical demonstration that verifier-gated closure reduces premature termination on math and spatial reasoning benchmarks relative to raw Pilot stopping, with an analysis of the length-confounding failure mode of sufficiency scores.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | MathVision + MathVista math/spatial splits | Complex multimodal reasoning where premature closure is costly |
| Primary metric | Accuracy at matched average step count | Isolates closure quality from raw deliberation budget |
| Baseline | Raw JeVLM Pilot stopping | Tests whether uncalibrated stop confidence is the gap |
| Baseline | Constant-threshold sufficiency gate | Tests whether rising threshold matters |
| Baseline | Fixed T_max forced stop | Tests whether gating beats brute-force deliberation |
| Baseline | PRM-guided stopping (Lightman-style step scorer thresholded at constant) | Tests whether CAGE is reducible to a standard PRM |
| Baseline | Temperature-scaled/isotonic-calibrated Pilot confidence | Tests whether calibrating Pilot alone suffices |
| Ablation-of-ours | CAGE without rising threshold | Isolates the monotone-threshold contribution |
| Ablation-of-ours | CAGE without isotonic calibration (raw g_phi scores) | Isolates the calibration step |

### Why this setup validates the claim

The central claim is that an AND-gate between Pilot's proposal and a calibrated monotone sufficiency certificate reduces premature termination without buying accuracy through extra deliberation. Raw JeVLM Pilot stopping directly tests whether calibration of the stop signal is the missing ingredient: if Pilot alone already matches us, the verifier adds nothing. The constant-threshold gate tests whether the monotone rising threshold is load-bearing or cosmetic — if constant-threshold equals CAGE, our length-confounding correction is unmotivated. The fixed T_max baseline tests whether any gain is just from thinking longer: matching average step counts across all arms forces the comparison onto closure quality rather than budget. The PRM-guided stopping baseline tests whether a standard process reward model thresholded at a constant already captures the benefit, which would make CAGE redundant. The temperature-scaled/isotonic-calibrated Pilot confidence baseline tests whether calibrating the raw stop signal alone is sufficient, isolating the contribution of the trained sufficiency head. The ablation (CAGE minus rising threshold) is the sharpest probe, since it should regress toward the constant-threshold baseline precisely on long traces. The ablation without isotonic calibration tests whether the calibration step is necessary for the threshold to be meaningful. Accuracy at matched average step count, rather than raw accuracy or raw step count, is the right metric because our mechanism claims a *reallocation* of deliberation — stopping earlier on sufficient traces and later on insufficient ones — which only shows up when budgets are held comparable.

### Expected outcome and causal chain

**vs. Raw JeVLM Pilot stopping** — On a case where the whiteboard problem requires reading two number cards before the equation resolves, Pilot's raw stop-confidence spikes after the first card because its System-1 judgment is uncalibrated for partial evidence. The baseline terminates early and decodes from an incomplete trace. Our method instead refuses closure because $\hat s_t$ from the pairwise-trained head stays below the rising threshold, forcing Jet to ingest the second card. We expect a noticeable accuracy gap concentrated on multi-hop math items, with near-parity on single-hop items where Pilot's confidence is already reliable.

**vs. Constant-threshold sufficiency gate** — On a case where a long, rambling trace accumulates many low-content steps, a constant threshold is satisfied by the sheer volume of shallow reasoning, so the gate stops on a verbose but underdetermined trace. The baseline's fixed bar cannot distinguish length from sufficiency. Our method's $\tau_{\text{suff}}(t)=a+b\log(1+t)$ (with $a,b$ fit on calibration data) raises the bar with trace length, so verbose traces must earn closure through content. We expect the constant-threshold arm to over-stop on long traces and underperform specifically in the high-step-count bucket, while CAGE holds accuracy there.

**vs. Fixed T_max forced stop** — On a case where the model would genuinely converge at step 8, the fixed-cap baseline burns all 32 steps and risks drifting into hallucinated elaboration, while on a genuinely hard item it truncates mid-derivation. The baseline treats every trace identically regardless of content. Our method stops at step 8 because both Pilot and the verifier agree, and continues past 32 only when the verifier certifies insufficiency. We expect CAGE to match or beat the cap on accuracy while using substantially fewer average steps, with the gap widening on the easy subset.

**vs. PRM-guided stopping (Lightman-style step scorer thresholded at constant)** — On a case where a step scorer assigns high reward to a plausible but incorrect intermediate step (a known failure mode of PRMs), the baseline stops early and decodes a wrong answer. Our method's calibrated sufficiency score, trained with a monotone pairwise loss and isotonic calibration, is less susceptible to such spurious high scores because it is calibrated on held-out traces. We expect CAGE to outperform the PRM baseline on items where the PRM's step-level reward is miscalibrated, particularly on multi-hop problems.

**vs. Temperature-scaled/isotonic-calibrated Pilot confidence** — On a case where Pilot's raw confidence is high but the trace is insufficient, calibrating Pilot's confidence alone cannot fix the problem because the confidence signal itself is not informative about sufficiency. Our method uses a separate sufficiency head that reads hidden states and visual coverage, providing a complementary signal. We expect the calibrated Pilot baseline to improve over raw Pilot but still underperform CAGE, especially on traces where Pilot's confidence is confidently wrong.

### What would falsify this idea

If CAGE's accuracy gain over raw Pilot stopping is uniform across multi-hop and single-hop subsets rather than concentrated on the multi-hop items where premature closure is predicted to occur, the calibration story is wrong and the gain is likely a generic deliberation-budget effect. Similarly, if removing the rising threshold leaves accuracy unchanged, the monotone-threshold contribution is not doing the work we claim.

## References

1. JeVLM: System 1.5 Made Easy for VLMs
