# Horizon-Calibrated Thinking Allowance for Robot-Use Agents

## Motivation

PEAR-Go's Thinking Allowance Reward discounts every success whose reasoning exceeds a fixed per-turn threshold, and its Atomic-Task Training splits demonstrations with a fixed granularity; neither quantity is conditioned on how hard the current manipulation sub-task actually is. As a result, the same penalty is applied to a long reasoning trace on a high-horizon, contact-rich sub-task and to an equally long trace caused by avoidable inefficiency, so the credit assigned to reasoning length is confounded with task difficulty and environment stochasticity across varying manipulation horizons. This confound also means the fixed allowance and fixed splitting cannot remain calibrated under the distribution shift to new task horizons or embodiments that the PEAR-Go abstract leaves untested.

## Key Insight

Because the sub-task boundary is held fixed while only the reasoning length is varied, the excess reasoning cost is identified as the residual of observed reasoning length after subtracting the horizon-conditional minimum length that the fixed-boundary decomposition makes necessary, rather than being assumed independent of task difficulty.

## Method

**What it is.** Horizon-Calibrated Thinking Allowance (HCTA) is a drop-in replacement for PEAR-Go's fixed per-turn allowance that outputs, for each atomic sub-task, a calibrated reasoning budget and a residual-length penalty used inside the success reward. Inputs are the atomic-task decomposition, the agent's per-turn reasoning token counts, and the binary sub-task success outcome; outputs are a per-sub-task allowance vector and a scalar reward term.

**Load-bearing assumption (stated explicitly).** HCTA assumes that PEAR-Go's frozen atomic-task boundaries are aligned with the true sub-task structure, so that the horizon-normalized allowance `a_k(tau_k, phi_k)` is the horizon-conditional minimum reasoning length and any tokens beyond it are attributable to avoidable inefficiency rather than to splitter error. This assumption fails when the fixed split is misaligned with the true sub-task structure (e.g., a sub-task that actually contains two skills is split as one), in which case `excess_k` reflects splitter error rather than inefficiency. We therefore (i) define `tau_k` from an outcome-independent measure of required motion/contact change rather than from raw token counts, (ii) attach a splitter-uncertainty term so that `excess_k` is only penalized when the boundary is confidently identified, and (iii) test the assumption directly with a boundary-perturbation diagnostic (see experiment).

**How it works.**

```pseudocode
# Phase 0: fixed-boundary decomposition (inherited from PEAR-Go)
for each demonstration d:
    split d into atomic sub-tasks s_1..s_K     # boundaries FROZEN, not learned

# Phase 0b: boundary-robust horizon estimate (replaces raw |s_k|/L_ref)
for each sub-task s_k:
    delta_k = ||p_ee(end(s_k)) - p_ee(start(s_k))||_2          # end-effector displacement
          + ||q_obj(end(s_k)) - q_obj(start(s_k))||_2          # object-pose delta (if tracked)
    tau_k = delta_k / median_d(delta_k)                        # normalized required motion/contact change
    # splitter-uncertainty: change-point detector over the demo trajectory
    c_k = change_point_confidence(s_k) in [0,1]                # 1 = boundary confidently identified
    # excess_k is only penalized when c_k >= c_min (c_min = 0.7)

# Phase 1: horizon-conditional allowance head (one small MLP, 2 hidden layers, 64 units, GeLU)
allowance(tau_k, phi_k) -> a_k in R_+        # phi_k = frozen text embedding of sub-task instruction (768-d)

# Phase 2: joint training of RUA policy pi and allowance head
for each episode:
    for each sub-task k:
        r_k ~ pi(. | context, s_k)            # reasoning trace, length n_k tokens, outcome y_k in {0,1}
        a_k = allowance(tau_k, phi_k)
        excess_k = max(0, n_k - a_k) * 1[c_k >= 0.7]   # gated by splitter confidence
        L_reason_k = lambda * excess_k / a_k  # lambda = 0.05, capped at 1.0
        R_k = y_k * (1 - L_reason_k)          # PEAR-Go Thinking Allowance Reward, allowance now a_k
        update pi with R_k; update allowance head with dR_k/da_k via REINFORCE

# Phase 3: held-out calibration probe (no gradient)
for each (tau_k, phi_k) cell on a held-out set (>= 512 (n_k, y_k) pairs per cell; cells with < 64 pairs are pooled by nearest tau_k):
    record (n_k, y_k) pairs; fit isotonic regression of y_k on n_k
    set a_k* = smallest n with fitted P(y=1 | n, tau_k, phi_k) >= 0.9
    regress a_k* on (tau_k, phi_k); use residuals as bias-correction target for Phase 1 head

# Phase 4: inference
for each sub-task k:
    a_k = allowance(tau_k, phi_k)             # frozen
    apply PEAR-Go Action-aware Context Dropping after sub-task k finishes
```

**Why this design.** We chose to keep the atomic-task boundaries frozen rather than jointly learning the decomposition with the allowance, because a learned splitter and a learned allowance can trade off against each other and make the excess-length signal unidentifiable; the cost is that a badly chosen fixed split will bias tau_k, which the calibration probe in Phase 3 partially absorbs and which the boundary-robust tau_k and splitter-confidence gate in Phase 0b explicitly guard against. We chose a small MLP over the frozen instruction embedding plus scalar horizon rather than a full language-model reward head, because the allowance must be cheap enough to evaluate at every sub-task during on-policy training; the cost is that phi_k cannot represent fine-grained visual difficulty, which we accept because tau_k carries the horizon signal that the confound is about. We chose a held-out isotonic calibration probe rather than trusting the jointly trained head's raw output, because the reward gradient on a_k is itself shaped by the same policy that produces n_k and would otherwise be self-confirming; the cost is an extra held-out rollout budget. This is not a variant of PEAR-Go's fixed Thinking Allowance Reward, nor of process reward models such as Lightman et al. (2023) or per-step Monte-Carlo value estimates such as VinePPO: those assign credit to individual reasoning steps from outcome labels, whereas HCTA calibrates a single per-sub-task budget against a held-out success-versus-length curve and penalizes only the residual above the horizon-conditional minimum.

**Why it measures what we claim.** The quantity `excess_k = max(0, n_k - a_k) * 1[c_k >= 0.7]` measures unnecessary reasoning because the fixed atomic-task boundary makes `a_k` the horizon-conditional minimum length required for sub-task k, so any tokens beyond it are not attributable to task horizon; this assumption fails when the fixed split is misaligned with the true sub-task structure, in which case `excess_k` reflects splitter error rather than inefficiency (which is why the penalty is gated on splitter confidence `c_k` and why `tau_k` is defined from motion/contact change rather than token counts). The quantity `a_k*` from the isotonic probe measures task difficulty because it is the length at which held-out success probability crosses 0.9 within a (tau_k, phi_k) cell, so it is defined by outcome data rather than by the policy's own length distribution; this assumption fails when the held-out cell is too sparse to fit a monotone curve (cells with < 64 pairs are pooled by nearest tau_k), in which case `a_k*` reflects sampling noise. The residual of the Phase 1 head against `a_k*` measures calibration bias because it compares the jointly trained allowance to an outcome-defined target on data the reward gradient did not touch; this assumption fails when the held-out distribution differs from training, in which case the residual reflects distribution shift rather than bias.

## Contribution

(1) Horizon-Calibrated Thinking Allowance (HCTA), a reward mechanism that replaces PEAR-Go's fixed per-turn allowance with a horizon- and instruction-conditioned allowance calibrated against a held-out success-versus-length curve, yielding an identified excess-reasoning penalty. (2) A design principle: keeping atomic-task boundaries fixed while calibrating the allowance on held-out outcome data makes reasoning cost identifiable from task difficulty, whereas jointly learning both leaves the confound unresolved. (3) A calibration probe procedure that produces per-sub-task allowance targets from isotonic regression of success on reasoning length within horizon cells, usable as a diagnostic for any thinking-allowance reward.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | LIBERO atomic sub-tasks | Horizon-varying manipulation; PEAR-Go comparable |
| Dataset | RoboLab zero-shot (horizon/embodiment shift) | Tests calibration under distribution shift |
| Primary metric | Success rate at matched token budget | Separates efficiency from raw capability |
| Secondary metric | Success vs. token-budget efficiency frontier | Shows gain is not a single operating point |
| Baseline | PEAR-Go fixed allowance | Tests whether calibration beats a constant budget |
| Baseline | Binary success reward | Tests whether any allowance shaping is needed |
| Baseline | Horizon-agnostic allowance | Tests whether horizon conditioning carries the gain |
| Baseline | Horizon-conditioned linear penalty (a_k = c * tau_k) | Tests whether isotonic calibration beats a simple linear rule |
| Baseline | Learned reward head (same data, no isotonic probe) | Tests whether the probe adds value over a learned scalar |
| Ablation-of-ours | HCTA without Phase 3 probe | Tests whether held-out calibration matters |
| Ablation-of-ours | HCTA with boundary perturbation (merge/split adjacent sub-tasks) | Tests the boundary-alignment assumption directly |

### Why this setup validates the claim

The central claim is that a per-sub-task reasoning budget calibrated against a held-out success-versus-length curve, rather than a fixed per-turn allowance, removes horizon-confounded excess reasoning and therefore buys success rate per token. LIBERO is the right primary testbed because its atomic sub-tasks differ sharply in horizon, which is exactly the variable the fixed allowance ignores; a benchmark with uniform horizons would make the hypothesis untestable. RoboLab is added because the PEAR-Go abstract leaves the distribution shift to new task horizons and embodiments untested, and HCTA's calibration claim is specifically about remaining calibrated under that shift. The baselines isolate nested sub-claims: binary success reward tests whether any length shaping helps at all, PEAR-Go's fixed allowance tests whether a constant budget is already sufficient, a horizon-agnostic allowance tests whether the gain comes specifically from conditioning on tau_k, a horizon-conditioned linear penalty tests whether the isotonic-calibrated residual is more than a more complex scalar function of tau_k, and a learned reward head trained on the same data tests whether the held-out probe adds anything beyond the head's capacity. The ablation removes the held-out isotonic probe, so any gap it shows is attributable to outcome-defined calibration rather than to the allowance head's capacity. The boundary-perturbation ablation merges or splits adjacent sub-tasks and measures how excess_k and the resulting reward correlate with human-annotated inefficiency, directly testing the load-bearing boundary-alignment assumption. Success rate measured at a matched token budget is the correct primary metric because it is the only one that cannot be won by simply reasoning longer; it forces the comparison onto the efficiency frontier the method claims to move.

### Expected outcome and causal chain

**vs. PEAR-Go fixed allowance** — On a case where a short-horizon sub-task such as a simple reach is followed by a long-horizon insertion, the baseline produces reasoning traces that are under-penalized on the long sub-task and over-penalized on the short one, because one per-turn allowance cannot represent both horizons. Our method instead sets a_k from tau_k and phi_k, so the short sub-task is held to a tight budget while the long one is granted room, and the excess signal only fires above the horizon-conditional minimum. We expect a noticeable success-rate gain concentrated on episodes containing extreme horizon contrast, with near-parity on uniform-horizon episodes.

**vs. Binary success reward** — On a case where the policy fails a sub-task after nearly completing it, the baseline produces no gradient distinguishing near-success from no-progress, because a binary outcome collapses both to zero and gives no signal about where reasoning was wasted. Our method instead yields R_k that discounts only tokens beyond a_k, so a near-success with bloated reasoning is still penalized while a genuine success with tight reasoning is rewarded. We expect the gap to appear mainly as higher success at low token budgets and as fewer long failing traces, not as a uniform lift at all budgets.

**vs. Horizon-agnostic allowance** — On a case where two sub-tasks share the same instruction embedding but differ in horizon, the baseline produces nearly identical allowances for both, because it conditions only on phi_k and cannot see tau_k. Our method instead separates them through the scalar horizon input, so the longer sub-task receives a larger a_k and its excess penalty does not fire prematurely. We expect the gap to be concentrated on the horizon-contrast subset, with parity where tau_k is nearly constant across sub-tasks.

**vs. Horizon-conditioned linear penalty (a_k = c * tau_k)** — On a case where the success-versus-length curve is non-linear in tau_k (e.g., a contact-rich insertion whose required reasoning grows faster than its motion delta), the linear baseline mis-sets the budget and either over-penalizes or under-penalizes. Our method instead fits a_k* from held-out outcome data via isotonic regression, so the budget tracks the empirical 0.9-success crossing rather than a fixed slope. We expect the gap to be largest on sub-tasks with non-linear horizon-to-difficulty mapping and to shrink where the linear rule happens to fit.

**vs. Learned reward head (same data, no isotonic probe)** — On a case where the learned head is shaped by the same policy that produces n_k, the baseline's budget is self-confirming and drifts toward the policy's own length distribution. Our method instead anchors a_k to an outcome-defined target on held-out data the reward gradient did not touch. We expect the gap to appear as a smaller calibration residual and as more stable budgets across training checkpoints.

**Boundary-perturbation diagnostic (tests the load-bearing assumption)** — When adjacent sub-tasks are merged or split, a misaligned boundary inflates tau_k and sets a_k too high, so excess_k is under-penalized on exactly the long-horizon sub-tasks the method claims to fix. We expect the correlation between excess_k and human-annotated inefficiency to degrade under perturbation, and the splitter-confidence gate (c_k >= 0.7) to suppress the penalty on the perturbed boundaries; if the correlation does not degrade, the boundary-alignment assumption is not load-bearing in practice.

### What would falsify this idea

If HCTA's gain over PEAR-Go's fixed allowance is uniform across all sub-task horizon subsets rather than concentrated on episodes with high horizon contrast, the horizon-conditioning mechanism is not what is producing the improvement. Likewise, if removing the Phase 3 held-out probe leaves performance unchanged, then the outcome-defined calibration claim is unsupported and the benefit comes from the learned head alone; and if the boundary-perturbation diagnostic shows no degradation in the excess_k-to-inefficiency correlation, the boundary-alignment assumption is not doing the work we claim.

## References

1. PEAR-Go: Learning to Use Robots Efficiently
