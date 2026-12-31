# State-Consistent Grounding Gates for Fast-Slow GUI Agents

## Motivation

Existing GUI agents treat grounding and execution as separate steps, assuming that a coordinate predicted from a screenshot remains valid when the action is later executed; SkyCUA's one-pass click prediction makes this assumption explicit by removing the reasoning trace that might otherwise re-check the screen, while GUI-World shows that current multimodal models struggle with dynamic sequential GUI content. The root cause is structural: neither the grounding/action-model branch (e.g., OS-Atlas, UGround) nor the dynamic-benchmark branch establishes that grounding accuracy and temporal understanding remain consistent when GUI state changes between perception and action. This shared residual gap means a fast policy can emit a stale but confident coordinate precisely in the reactive, dynamic settings where it is deployed.

## Key Insight

Execution-time coordinate validity is a state-equality invariant that can be checked by re-grounding the same referring expression on the current frame and comparing to the cached coordinate, so a disagreement between the two grounds is direct evidence of state drift rather than a confidence heuristic, and conditioning SkyCUA's fast-slow router on this invariant forces slow-path reasoning or re-grounding exactly when the perception-action state assumption is violated.

## Method

## TCG-SkyCUA: Temporal Consistency Gate for Fast-Slow GUI Agents

**(A) What it is.** TCG-SkyCUA augments SkyCUA's fast-slow framework with a temporal consistency gate (TCG) that takes a cached grounded coordinate $\hat{c}_{t}$ produced by the fast policy at step $t$, the referring expression $e_t$ that produced it, and the current GUI frame $I_{t+\Delta}$ captured immediately before execution, and outputs a binary consistency signal $g \in \{0,1\}$ plus, when $g=0$, a re-grounded coordinate $\hat{c}'_{t}$ and a routing decision (execute fast, re-ground-and-execute-fast, or escalate to slow).

**Load-bearing assumption (stated explicitly).** The gate treats IoU agreement between the cached box and a re-grounded box as evidence that the cached coordinate is still executable. This is valid only under two conditions: (A1) the cached box emitted by the fast head on $I_t$ is itself correct, and (A2) the same referring expression $e_t$ uniquely identifies the same element on $I_{t+\Delta}$. The gate is a self-consistency check between two samples from the same frozen grounding head, so it is not an oracle: when A1 fails in a stable way (the head systematically snaps to the first of several identical list items, or to a salient but wrong widget), the re-grounding on $I_{t+\Delta}$ reproduces the same wrong box, giving $\text{IoU}\approx 1$ and $g=1$ while the coordinate is invalid. When A2 fails (duplicate list items, repeated buttons), low IoU reflects expression ambiguity rather than state drift. The method therefore reports $g=1$ as "no evidence of drift" rather than "validity proven," and the calibration and diagnostic experiments below measure the false-positive and false-negative rates of this equivalence directly.

**(B) How it works.**

```pseudocode
# Inputs at step t:
#   I_t        : screenshot perceived by fast policy
#   e_t        : referring expression / target description for the click
#   c_hat_t    : coordinate predicted by fast policy's structured head
#   bbox_t     : element box emitted alongside c_hat_t on I_t
#   I_{t+Delta}: current frame captured at execution time (Delta = capture latency)
#   G          : shared frozen VLM backbone (same one SkyCUA uses)
#   tau        : consistency threshold, calibrated per target-size bucket
#                (default 0.5 of element bbox IoU; see step 6)

1. DEFER EXECUTION: hold c_hat_t in a pending-action buffer; do not click yet.
   Buffer entry = (e_t, c_hat_t, bbox_t, t_capture_I_t, t_perceive).
2. CAPTURE: grab I_{t+Delta} immediately before the click would fire.
   Record Delta = t_capture_I_{t+Delta} - t_perceive (measured, logged).
3. RE-GROUND: run G on (I_{t+Delta}, e_t) with the same structured grounding head
   used by the fast policy -> c_hat_prime, bbox_prime.
4. CONSISTENCY CHECK:
   iou = IoU(bbox_t on I_t, bbox_prime on I_{t+Delta})
   # bbox_t is the element box the fast head emitted alongside the coordinate
   # tau is selected from the size bucket of bbox_t (see step 6)
   g = 1 if iou >= tau else 0
5. ROUTE (deterministic rule, no learned controller):
   if g == 1:
       execute c_hat_t with fast path            # no evidence of drift
   elif g == 0 and re_ground_confidence_ok(bbox_prime):
       execute c_hat_prime with fast path        # drift detected, cheap repair
       append (e_t, c_hat_prime) to short plan
   else:
       escalate to slow teacher (frozen G + reasoning trace)
       slow teacher acts and leaves a short plan for subsequent fast steps
6. LOG: record (iou, g, route, latency, Delta, bbox_t area, outcome) for offline
   calibration of tau. Calibration set = 512 logged steps (256 drift, 256
   non-drift, labeled by whether the executed click hit the intended element).
   tau is fit per target-size bucket (small: area < 0.5% of frame; medium:
   0.5%-4%; large: > 4%) by maximizing balanced accuracy of g against the
   hit/miss label; default 0.5 is used only until calibration completes.
```

`re_ground_confidence_ok` is a fixed geometric check: the re-grounded box must lie fully inside the current viewport and its area must be within $[0.25, 4]\times$ the cached box area; no learned confidence head is used.

**(C) Why this design.** We chose a re-grounding comparison over a learned drift classifier because the invariant we need (same element, same location) is directly observable by re-running the same grounding head on the current frame, accepting the cost of one extra grounding forward pass per step; a learned classifier would need labels of drift that are unavailable at scale and would reintroduce the calibration problem that SkyCUA's distillation was designed to avoid. We chose a deterministic IoU threshold over a learned router because SkyCUA's routing decision is the actual hard problem and a learned controller would be untrainable without step-level drift labels, accepting that a fixed threshold may be suboptimal on interfaces with very small targets; the per-size-bucket calibration in step 6 is the concrete mitigation for that admitted weakness, fit from the (iou, g, route, outcome) triples the gate already logs. We chose to keep the fast path's one-pass prediction and defer only the click, rather than adding a reasoning trace to the fast policy, because SkyCUA's latency advantage comes from avoiding rationale generation and a deferred click preserves that advantage whenever the invariant holds. A domain expert would not describe this as a variant of SkyCUA: SkyCUA's router decides based on task difficulty inferred from hidden states, whereas TCG-SkyCUA's router is driven by a state-equality invariant measured on the execution-time frame, and the re-grounding step is a new computational quantity that SkyCUA does not produce.

**(D) Why it measures what we claim.** The IoU between the cached element box and the execution-time re-grounded box measures temporal consistency of grounding because the assumption that the same referring expression on the same element yields overlapping boxes makes IoU high exactly when the GUI state has not drifted; this assumption fails when the referring expression is ambiguous across two visually similar elements (e.g., repeated list items), in which case low IoU reflects expression ambiguity rather than state drift. The binary gate $g$ measures execution-time coordinate validity because the assumption that a fast-policy coordinate is valid iff its box still matches the re-grounded box makes $g=1$ equivalent to validity; this assumption fails when the fast head's cached box is itself wrong on $I_t$ and the re-grounding on $I_{t+\Delta}$ reproduces the same wrong box, in which case $g=1$ reflects a stable error rather than validity. The routing decision measures the motivation-level concept of triggering slow reasoning when the perception-action state assumption is violated because the assumption that drift is the dominant cause of fast-path failures makes $g=0$ a sufficient trigger; this assumption fails when failures are caused by mis-specified referring expressions rather than drift, in which case the gate under-triggers and the slow path is not invoked. The per-size-bucket threshold $\tau$ measures the size-dependence of the IoU-to-validity equivalence because the assumption that a single IoU cutoff separates drift from jitter makes $\tau=0.5$ valid across target sizes; this assumption fails for small targets (a few pixels of jitter or reflow pushes IoU below 0.5 with no state change) and for large containers (IoU stays above 0.5 after the true target is occluded or replaced), in which case a single $\tau$ reflects target geometry rather than state drift.

## Contribution

(1) A temporal consistency gate (TCG) for fast-slow GUI agents that re-grounds the cached referring expression on the execution-time frame and uses the resulting box IoU as a deterministic routing signal, replacing learned difficulty-based routing with an observable state-equality invariant. (2) A design principle for GUI agent evaluation: execution-time coordinate validity, measured as agreement between cached and execution-time grounding, is a distinct quantity from offline grounding accuracy and should be reported alongside it on dynamic sequential benchmarks. (3) An evaluation protocol and analysis across dynamic sequential GUI content and cross-platform interfaces (desktop, web, mobile) that quantifies how often fast-path coordinates become stale between perception and action.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | SkyCUA reactive and multi-step GUI suites | Matches the latency-accuracy tradeoff being tested |
| Dataset | GUI-World dynamic/sequential subset (video-format GUI tasks) | Tests gate on dynamic content beyond SkyCUA suites |
| Dataset | macOSWorld multilingual subset (English + Chinese + Arabic) | Tests cross-platform and cross-language gate behavior |
| Primary metric | Success rate at matched latency budget | Captures both repair benefit and deferral cost |
| Secondary metric | Gate false-positive rate (g=1 on a miss) and false-negative rate (g=0 on a hit), reported at tau ∈ {0.3, 0.4, 0.5, 0.6, 0.7} | Grounds the threshold choice empirically |
| Secondary metric | Per-step wall-clock latency and Delta distribution (mean, p95) | Makes deferral and extra-pass cost quantitative |
| Baseline | Native reasoning | Tests whether explicit rationales are needed |
| Baseline | SkyCUA fast-slow | Tests whether our gate adds value over hidden-state routing |
| Baseline | SkyCUA fast policy only | Tests whether gating repairs drift without escalation |
| Baseline | Learned drift classifier on the same logged (iou, g, route) data | Tests whether the invariant is more than a classifier proxy |
| Ablation-of-ours | TCG with gate always open | Isolates the contribution of the consistency check |
| Ablation-of-ours | TCG with fixed tau=0.5 (no per-size calibration) | Isolates the contribution of calibration |
| Ablation-of-ours | TCG with injected stable errors (wrong-but-stable cached boxes) | Measures gate false-positive rate under A1 failure |

### Why this setup validates the claim

The central claim is that a state-equality check on the execution-time frame recovers accuracy lost to GUI drift without surrendering SkyCUA's one-pass latency advantage. Native reasoning tests the sub-claim that explicit rationales are unnecessary when the invariant holds; SkyCUA fast-slow tests whether our measured invariant adds anything beyond hidden-state difficulty routing; the fast-only policy tests whether the gate's repair path alone, without escalation, already closes most of the gap. The always-open ablation is the key control: it preserves the deferral and re-grounding machinery but removes the decision, so any gain that survives must come from the consistency signal itself rather than from the extra forward pass. The learned drift classifier baseline tests whether the invariant-based gate is merely a proxy for a classifier trained on the same logged triples, and the fixed-tau ablation tests whether per-size calibration is doing work. The stable-error injection ablation directly measures the false-positive rate of the gate under the A1 failure mode the method admits. Success rate at a matched latency budget is the right metric because a gate that improves accuracy by always escalating would be indistinguishable from native reasoning, and a gate that never fires would be indistinguishable from the fast policy; only a metric that couples both axes can detect the predicted selective-improvement pattern. The GUI-World and macOSWorld subsets test whether the gate's benefit generalizes beyond SkyCUA's suites and across languages, and the false-positive/false-negative table at several tau values grounds the threshold choice rather than asserting it.

### Expected outcome and causal chain

**vs. Native reasoning** — On a reactive task where the target element shifts between perception and click, native reasoning produces a correct click but pays a rationale-generation delay on every step, including the many steps where nothing moved. Our method instead defers only the click, re-grounds on the execution-time frame, and executes the cached coordinate when IoU stays high, so the rationale cost is paid only on genuine drift. We expect parity in success rate with a clear latency advantage concentrated on low-drift reactive segments.

**vs. SkyCUA fast-slow** — On a case where the interface drifts but the task is easy, SkyCUA's hidden-state router sees a low-difficulty step and dispatches the fast policy, which clicks the stale coordinate because nothing in its routing signal observes the execution-time frame. Our method instead measures the invariant directly and re-grounds or escalates when IoU drops, so the same instance is repaired. We expect a noticeable success-rate gap on drift-heavy subsets with near-parity on static subsets, and a modest latency increase from the extra grounding pass.

**vs. SkyCUA fast policy only** — On a case where a menu reflows or a dialog appears between perception and click, the fast policy emits a coordinate that was valid on the earlier frame and misses the target, with no mechanism to notice. Our method instead detects the low IoU, re-grounds cheaply when the new box is viewport-valid and size-plausible, and escalates only when it is not, so most drift instances are repaired without a reasoning trace. We expect most of the fast-only accuracy deficit on drift instances to be recovered, while static instances remain unchanged.

**vs. Learned drift classifier** — The classifier is trained on the same logged (iou, g, route, outcome) triples the gate collects, so it has access to the same signal plus a learned decision boundary. We expect near-parity on SkyCUA suites; if the classifier substantially outperforms the invariant gate, the gate is a proxy rather than a distinct mechanism, and the per-size calibration is the only remaining differentiator.

**vs. TCG with gate always open** — The always-open ablation preserves deferral and re-grounding but removes the binary decision, so it re-grounds and executes the re-grounded coordinate on every step. We expect the full method to match or exceed it on static subsets (where the gate avoids unnecessary re-grounding) and to differ on drift subsets only if the binary signal carries information beyond re-grounding itself; if the ablation matches the full method on drift instances, the gate is not doing the work.

**vs. TCG with fixed tau=0.5** — The fixed-threshold ablation removes per-size calibration. We expect the calibrated gate to improve false-positive/false-negative balance on small-target and large-container subsets, with the largest gap on the small-target bucket where a few pixels of jitter can push IoU below 0.5 with no state change.

**vs. TCG with injected stable errors** — Injecting wrong-but-stable cached boxes (the A1 failure mode) should produce g=1 on invalid coordinates; the measured false-positive rate quantifies how often the gate mistakes a stable error for validity. We expect this rate to be non-zero and to be reported explicitly rather than assumed away.

### What would falsify this idea

If the gain over SkyCUA fast-slow is uniform across drift-heavy and static subsets rather than concentrated where execution-time frames actually differ, the consistency gate is not doing the work and the improvement is attributable to the extra forward pass or deferral alone. Likewise, if the always-open ablation matches our full method on drift instances, the binary signal carries no information beyond re-grounding itself, and if the injected-stable-error false-positive rate is high, the gate's equivalence between IoU agreement and coordinate validity is empirically broken.

## References

1. SkyCUA: Towards Real-Time Computer-Use Agents
