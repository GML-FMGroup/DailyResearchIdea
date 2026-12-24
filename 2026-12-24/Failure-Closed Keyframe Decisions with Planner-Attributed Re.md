# Failure-Closed Keyframe Decisions with Planner-Attributed Rewards for Text-Free Robot-Use Agents

## Motivation

Text-free robot-use agents such as JevBot reduce inference latency by answering a fixed eight-question keyframe vocabulary in a single forward pass, but that vocabulary is closed only over successful, feasible motions: when the motion planner reports infeasibility, collision, or tracking deviation, the decision head has no action that refers to the failure, and the binary task reward in robot-use reinforcement learning cannot tell a wrong keyframe choice from an unreachable choice or a planner-side execution error. This structural asymmetry means failure states are outside the decision space and credit for failures is unidentifiable, so the agent cannot attribute or correct its own mistakes without abandoning the sub-second text-free interface that motivated the design.

## Key Insight

Because the planner's feasibility, collision, and tracking residuals are computed from the same kinematic state and keyframe the decision head already conditions on, they form an observable, counterfactual-sufficient failure context that can be quantized into a closed recovery vocabulary appended to the existing eight-question head, making per-failure credit identifiable from the residual signature without any text generation.

## Method

**What it is.** Failure-Closed Keyframe Decisions (FCKD) extends JevBot's text-free eight-question decision model with a ninth question whose answer space is a closed recovery vocabulary, and trains it with a three-channel reward that separates wrong-keyframe, unreachable-keyframe, and planner-execution errors. Inputs are the current camera image, the previous keyframe selection, and a structured planner-failure residual vector; outputs are the same eight keyframe-choice answers plus a recovery answer and a predicted failure attribution channel.

**Load-bearing assumption (stated explicitly).** FCKD assumes that the planner's quantized residual signature (collision, tracking deviation, progress delta) is a counterfactual-sufficient, mutually exclusive identifier of the failure cause, so that a three-channel reward and an attribution head can recover per-failure credit from it without any text reasoning. This assumption is not asserted; it is calibrated and verified by the counterfactual probe and bin sweep described in Steps 1 and 4 below. It fails when a wrong keyframe simultaneously produces a collision and a tracking deviation (mixed failures), in which case the attribution target is multi-label rather than a hard argmax and the attribution head is trained with a soft multi-label target over the three channels.

**How it works.**

```pseudocode
# Per round, after the motion planner attempts the selected keyframe
observe camera image I_t, previous choice k_{t-1}
planner_status, residual r_t = (infeasible, collision, |tracking_dev|, progress_delta)

# Step 1 - failure context quantization (no text, adaptive bins)
# Bin edges are calibrated on 5% held-out RLBench-18 episodes by sweeping
# bin counts {2,3,4,5} per axis and selecting the count that maximizes
# attribution accuracy against ground-truth failure causes (see Step 4).
# Default: 3 x 3 x 3 bins over collision, tracking_dev, progress_delta,
# with edges set at the measured recoverability threshold (tracking_dev
# edge at 2 cm, the same tolerance used in r_exec).
if planner_status == OK:
    f_t = NONE
else:
    f_t = quantize(r_t)   # 3 x 3 x 3 bins over collision, tracking_dev, progress_delta

# Step 2 - single forward pass, same decision head
q_1..q_8 = argmax over keyframe-choice logits given (I_t, k_{t-1}, f_t)
q_9      = argmax over recovery logits given (I_t, k_{t-1}, f_t)
           # recovery vocabulary: {RESELECT_KEYFRAME, REQUERY_UPDATED_OBS,
           #                      CORRECTIVE_SUBGOAL, ABORT}
attr_hat = softmax attribution head over {WRONG_KEYFRAME, UNREACHABLE_KEYFRAME, EXEC_ERROR}

# Step 3 - execution
if q_9 == RESELECT_KEYFRAME:      planner.execute(q_1..q_8)
elif q_9 == REQUERY_UPDATED_OBS:  re-capture I_t, re-run Step 2 (max 2 retries)
elif q_9 == CORRECTIVE_SUBGOAL:   planner.execute(subgoal_from(q_1..q_8))
else:                             terminate episode

# Step 4 - decomposed reward for RURL (per transition)
# r_wrong: keyframe choice inconsistent with demonstration/rollout keyframe
# r_unreach: planner infeasible or collision on the chosen keyframe
# r_exec:    tracking deviation above 2 cm after a feasible plan
R_t = w_task * 1[task_success] - w_wrong * 1[wrong_keyframe]
      - w_unreach * 1[unreachable_keyframe] - w_exec * |tracking_dev| / 0.02
# w_task=1.0, w_wrong=0.3, w_unreach=0.5, w_exec=0.4 (tuned on 5% held-out RLBench-18 episodes)

# Counterfactual probe (planner-side, text-free, within the same forward-pass budget):
# after a failure, re-query the planner on the top-k=3 alternative keyframes
# from the same kinematic state; label the cause by which alternative succeeds.
# This replaces the single-shot residual-to-cause attribution with a
# counterfactual-sufficient label.
# Attribution target is a soft multi-label vector over the three channels,
# not a hard argmax of R_t, so overlapping causes are representable:
#   y_attr = normalize([1[wrong_keyframe], 1[unreachable_keyframe], 1[exec_error]])
# Attribution loss: cross-entropy(attr_hat, y_attr) with label smoothing 0.05.
```

**Why this design.** We chose to append a ninth question to the existing eight-question head rather than add a separate recovery policy module because the recovery decision is conditioned on exactly the same (image, previous keyframe) surface as keyframe selection, so a single head preserves the one-forward-pass, sub-second latency that distinguishes JevBot from token-reasoning robot-use agents, accepting the cost that the recovery vocabulary is fixed and cannot express novel recovery behaviors. We chose quantized planner residuals as the failure context rather than raw continuous residuals because the decision head is a discrete multiple-choice classifier and binning keeps the input distribution aligned with its training regime, accepting the cost that residual magnitudes below bin resolution are invisible. We chose a three-channel decomposed reward rather than JevBot's binary task reward because the binary signal assigns identical credit to a wrong keyframe and a planner collision, which makes attribution unidentifiable; the decomposition accepts the cost of three additional reward hyperparameters that must be tuned per embodiment. This is not a variant of Process Reward Models or VinePPO: those assign step-level credit by Monte-Carlo rollouts from a value model, whereas here credit is assigned from the planner's own residual signature, which is a physical measurement rather than a learned value estimate.

**Why it measures what we claim.** The quantized residual vector `f_t` measures the motivation-level concept of execution-failure context because the planner's infeasibility, collision, and tracking residuals are deterministic functions of the chosen keyframe and the observed kinematic state, under the assumption that residual bins are finer than the physical tolerance that distinguishes a recoverable from an unrecoverable error; this assumption fails when two physically distinct failures fall in the same bin, in which case `f_t` reflects only the coarsened failure class rather than the true failure cause. The recovery answer `q_9` measures failure-aware decision closure because every planner failure maps to a non-empty recovery vocabulary entry, under the assumption that the four recovery actions span the reachable recovery space; this assumption fails when a failure requires a recovery behavior outside the vocabulary, in which case `q_9` reflects the nearest available recovery rather than a correct one. The attribution head `attr_hat` measures identifiable per-failure credit because each reward channel is a disjoint indicator over planner status and keyframe consistency, under the assumption that the three failure channels are mutually exclusive per transition; this assumption fails when a wrong keyframe simultaneously causes a collision and tracking deviation, in which case `attr_hat` reflects the dominant channel rather than a unique cause. The counterfactual probe and soft multi-label target in Step 4 are the concrete calibration that tests this assumption: attribution accuracy is measured against ground-truth failure causes in simulation, and the bin sweep selects the resolution at which the mutual-exclusivity assumption holds best.

## Contribution

(1) A failure-closed decision interface that appends a ninth recovery question with a fixed four-entry vocabulary and a quantized planner-residual context to JevBot's text-free eight-question keyframe head, keeping single-forward-pass inference. (2) A three-channel decomposed reward (wrong-keyframe, unreachable-keyframe, planner-execution) with a paired attribution head that makes per-failure credit identifiable from planner residuals rather than from learned value estimates. (3) A closed-loop training and evaluation protocol on RLBench-18 and a real robot that reports failure-attribution accuracy alongside success rate and per-round latency.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | RLBench-18 plus real-robot trials | Matches JevBot's evaluation surface and failure regimes |
| Primary metric | Success rate at fixed round budget | Captures recovery benefit without latency confound |
| Secondary metric | Attribution accuracy on mixed-failure episodes | Tests the mutual-exclusivity assumption and the counterfactual probe |
| Secondary metric | Per-round latency (s) | Tests the sub-second, no-text decision claim |
| Baseline | JevBot (text-free eight-question model) | Isolates the ninth-question recovery contribution |
| Baseline | Token-reasoning robot-use agent | Tests the sub-second, no-text decision claim |
| Baseline | JevBot with binary task reward | Isolates the decomposed-reward attribution channel |
| Ablation-of-ours | FCKD without attribution head | Tests whether attribution supervision adds anything |
| Ablation-of-ours | FCKD with hard argmax attribution target | Tests whether the soft multi-label target improves mixed-failure attribution |
| Ablation-of-ours | FCKD with fixed 3x3x3 bins vs. swept bin counts {2,3,4,5} | Tests whether bin resolution is finer than the recoverability threshold |

### Why this setup validates the claim

The central claim is that appending a closed recovery question and a three-channel decomposed reward lets a text-free keyframe decision model close planner failures that the original eight-question model cannot, without surrendering its one-forward-pass latency. RLBench-18 is the right dataset because it is the surface on which JevBot's success rate and per-round cost were established, and it contains the collision, infeasibility, and tracking-deviation events that the recovery vocabulary is meant to address; the real-robot trials check that the residual bins transfer off simulation. Success rate at a fixed round budget is the right primary metric because it directly measures whether a failure that would have ended or stalled an episode is recovered, while holding the number of decision rounds constant so that a gain cannot be explained by simply taking more attempts. JevBot itself is the baseline that tests the recovery sub-claim, since it shares the eight-question head and differs only in the absence of question nine. The token-reasoning agent tests the latency sub-claim, and the binary-reward variant tests whether the decomposed reward and attribution head contribute beyond the extra question. The no-attribution ablation separates the effect of the recovery vocabulary from the effect of the attribution supervision. The mixed-failure attribution-accuracy metric and the bin sweep are the concrete calibration that tests the load-bearing assumption: if the three channels are not mutually exclusive, attribution accuracy on mixed-failure episodes will be low and the soft multi-label target will outperform the hard argmax target; if the bins are coarser than the recoverability threshold, the sweep will show attribution accuracy increasing with bin count up to the threshold.

### Expected outcome and causal chain

**vs. JevBot (text-free eight-question model)** — On a case where the chosen keyframe is reachable but the planner reports a collision or tracking deviation above tolerance, JevBot produces the same eight answers and re-selects blindly or stalls, because it has no channel in which a planner failure can be represented or answered. Our method instead receives the quantized residual in `f_t`, emits a recovery answer from the closed vocabulary, and either reselects, re-queries the updated observation, or executes a corrective subgoal. We expect a noticeable success-rate gap concentrated on episodes containing at least one planner failure, with near-parity on episodes whose plans execute cleanly.

**vs. Token-reasoning robot-use agent** — On a case where the arm is near a cluttered obstacle and the next keyframe is ambiguous, the token-reasoning agent produces a long textual rationale before moving, so a single round takes seconds and the episode exhausts its time budget before the manipulation completes. Our method instead answers all nine questions in one forward pass over the same image and previous keyframe, because the recovery decision is conditioned on exactly the same surface as keyframe selection. We expect comparable or slightly lower success on easy episodes but a clear advantage in completed-episode count under a fixed wall-clock budget, with per-round latency staying in the sub-second regime.

**vs. JevBot with binary task reward** — On a case where a wrong keyframe causes both a collision and a tracking deviation, the binary-reward variant assigns identical credit to the keyframe error and the execution error, so the attribution head cannot separate them and the recovery answer is learned as an undifferentiated retry. Our method instead uses the three disjoint reward channels to label the transition as a wrong-keyframe or unreachable-keyframe event, so the recovery vocabulary is selected for the actual cause. We expect the largest gap on the mixed-failure subset, where attribution is identifiable, and parity on single-cause failures.

**vs. FCKD with hard argmax attribution target** — On mixed-failure episodes where a wrong keyframe simultaneously causes a collision and a tracking deviation, the hard argmax target collapses the two causes into one channel, so the attribution head cannot represent the overlap. Our method instead uses the soft multi-label target `y_attr = normalize([1[wrong_keyframe], 1[unreachable_keyframe], 1[exec_error]])`, so overlapping causes are representable. We expect higher attribution accuracy on mixed-failure episodes and no degradation on single-cause episodes.

### What would falsify this idea

If the gain over JevBot is uniform across all episodes rather than concentrated on episodes containing planner failures, or if the binary-reward variant matches FCKD on the mixed-failure subset where attribution should be identifiable, then the recovery question and decomposed reward are not doing the work claimed. A second falsifying pattern is a large success gain accompanied by per-round latency rising into the token-reasoning regime, which would mean the one-forward-pass premise has been lost. A third falsifying pattern is attribution accuracy on mixed-failure episodes that does not improve with the soft multi-label target or with bin-count sweeps, which would mean the load-bearing mutual-exclusivity assumption is false and the residual signature is not a counterfactual-sufficient identifier of the failure cause.

## References

1. JevBot: Embodied Decision Models as Efficient Robot-Use Agents
