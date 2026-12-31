# Calibrated Success Predicates for Non-Checkable GUI Tasks

## Motivation

Existing GUI agent training and evaluation pipelines define success through programmatically checkable outcomes or fixed annotation labels: Youtu-VL-GUI builds tasks whose outcomes a program can check and trains on verified demonstrations, macOSWorld scores agents on fixed interactive task success, and GUI-World evaluates understanding through human-MLLM annotated question-answer pairs. Because these signals are tied to specific checkable or annotated endpoints, they do not establish a transferable success predicate when the real task criterion is non-programmatic, such as whether a desktop workflow was completed correctly or whether a dynamic multi-window interaction was understood; the structural root cause is that reward and evaluation signals are defined per-benchmark rather than as a calibrated, transferable predicate over agent trajectories and GUI states.

## Key Insight

A success predicate trained on checkable outcomes and annotated GUI-World question-answer pairs becomes transferable to non-checkable tasks only if it is calibrated as a monotone likelihood-ratio over paired success/failure trajectory evidence, because the paired contrast identifies the decision boundary independent of the specific task's checkability mechanism.

## Method

**What it is.** We introduce CALIPSO (Calibrated Likelihood-ratio Predicate for Success Outcomes), a learned verifier that takes a GUI agent trajectory (screenshots, actions, and task instruction) and outputs a calibrated success probability plus a pairwise preference score. It is trained on program-checkable tasks from Youtu-VL-GUI-style harnesses and on GUI-World-style annotated question-answer pairs, then calibrated against human judgments on non-checkable tasks.

**Load-bearing assumption (stated explicitly).** CALIPSO assumes that a trajectory-level success predicate trained on program-checkable success/failure pairs and GUI-World QA labels learns a task-agnostic notion of 'success' whose raw score is a monotone function of human success judgments on non-checkable desktop tasks, so that isotonic calibration on 500 human labels can recover human-aligned ordering. Two consequences follow and are made explicit here: (i) isotonic regression is monotone by construction, so it can only re-shape an ordering the verifier already produces — if the raw score ranks a stray-dialog failure above a clean success, no monotone map can fix that ordering, and calibration cannot be credited with restoring it; (ii) the paired-contrast construction assumes tau+ and tau- differ only in outcome, but GUI agent rollouts are stochastic and state-dependent, so the logistic loss can fit incidental style/length/latency differences. Both consequences are tested directly in the experiment (pre- vs. post-calibration ranking accuracy, and matched vs. unmatched pair diagnostics).

**How it works.**

```pseudocode
# Phase 1: Paired contrast construction
Input: checkable task set T_check with programmatic success labels y in {0,1}
Input: annotated GUI-World-style QA pairs (instruction, screenshots, answer, human label)
For each task t in T_check:
    collect trajectories tau+ (program-checkable success) and tau- (program-checkable failure)
    form contrastive pairs (tau+, tau-) sharing task instruction and initial state
    # nuisance matching: record per-trajectory nuisance vector n(tau) = (action_count, wall_clock_latency,
    #   terminal_state_diff_size, screenshot_count); tag each pair as matched if |n(tau+) - n(tau-)| is
    #   within 1 std of the task-level nuisance distribution on all four coordinates, else unmatched
For each QA pair:
    form contrastive pairs (answer+, answer-) from human-annotated correct/incorrect responses

# Phase 2: Success predicate training
Verifier V_theta: (instruction, screenshot sequence, action sequence) -> scalar score s
Objective: pairwise logistic loss over contrastive pairs
    L = sum_{(tau+, tau-)} log(1 + exp(-(s(tau+) - s(tau-))))
    + lambda * BCE(V_theta(qa), human_label)   # lambda = 0.5, held-out tuned
    + mu * L_nuisance   # mu = 0.1, held-out tuned; L_nuisance = sum_{(tau+,tau-) matched} |s(tau+) - s(tau-)| penalized
                        #   only on nuisance-matched pairs, so the score difference is forced to track outcome
                        #   rather than style/length/latency
Train V_theta as a lightweight head on frozen GUI-World/SpiritSight-style visual encoder
(shared encoder from UGround/OS-Atlas-style grounding backbone; head = 2-layer MLP, hidden 512, GeLU)
# Training: AdamW, lr 1e-4 for head, batch 32 pairs, 3 epochs, 1x A100-40GB (~6 GPU-hours)

# Phase 3: Calibration on non-checkable tasks
Collect human judgments h in {0,1} on N=500 non-checkable tasks (macOSWorld-style desktop workflows,
GUI-World dynamic multi-window scenarios); 200 of the 500 selected by active learning (uncertainty sampling
on |s - 0.5|) to concentrate labels near the decision boundary
Fit isotonic regression mapping raw score s -> calibrated probability p_hat
with 5-fold cross-validation; report ECE and Brier score on held-out fold
# Report ranking accuracy on human-labeled pairs BEFORE calibration (raw s) and AFTER calibration (p_hat)
# so the calibration claim is falsifiable rather than tautological

# Phase 4: Transfer evaluation
For each non-checkable task:
    run agent -> trajectory tau
    s = V_theta(tau); p_hat = isotonic(s)
    compare p_hat against human judgment h
    also evaluate ranking: does p_hat(tau_success) > p_hat(tau_failure) on held-out human-labeled pairs?
    also evaluate ranking on raw s (pre-calibration) to separate discrimination from calibration
```

**Why this design.** We chose paired contrastive training over direct binary classification because checkable tasks provide natural success/failure pairs from the same initial state, which removes task-difficulty confounds that binary labels alone would leave in the predicate; the cost is that contrastive pairs require generating or harvesting both outcomes, which is more expensive than single-label collection. We chose a frozen visual encoder with a lightweight trained head over end-to-end fine-tuning because the goal is a transferable predicate, not a new grounding model, and freezing preserves the encoder's cross-platform grounding ability established by UGround and OS-Atlas; the cost is that the head may underfit task-specific visual cues. We chose isotonic regression over temperature scaling for calibration because isotonic regression makes no parametric assumption about the score-to-probability mapping and is monotone by construction, which is required for the ranking property; the cost is that isotonic regression needs more human-labeled calibration points and can overfit small calibration sets, mitigated by 5-fold cross-validation. We added the nuisance-matching term L_nuisance because the paired-contrast assumption (tau+ and tau- differ only in outcome) is violated by stochastic, state-dependent rollouts; the cost is that matched pairs are scarcer than all pairs, so the term is applied only to the matched subset. This differs from Process Reward Models (Lightman 2023) and VinePPO-style Monte-Carlo prefix rewards, which assign step-level credit within a single trajectory; CALIPSO instead learns a trajectory-level predicate from cross-trajectory pairs and explicitly calibrates it against human judgments on non-checkable tasks, a quantity those methods do not produce.

**Why this measures what we claim.** The pairwise logistic loss measures transferable success discrimination because the assumption that checkable success/failure pairs share task instruction and initial state makes the score difference s(tau+) - s(tau-) isolate outcome quality rather than task difficulty; this assumption fails when the failure trajectory differs from the success trajectory in incidental ways (e.g., different random UI latency), in which case the loss reflects trajectory-style differences rather than success — the nuisance-matching term and the matched-vs-unmatched diagnostic test exactly this. The isotonic-calibrated probability p_hat measures human-aligned success likelihood because the assumption that human judgments on non-checkable tasks are a monotone function of the verifier's raw score makes isotonic regression the correct calibration map; this assumption fails when human judges weight criteria the verifier never saw during checkable training (e.g., aesthetic quality of a desktop layout), in which case p_hat reflects checkable-outcome similarity rather than human success — and because isotonic regression is monotone, it cannot repair an ordering the raw score already gets wrong, which is why pre- and post-calibration ranking accuracy are both reported. The held-out ranking accuracy (p_hat(tau_success) > p_hat(tau_failure)) measures transferable ordering because the assumption that human-labeled success/failure pairs on non-checkable tasks are drawn from the same distribution as the calibration set makes held-out ranking an unbiased estimate; this assumption fails under distribution shift across platforms (e.g., macOS to Windows), in which case ranking accuracy reflects in-distribution calibration rather than cross-platform transfer.

## Contribution

(1) CALIPSO, a calibrated success-predicate verifier trained on paired checkable-outcome contrasts and GUI-World-style annotated QA pairs, producing a monotone calibrated success probability for GUI agent trajectories. (2) A calibration-and-transfer evaluation protocol that measures whether a verifier trained only on checkable outcomes ranks and calibrates human success judgments on non-checkable desktop and dynamic multi-window tasks. (3) A paired-contrast dataset construction procedure that harvests success/failure trajectory pairs from program-checkable GUI harnesses for predicate training.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | macOSWorld + GUI-World non-checkable tasks | Human-judged, dynamic, multilingual desktop workflows |
| Primary metric | Held-out pairwise ranking accuracy | Directly tests whether calibrated scores order successes above failures |
| Baseline | Raw V_theta score (no isotonic calibration) | Isolates calibration contribution from discrimination |
| Baseline | Binary success classifier (same encoder) | Tests whether contrastive pairs beat single-label training |
| Baseline | Step-level PRM-style verifier | Tests trajectory-level predicate against prefix-reward credit |
| Ablation-of-ours | CALIPSO without paired contrastive loss | Isolates the paired-outcome training signal |
| Ablation-of-ours | CALIPSO without nuisance-matching term (mu = 0) | Isolates the confound-control contribution |
| Diagnostic | Matched vs. unmatched pair score-difference distribution | Directly tests the same-initial-state confound-removal assumption |

### Why this setup validates the claim

The central claim is that a trajectory-level predicate trained on paired checkable outcomes, then isotonic-calibrated against human judgments, transfers to non-checkable desktop tasks as a human-aligned success ranking. Each row tests a distinct sub-claim. The raw-score baseline removes calibration and therefore tests whether isotonic mapping is what buys human alignment rather than discrimination alone; because isotonic regression is monotone, any ranking-accuracy difference between raw s and p_hat is bounded by the ordering the raw score already produces, and we report both so the calibration claim is falsifiable rather than tautological. The binary classifier uses the same frozen encoder and labels but loses the paired same-initial-state structure, so any gap isolates the difficulty-confound removal that contrastive construction is meant to provide. The PRM-style baseline assigns step-level credit within one trajectory and never produces a calibrated trajectory-level probability, so it tests whether cross-trajectory pairs and explicit calibration are doing work that prefix rewards cannot. The ablation removes the pairwise logistic term while keeping data and calibration, testing whether the contrastive objective is the active ingredient. The nuisance-matching ablation (mu = 0) and the matched-vs-unmatched diagnostic directly test the load-bearing assumption that tau+ and tau- differ only in outcome: if the score difference on matched pairs is not larger than on unmatched pairs, the logistic loss is fitting incidental style/length/latency differences rather than outcome quality. Pairwise ranking accuracy is the right primary metric because the claim is ordinal and human-referenced: if calibrated scores order human-judged successes above failures on held-out non-checkable tasks, the predicate transfers; if they do not, no calibration curve can rescue the claim. Calibration error is reported as a secondary diagnostic, not the primary test, because ranking is the property the design explicitly requires.

### Expected outcome and causal chain

**vs. Raw V_theta score (no isotonic calibration)** — On a non-checkable macOSWorld workflow where the agent completes the task but leaves a stray dialog open, the raw score is compressed near the decision boundary because checkable training never saw this failure style, so the baseline misorders this trajectory against a clean success. Our method applies a monotone isotonic map fit on human judgments, which stretches the compressed region and restores the correct ordering because human labels anchor the score-to-probability shape. We expect a modest but consistent ranking-accuracy gain concentrated on boundary-adjacent pairs, with near-parity on clear-cut successes and failures. Because isotonic regression is monotone, we expect the gain to come only from pairs whose raw-score ordering is already correct but whose probability spacing is compressed; pairs the raw score orders incorrectly cannot be fixed by calibration, and we report the fraction of such pairs explicitly.

**vs. Binary success classifier (same encoder)** — On a task where two trajectories share the instruction and initial state but differ only in whether the final submit action landed, the binary classifier assigns similar probabilities because task difficulty dominates its single-label gradient and it never sees the matched pair. Our method trains on the explicit (tau+, tau-) contrast from the same initial state, so the logistic loss pushes the score difference apart and removes the shared difficulty component. We expect a clear gap on same-initial-state pairs and much smaller differences on pairs drawn from different tasks, which is the diagnostic signature of confound removal. We report the score-difference distribution on matched versus unmatched pairs to confirm this signature rather than asserting it.

**vs. Step-level PRM-style verifier** — On a multi-window GUI-World scenario where early steps look correct but a late action corrupts state, the PRM-style verifier rewards the well-formed prefix and produces a high aggregate score, misranking the failed trajectory above a shorter clean success. Our method scores the whole trajectory against a human-calibrated predicate trained on outcome pairs, so the corrupted terminal state lowers the score directly. We expect our ranking accuracy to exceed the PRM baseline specifically on long trajectories with late failures, with parity on short tasks where prefix and outcome agree.

**vs. CALIPSO without nuisance-matching term (mu = 0)** — On a pair where tau+ and tau- share the initial state but tau- has a longer action count or higher latency, the mu = 0 model can separate them on style rather than outcome. With the nuisance-matching term active, the score difference on matched pairs is forced to track outcome. We expect the mu = 0 ablation to show a larger matched-vs-unmatched score-difference gap (i.e., more style leakage) and lower ranking accuracy on matched pairs, with the gap shrinking when mu = 0.1 is restored.

### What would falsify this idea

If the ranking-accuracy gain over the binary classifier is uniform across same-initial-state and different-task pairs rather than concentrated on matched pairs, the contrastive confound-removal mechanism is not what drives the result. Likewise, if removing isotonic calibration leaves held-out ranking unchanged on boundary-adjacent human-labeled pairs, the calibration claim is unsupported and the predicate is merely a discriminator; and if the raw score already misorders the stray-dialog failure above the clean success, no monotone calibration map can repair it, which would falsify the claim that calibration restores the correct ordering.

## References

1. Youtu-VL-GUI: A Compact GUI-Only Agent Toward High-Performance Computer Use
