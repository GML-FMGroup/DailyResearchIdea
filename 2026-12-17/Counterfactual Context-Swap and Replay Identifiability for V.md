# Counterfactual Context-Swap and Replay Identifiability for Vision-Language-Action Models

## Motivation

Current VLA evaluations report a single success rate under context manipulation, which structurally conflates a policy that reads and conditions on planner context with one that ignores the context and replays memorized action sequences. The planner-context study (What Should a Planner Tell an Action Model?) varied planner-context content while holding the task fixed but retained success rate as the sole outcome, and LIBERO-PRO shows that standard success can collapse to 0.0% under reasonable perturbations, exposing memorization rather than task understanding. Because no evaluation isolates whether context causally changes the action distribution independently of trajectory recall, the field cannot tell whether reported context-conditioning gains reflect genuine context-conditioned task understanding or memorized action replay.

## Key Insight

Under a context-swap intervention that holds the visual observation and task fixed while replacing only the planner context, genuine context-conditioned policies must change their action distribution in a context-specific, representation-separable way, whereas memorized-replay policies are invariant to the swap; thus the joint pattern of swap sensitivity, replay detection, and representation separability identifies which mechanism a VLA is actually using rather than reporting a single success rate.

## Method

**What it is.** We introduce CIPHER (Context-Intervention Protocol for Hybrid Evidence of Reasoning), an identifiability protocol that takes a trained VLA, a set of task episodes with paired planner contexts, and produces a per-policy decomposition of context-manipulation success into a context-conditioned-understanding score and a memorized-action-replay score. Inputs are (observation o_t, instruction i, planner context c, action sequence a_{1:T}); outputs are three per-episode quantities: counterfactual swap sensitivity S, replay-detection score R, and representation separability D, plus a decision label (context-conditioned / replay-driven / mixed).

**Load-bearing assumption (stated explicitly).** CIPHER's decomposition treats S, R, and D as conditionally independent evidence channels for three distinct mechanisms, so that the product U = S(1−R)D and M = R(1−S) can be read as a valid per-episode decomposition of success into context-conditioned understanding versus memorized replay. This assumption is not free: S and D are computed from the same forward pass on the same context tokens, so a policy sensitive to context surface form (paraphrase, token order, prompt template) raises both S and D without any change in task-relevant behavior; and a policy that ignores the instruction channel produces outputs invariant to corrupted/messy tokens, so R and (1−S) co-occur by construction rather than being independent views. We therefore make the assumption explicit and add two matched-format controls that subtract the confounds before the channels are combined: a paraphrase control for S and a task-geometry-matched null bank for R. The channels are then reported as a 2D scatter of (S_sem, R_excess) with the label as a region assignment, and we drop the claim that the channels are independent evidence.

**How it works.**
```pseudocode
# Phase 1: Counterfactual context-swap intervention (with matched-format control)
for each episode e = (o_{1:T}, i, c, a_{1:T}) in benchmark:
    c_swap = sample_context_from_same_task_different_plan(e)   # same task, different planner context
    c_para = paraphrase_context(c)                             # semantically equivalent, different surface form
    c_null = empty_context()
    a_orig  = VLA(o_{1:T}, i, c)
    a_swap  = VLA(o_{1:T}, i, c_swap)
    a_para  = VLA(o_{1:T}, i, c_para)
    a_null  = VLA(o_{1:T}, i, c_null)
    S_raw(e)  = normalized_action_divergence(a_orig, a_swap)   # 0 = invariant, 1 = fully context-sensitive
    S_lex(e)  = normalized_action_divergence(a_orig, a_para)   # lexical/surface-form sensitivity
    S(e)      = max(0.0, S_raw(e) - S_lex(e))                  # semantic swap sensitivity, lexical sensitivity subtracted
    S_null(e) = normalized_action_divergence(a_orig, a_null)   # context-removal sensitivity

# Phase 2: Action-sequence replay detection (with task-geometry-matched null bank)
for each e:
    # nearest-neighbor replay check against the training trajectory bank
    d_nn(e) = min_{a' in TrainBank} DTW_distance(a_orig, a')
    # task-geometry-matched null bank: trajectories from other tasks with the same object layout
    d_null(e) = min_{a' in NullBank_same_layout} DTW_distance(a_orig, a')
    R_excess(e) = 1 - min( max(0.0, d_nn(e) - d_null(e)) / tau_replay, 1.0 )   # proximity beyond geometry
    R(e) = R_excess(e)                                         # tau_replay = 95th pct of within-task DTW
    # context-invariance check: replay is suspected if S(e) < eps_swap AND R(e) > r_hi

# Phase 3: Representation-level separability test
for layer l in probe_layers(VLA):
    h_l(e, c)      = hidden_state(VLA, o_{1:T}, i, c, layer=l)
    h_l(e, c_swap) = hidden_state(VLA, o_{1:T}, i, c_swap, layer=l)
    h_l(e, c_para) = hidden_state(VLA, o_{1:T}, i, c_para, layer=l)
    # linear probe trained to predict context-derived task-relevant attributes
    acc_l = linear_probe_accuracy(h_l, context_attributes)
    # separability: can a linear classifier distinguish c vs c_swap from h_l?
    sep_l = linear_separability(h_l(e,c), h_l(e,c_swap))
    sep_lex_l = linear_separability(h_l(e,c), h_l(e,c_para))   # surface-form separability
    D(e) = max_l ( max(0.0, sep_l - sep_lex_l) * acc_l )        # high only if context is both encoded and separable beyond surface form

# Phase 4: Decomposition and decision (2D region assignment, not a product)
# Report (S_sem, R_excess) as a 2D scatter; label is a region assignment:
label(e) = 'context-conditioned' if S(e) > theta_S and R(e) < theta_R
         else 'replay-driven'    if R(e) >= theta_R and S(e) < eps_swap
         else 'mixed'
# U and M are reported as diagnostic coordinates, not as independent-evidence products:
U(e) = S(e) * (1 - R(e)) * D(e)          # context-conditioned understanding score (diagnostic)
M(e) = R(e) * (1 - S(e))                  # memorized-replay score (diagnostic)
report per-policy: mean S_sem, mean R_excess, mean U, mean M, label distribution, and layer-wise D profile
```

**Why this design.** We chose a paired counterfactual swap (same observation and instruction, only planner context replaced) over simply removing context, because removal conflates context irrelevance with distribution shift and cannot separate a policy that ignores context from one that is confused by missing input; the cost is that swap contexts must be sampled from a matched same-task distribution, requiring a context bank. We chose an explicit DTW nearest-neighbor replay detector over a learned memorization classifier because DTW gives a deterministic, auditable distance to the training trajectory bank and does not require labels for memorization; the cost is sensitivity to trajectory timing noise, which we absorb with a task-specific tau_replay calibrated on held-out within-task pairs. We chose linear separability probes at multiple layers over a single end-to-end disentanglement head because prior work (e.g., layer-wise probing in the planner-context study and OpenVLA symbolic-state probing) shows context information is distributed across layers and a learned independence head would assert a statistical independence the tightly coupled VLA representation does not contain; the cost is that linear probes only detect linearly decodable context, so nonlinearly encoded context is under-counted. This differs from the planner-context study's one-factor-at-a-time success-rate comparisons and from LIBERO-PRO's perturbation success collapse: neither computes a counterfactual swap sensitivity jointly with a trajectory-bank replay distance and a representation separability product, so neither can decompose success into understanding versus replay.

**Why it measures what we claim.** The swap sensitivity S(e) measures context-conditioned task understanding because it assumes that under a valid same-task context swap, a policy that genuinely conditions on planner context must change its action distribution in a context-specific way; this assumption fails when the swapped context is semantically equivalent to the original (e.g., paraphrases) or when the policy is sensitive to surface form rather than meaning, in which case S reflects lexical sensitivity rather than task understanding. The replay score R(e) measures memorized action replay because it assumes that a policy replaying training trajectories will produce action sequences close in DTW distance to the training bank and invariant to context swaps; this assumption fails when a genuine policy happens to produce a trajectory similar to a training example by task geometry, in which case R reflects task similarity rather than memorization. The separability product D(e) measures representation-level context encoding because it assumes that context-conditioned understanding requires a linearly separable context representation that also carries task-relevant attributes; this assumption fails when context is encoded nonlinearly or entangled with observation features, in which case D under-reports genuine conditioning. The composite U(e)=S(1-R)D measures context-conditioned understanding only under the joint assumption that swap sensitivity, replay distance, and separability are independent evidence channels; this fails when a policy is both replay-driven and superficially context-sensitive (e.g., context changes only a prefix token), in which case U over-credits understanding and the mixed label must be inspected. The matched-format controls (S_lex, sep_lex_l, d_null) are the concrete tests for these failure modes: S_sem subtracts lexical sensitivity, R_excess subtracts task-geometry proximity, and D subtracts surface-form separability.

## Contribution

(1) CIPHER, an identifiability protocol that jointly applies counterfactual context-swap interventions, DTW-based action-sequence replay detection against the training trajectory bank, and layer-wise linear separability probes to decompose VLA context-manipulation success into context-conditioned understanding versus memorized action replay. (2) A design principle that context-conditioning claims for VLAs must be reported as a triple (swap sensitivity, replay score, representation separability) rather than a single success rate, because success under context manipulation is not identifiable from success alone. (3) A reusable evaluation harness and per-episode decomposition labels (context-conditioned, replay-driven, mixed) applicable to existing VLA families and benchmarks.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | RoboMME paired planner-context episodes | Same-task context swaps already feasible and documented |
| Primary metric | Per-policy label distribution (context-conditioned / replay-driven / mixed) | Directly tests the claimed decomposition, not raw success |
| Baseline | Instruction-only VLA (no planner context) | Tests whether context conditioning is real, not lexical noise |
| Baseline | Planner-context-trained VLA (full 9B/27B outputs) | Tests whether added context reflects understanding or memorized replay |
| Baseline | LIBERO-PRO-perturbed VLA | Tests whether our protocol localizes the known memorization collapse |
| Ablation-of-ours | CIPHER with swap removed (removal-only, no c_swap) | Isolates the counterfactual swap as the discriminating channel |
| Ablation-of-ours | CIPHER with paraphrase control removed (S_raw instead of S_sem) | Isolates lexical-sensitivity subtraction |
| Ablation-of-ours | CIPHER with null-bank control removed (d_nn instead of R_excess) | Isolates task-geometry subtraction |
| Calibration | Synthetic ground-truth policies (hand-coded context-conditioned and replay policies) | Validates that S, R, D separate known mechanisms |

### Why this setup validates the claim

The central claim is that success under planner context decomposes into context-conditioned understanding and memorized action replay, and that these are separable per policy. A dataset with paired same-task planner contexts (RoboMME) is required because only then can the counterfactual swap hold observation and instruction fixed while changing only the context that is supposed to drive behavior. The instruction-only baseline tests the sub-claim that context genuinely changes action distributions at all; if it matches the context-trained policy on our S and D channels, the protocol is measuring nothing. The planner-context-trained baseline tests the harder sub-claim that context-induced success can still be replay: it is the policy most likely to score high on raw success yet low on S and high on R, which is exactly the mixed pattern our label distribution should expose. LIBERO-PRO-perturbed VLA tests whether our decomposition localizes the memorization collapse that benchmark already documents, rather than merely re-measuring success. The removal-only ablation is the load-bearing control: if dropping c_swap leaves the per-policy decomposition unchanged, then the swap channel adds no information and the claimed identifiability does not exist. The paraphrase and null-bank ablations are the concrete tests for the load-bearing independence assumption: if S_raw and S_sem give the same label distribution, lexical sensitivity is not a confound; if d_nn and R_excess give the same label distribution, task geometry is not a confound. The synthetic-policy calibration validates that the three channels separate known mechanisms before they are applied to real checkpoints. The primary metric is the label distribution rather than success rate because success alone cannot distinguish a policy that understands context from one that replays training trajectories; the label distribution is the observable that the claim predicts. Layer-wise D profiles are reported as a secondary diagnostic to check that any context-conditioned label is backed by separable representation, not by surface-form sensitivity.

### Expected outcome and causal chain

**vs. Instruction-only VLA (no planner context)** — On a case where the planner context specifies a subgoal order (e.g., clear the plate before placing the cup), the instruction-only baseline produces a context-invariant action sequence because it has no channel for planner context, so its S(e) is near zero by construction. Our method instead computes S against a matched same-task swap and a null context, so the same episode yields a low S but also a low R (its trajectory is not close to the training bank) and a low D (no context is encoded), producing a "mixed" or indeterminate label rather than a false "context-conditioned" one. We expect the instruction-only policy to show uniformly low S and D across subsets, with the gap between it and the context-trained policy concentrated on episodes where the swapped context changes the required action order, not on episodes where contexts are paraphrases.

**vs. Planner-context-trained VLA (full 9B/27B outputs)** — On a case where the target object is replaced by an irrelevant item, the context-trained baseline still executes the memorized grasp sequence because its success was driven by training-trajectory replay rather than context-conditioned perception; its action sequence stays close to the training bank (high R) and nearly invariant to the swap (low S), so it receives a replay-driven label despite high raw success. Our method instead detects the high DTW proximity and the swap invariance jointly, and the separability probe shows the context attributes are not linearly decodable at the layers that feed action prediction, so U collapses while M stays high. We expect this baseline to show a large replay-driven fraction and a success-to-U gap that is largest on object-substitution and instruction-corruption subsets, with near-parity on standard LIBERO episodes where replay happens to be correct.

**vs. LIBERO-PRO-perturbed VLA** — On a case where the instruction is corrupted or replaced with messy tokens, the perturbed baseline's outputs remain unchanged because it has learned to ignore the instruction channel, which LIBERO-PRO reports as a success collapse to near zero under perturbation; that collapse is a single scalar and cannot say whether the failure is replay or missing conditioning. Our method instead assigns the same episode a replay-driven label via high R and low S, and the layer-wise D profile shows no separable context representation at the action-prediction layers, so the collapse is attributed to a specific mechanism rather than to perturbation severity. We expect our protocol to reproduce LIBERO-PRO's collapse direction while adding a decomposition: the perturbed policy should show high M and low U on the same episodes, and the removal-only ablation should show a smaller, less stable separation, confirming the swap channel is what localizes the failure.

### What would falsify this idea

If the per-policy label distribution is effectively identical between the full CIPHER protocol and the removal-only ablation, or if the replay-driven fraction does not concentrate on the object-substitution and instruction-corruption subsets where the predicted failure mode lives, then the counterfactual swap and replay channels are not adding identifying information and the central decomposition claim is wrong. Likewise, if policies labeled context-conditioned show no layer-wise D separation above the instruction-only baseline, the separability channel is not measuring what we claim and U should not be trusted as an understanding score.

## References

1. What Should a Planner Tell an Action Model? An Empirical Study of Context Conditioning in Vision-Language-Action Models
2. Hi Robot: Open-Ended Instruction Following with Hierarchical Vision-Language-Action Models
3. Probing a Vision-Language-Action Model for Symbolic States and Integration into a Cognitive Architecture
4. Cognitive LLMs: Towards Integrating Cognitive Architectures and Large Language Models for Manufacturing Decision-making
5. Is Bigger and Deeper Always Better? Probing LLaMA Across Scales and Layers
6. RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control
7. RACER: Rich Language-Guided Failure Recovery Policies for Imitation Learning
