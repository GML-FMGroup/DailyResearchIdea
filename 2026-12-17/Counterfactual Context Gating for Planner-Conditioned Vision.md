# Counterfactual Context Gating for Planner-Conditioned Vision-Language-Action Models

## Motivation

Planner-augmented VLAs are trained and deployed with an undifferentiated language-conditioning pathway, so planner text that carries no marginal information for the current action is still encoded into the action prediction. The context-conditioning study (What Should a Planner Tell an Action Model?) shows that redundant planner context is not free and that layer-wise probes detect zero-gain text still propagating toward action decoding, yet it only diagnoses this behavior through factor-isolated manipulation and never modifies the conditioning pathway. The root cause is architectural: because every planner token enters the same residual stream as instruction tokens, the action head has no mechanism to suppress tokens whose removal would leave the decoded action unchanged, and standard next-action likelihood training provides no signal that distinguishes informative from zero-gain context.

## Key Insight

A planner token is zero-gain for an action exactly when the action distribution is invariant to replacing that token with a counterfactual null context, so a per-token gate trained on the divergence between factual and context-dropped action decodings identifies suppressible tokens without any independence assumption between planner text and action semantics.

## Method

## CausalGate: counterfactual context gating for planner-conditioned VLAs

**(A) What it is.** CausalGate is a token-level gating module inserted between the VLM backbone's language-token representations and the action head of a VLA. It takes as input the layer-L hidden states of planner-text tokens plus the instruction and visual tokens, and outputs a soft mask $g \in [0,1]^{T_p}$ over planner tokens that multiplicatively scales their key/value contributions before action decoding, together with the gated action distribution.

**(B) How it works.**

```pseudocode
# Inputs: visual tokens V, instruction tokens I, planner tokens P (length T_p)
# Backbone: pretrained VLM, layers 1..L; action head A_theta
# Gate_phi: 2-layer MLP, hidden=256, GeLU, sigmoid output, shared across positions
# NULL_EMBED: learned vector, initialized to the mean of the VLM input-embedding table

PHASE 1 - Counterfactual pair construction (per training example)
  h = VLM_layers_1_to_L(V, I, P)              # h_P: planner-token states
  a_fact = A_theta(h)                          # factual action distribution
  # Set-level counterfactual: drop the whole planner span (one extra forward pass)
  h_drop_full = VLM_layers_1_to_L(V, I, NULL_EMBED x T_p)
  a_drop_full = A_theta(h_drop_full)
  delta_full  = D_KL(a_fact || a_drop_full)    # total planner effect for this state
  # Per-token counterfactuals: sample K=8 planner tokens per step (not all T_p)
  # Batched: all K dropped variants in one forward pass (batch dim = K)
  for each sampled planner token j in 1..K:
      P_drop_j = P with token j replaced by NULL_EMBED
      h_drop_j = VLM_layers_1_to_L(V, I, P_drop_j)
      a_drop_j = A_theta(h_drop_j)
      delta_j  = D_KL(a_fact || a_drop_j)      # marginal effect of token j

PHASE 2 - Gate supervision and gate prediction
  # Per-state normalized target: fraction of the total planner effect
  # (invariant to action-distribution entropy and to token redundancy)
  rho_j    = delta_j / (delta_full + eps)      # eps = 1e-6
  target_j = 1[rho_j > tau_rel]                # tau_rel = 0.05 (calibrated on held-out)
  # tau_rel calibrated on a held-out split of 512 examples: sweep tau_rel in
  # {0.01, 0.02, 0.05, 0.10, 0.20}, pick the value maximizing agreement between
  # target_j and the argmax-invariance check below
  g_hat    = Gate_phi(h_P, h_I)                # sigmoid, shared across positions
  L_gate   = BCE(g_hat, target) + lambda * mean_j(g_hat_j)   # lambda = 0.1 sparsity

PHASE 3 - Gated action decoding
  h_gated  = concat(h_V, h_I, g_hat_j * h_P_j for j in 1..T_p)
  a_gated  = A_theta(h_gated)
  L_act    = cross_entropy(a_gated, a_star)    # a_star = demonstrated action

PHASE 4 - Counterfactual context-dropout objective
  sample mask m ~ Bernoulli(1 - g_hat.detach())   # drop tokens the gate calls zero-gain
  a_cf     = A_theta(concat(h_V, h_I, m_j * h_P_j))
  L_cf     = D_KL(stopgrad(a_fact) || a_cf) * (1 - mean(m))  # consistency under dropping

PHASE 5 - Total loss and inference
  L = L_act + beta * L_gate + gamma * L_cf      # beta = 0.5, gamma = 0.2
  at inference: g_hat = Gate_phi(h_P, h_I); tokens with g_hat < 0.5 are masked
                before the action head; action = argmax A_theta(h_gated)
```

**Why this design.** We chose a per-token counterfactual KL target over a learned informativeness head because the latter has no ground truth and would collapse onto surface features such as token length or planner style, whereas the KL target is computed from the model's own action decoder and therefore directly reflects the quantity we want to suppress, accepting the cost that Phase 1 requires extra backbone forward passes per training example (mitigated by sampling 8 tokens per step rather than all, batched into one forward pass, plus one full-span drop pass). We chose a multiplicative gate on key/value contributions over hard token deletion during training because hard deletion gives zero gradient to the gate and makes the gate unlearnable, accepting the cost that the gate must be sharpened by the sparsity penalty and the BCE target rather than by the action loss alone. We chose a detached counterfactual dropout term over jointly optimizing the gate through the dropout because joint optimization lets the gate lower $L_{cf}$ by collapsing to all-zeros, accepting the cost that the gate is trained only by its own BCE supervision and the dropout term acts as a consistency regularizer on the action head. We chose a single shared MLP gate over per-layer gates because the planner-token states at layer $L$ already summarize the residual-stream content that reaches the action head, accepting the cost that we cannot suppress a token at an intermediate layer where it may still influence later planner-token representations. This is structurally different from a learned independence head (which asserts a statistical property the data need not satisfy) and from the factor-isolated probing of What Should a Planner Tell an Action Model?, which measures but never intervenes on the conditioning pathway.

**(D) What the counterfactual target assumes, and how we check it.** The quantity $\delta_j = D_{KL}(a_{fact} \| a_{drop\_j})$ measures the marginal causal effect of planner token $j$ on the decoded action because replacing token $j$ with a null embedding while holding all other inputs fixed is a valid intervention on the conditioning pathway under the assumption that the backbone's representation of token $j$ is localized to position $j$ and does not re-enter through attention to other planner tokens; this assumption fails when planner tokens are strongly correlated (e.g., a repeated phrase where dropping one token leaves the rest carrying the same information), in which case $\delta_j$ reflects redundancy rather than irrelevance and the gate suppresses a token that is jointly necessary. We make this assumption explicit and check it directly: for each sampled token $j$ we record the cosine similarity between $h_{P,j}$ before and after the drop and the attention-mass redistribution across planner positions, and we report the fraction of tokens where the localization assumption is violated (cosine similarity of the dropped position's state below 0.95 or attention mass shifted onto other planner tokens by more than 10%). The gate output $\hat{g}_j$ measures whether token $j$ is zero-gain for action decoding because it is trained to predict $1[\rho_j > \tau_{rel}]$ where $\rho_j = \delta_j / (\delta_{full} + \epsilon)$ is the fraction of the total planner effect attributable to token $j$, under the assumption that this per-state normalized ratio separates numerically negligible KL from task-relevant KL independently of action-distribution entropy; this assumption fails when the action distribution is near-uniform (high-entropy states where even informative tokens produce small KL), in which case the gate suppresses informative tokens and the layer-wise probe will show the action prediction losing sensitivity to context. We verify the gate by checking that masked tokens are those whose removal leaves the action argmax unchanged, not merely whose KL is below a constant. The counterfactual dropout loss $L_{cf}$ measures whether the action head's prediction is invariant to removing gate-suppressed tokens because it compares the factual action distribution to the action distribution under Bernoulli dropping with probability $1-\hat{g}_j$ under the assumption that the dropout mask is independent of the action label; this assumption fails when the gate is correlated with task difficulty, in which case $L_{cf}$ rewards invariance on easy states and penalizes it on hard states, reflecting difficulty rather than context redundancy.

## Contribution

(1) CausalGate, a token-level counterfactual gating module for planner-conditioned VLAs that computes per-token marginal action effects via null-embedding substitution and suppresses zero-gain planner tokens before the action head. (2) A training objective combining a counterfactual KL gate target, a sparsity-regularized BCE gate loss, and a detached context-dropout consistency term that makes the gate learnable without collapsing to all-zeros. (3) A layer-wise probing protocol that verifies suppressed tokens no longer propagate into action prediction, converting the diagnostic finding of prior context-conditioning work into an architectural intervention.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | RoboMME | Planner-conditioned tasks with varying instruction context. |
| Dataset | Hierarchical VLA with situated feedback (Hi Robot-style) | Tests gating under multi-turn planner context. |
| Dataset | Long-horizon manipulation suite (LIBERO-PRO perturbations) | Tests robustness beyond memorized action sequences. |
| Primary metric | Success rate | Directly measures whether gated context improves action decoding. |
| Secondary metric | Inference FLOPs / latency | Quantifies compute savings from masking. |
| Baseline | Instruction-only VLA | Tests whether planner context helps at all. |
| Baseline | Full-planner-output VLA | Tests whether all planner tokens are needed. |
| Baseline | Learned informativeness head | Tests whether counterfactual KL targets are necessary. |
| Baseline | Leave-one-out attribution + hard masking at inference | Tests whether a learned gate adds beyond post-hoc attribution. |
| Baseline | Token-attention-entropy gate | Tests whether attention entropy is a sufficient gate signal. |
| Ablation-of-ours | CausalGate without L_cf | Isolates the counterfactual consistency regularizer. |
| Ablation-of-ours | CausalGate with fixed tau = 0.02 nats (no per-state normalization) | Isolates the per-state normalized target. |
| Ablation-of-ours | CausalGate with single-token ablation only (no full-span delta_full) | Isolates the set-level counterfactual. |

### Why this setup validates the claim

This setup forms a falsifiable test of the central claim that planner-token gating should suppress zero-gain context while preserving task-relevant tokens. The instruction-only baseline establishes the value of planner conditioning; if our method does not beat it, the gate is not extracting useful context. The full-planner-output baseline tests whether all planner tokens contribute, and our method should match or exceed it only if the gate removes genuinely redundant tokens rather than informative ones. The learned informativeness head baseline tests whether the counterfactual KL target is doing real work; if a simpler head performs equally, our causal supervision is unnecessary. The leave-one-out attribution baseline applies the same $\delta_j$ targets but hard-masks at inference without a learned gate, isolating whether the learned gate adds anything beyond post-hoc attribution; the token-attention-entropy gate tests whether attention entropy alone is a sufficient signal. The ablation without the counterfactual dropout term isolates whether the consistency regularizer contributes beyond gate supervision. The fixed-$\tau$ and single-token-ablation ablations isolate the two repairs to the load-bearing assumption: per-state normalization and set-level counterfactuals. Success rate is the right primary metric because the claim is about action decoding quality, not about gate accuracy itself; a gate that predicts KL targets well but does not improve task success would not support the idea. Inference FLOPs/latency reports the compute side of the significance claim.

### Expected outcome and causal chain

**vs. Instruction-only VLA** — On a case where the instruction is underspecified and the planner supplies the missing object or spatial constraint, the instruction-only baseline produces a plausible but wrong action because it has no conditioning pathway for that constraint. Our method instead retains planner tokens whose removal changes the action distribution and suppresses the rest, so we expect a noticeable success-rate gain on planner-dependent tasks and parity on tasks solvable from the instruction alone.

**vs. Full-planner-output VLA** — On a case where the planner output contains repeated or stylistic filler tokens, the full-output baseline produces the same action as with the informative tokens alone but carries unnecessary context that can dilute attention. Our method instead gates those low-$\rho_j$ tokens down before action decoding, so we expect a modest improvement concentrated on tasks with long or redundant planner outputs, with parity on short clean outputs.

**vs. Learned informativeness head** — On a case where surface features such as token length or planner style correlate with task difficulty, the learned head produces gate values that track style rather than causal relevance because it has no ground-truth target. Our method instead supervises the gate with per-token counterfactual KL normalized by the total planner effect, so we expect our gate to suppress tokens that are stylistically salient but action-irrelevant, yielding a larger gain than the learned head specifically on style-confounded subsets.

**vs. Leave-one-out attribution + hard masking at inference** — On a case where the same $\delta_j$ targets are available but no learned gate is trained, the attribution baseline hard-masks tokens below threshold at inference without adapting to the state. Our method instead learns a state-conditioned gate from those targets, so we expect a gain specifically on states where the attribution threshold is miscalibrated (high-entropy or correlated-token states), and parity elsewhere.

**vs. Token-attention-entropy gate** — On a case where planner tokens receive high attention mass but carry no marginal action information, the entropy gate suppresses the wrong tokens because attention mass is not causal relevance. Our method instead uses counterfactual KL, so we expect a larger gain on tasks where attention and causal relevance diverge.

### What would falsify this idea

If our gain over the full-planner-output baseline is uniform across redundant and non-redundant planner outputs, or if the gate suppresses tokens whose removal actually changes the action distribution, then the counterfactual target is not identifying zero-gain context and the central claim is wrong. Likewise, if removing the counterfactual dropout term changes nothing while the learned head matches our performance, the causal supervision is not the source of any benefit; and if the localization check shows the assumption is violated for a large fraction of tokens, the per-token $\delta_j$ target is not a valid causal measure.

## References

1. What Should a Planner Tell an Action Model? An Empirical Study of Context Conditioning in Vision-Language-Action Models
2. Hi Robot: Open-Ended Instruction Following with Hierarchical Vision-Language-Action Models
3. Probing a Vision-Language-Action Model for Symbolic States and Integration into a Cognitive Architecture
4. Cognitive LLMs: Towards Integrating Cognitive Architectures and Large Language Models for Manufacturing Decision-making
5. Is Bigger and Deeper Always Better? Probing LLaMA Across Scales and Layers
6. RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control
7. RACER: Rich Language-Guided Failure Recovery Policies for Imitation Learning
