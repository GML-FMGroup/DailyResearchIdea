# Feasibility-Closed Option Kernels for Vision-Language-Action Models

## Motivation

Across vision-language-action model families (LAPA, CoT-VLA, OTTER, LLaRA, SimLingo) and the open-vocabulary decision model LightDecision-1, the option set is treated as fixed and feasible at inference: a permutation-equivariant head produces a probability distribution over a static set of natural-language options, with no branch modeling option infeasibility or probability-mass redistribution when an option becomes impossible. This is a structural gap at the kernel level, not a per-tree limitation — LightDecision-1's permutation-equivariant head is explicitly order-invariant over a fixed candidate set, so when environmental feedback (e.g., a blocked grasp, an occluded lane) rules out an option, the head must still assign mass to it, and no training signal teaches the model what the conditional distribution over the surviving options should be.

## Key Insight

Feasibility closure is a renormalization invariant: the conditional distribution over surviving options after an infeasibility event must equal the pre-event distribution renormalized by the surviving mass, and this invariant can be enforced as a substitution-consistency constraint that ties the masked post-failure head to the unmasked pre-failure head rather than to any external label.

## Method

```pseudocode
# FARA: Feasibility-Aware Renormalization Attention
# Inputs: multimodal state s, option set O = {o_1..o_K}, feasibility feedback f in {0,1}^K (from classifier or env)
# Outputs: closed distribution p_closed over feasible options, substitution-consistency loss L_sc

PHASE 1 - Pre-failure distribution (LightDecision-1 backbone, retained):
  h_i    = OptionEncoder(o_i, s)                  # per-option branch, shared multimodal state
  z_i    = PermEquivAttention(h_1..h_K; query=q(s))  # order-invariant logits
  p_pre  = softmax(z)                             # distribution over all K options

PHASE 2 - Feasibility signal:
  # learned classifier head on (h_i, s), thresholded at tau=0.5, OR env feedback when available
  c_i    = FeasibilityClassifier(h_i, s) in [0,1]  # 2-layer MLP, hidden=256, GeLU, sigmoid output
  f_i    = 1[c_i >= tau]                          # feasible mask, tau=0.5 default
  # if all f_i = 0, fall back to p_pre (no closure possible)

PHASE 3 - Masked softmax closure:
  z_masked_i = z_i + log(f_i + eps)               # -inf on infeasible options, eps=1e-8
  p_closed   = softmax(z_masked)                  # renormalized over feasible options

PHASE 4 - Substitution-consistency loss:
  # target: pre-failure conditional over surviving options
  p_target_i = p_pre_i * f_i / sum_j(p_pre_j * f_j)
  L_sc = KL(p_target || p_closed)                 # penalize deviation of closed head from renormalized pre-head
  L_total = L_task(p_closed, y) + lambda_sc * L_sc + lambda_feas * BCE(c, f_gt)
  # lambda_sc=1.0, lambda_feas=1.0, AdamW lr=1e-4, batch=64, 20k steps
```

**Load-bearing assumption (stated explicitly).** The method assumes the pre-failure head's conditional distribution over the surviving options is a valid target for post-failure behavior: that p_pre·f/Z is the correct post-failure distribution, so enforcing KL(p_target || p_closed) with p_target defined as that renormalization teaches the model the right conditional rather than merely distilling the pre-head's own miscalibration. This assumption is load-bearing because Phase 3's masked softmax already produces p_closed = p_pre·f/Z by construction, so L_sc has near-zero gradient at the target unless the classifier mask f and the logits z disagree. To make L_sc non-degenerate, the feasibility classifier is trained on a separate signal (annotated infeasibility labels via BCE) and its mask f is computed from the per-option embedding h_i and state s, not from z_i; the independence of f and z is the condition under which KL>0 is possible. The method's own failure mode is when the pre-head is miscalibrated over survivors (e.g., assigns near-zero mass to the eventually-chosen option), in which case L_sc reflects pre-head miscalibration rather than closure error.

**Why this design.** We chose a masked softmax over a separately-trained post-failure policy because the renormalization must be a deterministic function of the pre-failure head — otherwise the model can drift and the substitution-consistency target is undefined; the cost is that when the pre-failure head is badly miscalibrated over surviving options, closure inherits that error. We chose a learned feasibility classifier with a fixed threshold (tau=0.5) over log-prob gating because LightDecision-1's per-option branch already produces a state-conditioned embedding that the classifier can exploit, and a threshold gives a discrete mask that makes the KL target well-defined; the cost is that classifier false positives remove feasible options, so we train it with a BCE term on annotated infeasibility. We chose the substitution-consistency KL over a direct supervised loss on post-failure labels because post-failure labels are scarce (failures are rare in demonstration data), whereas the renormalization target is available whenever a mask is available; the cost is that L_sc is only as good as the pre-failure head's conditional. A domain expert would not describe this as a variant of LightDecision-1's permutation-equivariant head: that head is order-invariant over a fixed feasible set, whereas FARA adds a feasibility-closure operator whose target is defined by an invariance (renormalization) that the original head does not satisfy and is not trained to satisfy.

**Why this measures what we claim.** The substitution-consistency KL measures feasibility-closure consistency because the renormalization identity p_post = p_pre * f / Z is the unique distribution over surviving options that preserves the pre-failure conditional ratios; this assumption fails when the pre-failure head is itself misspecified over surviving options (e.g., it assigns near-zero mass to the eventually-chosen option), in which case L_sc reflects pre-head miscalibration rather than closure error. The feasibility classifier's thresholded output measures option infeasibility because the classifier is trained on annotated infeasibility labels and the threshold is fixed at 0.5; this assumption fails when the classifier is overconfident on out-of-distribution states, in which case the mask reflects classifier bias rather than environmental infeasibility. The masked softmax normalization constant Z measures the surviving probability mass because softmax over the masked logits is exactly the renormalized pre-failure distribution when the mask is correct; this assumption fails when eps leaks mass to infeasible options, in which case p_closed reflects a smoothed rather than exact closure. The independence of the classifier mask f and the logits z is the condition under which L_sc is non-degenerate (KL>0); this assumption fails when f is derived from the same logits as z (making L_sc identically zero), in which case L_sc measures nothing and the closure reduces to standard masking.

## Contribution

['A feasibility-closure operator for option kernels — a masked softmax over a permutation-equivariant head plus a substitution-consistency loss that enforces the renormalization invariant — that any VLA/decision model with an option head can adopt without changing its backbone.', 'A training scheme that derives post-failure supervision from the pre-failure head via the renormalization identity, avoiding the need for dense post-failure labels and making closure trainable from sparse infeasibility annotations.', 'An analysis of when the renormalization target is well-defined and when it inherits pre-head miscalibration, yielding a design principle: closure consistency should be evaluated jointly with pre-head calibration over surviving options.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Open-vocabulary option-selection tasks with injected infeasibility (4B backbone only; 27B pre-registered as secondary) | Provides feasibility ground truth and rare-failure regime |
| Primary metric | Accuracy on feasible options under closure (post-failure) | Directly tests renormalization correctness |
| Baseline | LightDecision-1 (unmasked permutation-equivariant head) | Tests whether closure adds value over raw logits |
| Baseline | Log-prob gating (threshold on p_pre) | Tests learned classifier vs score-based masking |
| Baseline | Post-failure policy trained on scarce failure labels | Tests KL target vs direct supervision |
| Baseline | Formal constrained-decoding / feasibility-masked softmax (LLM literature) | Tests whether renormalization-identity target differs from standard masking |
| Ablation-of-ours | FARA without substitution-consistency KL (λ_sc=0) | Isolates whether KL enforces closure identity |
| Ablation-of-ours | FARA with oracle mask (replaces classifier) | Shows L_sc is non-degenerate when mask and logits are independent |
| Ablation-of-ours | Tau sensitivity sweep {0.3, 0.5, 0.7} | Shows closure result is not an artifact of fixed threshold |

Infeasibility-injection protocol: for each episode, at a pre-registered step t_inj (uniformly sampled from the middle 50% of the episode), one option o_k is marked infeasible by the environment (e.g., blocked grasp, occluded lane); the annotation source is the environment's ground-truth feasibility flag, used only for evaluation and for training the classifier's BCE term. The classifier is trained on a held-out set of 512 annotated infeasibility examples; calibration is reported as AUROC and false-positive rate at tau=0.5 on OOD states.

### Why this setup validates the claim

The central claim is that a feasibility-closure operator applied deterministically to a pre-failure head yields better post-failure option selection than either leaving the head unmasked or learning a separate post-failure policy. The dataset must contain cases where some options become infeasible so that closure is exercised and where failure labels are scarce so the direct-supervision baseline is data-starved. The primary metric — post-closure accuracy over surviving feasible options — is the right detector because it is exactly the quantity that renormalization is supposed to preserve; a method that merely reweights without preserving conditional ratios will show accuracy degradation concentrated on instances where the pre-failure head is well-calibrated over survivors. The unmasked LightDecision-1 baseline tests whether closure matters at all; the log-prob gating baseline tests whether a learned classifier beats score-thresholding; the post-failure-policy baseline tests whether the KL target beats scarce direct labels; the constrained-decoding baseline tests whether the renormalization-identity target provably differs from standard masking. The λ_sc=0 ablation is the critical diagnostic: if removing the substitution-consistency term does not change behavior, the KL is inert and the mechanism claim collapses. The oracle-mask ablation is the non-degeneracy check: if L_sc is non-zero and improves accuracy when the mask is independent of the logits, the KL is doing work; if it is identically zero, the independence assumption is violated. The tau sweep tests robustness to the fixed threshold.

### Expected outcome and causal chain

**vs. LightDecision-1 (unmasked head)** — On a case where one option becomes infeasible mid-episode but retains high pre-failure logit mass, the baseline keeps assigning probability to it because its permutation-equivariant head was trained only over fixed feasible sets and never zeroes mass. Our method instead masks the logit and renormalizes, because the closure operator is a deterministic function of the pre-failure head. We expect a noticeable accuracy gap concentrated on instances with high-mass infeasible options, and near-parity where the infeasible option already had low mass.

**vs. Log-prob gating** — On a case where the pre-failure head is overconfident on an infeasible option (high p_pre but infeasible), log-prob gating fails to mask it because the score conflates preference with feasibility, removing a feasible alternative instead. Our method uses a separately trained classifier head on the per-option embedding, which can flag infeasibility independent of preference magnitude. We expect the gap to concentrate on overconfident-infeasible instances, with parity on well-calibrated ones.

**vs. Post-failure policy trained on scarce failure labels** — On a rare-failure instance where only a handful of post-failure labels exist, the direct-supervision baseline drifts because its target is underdetermined, producing unstable reweighting across survivors. Our method instead derives its target from the renormalization identity, which is available whenever a mask exists, so it stays anchored to the pre-failure conditional. We expect lower variance across rare-failure subsets and a smaller gap as failure-label density decreases.

**vs. Formal constrained-decoding / feasibility-masked softmax** — On instances where the pre-failure head is provably misspecified over survivors (e.g., near-zero mass on the eventually-chosen option), standard masking inherits the misspecification because it only renormalizes the same logits. Our method's substitution-consistency KL, when the mask is independent of the logits (oracle-mask ablation), can correct the conditional ratios toward the renormalized target. We expect the gap to appear only in the misspecified-survivor regime and to vanish when the pre-head is well-calibrated, confirming the renormalization-identity target differs from standard masking exactly where predicted.

### What would falsify this idea

If the λ_sc=0 ablation matches the full method on post-closure accuracy, the substitution-consistency KL is inert and the closure-identity claim is unsupported. If the oracle-mask ablation shows L_sc is identically zero or does not improve accuracy, the independence assumption fails and the KL is degenerate. If the gain over the unmasked baseline is uniform across all subsets rather than concentrated where infeasible options carry high pre-failure mass, the improvement is not attributable to feasibility closure.

## References

1. LightDecision-1: An Open-Vocabulary Probabilistic Multimodal Decision Model
