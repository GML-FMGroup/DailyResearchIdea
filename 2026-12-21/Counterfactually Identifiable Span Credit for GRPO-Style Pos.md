# Counterfactually Identifiable Span Credit for GRPO-Style Post-Training

## Motivation

Outcome-only verifiers cannot localize a multi-step reasoning error to the responsible span, and this structural blindness recurs across training paths: the matched-protocol study of weight-space programming versus GRPO (arXiv:2612.25872) shows that gradient-free edits repair formatting while GRPO changes reasoning, yet GRPO's own final-answer reward provides no signal about which intermediate span caused a failure. The root cause is that the reward is a single scalar attached to the whole trajectory, so the policy gradient cannot distinguish a span that was necessary for a correct answer from one that was merely correlated with it, and a span-level verifier trained on trajectory-level labels inherits the same confounding. The Format-Content Split control from that study makes the gap measurable but does not alter GRPO's reward attribution.

## Key Insight

A span's credit is identifiable only if the span is a minimal sufficient cause of the terminal outcome, which is established by an on-policy leave-one-span-out counterfactual re-scoring rather than by any correlation between span-level verifier scores and final correctness.

## Method

**What it is.** Counterfactually Identified Span Credit (CISC) is a GRPO-style post-training procedure for reasoning language models. Its inputs are a policy π_θ with a LoRA adapter (rank 16, α=32, applied to all attention and MLP projections), a dataset of prompts with verifiable final answers, and a frozen span-level verifier head V_φ (2-layer MLP, hidden=256, GeLU, scalar output) attached to the policy's hidden states at span boundaries; its outputs are updated adapter parameters θ and verifier parameters φ, where the advantage assigned to each reasoning span is a clipped counterfactual necessity score rather than a terminal 0/1 reward.

**Load-bearing assumption (stated explicitly).** The estimator n_j = r_full·(1 − r_minus_j) is a valid estimate of span s_j's causal necessity only under the semantic-invariance assumption A: deleting span s_j leaves the semantic interpretation of every remaining span unchanged — no later span references the deleted premise, no grammatical collapse occurs, and the resulting trajectory remains parseable by the answer checker. When A fails (failure mode F: a later span contains a dangling reference such as "substituting into" or "therefore" whose antecedent was s_j, or deletion makes the trajectory ungrammatical/unparseable), r_minus_j = 0 reflects coherence damage rather than the causal necessity of s_j, and n_j is a coherence artifact. CISC therefore (i) gates every n_j on a coherence check of the counterfactual trajectory, (ii) reports the fraction of spans with n_j = 1 and the fraction of trajectories where F occurs, and (iii) runs a sensitivity analysis excluding F-trajectories.

**How it works.**

```pseudocode
# Phase 1: rollouts and span segmentation
for each prompt x in minibatch B (size 8):
    sample G=8 full reasoning trajectories y ~ pi_theta(.|x)
    segment each y into reasoning spans s_1..s_m at sentence/newline boundaries
    # each span is a contiguous token interval; m typically 3-12

# Phase 2: counterfactual leave-one-span-out re-scoring (the credit estimator)
for each trajectory y with spans s_1..s_m:
    r_full = answer_checker(x, y)                      # terminal 0/1
    for j in 1..m:
        y_minus_j = delete span s_j from y
        r_minus_j = answer_checker(x, y_minus_j)       # terminal 0/1
        # coherence gate for assumption A: counterfactual must be parseable
        # and non-degenerate (>= 2 spans remain, no empty answer field)
        coherent_j = is_parseable(y_minus_j) and (m - 1 >= 2)
        # necessity: did removing this span destroy correctness?
        n_j = r_full * (1 - r_minus_j) * coherent_j    # in {0,1}
        # diagnostic counters (logged per minibatch, not used in loss)
        log frac_n1 += n_j / m
        log frac_F  += (1 - coherent_j) / m
    # normalize within trajectory to keep advantages on a common scale
    a_j = n_j / max(1, sum_k n_k)   if r_full == 1 else -1/m   # negative spans share failure penalty
    # clip to bound variance from rare counterfactual flips
    a_j = clip(a_j, -1.0, 1.0)

# Phase 3: span-level verifier training (auxiliary supervision, same surface as policy)
for each (hidden_states h_j, label a_j):
    loss_V = BCE(V_phi(h_j), 1[a_j > 0]) + 0.1 * MSE(V_phi(h_j), a_j)
    update phi by Adam(lr=1e-4)

# Phase 4: GRPO-style policy update with CISC advantages
# group-normalize span advantages across the G trajectories per prompt;
# each span contributes one scalar a_j regardless of its token length, so the
# group mean/std are computed over the pooled span list (sum_g m_g spans),
# not over trajectories, avoiding a span-count normalization mismatch
A_j = (a_j - mean_group(a)) / (std_group(a) + 1e-6)
for each token t inside span s_j:
    ratio_t = exp(log pi_theta(y_t|.) - log pi_old(y_t|.))
    loss_pi += -min(ratio_t * A_j, clip(ratio_t, 0.8, 1.2) * A_j)
    loss_pi += 0.01 * KL(pi_theta || pi_ref)          # small KL anchor, not the credit signal
update theta by AdamW(lr=1e-5) for 2000 steps
# every 100 steps, refresh V_phi on the latest on-policy rollouts (co-adaptation)
# counterfactual checker calls are cached by (x, y_minus_j) hash and reused across epochs
```

**Why this design.** We chose on-policy leave-one-span-out counterfactual re-scoring over VinePPO-style per-step Monte-Carlo value rollouts because MC value estimates average over many continuations and therefore assign credit to spans that are merely correlated with success, whereas deletion directly tests necessity; the cost is m extra answer-checker calls per trajectory (≈8× the checker calls of standard GRPO), which is acceptable because the checker is cheap relative to generation and the calls are cached. We chose a single shared-surface span verifier head over a separate process reward model trained on human step labels (as in Lightman et al.'s PRM) because human step labels are unavailable at scale and a separate model would introduce a distribution mismatch with the policy; the cost is that the verifier is only as good as the counterfactual labels, which is why Phase 3 co-adapts it every 100 steps. We chose hard clipping of a_j to [-1,1] over unclipped necessity counts because a single span deletion can flip the answer in a way that produces a large advantage and destabilizes the group-normalized update; the cost is that genuinely large causal effects are under-weighted, which we accept because the group normalization already rescales advantages. We chose a coherence gate on the counterfactual trajectory over an ungated deletion because deletion can break referential dependencies and inflate n_j; the cost is that gated spans receive zero necessity and are under-credited, which we accept and report via the F-fraction diagnostic. A domain expert would not describe CISC as a variant of VinePPO or PRM because neither constructs a counterfactual deletion to define the span label: VinePPO estimates value, PRM predicts correctness from features, and CISC defines credit as a difference in terminal outcomes under an intervention on the span itself.

**Why this measures what we claim.** The quantity n_j = r_full·(1 − r_minus_j)·coherent_j measures counterfactual necessity of span s_j because the assumption that deleting a span and re-running the verifier isolates that span's causal contribution holds when the deletion does not change the semantic interpretation of the remaining spans; this assumption fails when deleting a span makes the remaining reasoning ungrammatical or changes the meaning of a later span (e.g., removing a premise that a later step references), in which case n_j reflects a coherence penalty rather than causal necessity — which is why the coherence gate zeroes such labels and the F-fraction is reported. The group-normalized advantage A_j measures relative span-level credit within a prompt because the assumption that trajectories in a group are exchangeable apart from their spans holds when the G samples come from the same policy and prompt; this assumption fails when group samples collapse to near-duplicates, in which case A_j reflects sampling noise rather than credit. The verifier output V_φ(h_j) measures the policy's internal span-level correctness signal because the assumption that hidden states at span boundaries encode span content holds when spans are sentence-aligned; this assumption fails when a span boundary splits a token-level reasoning unit, in which case V_φ reflects boundary artifacts rather than span correctness. The Format-Content Split control measures genuine content improvement because the assumption that format repair and content repair are separable at the answer-parse boundary holds when the checker distinguishes unparsed from parsed-wrong answers; this assumption fails when a model's format error masks a content error, in which case the split attributes content gains to format repair.

**Contribution.** (1) CISC, a GRPO-style post-training algorithm that defines span-level credit by on-policy leave-one-span-out counterfactual re-scoring and trains a shared-surface span verifier head on those counterfactual labels. (2) A design principle: span credit is identifiable only under counterfactual deletion, and terminal-correctness correlation is insufficient, which implies that process-level reward attribution requires an intervention rather than a learned correlation head. (3) A Format-Content Split evaluation protocol for span-credit methods that separates format repair from content repair in reasoning benchmarks.

## Contribution

(1) CISC, a GRPO-style post-training algorithm that defines span-level credit by on-policy leave-one-span-out counterfactual re-scoring and trains a shared-surface span verifier head on those counterfactual labels. (2) A design principle: span credit is identifiable only under counterfactual deletion, and terminal-correctness correlation is insufficient, which implies that process-level reward attribution requires an intervention rather than a learned correlation head. (3) A Format-Content Split evaluation protocol for span-credit methods that separates format repair from content repair in reasoning benchmarks.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | GSM8K and MATH-500 reasoning splits | Verifiable answers enable span-deletion counterfactuals |
| Primary metric | Format-Content Split accuracy | Separates genuine content credit from format repair |
| Baseline 1 | GRPO | Standard terminal-reward span-agnostic credit baseline |
| Baseline 2 | WSP | Tests whether gradient-free weight edits substitute for credit |
| Baseline 3 | PRM-trained span verifier | Tests correlation-based process reward against intervention |
| Ablation-of-ours | CISC without counterfactual deletion | Isolates necessity intervention from verifier co-adaptation |
| Diagnostic | Coherence-gate F-fraction and n_j=1 fraction | Detects deletion artifacts and all-ones collapse |

### Why this setup validates the claim

The central claim is that span credit is identifiable only under counterfactual deletion, so the design must pit an intervention-based credit signal against mechanisms that assign credit by terminal-reward correlation or learned feature prediction. GSM8K and MATH-500 provide verifiable final answers, which makes leave-one-span-out re-scoring well-defined and lets the Format-Content Split distinguish recovered unparsed answers from genuine content repairs. GRPO tests whether span-level necessity adds anything beyond terminal 0/1 reward; WSP tests whether gradient-free weight edits can substitute for policy-gradient credit; the PRM baseline tests whether a correlation-trained span head captures the same signal as deletion. The ablation removes the intervention while keeping the verifier, so any gain that survives without deletion would undermine the identifiability claim. The metric is right because it detects the predicted effect specifically on parsed-correct subsets rather than on format-repaired answers. The coherence-gate diagnostic is right because the load-bearing assumption A (deletion preserves the semantic interpretation of remaining spans) is directly measurable: we log the fraction of spans where the counterfactual trajectory is unparseable or has fewer than two remaining spans (F-fraction), the fraction of spans with n_j=1 (to detect all-ones collapse), and we run a sensitivity analysis excluding F-trajectories; if the F-fraction is high and the sensitivity analysis removes the gain, the identifiability claim is unsupported.

### Expected outcome and causal chain

**vs. GRPO** — On a case where a long trajectory contains one decisive premise span and several fluent but irrelevant spans, GRPO produces a uniform terminal advantage across all tokens because its reward is only the final 0/1 outcome, so irrelevant spans receive the same credit as the decisive one. Our method instead deletes each span and re-scores, assigning positive necessity only to the span whose removal destroys correctness, because the counterfactual isolates that span's causal contribution. We expect a noticeable gap on parsed-correct questions requiring multi-step reasoning, with near-parity on short or single-step items where credit is unambiguous. We additionally expect the n_j=1 fraction to be well below 1 on multi-step items (if it approaches 1, the all-ones collapse predicted by the coherence-damage failure mode has occurred and the gap should vanish).

**vs. WSP** — On a case where the base model's answer is truncated or malformed, WSP produces a large apparent gain by rescaling end-of-turn or answer-tag embeddings, because its edits act as format and termination repair rather than content improvement. Our method instead assigns span credit through deletion and re-scoring, so a format-only repair yields no necessity signal on content spans and the policy update targets reasoning spans that actually flip the checker. We expect our gain to concentrate on parsed-correct questions where WSP improves only one of twenty settings, and to show little advantage on unparsed-base subsets where WSP's format repair dominates.

**vs. PRM-trained span verifier** — On a case where a span is fluent and correlates with success but is not necessary, a PRM produces a high correctness score for that span because it learns feature-level correlation from step labels, and the policy is reinforced on a spurious span. Our method instead labels that span with zero necessity because deleting it leaves the answer correct, so the verifier is trained on intervention outcomes rather than correlations. We expect the PRM to match CISC on easy items but to degrade on items with redundant or distractor spans, where CISC's advantage should be most visible.

### What would falsify this idea

If CISC's gain over GRPO is uniform across parsed-correct and unparsed-base subsets rather than concentrated where counterfactual necessity should matter, or if the no-deletion ablation matches CISC, then the central claim that span credit requires an intervention rather than a learned correlation head is wrong. Additionally, if the coherence-gate F-fraction is high and the sensitivity analysis excluding F-trajectories eliminates the gain, the deletion-necessity equivalence is not supported.

## References

1. Can Weight-Space Programming Replace GRPO for LLM Post-Training?
