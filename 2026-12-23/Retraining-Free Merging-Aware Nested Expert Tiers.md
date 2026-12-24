# Retraining-Free Merging-Aware Nested Expert Tiers

## Motivation

Nested-MoE can adapt one pretrained MoE into a nested family of intact-expert sub-models, but its second stage reintroduces offline teacher responses and a verifier, so the resulting family is not retraining-free; HC-SMoE, by contrast, shows that frequency-weighted hierarchical clustering can merge sparse experts without retraining, yet it does not produce a nested family across memory budgets. The structural gap is that Nested-MoE removes intact experts through signed cross-expert interactions while HC-SMoE merges experts by output similarity, and neither mechanism alone preserves both nested memory boundaries and reasoning closure without teacher supervision.

## Key Insight

The nested family can remain retraining-free if each tier boundary is enforced by a monotone expert-order invariant and the experts removed at that boundary are first merged into retained experts under frequency-weighted output clustering, so the merged parameters absorb the removed experts' routing mass before the boundary is crossed.

## Method

## MAVEN-Tier: Merging-Aware Nested Expert Tiers

### (A) What it is
MAVEN-Tier takes a pretrained sparse MoE and a set of memory budgets, and outputs a strictly nested family of intact-expert sub-models without any gradient updates or offline teacher responses. Its inputs are the pretrained router, expert parameters, and a small calibration set of unlabeled prompts; its outputs are per-tier expert masks and merged expert parameters. The load-bearing assumption is stated explicitly: we assume that a frequency-weighted linear combination of removed experts' FFN weights into a retained anchor, plus a router-bias correction, is functionally equivalent to the removed experts' contribution, so that merging can substitute for deletion-plus-distillation at every nested tier boundary without any gradient updates. Because expert FFNs are nonlinear (SwiGLU/GeLU), this equivalence is not exact; Phase 3 therefore fits the merged anchor to the frequency-weighted mixture of member outputs on calibration tokens via closed-form ridge regression, and Phase 4 gates each merge on a held-out calibration reconstruction error rather than on routing entropy alone.

### (B) How it works

```pseudocode
INPUT: pretrained MoE M with L layers, E experts per layer, router g_l,
       calibration prompts D (unlabeled, |D| = N_cal = 256), memory budgets B_1 < ... < B_T
OUTPUT: nested family {M_t}_{t=1..T}, masks m_t, merged expert weights

Phase 1: Activation and routing statistics (no labels, no teacher)
  for each layer l, expert e:
      collect routing frequency f_{l,e} = fraction of calibration tokens routed to e
      collect output fingerprints phi_{l,e} = mean over routed tokens of
          (g_l(token,e) * ||expert_e(h)||_2, pool(expert_e(h)))
      collect signed cross-expert interaction s_{l,e,e'} from co-activation
          statistics on the same tokens

Phase 2: Recalibrated backward expert ordering (per layer)
  score_{l,e} = f_{l,e} * ||phi_{l,e}||_2 + lambda_s * sum_{e'} |s_{l,e,e'}|
  order experts by score in descending order; assign each expert a rank r_{l,e}
  enforce monotone rank across tiers: expert e survives tier t iff r_{l,e} <= K_t
  (K_t derived from budget B_t and layer-wise parameter counts)

Phase 3: Boundary-aware frequency-weighted hierarchical clustering
  for each tier boundary t (experts with rank in (K_t, K_{t-1}] are to be removed):
      for each layer l:
          build clusters over removed experts R_{l,t} using average-linkage
              hierarchical clustering on cosine distance of phi_{l,e}
          choose number of clusters c = max(1, round(|R_{l,t}| / merge_ratio))
          for each cluster C:
              pick anchor expert a in C with highest f_{l,a}
              merge weights: w_a <- w_a + sum_{e in C, e != a} (f_{l,e}/sum_{e' in C} f_{l,e'}) * w_e
              update router logit for a: b_{l,a} <- b_{l,a} + log(sum_{e in C} f_{l,e} / f_{l,a})
              fit anchor to member outputs: solve closed-form ridge regression on the
                  calibration tokens routed to C, matching anchor FFN output to the
                  frequency-weighted mixture sum_{e in C} p_e * expert_e(h) with
                  p_e = f_{l,e}/sum_{e' in C} f_{l,e'}, ridge lambda = 1e-3, on the
                  anchor's first and second linear layers (no gradients, no teacher)
          drop all experts in R_{l,t}

Phase 4: Ending-position retention check (no teacher)
  for each tier t:
      run calibration prompts through M_t and record final-layer routing entropy H_t
      if H_t > H_{t-1} + tau_entropy:
          restore the lowest-scored removed expert in the layer with highest entropy
          and re-run Phase 3 for that boundary with a larger c
      for each merged cluster C at boundary t:
          compute held-out calibration reconstruction error
              err_C = mean over held-out tokens routed to C of
                  ||anchor_output - sum_{e in C} p_e * expert_e(h)||_2 / ||sum_{e in C} p_e * expert_e(h)||_2
          if err_C > tau_recon (tau_recon = 0.10):
              fall back to retaining the lowest-scored expert in C at tier t
              instead of merging it
  return nested family
```

Hyperparameters: `lambda_s = 0.5`, `merge_ratio = 2.0` (two removed experts per merged anchor), `tau_entropy = 0.05` nats, `tau_recon = 0.10`, ridge `lambda = 1e-3`, `N_cal = 256` prompts (200 fit / 56 held-out for reconstruction error).

### (C) Why this design
We chose recalibrated backward expert ordering with a monotone rank invariant over per-tier independent pruning because Nested-MoE's nested property requires that every expert surviving a smaller budget also survives every larger budget; enforcing a single global rank per layer guarantees strict nesting by construction, accepting the cost that a locally optimal per-tier choice may be suboptimal at intermediate budgets. We chose frequency-weighted hierarchical clustering with output fingerprints over router-score-only pruning (He et al. 2024) because HC-SMoE shows that merging preserves learned representations that deletion destroys, and frequency weighting ensures that high-traffic experts dominate the merged anchor; the cost is that clustering adds a per-layer O(E^2) step and can merge experts that are similar in output but distinct in routing context. We chose an entropy-based ending-position retention check over Nested-MoE's verifier-protected distillation because the goal is to remove offline teacher supervision entirely; entropy on unlabeled calibration prompts is a proxy for reasoning closure that needs no labels, accepting the cost that it can miss semantic degradation that does not manifest as routing entropy. Because expert FFNs are nonlinear, we additionally fit each merged anchor by closed-form ridge regression to the frequency-weighted mixture of member outputs on calibration tokens and gate the merge on held-out reconstruction error, so a merge that cannot reproduce member outputs falls back to retaining the expert rather than silently degrading the tier. A domain expert would not describe this as HC-SMoE applied to Nested-MoE, because HC-SMoE merges within a single fixed model and has no nested boundary invariant, while Nested-MoE's ordering stage is designed for deletion and distillation rather than merging; MAVEN-Tier couples the monotone rank invariant with boundary-local merging so that the merge decision is conditioned on which experts the nested boundary will remove.

### (D) Why it measures what we claim
Routing frequency `f_{l,e}` measures expert traffic importance because we assume calibration prompts are drawn from the deployment distribution; this assumption fails when calibration prompts are out-of-domain, in which case `f_{l,e}` reflects calibration-set routing rather than deployment routing. The output fingerprint distance `cos(phi_{l,e}, phi_{l,e'})` measures representational redundancy because we assume two experts with similar mean pooled outputs on co-routed tokens can be linearly combined without losing the function they compute; this assumption fails when experts are similar in mean output but differ on rare tokens, in which case the distance reflects average-case similarity rather than functional equivalence. The signed cross-expert interaction `s_{l,e,e'}` measures removal impact because we assume co-activation sign patterns on calibration tokens predict the effect of removing one expert on the other's contribution; this assumption fails when interactions are highly input-dependent, in which case `s` reflects average co-activation rather than causal dependence. The ending-position routing entropy `H_t` measures reasoning closure because we assume that preserved reasoning manifests as stable, low-entropy final-layer routing on calibration prompts; this assumption fails when the model is confidently wrong with low entropy, in which case `H_t` reflects routing confidence rather than reasoning correctness. The held-out reconstruction error `err_C` measures merge fidelity because we assume that matching the merged anchor's output to the frequency-weighted mixture of member outputs on held-out calibration tokens implies the anchor substitutes for the members; this assumption fails when held-out tokens do not cover the members' rare routing contexts, in which case `err_C` reflects average-case reconstruction rather than functional equivalence.

## Contribution

(1) MAVEN-Tier, a retraining-free framework that produces a strictly nested family of intact-expert MoE sub-models by coupling a monotone expert-rank invariant with boundary-local frequency-weighted hierarchical merging of the experts removed at each memory boundary. (2) A design principle showing that nested expert removal and HC-SMoE-style merging can be composed without offline teacher responses when the merge target is chosen by routing frequency and the nested boundary is enforced before merging. (3) An entropy-based ending-position retention check that operates on unlabeled calibration prompts as a substitute for verifier-protected distillation in the nested-family setting.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | Mixtral 8×7B calibration set: 256 unlabeled prompts from MMLU plus in-domain prompts (200 fit / 56 held-out) | Tests nested tiers under realistic routing traffic |
| Dataset | DeepSeek and Qwen MoE backbones with the same 256-prompt calibration protocol | Tests architecture generality beyond Mixtral |
| Primary metric | Average accuracy across memory budgets | Directly measures the claimed nested accuracy–memory frontier |
| Secondary metric | Nesting-consistency check: fraction of experts surviving tier t that also survive tier t+1 | Directly tests the strict-nesting claim |
| Secondary metric | Pearson correlation between ending-position routing entropy H_t and held-out labeled task accuracy | Grounds the entropy proxy claim |
| Baseline | Nested-MoE | Tests whether merging beats deletion-plus-distillation nesting |
| Baseline | HC-SMoE | Tests whether boundary-local merging beats single-model retraining-free merging |
| Baseline | HC-SMoE applied independently at each budget | Isolates the novelty of the monotone-rank plus boundary-local coupling |
| Baseline | MC-Suite top-frequency pruning | Tests whether our importance score beats simple frequency ranking |
| Ablation-of-ours | MAVEN-Tier without cross-expert interaction term | Isolates the contribution of signed interaction scoring |
| Ablation-of-ours | MAVEN-Tier without ridge fit (single-anchor weight averaging only) | Isolates the contribution of the closed-form merge fit |
| Ablation-of-ours | MAVEN-Tier without reconstruction-error gate | Isolates the contribution of the held-out merge gate |

### Why this setup validates the claim

The central claim is that coupling a monotone rank invariant with boundary-local frequency-weighted merging yields a strictly nested family of intact-expert sub-models that tracks the full model's accuracy better than deletion-based nesting, single-model merging, or frequency-only pruning. The baselines isolate distinct sub-claims: Nested-MoE tests whether our merging stage is preferable to its deletion-plus-distillation ordering; HC-SMoE tests whether conditioning the merge decision on the nested boundary matters relative to merging within one fixed model; HC-SMoE applied independently at each budget isolates whether the monotone-rank coupling itself is necessary for strict nesting; MC-Suite top-frequency pruning tests whether our importance score adds anything beyond raw routing traffic. The ablations remove the interaction term, the ridge fit, and the reconstruction gate to check that the gain is not merely a consequence of frequency weighting or of the merge fit alone. Average accuracy across budgets is the right metric because the claim is specifically about the shape of the accuracy–memory frontier across nested tiers, not about any single operating point; the nesting-consistency check directly tests the strict-nesting claim, and the entropy–accuracy correlation grounds the proxy claim. The DeepSeek and Qwen runs test whether the mechanism is architecture-specific.

### Expected outcome and causal chain

**vs. Nested-MoE** — On a case where a mid-budget tier must remove experts that are individually low-scoring but jointly redundant, the baseline produces a sharp accuracy drop because its ordering deletes intact experts and relies on verifier-protected distillation to repair reasoning closure, which is unavailable in our no-teacher setting. Our method instead merges those redundant experts into a high-traffic anchor with frequency-weighted parameters, a corrected router bias, and a closed-form ridge fit to the member outputs because the boundary-local clustering sees the exact set the tier will remove. We expect a noticeable gap at intermediate budgets, with parity at the largest budget where little is removed.

**vs. HC-SMoE** — On a case where a single fixed merge decision is applied across several memory budgets, the baseline produces a frontier that is not strictly nested, so an expert surviving a smaller budget may be absent at a larger one, and task-agnostic merging can merge experts that a given tier would have kept. Our method instead conditions each merge on the boundary that tier removes because the monotone rank invariant fixes the surviving set before clustering. We expect a gap concentrated at intermediate budgets and on the nesting-consistency check, not at the cheapest tier.

**vs. HC-SMoE applied independently at each budget** — On a case where each budget is merged independently, the baseline can produce non-nested families because the merge decisions at different budgets are not coupled; our method enforces a single global rank per layer so every expert surviving a smaller budget also survives every larger budget. We expect the gap to appear on the nesting-consistency check and at intermediate budgets where independent merges diverge.

**vs. MC-Suite top-frequency pruning** — On a case where a rarely routed expert carries distinctive outputs on a subset of prompts, the baseline produces a larger drop on that subset because frequency alone cannot distinguish rare-but-unique experts from redundant ones. Our method instead scores experts with routing frequency, output-fingerprint norm, and signed cross-expert interaction because the interaction term flags experts whose removal perturbs co-activated partners. We expect the gap to concentrate on rare-expert-heavy subsets and to shrink in the no-interaction ablation.

**Ablation: no ridge fit / no reconstruction gate** — On a case where a merged anchor's nonlinear FFN cannot reproduce the frequency-weighted mixture of member outputs, the no-ridge ablation produces a larger drop because weight averaging is not functionally equivalent to the members; the no-gate ablation produces a larger drop because failed merges are not caught. We expect the full method to outperform both ablations at intermediate budgets, with the gap concentrated on clusters whose held-out reconstruction error exceeds tau_recon.

### What would falsify this idea

If the accuracy gap over Nested-MoE is uniform across all subsets and budgets rather than concentrated at intermediate budgets and rare-expert subsets where the predicted failure modes occur, or if the no-interaction ablation matches the full method, or if the entropy–accuracy correlation is near zero, then the claimed mechanism is not what produces the gain and the idea is falsified.

## References

1. Nested-MoE: Learning a Model Family Across Memory Budgets from One Pretrained MoE
2. Finding Fantastic Experts in MoEs: A Unified Study for Expert Dropping Strategies and Observations
