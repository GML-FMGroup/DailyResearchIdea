# Certified Fidelity-Aware Token Selection for Vision-Language Pretraining under Distribution Shift

## Motivation

Across the vision-language pretraining tree, sparse visual-token selection and multi-depth feature fusion are deployed as fixed, query-independent mechanisms whose downstream semantic sufficiency is simply assumed: CausalViT's PatchSelector discards 60–75% of contextualized tokens with no guarantee that task-relevant semantics survive, and Florence-VL's DBFusion fuses depth/prompt features with no fidelity account relative to the full token set. The structural root cause is that selection/fusion is modeled as an approximation with no reference-side error term, so under distribution shift the residual semantic drift is invisible to the pretraining objective and cannot be corrected — the field optimizes throughput while leaving fidelity unmeasured. This meta-level gap recurs across both paper-trees: neither ancestor represents selection as a certified approximation against a full-token-set reference.

## Key Insight

If the selector's drift from the full contextualized token set is bounded per-selection by a reference-anchored certificate computed under an explicit shift model, then that same certificate is a differentiable, self-verifying fidelity signal that can be minimized jointly with the pretraining loss — turning an unmeasured approximation into a controlled one.

## Method

**What it is.** FidelityCert is a certified fidelity-aware token selector plus a shift-robust calibration term for two-stage vision-language pretraining. Inputs: contextualized visual tokens $H \in \mathbb{R}^{N\times d}$ from a CausalViT-style backbone, text tokens, and a shift model $\mathcal{S}$. Outputs: a selected token subset $S$ ($|S|\!=\!\rho N$, $\rho\!\approx\!0.3$), a per-selection drift certificate $\epsilon_S$, and a calibrated pretraining loss.

**How it works.**

```pseudocode
# Phase 1: reference-side fidelity statistic (query-independent, full token set)
# Reference is a frozen task head (2-layer MLP, hidden=256, GeLU) trained on the pretraining objective
# (next-token prediction) on a 512-example warmup set, then frozen.
for each contextualized token h_i in H:
    # reconstruction of h_i from the selected set S under the frozen task head W
    r_i(S) = || h_i - W * sum_{j in S} a_ij h_j ||^2      # a_ij = softmax similarity, temperature tau=0.1
    # per-token semantic drift = normalized reconstruction residual
    delta_i(S) = r_i(S) / (||h_i||^2 + lambda)             # lambda = 1e-4 stabilizer

# Phase 2: certified selection with drift bound
# shift model S: bounded feature perturbation ||h_i' - h_i|| <= gamma * ||h_i||, gamma specified per-corpus
# per-token perturbation bound uses 95th-percentile of ||h_i|| to avoid outlier domination
q95 = quantile(||h_i||, 0.95)
epsilon_S = max_i delta_i(S) + 2*gamma*q95 / min_i ||h_i||   # certificate = empirical drift + shift inflation
select S = argmin_{|S|=rho N} [ epsilon_S + beta * L_task(S) ]   # beta = 1.0, greedy + swap refinement, 3 passes

# Phase 3: shift-robust calibration term in two-stage pretraining objective
L_total = L_pretrain(S) + alpha * epsilon_S + eta * E_{S'~S}[ |epsilon_{S'} - epsilon_S| ]
# alpha = 0.5, eta = 0.2; S' = perturbed-token selection under shift model, 4 Monte-Carlo draws
# Stage 1 (20B image-text): alpha ramps 0 -> 0.5 over first 10% steps; Stage 2 (5B image-text + video-text): alpha fixed
return S, epsilon_S, L_total
```

**Why this design.** We chose a reference-anchored reconstruction residual over a learned importance head because a learned head has no reference against which to certify drift, accepting the cost that the task head $W$ must be frozen and periodically re-fit to avoid gaming. We chose a worst-case (max-over-tokens) certificate over a mean drift because downstream VQA and OCR failures are driven by the few most-corrupted tokens, accepting the cost that the certificate is pessimistic and may over-select. We chose greedy-plus-swap refinement over end-to-end differentiable top-k because the certificate must remain computable and auditable at inference, accepting the cost that selection is not jointly optimized with the LLM. We chose a Monte-Carlo shift-inflation term over a closed-form Lipschitz constant because the explicit shift model $\gamma$ is corpus-specific and a global constant would be vacuous, accepting variance in the calibration estimate. A domain expert would not describe this as a variant of CausalViT's PatchSelector or Florence-VL's DBFusion because neither computes a reference-side residual against the full token set nor exposes a certificate that enters the training loss; PatchSelector is query-independent top-k on contextualized features with no fidelity account, and DBFusion concatenates depth/prompt features with no drift term.

**Why this measures what we claim.** The reconstruction residual $\delta_i(S)$ measures semantic drift of a selected token set relative to the full contextualized token set because the frozen task head $W$ is assumed to be a sufficient decoder of contextualized visual features under the backbone's training distribution; this assumption fails when the task head is under-fit or the backbone distribution shifts beyond the warmup corpus, in which case $\delta_i$ reflects task-head capacity rather than true semantic loss. The shift-inflation term $2\gamma \, q95 / \min\|h_i\|$ measures robustness of the certificate under distribution shift because $\gamma$ is assumed to bound per-token feature perturbation under the stated shift model and the 95th-percentile norm $q95$ is assumed to represent typical high-norm tokens without being dominated by a few outliers; this assumption fails when the true shift is adversarial or heavy-tailed beyond $\gamma$, or when the norm distribution has extreme outliers beyond the 95th percentile, in which case the certificate under-estimates real drift. The Monte-Carlo term $\mathbb{E}_{S'}|\epsilon_{S'}-\epsilon_S|$ measures certificate stability because $S'$ is assumed to be a valid draw from the shift model; this assumption fails when the shift model is misspecified, in which case stability reflects sampling noise rather than shift robustness.

## Contribution

(1) A certified fidelity-aware token selector (FidelityCert) that computes a per-selection semantic-drift certificate against the full contextualized token set and uses it as a selection objective, replacing query-independent top-k selection. (2) A shift-robust calibration term for two-stage vision-language pretraining that couples the certificate to the pretraining loss, plus the design principle that selection fidelity must be represented as a reference-side residual rather than assumed. (3) An open protocol pairing the certificate with downstream image-understanding, OCR, and long-video benchmarks to test whether certified low-drift selection preserves task-relevant semantics better than uncertified selection at matched token budget.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | CausalViT two-stage corpus (20B image-text + 5B video-text) | Matches claimed pretraining regime and shift sources |
| Primary metric | Accuracy on OCR/Chart and long-video QA subsets | Worst-token corruption drives these, matching certificate design |
| Baseline | CausalViT PatchSelector | Query-independent top-k with no fidelity account |
| Baseline | Florence-VL DBFusion encoder | Depth/prompt fusion with no drift term |
| Baseline | Context-Aware Multimodal Pretraining | Few-shot adaptation without reference-side certificate |
| Ablation-of-ours | FidelityCert minus shift-inflation term | Isolates certificate robustness contribution |
| Ablation-of-ours | FidelityCert with linear probe W (original) | Tests task-head vs linear-probe sufficiency |
| Ablation-of-ours | FidelityCert with max-norm shift term (original) | Tests outlier-robustness of quantile-clipped shift term |

### Why this setup validates the claim

The central claim is that a reference-anchored, worst-case drift certificate over selected visual tokens, when fed into the pretraining loss, preserves the tokens whose corruption actually causes downstream failures. The dataset choice matters because CausalViT's two-stage recipe (image-text, then image-text plus long video) is exactly where token selection under distribution shift is claimed to bite; evaluating on the same regime keeps the test honest. PatchSelector is the sharpest baseline: it is the same query-independent selection family but lacks any reference-side residual, so any gain concentrated on corruption-sensitive subsets isolates the fidelity account. DBFusion tests whether the effect is just richer features rather than certified selection. The context-aware baseline tests whether shift-robust calibration alone, without a certificate, suffices. The metric choice is deliberate: OCR/Chart and long-video QA are where a handful of badly-drifted tokens should dominate, so a mean-drift or feature-richness explanation predicts diffuse gains, while our mechanism predicts concentration on these subsets. The ablation removing the shift-inflation term tests whether the certificate's robustness component is doing the work; its removal should flatten the subset-specific advantage while leaving easy subsets at parity. The additional ablation swapping the task head for a linear probe directly tests the load-bearing assumption that a linear probe is a sufficient decoder; if the linear-probe variant underperforms on OCR/Chart, it confirms that task-head sufficiency matters. The ablation replacing the quantile-clipped shift term with the original max-norm ratio tests whether outlier tokens dominate the certificate; if the max-norm variant shows no subset-specific gain, it confirms the need for quantile clipping.

### Expected outcome and causal chain

**vs. CausalViT PatchSelector** — On a chart or dense-OCR page where a few table cells or axis labels carry the answer, PatchSelector's query-independent top-k drops those low-salience-but-decisive tokens because it ranks by contextualized feature magnitude with no reference to the full set. Our method instead flags them via high reconstruction residual against the frozen task head and forces them into $S$, so we expect a clear gap on OCR/Chart and long-video detail QA, with parity on coarse scene-description VQA.

**vs. Florence-VL DBFusion** — On a long-video clip where the relevant frame is temporally distant and its features are perturbed by motion blur, DBFusion concatenates depth and prompt features but has no drift term, so corrupted tokens enter the LLM unfiltered and hallucination rises. Our method's shift-inflation term inflates $\epsilon_S$ under the video shift model and re-selects more conservative tokens, so we expect fewer hallucinated entities on long-video QA while general VQA stays comparable.

**vs. Context-Aware Multimodal Pretraining** — On a few-shot downstream task with a distribution-shifted corpus, the context-aware objective adapts representations but cannot certify which selected tokens are trustworthy, so adaptation gains leak into corrupted tokens. Our calibrated loss penalizes selections with unstable $\epsilon_S$ across Monte-Carlo shift draws, so we expect our few-shot gains to concentrate on shift-heavy subsets rather than being uniform.

**vs. FidelityCert with linear probe W** — The linear probe is a second-moment statistic that may re-rank tokens by the same salience signal as PatchSelector, missing low-norm task-decisive tokens. Our task-head variant uses the pretraining objective to define drift, so we expect it to outperform the linear-probe variant specifically on OCR/Chart and long-video detail QA, confirming that task-head sufficiency is necessary for the certificate to measure semantic drift rather than probe capacity.

**vs. FidelityCert with max-norm shift term** — The max-norm ratio is dominated by a few outlier tokens (e.g., high-norm registers), making the shift term uninformative. Our quantile-clipped (95th-percentile) shift term avoids this domination, so we expect the max-norm variant to show no subset-specific advantage over PatchSelector, while our quantile-clipped variant retains the advantage on corruption-sensitive subsets.

### What would falsify this idea

If our advantage over PatchSelector were uniform across easy and corruption-sensitive subsets rather than concentrated on OCR/Chart and long-video detail QA, the reference-side certificate would not be doing the claimed work. Likewise, if removing the shift-inflation term left the subset-specific gain intact, the robustness component would be inert and the central claim wrong. Additionally, if the task-head variant did not outperform the linear-probe variant on corruption-sensitive subsets, the load-bearing assumption that a linear probe suffices would be unsupported.

## References

1. CausalViT: A Native Causal Vision Encoder at Million-Token Scale
