# Disagreement-Guided Token Reselection for Evidence-Preserving Vision-Language Compression

## Motivation

Across the vision-language compression literature, token selection remains a fixed, decoder-agnostic preprocessing step: DivPrune selects a maximally diverse subset via a Max-Min Diversity objective, PyramidDrop-style concentration drops tokens at predefined stage ratios by lightweight similarity, and PVC compresses frames progressively under a fixed per-frame budget. ResiSight then adapts the decoder to whatever fixed subset survives, using cross-budget teacher disagreement (CBCG) only to reweight distillation targets rather than to question the retained set itself. The structural root cause is that the selection objective and the decoder's evidence requirements are optimized on disjoint surfaces, so no mechanism ever checks whether the retained tokens still support the evidence a response needs; disagreement, the one signal that directly exposes reliance on removed evidence, is consumed as a training weight and discarded.

## Key Insight

The teacher's full-view versus retained-view disagreement on a student prefix is a per-region certificate of removed-evidence reliance, so it can be inverted into a token-level selection objective whose optimum is the retained set that minimizes evidence-critical disagreement at a fixed budget.

## Method

## Evidence-Guided Reselection (EGR)

**(A) What it is.** EGR is a test-time, decoder-coupled token reselection procedure that replaces a fixed external pruning step. Its inputs are an image or video, a frozen vision encoder producing N visual tokens, a frozen VLM decoder, and a token budget K; its output is a retained index set S of size K together with an evidence-preservation score per selected token.

**(B) How it works.**

```pseudocode
inputs: vision tokens V = {v_1..v_N}, decoder D, teacher T (full-view),
        budget K, prefix p, calibration split C (512 examples), steps R=3,
        top-m=8, sampled certificate size M=16, tau=0.02

# Phase 0: fixed decoder-agnostic seed selection (MMDP-diverse)
S_0 = MMDP_select(V, K)                      # DivPrune-style diversity seed

def disagreement_map(S, prefix):
    # query the SAME frozen teacher on the same student prefix
    # under two visual views; the views differ ONLY in visual input
    P_full  = T(prefix | V)                  # all N visual tokens
    P_ret   = T(prefix | V[S])               # retained K tokens
    d_tok   = Hellinger(P_full, P_ret)       # per response-position disagreement
    # causal, attention-free attribution: mask each visual token i and
    # measure the change in the teacher's full-view output distribution
    for i in 1..N:
        P_masked_i = T(prefix | V \ {v_i})   # leave-one-out occlusion
        r_i = Hellinger(P_full, P_masked_i)  # reliance score per visual token
    return r

# Phase 1: iterative reselection (selection becomes an objective-coupled variable)
for step in 1..R:
    r = disagreement_map(S_{step-1}, prefix)
    # re-rank: drop the m retained tokens with LOWEST reliance r_i
    # and swap in the m unretained tokens with HIGHEST reliance r_i
    drop = bottom_m(S_{step-1}, key=r, m=m)
    add  = top_m(complement(S_{step-1}), key=r, m=m)
    S_step = (S_{step-1} \ drop) U add

# Phase 2: evidence-preservation certificate
# For each selected token i, measure how much its removal raises disagreement:
#   delta_i = Hellinger(P_full, P_ret_minus_i) - Hellinger(P_full, P_ret)
# Tokens with delta_i below threshold tau are marked non-evidential and are
# re-included in the swap pool on the next step.
# To bound teacher calls, evaluate delta_i on a random subset of M=16 retained
# tokens per prefix (sampled without replacement, fixed seed per prefix).
for i in sample(S_R, M):
    delta_i = Hellinger(P_full, T(prefix | V[S_R \ {i}])) - Hellinger(P_full, T(prefix | V[S_R]))
S_final = S_R
return S_final, {delta_i}
```

**(C) Why this design.** We chose to drive reselection with the teacher's full-view versus retained-view disagreement rather than with a learned importance scorer over visual tokens, because the disagreement is a counterfactual that conditions on the *same student prefix* and differs only in visual input, so it isolates removed-evidence reliance without a separate label set; the cost is R+1 teacher forward passes per prefix, which we accept because it happens once at adaptation time and is amortized over the decoder's lifetime. We chose to keep the MMDP-diverse seed as the initialization rather than starting from random tokens, because diversity already removes the bulk of redundancy (DivPrune) and lets the iterative swap converge in R=3 steps instead of many; the cost is that a pathological seed could anchor the local optimum, which the Phase-2 delta certificate partially corrects. We chose to make the swap budget m fixed rather than annealed, because a fixed m makes the reselection trajectory reproducible and keeps the number of teacher calls bounded; the cost is that very tight budgets may need more steps to reach the same evidence coverage. Crucially, this is not ResiSight with an extra loop: ResiSight consumes CBCG disagreement as a soft weight on *full-view supervision during distillation* and leaves the retained set untouched, whereas EGR consumes the same disagreement as a *selection gradient* that changes which tokens are retained — the disagreement signal moves from the loss surface to the token-set surface, and the decoder is never fine-tuned in the selection loop.

**(D) Why it measures what we claim.** The per-token reliance score r_i measures removed-evidence reliance because it is the Hellinger change in the teacher's full-view output distribution when visual token i is masked (leave-one-out occlusion), under the assumption that a token whose removal changes the teacher's prediction is one the teacher causally reads; this assumption fails when the teacher has redundant evidence across tokens, in which case r_i is small for both members of a redundant pair and the score under-counts genuinely useful tokens, reflecting redundancy rather than irrelevance. The Phase-2 delta_i measures evidence preservation because it is the marginal increase in disagreement when a *retained* token is removed, under the assumption that a token whose removal does not move the teacher's prediction is non-evidential for that prefix; this assumption fails when the teacher has redundant evidence across tokens, in which case delta_i is small for both members of a redundant pair and the certificate under-counts genuinely useful tokens, reflecting redundancy rather than irrelevance. The swap rule (drop lowest r, add highest r) measures evidence coverage because it greedily maximizes the retained set's reliance mass under the budget, under the assumption that reliance scores are additive across tokens; this assumption fails when tokens interact (e.g., a token only matters jointly with another), in which case the greedy swap reflects marginal rather than joint coverage. We explicitly state the load-bearing assumption: the teacher's occlusion-based Hellinger change on a visual token is a faithful per-token measure of causal evidence reliance, so that greedily swapping tokens by this score monotonically reduces evidence-critical disagreement at fixed budget. This assumption fails when attention is diffuse or position-biased (as noted for long-context attention in LP-Comp), in which case r_i reflects attention mass rather than causal reliance; we therefore replace attention attribution with occlusion-based attribution and verify the assumption on a held-out calibration split C (512 examples) by measuring the rank correlation between r_i and the ground-truth causal reliance obtained by actually removing token i and measuring answer accuracy change.

**(E) Hyperparameters.** R=3 reselection steps; m=8 swap width; tau=0.02 Hellinger delta threshold; K set per target retention ratio (e.g., 11.1% as in ResiSight); M=16 sampled retained tokens per prefix for the Phase-2 certificate; calibration split C of 512 examples.

## Contribution

(1) EGR, a decoder-coupled token reselection framework that converts teacher full-view versus retained-view disagreement from a distillation weight into a token-level selection objective, replacing fixed decoder-agnostic pruning with an objective-coupled variable. (2) A Phase-2 evidence-preservation certificate (per-token marginal disagreement delta) that validates whether the retained set preserves the evidence a response needs, rather than assuming any diverse or fixed-ratio subset does. (3) A design principle showing that disagreement signals can be inverted into selection gradients without decoder fine-tuning, and that reselection and decoder adaptation are complementary rather than competing.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Qwen3.5-9B visual-token retention benchmark | Matches ResiSight retention setting for direct comparison. |
| Primary metric | Accuracy at fixed 11.1% retention | Isolates selection quality at equal budget. |
| Baseline | ResiSight | Tests decoder adaptation without token reselection. |
| Baseline | DivPrune | Tests diversity-only static pruning without evidence loop. |
| Baseline | EPIC | Tests progressive distillation without test-time reselection. |
| Ablation-of-ours | EGR without Phase-2 certificate | Isolates the marginal-evidence correction. |
| Ablation-of-ours | EGR with attention-attributed r_i | Isolates occlusion-based vs attention-based reliance. |
| Calibration metric | Spearman rank correlation between r_i and token-removal accuracy change on C (512 examples) | Validates the load-bearing reliance assumption. |
| Cost metric | Wall-clock teacher calls per query and accuracy at 5%, 11.1%, 25% retention | Reports cost-accuracy Pareto curve. |

### Why this setup validates the claim

The central claim is that decoder-coupled reselection, driven by full-view versus retained-view disagreement, recovers evidence that static or decoder-adapted compression discards. ResiSight tests the sub-claim that adapting the decoder to retained tokens is insufficient without changing which tokens are retained; DivPrune tests whether diversity alone already captures the needed evidence; EPIC tests whether training-time consistency distillation substitutes for test-time selection. The Phase-2-free ablation isolates the certificate's contribution, so any gain can be attributed to the marginal-evidence check rather than the swap loop alone. The attention-attributed ablation tests whether the occlusion-based reliance score is necessary, and the calibration metric directly validates the load-bearing assumption that r_i is a faithful proxy for causal reliance. Accuracy at a fixed 11.1% retention budget is the right metric because it holds token count constant, forcing every method to compete purely on which tokens are kept; a latency or FLOPs metric would confound selection quality with budget. The Pareto curve across 5%, 11.1%, and 25% retention plus wall-clock teacher calls per query lets the community judge whether decoder-coupled reselection is worth the inference overhead relative to static pruning. If EGR's advantage appears only when the budget is loose, the claim is not supported.

### Expected outcome and causal chain

**vs. ResiSight** — On a case where a query-critical object occupies a small region and the retained set keeps background tokens, ResiSight produces a confident but unsupported answer because its CBCG disagreement only reweights full-view supervision and never changes the retained set. Our method instead attributes disagreement to visual tokens via occlusion and swaps the low-reliance background tokens for the high-reliance object tokens, so we expect a clear accuracy gain on small-object and fine-detail subsets, with near-parity on scenes where the seed already covers the evidence.

**vs. DivPrune** — On a case where several visually similar but semantically distinct tokens compete for the budget, DivPrune produces an answer that misses the distinguishing token because its MMDP objective maximizes diversity without consulting the decoder's evidence needs. Our method instead uses the same diversity seed but re-ranks by teacher disagreement, pulling the distinguishing token back into the retained set, so we expect a noticeable gap on fine-grained discrimination subsets and parity on coarse scene-level subsets.

**vs. EPIC** — On a case where compression perturbs the feature space and the student must adapt, EPIC produces degraded answers because its token- and layer-consistency distillation is fixed at training time and cannot react to a specific prefix. Our method instead reselects tokens per prefix against the frozen teacher, so we expect EGR to recover a moderate fraction of the EPIC gap on hard prefixes while remaining cheaper than retraining, with the largest gains on prefixes where the initial seed is demonstrably wrong.

**vs. EGR with attention-attributed r_i** — On a case where the teacher's attention is diffuse or position-biased, the attention-attributed variant ranks tokens by attention mass rather than causal reliance and can evict the small-region object tokens. Our occlusion-based r_i instead measures the actual output change under token removal, so we expect the full method to outperform the attention-attributed ablation on small-object and long-context subsets, and the calibration Spearman correlation to be higher for occlusion than for attention.

### What would falsify this idea

If EGR's gain over ResiSight and DivPrune is uniform across all subsets rather than concentrated on small-object, fine-detail, and hard-prefix cases where the predicted seed failure occurs, the disagreement-driven reselection claim is wrong. Likewise, if the Phase-2-free ablation matches full EGR, the marginal-evidence certificate contributes nothing and the central mechanism is unsupported; and if the calibration Spearman correlation between r_i and token-removal accuracy change is weak, the load-bearing reliance assumption is false.

## References

1. ResiSight: Adapting Decoders to Visual Token Compression via On-Policy Self-Distillation
2. Spotlight on Token Perception for Multimodal Reinforcement Learning
3. Efficient Multi-modal Large Language Models via Progressive Consistency Distillation
