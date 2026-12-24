# Verifier-Corrected Distillation for Nested Mixture-of-Experts Submodels

## Motivation

Nested-MoE's verifier-protected joint distillation moves teacher supervision offline but uses the verifier only as a binary gradient gate: when the smaller submodel passes, the larger submodel's direct gradients on overlapping routed experts are blocked, yet the teacher response distribution itself is never audited or corrected, so student learning remains structurally bounded by teacher errors. The same residual gap recurs across the expert-compression literature: MC-Suite benchmarks which experts can be dropped but assumes the retained knowledge is reliable, and Nested-MoE assumes offline teacher responses are reliable enough to supervise all memory tiers. The root cause is that the verifier is attached only to the student-gate path, not to the supervision signal, so a teacher ranking error that is inconsistent with verifier-consistent student predictions is propagated unchanged into every tier.

## Key Insight

Because the verifier is an objective, tier-independent constraint on answer validity, any teacher token ranking that conflicts with a verifier-consistent student prediction is identifiable as teacher error rather than student deficiency, so down-weighting or correcting that ranking removes the teacher-quality ceiling without introducing a learned judge.

## Method

## What it is
Verifier-Corrected Distillation (VCD) takes as input a pretrained MoE, its nested intact-expert submodels across memory budgets, offline teacher responses, and a verifier that scores candidate answers; it outputs nested submodels trained with prompt-level teacher-ranking corrections and a cross-tier consistency loss, rather than with raw teacher token distributions. The load-bearing assumption is stated explicitly: a verifier-consistent student completion that disagrees with the teacher's top-1 token at position t is treated as evidence of a teacher ranking error rather than a student deficiency, because the verifier is assumed to be tier-independent and objective. This assumption is calibrated and checked before any repair is allowed (steps 0 and 4 below), and it fails when the verifier is under-specified for the task or insensitive to intermediate reasoning quality, in which case the conflict indicator reflects verifier noise or sampling variance instead of teacher error.

## How it works
```pseudocode
# Inputs: pretrained MoE M; nested submodels S_1..S_K (S_1 smallest);
#         offline teacher responses T; verifier V; prompts D
# Hyperparams: tau=0.15 (conflict margin), alpha=0.5 (down-weight), beta=0.3 (consistency),
#              lambda=0.1 (anchor), m=4 (sample count), N=20 (repair candidates),
#              tau_cal (calibrated margin, set in step 0), rho=0.5 (majority support threshold)

# 0. Verifier calibration on a held-out set D_cal of 512 prompts with
#    teacher-correct and teacher-incorrect responses (ground truth from
#    exact-match for GSM8K, answer-key match for MMLU):
#    - measure V's false-positive and false-negative rates on teacher errors
#    - set tau_cal = smallest margin such that V separates teacher-correct
#      from teacher-incorrect responses at >= 0.8 precision on D_cal
#    - record per-domain calibration; repair is only enabled on domains where
#      this separation criterion is met

for each prompt x in D:
    # 1. Teacher output and verifier score
    y_T = T(x);  s_T = V(x, y_T)

    # 2. Sample m student completions per tier; keep verifier-consistent ones
    for k in 1..K:
        Y_k = sample(S_k, x, m)
        C_k = { y in Y_k : V(x, y) >= V(x, y_T) - tau_cal }

    # 3. Repair teacher ranking where a verifier-consistent student disagrees
    w_T = ones(len(y_T))                      # per-token teacher weight
    for each position t in y_T:
        # require majority support across the m samples of at least one tier,
        # not a single completion, to reduce sampling variance
        support = fraction of y in C_k (over all k) with top-1 token != y_T[t] at t
        if support >= rho:
            w_T[t] = alpha                     # down-weight conflicting teacher token
            y_hat[t] = argmax_{y in C_k} V(x, y) token at t   # student-consistent token
        else:
            y_hat[t] = y_T[t]
    # 4. Re-score repaired response with an independent check; keep only
    #    verifier-accepted repairs. The acceptance check is NOT the same V
    #    used to select C_k: it is an answer-level exact-match (GSM8K) or
    #    answer-key match (MMLU) plus a step-level check (symbolic/unit-test
    #    or LLM-judge with a different prompt template) on the repaired chain.
    if V_indep(x, y_hat) >= V_indep(x, y_T):
        y_star = y_hat; w_star = w_T
    else:
        y_star = y_T;  w_star = ones(len(y_T))

    # 5. Joint distillation with verifier-protected gradient blocking (Nested-MoE gate)
    for k in 1..K-1:
        L_kd = weighted_CE(S_k(x), y_star, w_star)
        L_cons = KL( S_k(x) || stopgrad(S_{k+1}(x)) )   # cross-tier consistency
        L_anchor = CE(S_k(x), y_T)                       # keep teacher anchor
        L_k = L_kd + beta * L_cons + lambda * L_anchor
        # block direct gradients on overlapping routed experts when S_k passes V
        if V(x, sample(S_k, x, 1)) >= V(x, y_T):
            mask_grad(S_{k+1}, overlapping_experts(S_k, S_{k+1}))
        update(S_k, L_k)
```

## Why this design
We chose a verifier-anchored repair rule over a learned judge because the verifier already defines answer validity independently of the teacher, so it can identify teacher ranking errors without a new model to train; the cost is that repairs are only as reliable as the verifier's coverage of the task, which is why step 0 calibrates the verifier and restricts repair to domains where it separates teacher-correct from teacher-incorrect responses. We chose per-token down-weighting (alpha=0.5) over hard deletion of conflicting teacher tokens because hard deletion discards potentially correct teacher context and destabilizes distillation on long responses, accepting that some residual teacher error survives. We chose cross-tier consistency (beta=0.3) over a second teacher ensemble because nested submodels share routed experts and should agree on verifier-consistent predictions, accepting that consistency can propagate a shared error across tiers. We chose to retain a small teacher anchor (lambda=0.1) because fully replacing teacher supervision would collapse the student onto the verifier's narrow acceptance region. This is not a variant of Nested-MoE's verifier-protected joint distillation: Nested-MoE uses the verifier only to block gradients on overlapping experts, whereas VCD uses the verifier to audit and repair the supervision signal itself before distillation, which is a different mechanism operating on a different surface (teacher rankings, not student gradients).

## Why it measures what we claim
The per-token conflict indicator (a verifier-consistent student top-1 token differing from the teacher token, supported by a majority of m samples) measures teacher ranking error because the verifier is assumed to be tier-independent and objective, so a student that passes verification while disagreeing with the teacher exposes a teacher error rather than a student deficiency; this assumption fails when the verifier is under-specified for the task, in which case the indicator reflects verifier noise instead of teacher error. The repaired response's independent verifier score V_indep(x, y_hat) measures whether correction improved supervision because we accept a repair only when it does not lower an independent answer-level and step-level check; this assumption fails when the verifier is insensitive to reasoning quality, in which case the score reflects surface answer matching. The cross-tier KL consistency measures shared-structure preservation because nested submodels share routed experts and should agree on verifier-consistent predictions; this assumption fails when tiers legitimately differ in capacity, in which case consistency reflects capacity mismatch rather than shared knowledge. The teacher anchor weight measures retention of teacher knowledge because the teacher is assumed correct on non-conflicting positions; this assumption fails when teacher errors are not caught by the conflict test, in which case the anchor propagates those errors.

## Contribution

(1) A verifier-corrected distillation framework that audits and repairs offline teacher token rankings using verifier-consistent student predictions before joint distillation, replacing binary gradient gating with supervision-level correction. (2) A cross-tier consistency objective coupled with verifier-protected gradient blocking that trains nested MoE submodels without a learned judge or teacher ensemble. (3) A design principle: verifier-anchored conflict detection can identify teacher ranking errors without a calibrated confidence signal, provided the verifier is tier-independent.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | GSM8K and MMLU at matched memory budgets | Verifier-scored reasoning tasks with tier-wise budgets |
| Dataset | Code generation with unit tests (e.g., HumanEval) | Non-verifier-scored domain tests generality |
| Backbone | Mixtral 8x7B, DeepSeek-MoE, Qwen2-MoE | Multiple MoE backbones test generality |
| Primary metric | Verifier-judged accuracy across nested tiers | Directly measures supervision correction and budget trade-off |
| Secondary metric | Verifier false-positive/false-negative rate on held-out teacher errors | Grounds the central assumption |
| Baseline | Nested-MoE verifier-protected distillation | Tests whether repairing supervision adds value beyond gradient blocking |
| Baseline | One-shot expert pruning plus conventional distillation | Tests whether iterative verifier-corrected supervision beats static pruning |
| Baseline | Raw-teacher joint distillation across tiers | Tests whether verifier-guided repair improves over unmodified teacher targets |
| Baseline | STaR-style rejection sampling with the same verifier | Tests whether per-token repair beats standard verifier-filtered distillation |
| Baseline | Budget-matched verifier-call baseline | Controls for verifier-call cost |
| Ablation-of-ours | VCD without teacher-ranking repair | Isolates the contribution of the repair mechanism itself |
| Ablation-of-ours | VCD with whole-response rejection instead of per-token repair | Isolates per-token conflict indicator vs whole-response rejection |
| Ablation-of-ours | VCD with uncalibrated tau=0.15 | Tests whether calibration matters |
| Ablation-of-ours | VCD with single-sample conflict (m=1) vs majority (m=4) | Tests sampling-variance control |

### Why this setup validates the claim

The central claim is that auditing and repairing teacher supervision with a tier-independent verifier improves nested MoE submodels beyond what verifier-protected gradient blocking alone achieves. Nested-MoE's method is the key baseline because it shares our nested architecture and verifier gate but does not modify teacher targets; any advantage we show therefore isolates the supervision-repair mechanism. One-shot pruning plus conventional distillation tests whether our gains come merely from stronger compression recipes rather than from the repair loop, and raw-teacher joint distillation tests whether the verifier-based correction matters at all. The STaR-style rejection-sampling baseline tests whether our per-token repair adds value beyond standard verifier-filtered distillation, and the budget-matched baseline controls for verifier-call cost. The ablation without repair is the direct mechanism check: if removing it collapses our gains, the repair step is doing the work. The whole-response-rejection ablation isolates whether per-token repair is genuinely better than rejecting entire teacher responses. Verifier-judged accuracy across matched tiers is the right primary metric because it simultaneously reflects answer validity, tier capacity, and the exact verifier signal our method optimizes; it can detect the predicted pattern of gains concentrated where teacher errors are verifier-detectable. The calibration experiment measuring verifier false-positive and false-negative rates on held-out teacher errors grounds the central assumption that the conflict indicator identifies teacher error rather than verifier noise.

### Expected outcome and causal chain

**vs. Nested-MoE verifier-protected distillation** — On a reasoning prompt where the teacher commits a verifier-detectable error and a smaller student tier samples a verifier-consistent alternative, the baseline keeps the teacher target unchanged because its verifier only blocks overlapping-expert gradients. Our method instead flags the conflicting token, down-weights it, and adopts the verifier-accepted student token before distillation, so the smaller tier learns the corrected ranking rather than the teacher's mistake. We expect a noticeable accuracy gap on prompts where teacher errors are verifier-detectable, but near-parity on prompts where the teacher is already correct.

**vs. One-shot expert pruning plus conventional distillation** — On a prompt where one-shot pruning removes an expert that is important for a reasoning chain, the baseline distills from the raw teacher into a damaged submodel and cannot recover the lost capability because its targets carry no corrective signal. Our method instead uses nested intact-expert submodels and repairs supervision wherever the verifier exposes a teacher error, giving the smaller tier a corrected target it can actually fit. We expect our method to show a clear advantage at the smallest memory budgets and a narrowing gap as budget increases.

**vs. Raw-teacher joint distillation across tiers** — On a prompt where the teacher's answer is plausible but verifier-invalid, the baseline propagates the teacher's token distribution across all tiers and the cross-tier consistency term reinforces that shared error. Our method instead replaces conflicting teacher tokens with verifier-accepted student tokens and retains only a small teacher anchor, so consistency is applied to corrected targets rather than to the teacher's mistake. We expect higher verifier-judged accuracy on verifier-detectable error cases with little change on cases where the teacher is already correct.

**vs. STaR-style rejection sampling with the same verifier** — On a prompt where the teacher is wrong but a student sample is verifier-consistent, the baseline accepts the student response wholesale and discards the teacher's correct tokens elsewhere in the response. Our method instead repairs only the conflicting positions and keeps the teacher's correct context, so we expect higher accuracy on long responses where partial teacher correctness matters.

**vs. Budget-matched verifier-call baseline** — On a prompt where the baseline spends the same number of verifier calls on additional sampling rather than on repair, our method should show higher accuracy per verifier call because repair targets the specific positions where teacher error is verifier-detectable.

### What would falsify this idea

If our gains over Nested-MoE and raw-teacher distillation are uniform across prompts rather than concentrated on cases where the teacher is verifier-detectably wrong, or if the no-repair ablation matches our full method, or if the calibration experiment shows the conflict indicator does not correlate with ground-truth teacher error, then the central claim that verifier-guided supervision repair drives the improvement is false.

## References

1. Nested-MoE: Learning a Model Family Across Memory Budgets from One Pretrained MoE
2. Finding Fantastic Experts in MoEs: A Unified Study for Expert Dropping Strategies and Observations
