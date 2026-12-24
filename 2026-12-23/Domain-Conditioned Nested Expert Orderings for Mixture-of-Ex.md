# Domain-Conditioned Nested Expert Orderings for Mixture-of-Experts Compression

## Motivation

Existing expert-dropping pipelines treat expert importance as a single task-agnostic ranking, so the same removal sequence is reused across domains even though the experts that support reasoning closure differ by task distribution. Nested-MoE improves this with signed cross-expert interactions and refreshed layer inputs, but its backward ordering is still computed once and shared across all memory tiers and domains; MC-Suite and EASY-EP likewise identify redundant experts without conditioning on the target domain. The root cause is structural: expert interactions are evaluated on a single calibration distribution, so the ordering conflates globally redundant experts with experts whose necessity is domain-specific.

## Key Insight

Expert removal cost is a domain-conditioned interaction functional, so recomputing the signed cross-expert interaction on domain-refreshed layer inputs yields a domain-specific nested ordering whose retained subsets can differ across domains while remaining strictly nested within each domain's memory budget.

## Method

**Domain-Conditioned Nested Ordering (DCNO)** takes a pretrained MoE, a target domain calibration set D_d (n examples, default n=128; ablation over n in {8, 32, 128, 512}), and a set of memory budgets B = {b_1 < ... < b_T}; it outputs, for each domain d and budget b_t, an intact-expert sub-model whose routed-expert set is nested within that domain's sequence and whose ordering may differ from other domains.

**Load-bearing assumption (stated explicitly).** DCNO assumes that running the pretrained MoE on D_d produces layer-refreshed activations whose routing and cross-expert compensation structure faithfully represents the target domain's true removal cost, so that the backward ordering pi_d computed on D_d transfers to unseen in-domain inputs at every memory budget. This assumption fails when D_d is too small or unrepresentative: the interaction signal is a difference of near-identical forward passes (||f_S(x) - f_{S\{e}}(x)||_2^2), which is dominated by calibration noise at small n, so J_d reflects calibration-set noise rather than domain necessity. DCNO therefore estimates J_d with variance control and gates each removal on a confidence interval rather than the raw argmin, falling back to the global ordering pi_0 for experts whose domain-specific score is not statistically distinguishable from the generic score.

```pseudocode
Input: pretrained MoE M, domain calibration set D_d (n examples, default n=128),
       budgets B = {b_1 < ... < b_T}, bootstrap resamples R=100, confidence level 0.90,
       lambda=0.5, fallback threshold delta=0.0
Output: per-domain nested orderings pi_d and sub-models M_{d,t}

1. Base ordering: compute global backward ordering pi_0 using signed
   cross-expert interactions on a generic calibration set (Nested-MoE stage 1).
   Record the generic score J_0(e; S) for every (e, S) visited.
2. Domain refresh: run M on D_d; for each layer l, replace the cached
   layer input with the domain-refreshed activation h_l(d) computed on D_d.
3. Interaction rescoring (variance-controlled): for each candidate expert e in
   the current retained set S, compute the point estimate
       J_d(e; S) = mean_{x in D_d} [ -|| f_S(x) - f_{S\{e}}(x) ||_2^2
                                   + lambda * <g_e(x), o_e(x)> ]
   and its bootstrap standard error SE_d(e; S) by resampling D_d with
   replacement R=100 times and recomputing the mean. Form the 90% confidence
   interval CI_d(e; S) = J_d(e; S) +/- 1.645 * SE_d(e; S).
   Gate the removal score: if the CI_d(e; S) overlaps the generic score
   J_0(e; S) (i.e., |J_d(e; S) - J_0(e; S)| <= 1.645 * SE_d(e; S)), set the
   effective score to J_eff(e; S) = J_0(e; S); otherwise J_eff(e; S) = J_d(e; S).
4. Backward selection (budget-feasibility check): starting from S = all experts,
   repeatedly remove argmin_{e in S} J_eff(e; S), recording pi_d; at each step
   verify that the remaining set size is >= b_1 and that the prefix of pi_d of
   length |b_t| is a subset of the prefix of length |b_{t+1}| for all t; if a
   budget-feasibility check fails, re-run steps 3-4 with the violating expert
   pinned (its J_eff set to +inf) until the check passes. Stop at the smallest
   budget b_1.
5. Nesting enforcement: for each budget b_t, retain the first |b_t| experts of
   pi_d; verify S_{d,t+1} subset S_{d,t} and, if violated, re-run steps 3-4 with
   the violated expert pinned.
6. Optional stage 2: run Nested-MoE verifier-protected joint distillation
   on adjacent (S_{d,t}, S_{d,t+1}) pairs using D_d teacher responses.
```

**Why this design.** We chose domain-refreshed layer inputs over reusing the generic cached activations because refreshed inputs make the interaction functional reflect the domain's actual routing distribution, accepting the cost of one forward pass over D_d per domain. We chose a signed interaction term (negative output-disruption plus a positive gate-output alignment) over a pure magnitude score because signed interactions distinguish experts whose removal is compensated by another expert from experts whose removal breaks reasoning closure, accepting the cost of an extra pairwise evaluation. We chose strict per-domain nesting over independent per-budget pruning because nesting lets one checkpoint family serve multiple memory tiers without retraining each tier separately, accepting the constraint that a domain's ordering cannot be re-optimized per budget. We chose bootstrap confidence intervals with fallback to pi_0 over the raw argmin because the interaction signal is a difference of near-identical forward passes and is dominated by calibration noise at small n, accepting the cost of R=100 resampled evaluations per candidate expert. This is not a variant of Nested-MoE: Nested-MoE computes one interaction ordering on generic inputs and reuses it across tiers and domains, whereas DCNO recomputes the interaction functional on domain-refreshed inputs and allows different domains to retain different intact-expert subsets while preserving nesting within each domain.

**Why it measures what we claim.** The quantity J_d(e; S) measures domain-conditioned removal cost because the assumption that refreshed layer inputs on D_d induce the same routing and compensation structure as the target domain makes the interaction functional equivalent to the domain's true removal cost; this assumption fails when D_d is too small or unrepresentative, in which case J_d reflects calibration-set noise rather than domain necessity. The bootstrap confidence interval CI_d(e; S) measures the reliability of that estimate because the assumption that the empirical mean over D_d converges to the domain's expected removal cost makes the interval width shrink with n; this assumption fails when D_d is biased, in which case the interval is narrow but centered on the wrong value. The nesting check measures ordering consistency because the assumption that a single backward sequence can realize all budgets makes prefix retention equivalent to optimal per-budget selection; this assumption fails when two budgets require conflicting experts, in which case the check reflects a constrained ordering rather than independent optima.

## Contribution

(1) A domain-conditioned nested expert ordering algorithm that recomputes signed cross-expert interactions on domain-refreshed layer inputs and produces per-domain nested sub-model families. (2) A design principle that expert importance for compression is a domain-conditioned interaction functional rather than a task-agnostic ranking, enabling different domains to retain different intact-expert subsets under a shared memory budget. (3) A nesting-enforcement procedure that preserves strict prefix nesting within each domain while allowing cross-domain divergence.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | Domain-shifted MoE calibration/eval suite: code (HumanEval, MBPP), math (GSM8K, MATH), multilingual (MGSM), plus generic (MMLU, WikiText-2) | Tests domain-conditioned retention under realistic shift |
| Primary metric | Average accuracy across memory budgets (b_t = 75%, 50%, 25% of routed experts) | Measures nested family quality at every tier |
| Secondary metric | Jaccard similarity of top-retained expert sets across domains at each budget | Quantifies prevalence of domain-specific expert necessity |
| Secondary metric | Spearman correlation between J_d(e; S) and true removal disruption on held-out domain set | Directly tests the linking assumption |
| Baseline | Nested-MoE global ordering (pi_0 reused across domains) | Tests whether domain refresh beats generic ordering |
| Baseline | One-shot expert pruner (independent per budget) | Tests whether backward nested ordering beats independent pruning |
| Baseline | Retraining-free expert merging (HC-SMoE) | Tests whether intact-expert retention beats parameter merging |
| Baseline | Domain-conditioned one-shot pruner (same J_d, independent per budget) | Isolates interaction functional from nesting |
| Baseline | Generic ordering with domain-specific prefix selection (pi_0, per-domain prefixes) | Isolates domain conditioning from nesting |
| Ablation-of-ours | DCNO without domain refresh (J_d computed on generic activations) | Isolates contribution of domain-refreshed activations |
| Ablation-of-ours | DCNO without bootstrap gating (raw argmin, no CI fallback) | Isolates contribution of variance control |
| Ablation-of-ours | Calibration-set size n in {8, 32, 128, 512} | Tests sensitivity to calibration-set size |

### Why this setup validates the claim
This design directly tests the central claim that domain-conditioned interaction rescoring yields better nested intact-expert sub-models than generic or independent compression. Nested-MoE is the critical baseline because it shares the nested-ordering mechanism but uses a single generic interaction order; if DCNO beats it, the gain must come from domain-refreshed scoring rather than from nesting itself. The domain-conditioned one-shot pruner and the generic-ordering-with-domain-prefix baseline are the two controlled contrasts that isolate the novelty: the former uses the same J_d scores but selects independently per budget, and the latter reuses pi_0 but chooses different prefixes per domain; together they show whether the novelty lies in the interaction functional or merely in per-domain prefix selection. The one-shot pruner tests the opposite sub-claim: that ordering consistency across budgets matters, not just per-budget importance. The merging baseline tests whether preserving intact experts is better than consolidating parameters. The no-refresh ablation is decisive because it removes only the domain-conditioning step while keeping the rest of DCNO fixed; any remaining gap therefore isolates refreshed activations. The bootstrap-gating ablation isolates the variance-control step. The Jaccard-similarity measurement quantifies whether domain-specific expert necessity is prevalent enough to justify per-domain orderings, and the Spearman correlation between J_d and true removal disruption directly tests the linking assumption. Average accuracy across budgets is the right metric because the claim is about a whole nested family, not a single tier, and it exposes whether the ordering degrades gracefully as memory shrinks.

### Expected outcome and causal chain

**vs. Nested-MoE global ordering** — On a case where the target domain routes disproportionately to a small expert subset that generic calibration underweights, the baseline produces a nested order that drops domain-critical experts early because its interaction scores come from generic activations. Our method instead recomputes J_d on domain-refreshed layer inputs, so those experts receive high removal cost and survive longer in pi_d. We expect a noticeable accuracy gap on domain-specific subsets at the tighter budgets, with parity or only small differences on generic benchmarks.

**vs. One-shot expert pruner** — On a case where two budgets require conflicting expert sets, the baseline produces independent per-budget subsets that are not nested, forcing separate checkpoints and inconsistent behavior across tiers. Our method instead enforces a single backward sequence per domain, so each smaller budget is a prefix of the larger one. We expect comparable or slightly lower peak accuracy at one budget but a clear advantage in checkpoint reuse and smooth accuracy degradation across the budget ladder, especially at the smallest tier.

**vs. Retraining-free expert merging** — On a case where two experts encode distinct domain-specific functions, the baseline produces merged parameters that blur both functions because averaging cannot preserve separate routing identities. Our method instead retains intact experts selected by domain-conditioned removal cost, so distinct experts remain separable. We expect a clear gap on tasks requiring fine-grained expert specialization, while merging may match or slightly beat us on broad generic tasks where redundancy is genuine.

**vs. Domain-conditioned one-shot pruner** — On a case where the same J_d scores are used but budgets are selected independently, the baseline can pick different expert sets per budget that are not nested. Our method enforces a single backward sequence per domain, so each smaller budget is a prefix of the larger one. We expect comparable peak accuracy at the largest budget but a clear advantage in checkpoint reuse and smooth degradation, isolating the nesting contribution from the interaction functional.

**vs. Generic ordering with domain-specific prefix selection** — On a case where pi_0 is reused but different prefixes are chosen per domain, the baseline can only select from the generic ordering's prefix structure. Our method recomputes J_d on domain-refreshed inputs, so domain-critical experts can move earlier in pi_d. We expect a clear gap on domain-specific subsets at tighter budgets, isolating the domain-conditioning contribution from the nesting mechanism.

**vs. DCNO without domain refresh** — On a case where domain-refreshed activations change the routing distribution, the baseline computes J_d on generic activations and therefore produces a pi_d close to pi_0. Our method uses domain-refreshed activations, so J_d reflects the domain's actual routing. We expect the no-refresh ablation to match Nested-MoE closely, confirming that the gain comes from refreshed activations rather than from the bootstrap or nesting steps.

**vs. DCNO without bootstrap gating** — On a case where n is small (n=8 or 32), the raw argmin over J_d is dominated by calibration noise. Our method gates removal on a 90% confidence interval and falls back to pi_0 when the domain score is not distinguishable from the generic score. We expect the no-gating ablation to degrade sharply at small n, while DCNO degrades gracefully, confirming the variance-control contribution.

### What would falsify this idea
If DCNO's gain over Nested-MoE is uniform across domain-specific and generic subsets rather than concentrated where domain routing differs, or if removing domain refresh changes nothing, or if the Spearman correlation between J_d and true removal disruption is near zero on held-out domain data, then the claimed domain-conditioning mechanism is not doing the work and the central idea is wrong.

## References

1. Nested-MoE: Learning a Model Family Across Memory Budgets from One Pretrained MoE
2. Finding Fantastic Experts in MoEs: A Unified Study for Expert Dropping Strategies and Observations
