# Credit-Consistent Adaptive Validation for Multi-Stage Language Programs

## Motivation

Adaptive validation methods such as Ruler-SI decide whether a self-improvement candidate is better by allocating budget to a single scalar rollout score, so they cannot distinguish a genuine module-level improvement from a compensating regression elsewhere in a multi-stage program and cannot certify that the accepted candidate ordering matches the full-rollout ordering. This is structural: a scalar score is a projection of a high-dimensional per-module effect vector, and the same projection can be produced by different module changes, so noise-calibrated stopping on the scalar leaves credit assignment and reflection consistency unconstrained. The problem recurs across GEPA, MIPRO, STOP, and Darwin Gödel Machine, whose proposal and reflection mechanisms all consume scalar validation feedback while their improvements are attributed to individual prompts, modules, or self-modifications.

## Key Insight

When per-module credit is estimated by paired, module-isolated counterfactual rollouts and the adaptive allocator's stopping rule is defined on the resulting credit vector and on rank-agreement events rather than on the scalar mean, the accepted candidate ordering is invariant to the projection ambiguity that makes scalar validation insufficient.

## Method

**What it is.** CC-AV (Credit-Consistent Adaptive Validation) is a plug-in validation controller for multi-stage LM programs. Inputs: a base program P0 with modules m=1..M, a stream of candidate updates (each a set of changed modules with proposed prompts and associated reflection text), and a rollout oracle. Outputs: per-candidate per-module credit estimates with confidence intervals, a noise-calibrated accept/reject/continue decision, a reflection-consistency score, and a ranking certificate stating whether the accepted order agrees with the full-rollout order within a declared tolerance.

**Load-bearing assumption (stated explicitly).** CC-AV's credit vector is used as an allocation heuristic and as a sign-consistency diagnostic, not as the object whose ordering is certified. The controller assumes that module-isolated paired ablation deltas delta_m(x) = score(P_C) - score(P_C with m reset to P0[m]) are an additive, order-preserving decomposition of the full-rollout effect, so that the credit vector's sign structure and the accepted candidate ordering derived from it coincide with the full-rollout ordering. This assumption is explicitly checked, not presumed: (i) a pairwise interaction term delta_{m,m'}(x) = score(P_C) - score(P_C with m and m' reset) - delta_m(x) - delta_m'(x) is estimated for every pair of changed modules, and the additivity residual rho_C = max_{m,m'} |delta_{m,m'}(x)| / (|delta_m(x)| + |delta_{m'}(x)| + 1e-6) is reported per candidate; (ii) when rho_C > 0.25 the candidate is flagged as non-additive and the controller falls back to full-rollout paired differences on the confirmation sample for its accept/reject and ranking decisions, using the credit vector only to choose which module to probe next; (iii) the ranking certificate is always computed from full-rollout paired differences on the confirmation sample, never from the credit vector. The independent-variance UCB is replaced by a paired-difference bound computed on the shared-sample design: for each module m, the probe variance is estimated from the paired differences delta_m(x_i) - delta_m(x_j) across the shared task sample, and the aggregate bound uses the empirical covariance matrix Sigma_hat over the M changed modules (estimated from the same paired probes) so that UCB_total(C) = sum_m mu_m + z_{1-alpha} * sqrt(1^T Sigma_hat 1 / n_eff), where n_eff is the harmonic mean of per-module probe counts; when M > 8 and Sigma_hat is rank-deficient, the bound falls back to the conservative sum of per-module bounds plus the sum of absolute off-diagonal covariances.

**How it works.**
```pseudocode
# Phase 1: paired counterfactual credit probes
for candidate C with changed module set S_C:
    for each changed module m in S_C:
        draw paired task sample x ~ D_eval (shared across m)
        y_full  = rollout(P_C, x)              # all changes active
        y_abl   = rollout(P_C with module m reset to P0[m], x)
        delta_m(x) = score(y_full) - score(y_abl)   # module-isolated credit
    # unchanged modules inherit delta_m = 0 by construction
    # pairwise interaction check (for every pair m,m' in S_C, |S_C| <= 6):
    for each pair (m,m') in S_C:
        y_abl2 = rollout(P_C with m and m' reset to P0[m], P0[m'], x)
        delta_{m,m'}(x) = score(y_full) - score(y_abl2) - delta_m(x) - delta_{m'}(x)
    rho_C = max_{m,m'} |delta_{m,m'}(x)| / (|delta_m(x)| + |delta_{m'}(x)| + 1e-6)
    non_additive = (rho_C > 0.25)

# Phase 2: noise-calibrated adaptive allocation over the credit vector
# state: per-module running mean mu_m, variance v_m, sample count n_m,
#        empirical covariance Sigma_hat over changed modules
# gate: learned logistic gate g(features) trained on held-out calibration pairs
while budget remaining for C:
    pick module m* = argmax_m [ v_m / n_m ] * w_m   # w_m = |mu_m| importance weight
    evaluate one paired probe for m* (one full + one ablated rollout)
    update mu_m*, v_m*, n_m*, Sigma_hat
    # early rejection: paired-difference UCB on total credit
    #   UCB_total(C) = sum_m mu_m + z_{1-alpha} * sqrt(1^T Sigma_hat 1 / n_eff)
    if UCB_total(C) < tau_reject: return REJECT(C)
    # learned gate stops when further probes are unlikely to flip the decision
    if g(mu, v, n, delta_prev, reflection_score) > 0.5 and LCB_rank_gap(C) > 0:
        break
    # non-additive fallback: if non_additive, accept/reject uses full-rollout
    #   paired differences on the confirmation sample instead of UCB_total

# Phase 3: reflection-consistency check
# reflection text r_C names modules and directions of intended change
predicted_sign_m = parse_sign(r_C, m)   # +1 improve, -1 degrade, 0 unmentioned
consistent = (sign(mu_m) == predicted_sign_m for all m with predicted_sign_m != 0)
reflection_score = fraction of named modules whose estimated credit sign matches
# when non_additive, reflection_score is computed on full-rollout paired
#   differences per module on the confirmation sample, not on delta_m

# Phase 4: ranking certificate
# maintain accepted set A ordered by estimated total credit
# rank-agreement event: for every pair (C1,C2) in A, sign(mu_total(C1)-mu_total(C2))
#   equals sign of full-rollout score difference on a held-out confirmation sample
# certificate is computed ONLY from full-rollout paired differences on the
#   confirmation sample (n_conf = 200 task samples, drawn exchangeably from D_eval)
if rank_agreement_event holds within tolerance eps: emit CERTIFIED_ORDER(A)
else: request additional budget for the closest pair; if budget exhausted, emit UNCERTIFIED_ORDER
```

Hyperparameters: alpha=0.05 for confidence bounds; tau_reject set by the optimizer's native acceptance threshold; z_{1-alpha} normal quantile; gate g is a logistic regression on features (mu, v, n, delta_prev, reflection_score) fit on 200 held-out candidate pairs from prior optimization rounds, with a cold-start procedure that fits the gate online from the first optimization round using 32 synthetic candidate pairs (16 clearly superior, 16 clearly inferior, generated by perturbing P0 prompts by +/-1 token) and reports the gate's calibration cost separately; eps=0.01 score tolerance for rank agreement; n_conf=200 confirmation samples; rho_C threshold 0.25 for non-additivity flagging; pairwise interaction probes capped at |S_C| <= 6 changed modules (15 pairs max).

**Why this design.** We chose paired module-isolated counterfactual probes over single-rollout scalar scoring because the scalar mean cannot separate a module's contribution from compensating changes in other modules, accepting the cost that each probe requires two rollouts and that ablation of a module may change downstream module behavior in ways that are not purely additive. We chose to define the adaptive stopping rule on the credit vector's uncertainty rather than on the scalar mean because the allocator must spend budget where the decision is actually uncertain, which is per-module when modules differ in effect size, accepting the cost that the gate's feature dimension grows with M and needs calibration data. We chose a learned logistic gate over a fixed sample-count threshold because evaluation noise varies across models and benchmarks, as Ruler-SI observes, accepting the cost that the gate must be refit when the backbone model or benchmark changes. We chose to certify rank agreement on a held-out confirmation sample rather than to trust the credit estimates alone because the credit vector is an ablation-based proxy for the full-rollout effect, accepting the cost of a small reserved confirmation budget. A domain expert would not describe this as a variant of Ruler-SI: Ruler-SI's controller operates on a scalar score and its stopping rule is a function of score difference and noise, whereas CC-AV's controller operates on a vector of module-isolated counterfactual credits and its stopping rule is a function of rank-agreement events, so the decision surface and the quantity being certified are different objects.

**Why it measures what we claim.** The quantity `delta_m(x) = score(y_full) - score(y_abl)` measures module-level credit because the paired design holds the task sample and all other modules fixed, so the difference isolates module m's effect under the assumption that module effects are additive on the score scale and that ablating module m does not induce compensating behavior in downstream modules; this assumption fails when modules interact strongly (e.g., a planner change alters which tools an executor calls), in which case delta_m reflects the marginal effect of m given the rest of the program rather than an intrinsic module contribution, and the pairwise interaction term delta_{m,m'} and residual rho_C are the quantities that detect this failure. The quantity `UCB_total(C)` measures decision-relevant uncertainty because it aggregates per-module variance under the assumption that module-level probe variances are independent across modules; this assumption fails when the same task sample is reused across modules, in which case the bound is anti-conservative and the controller may stop too early, which is why the bound is computed from the empirical covariance Sigma_hat over the shared-sample paired differences rather than from independent per-module variances. The quantity `reflection_score` measures reflection-loop consistency because it compares the sign of each named module's estimated credit to the direction predicted in the reflection text under the assumption that reflection text names modules in a parseable way; this assumption fails when reflections are free-form and module references are implicit, in which case the score reflects parser coverage rather than consistency. The quantity `rank_agreement_event` measures whether the accepted candidate ordering preserves the full-rollout ordering because it checks sign agreement on a held-out confirmation sample under the assumption that the confirmation sample is drawn exchangeably from the same rollout distribution as evaluation; this assumption fails under distribution shift between validation and deployment, in which case the certificate reflects agreement on the validation distribution only, and the false-certification rate under a deliberately shifted confirmation sample is the quantity that measures this failure.

## Contribution

(1) A credit-consistent adaptive validation controller (CC-AV) that extends noise-calibrated budget allocation from scalar scores to per-module counterfactual credit vectors and defines stopping on rank-agreement events rather than on score differences. (2) A reflection-consistency score that links natural-language reflection text from optimizers such as GEPA to estimated per-module credit signs, providing a validation-side signal for whether reflection loops propose changes in the direction they claim. (3) A ranking certificate procedure that emits a certified or uncertified candidate ordering with a declared tolerance, making the sufficiency of the validation budget an explicit output rather than an implicit assumption.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Multi-stage LM programs with module-level ground-truth credit (synthetic 2-module and 4-module programs with known additive and interacting effects; plus one real multi-stage program from the GEPA/MIPRO/STOP family with actual reflection text) | Lets us check whether estimated credit matches true contribution and whether the reflection score predicts downstream gains |
| Primary metric | Regret of accepted candidate versus full-rollout best | Directly measures the decision the controller is meant to improve |
| Secondary metric | False-certification rate of the rank certificate under a deliberately shifted confirmation sample (validation-to-deployment shift, e.g., 20% task-distribution shift) | Tests whether the exchangeability assumption behind the certificate holds |
| Secondary metric | Reflection-consistency score vs. downstream optimization gain correlation (Spearman) on the real multi-stage program | Grounds the reflection-consistency claim in an end-to-end loop |
| Baseline | Native validation (Ruler-SI-style scalar adaptive validation) | Tests whether vector credit beats scalar stopping |
| Baseline | Fixed-budget evaluation | Tests whether adaptive allocation beats uniform budget |
| Baseline | Statistical test baseline (SAVI-style anytime-valid test) | Tests whether rank certification adds value over sequential testing |
| Ablation-of-ours | CC-AV with scalar-mean stopping, no credit vector | Isolates whether per-module credit drives the gain |
| Ablation-of-ours | CC-AV with independent-variance UCB instead of paired-difference covariance bound | Isolates whether the shared-sample correlation correction matters |
| Ablation-of-ours | CC-AV with additivity check disabled (rho_C ignored) | Isolates whether the non-additivity fallback matters |

### Why this setup validates the claim

The design forms a falsifiable test because each baseline isolates one sub-claim. Native validation tests whether operating on a vector of module-isolated credits beats a scalar score-difference stopping rule; fixed-budget evaluation tests whether adaptive allocation itself matters; the SAVI-style statistical test tests whether the rank-agreement certificate adds anything beyond anytime-valid sequential testing. The ablation — replacing the credit-vector stopping rule with a scalar-mean rule while keeping everything else — is the critical control: if CC-AV's advantage survives when the vector is collapsed, then the claimed mechanism (per-module uncertainty allocation) is not what produces the effect. The covariance-bound ablation and the additivity-check ablation are the two controls that test the load-bearing assumption directly: if the independent-variance UCB matches the paired-difference bound, the shared-sample correlation is not what drives the gain; if disabling the rho_C fallback does not change regret on interacting-module candidates, the non-additivity repair is not load-bearing. Regret of the accepted candidate against the full-rollout best is the right primary metric because the controller's stated job is to accept a good candidate cheaply, not to estimate scores precisely; a method that produces tight credit estimates but accepts the wrong candidate would show low estimation error and high regret, and the metric would expose that. Conversely, a method that accepts well but wastes budget would show low regret at high cost, which the budget-matched comparison against fixed-budget evaluation detects. The false-certification rate under a shifted confirmation sample is the direct test of the exchangeability assumption behind the rank certificate, and the reflection-score correlation on the real multi-stage program is the direct test of whether the reflection-consistency quantity tracks downstream optimization gains rather than parser coverage.

### Expected outcome and causal chain

**vs. Native validation (Ruler-SI-style scalar adaptive validation)** — On a case where two changed modules have compensating effects (one improves, one degrades, scalar total nearly unchanged), the scalar baseline sees a small score difference against noise and either stops too early or spends budget uniformly because it cannot tell which module is uncertain. Our method instead allocates probes to the module with the largest variance-to-count ratio and rejects early only when the aggregate upper bound falls below threshold, so it resolves the compensating pair. We expect a noticeable regret gap on multi-module candidates with offsetting changes, but near-parity on single-module candidates where the scalar view is already sufficient.

**vs. Fixed-budget evaluation** — On a case where one candidate is clearly inferior after a handful of paired probes while another is a close call, fixed-budget evaluation spends the same number of rollouts on both because its budget is pre-committed. Our method rejects the clearly inferior candidate early via the upper-confidence-bound test and reserves the freed budget for the close comparison, so it reaches a reliable decision on the hard pair within the same total budget. We expect lower regret at matched budget, concentrated on candidate sets that mix easy rejects with close calls, with parity when all candidates are equally hard.

**vs. Statistical test baseline (SAVI-style anytime-valid test)** — On a case where the accepted ordering is correct on average but one adjacent pair is within the declared tolerance, an anytime-valid test on scalar scores can stop with a valid confidence statement that does not certify the ordering itself. Our method instead checks pairwise rank agreement on a reserved confirmation sample and requests extra budget only for the closest pair, so it either certifies the order or flags it as uncertified rather than emitting a confident but unverified ranking. We expect fewer uncertified-but-wrong orderings and a modest confirmation-budget overhead, with the gain concentrated on near-tie candidate pairs.

**vs. CC-AV with independent-variance UCB** — On a case where the same task sample is reused across modules, the independent-variance bound is anti-conservative and licenses premature stopping. Our paired-difference covariance bound uses the empirical covariance Sigma_hat over the shared-sample paired differences, so the bound is valid under the actual correlation structure. We expect fewer premature stops and lower regret on shared-sample candidates, with parity when per-module samples are drawn independently.

**vs. CC-AV with additivity check disabled** — On a case where a planner change alters which tools an executor calls, delta_planner and delta_executor are both functions of the same interaction term, so the vector can have the correct total sign while every component sign is wrong. With the rho_C > 0.25 fallback enabled, the controller flags the candidate as non-additive and computes accept/reject and ranking from full-rollout paired differences on the confirmation sample. We expect lower regret and fewer wrong reflection-consistency scores on interacting-module candidates, with parity on additive candidates where rho_C stays below threshold.

### What would falsify this idea

If CC-AV's regret advantage over the scalar-stopping ablation is uniform across single-module and multi-module candidates rather than concentrated on candidates with offsetting or interacting module changes, then per-module credit allocation is not the causal driver and the central claim is wrong. Likewise, if the rank certificate frequently certifies orderings that disagree with full-rollout order on the confirmation sample, or if the false-certification rate under a shifted confirmation sample is not higher than under an exchangeable one, the certification mechanism is not measuring what it claims.

## References

1. Ruler-SI: Noise-Calibrated Adaptive Validation for Agent Self-Improvement
2. Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations
3. GEPA: Reflective Prompt Evolution Can Outperform Reinforcement Learning
