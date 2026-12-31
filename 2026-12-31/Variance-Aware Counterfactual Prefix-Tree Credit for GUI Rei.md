# Variance-Aware Counterfactual Prefix-Tree Credit for GUI Reinforcement Learning

## Motivation

Prefix-tree turn attribution in Youtu-VL-GUI assigns credit post hoc from logged trajectories, so it implicitly treats the GUI transition as deterministic and cannot distinguish a turn that caused a later success from a turn that merely preceded it under stochastic, delayed effects. Across GUI RL, the same structural gap recurs: ancestors and frontier methods attribute credit from logged trajectories without any counterfactual correction, so delayed or non-deterministic effects of an earlier click, scroll, or focus change are misattributed to whichever descendant happened to finish the task. The root cause is that credit is computed from one realized continuation per prefix rather than from a comparison between the observed continuation and what the same prefix could have produced under perturbation.

## Key Insight

Replaying a verified demonstration prefix under matched stochastic transition perturbations and comparing the observed continuation to sampled counterfactual continuations from the same prefix yields a turn-level causal contrast whose variance is estimable from the counterfactual spread, so a variance-penalized advantage corrects delayed or non-deterministic turn effects that deterministic prefix-tree attribution structurally cannot see.

## Method

## VAC-PTC (Variance-Aware Counterfactual Prefix-Tree Credit)

**(A) What it is.** VAC-PTC is a credit estimator for GUI reinforcement learning that takes as input a verified demonstration prefix tree (turns, actions, screenshots, programmatic outcome labels), a GUI agent policy, and a stochastic transition perturbation family; it outputs a per-turn variance-penalized advantage used to reweight RL updates, replacing the deterministic post-hoc credit of prefix-tree attribution.

**Load-bearing assumption (stated explicitly).** VAC-PTC assumes that the perturbation family P, applied at transition t->t+1, is a matched and sufficient surrogate for the actual stochasticity of the GUI environment, so that the observed continuation and the perturbed continuations are exchangeable and delta(t) = R_obs(t) - mu_cf(t) isolates the causal effect of turn t rather than perturbation-induced drift. This assumption is load-bearing and is checked, not assumed, by the calibration procedure in Phase 0 below; when it fails (e.g., an unmodeled server-side state change), delta(t) reflects drift rather than turn causality.

**(B) How it works.**

```pseudocode
INPUT: prefix tree T of verified demonstrations (node = turn t with action a_t, screenshot s_t)
       policy pi_theta, perturbation family P (latency jitter, focus/scroll offsets, render nondeterminism)
       counterfactual samples K=4, variance penalty lambda=0.5, prefix depth cap D=12
       calibration set: N_cal=200 turn nodes sampled stratified by depth (uniform over depths 1..D)
       high-K reference: K_ref=32 on the calibration set only
       empirical-Bayes prior: (nu_0=4, s_0^2 = pooled empirical variance over calibration set)
OUTPUT: variance-penalized advantage A_tilde(t) for each turn node t

PHASE 0 - CALIBRATION / COVERAGE CHECK (run once before trusting delta)
for each calibration node t in N_cal:
    replay prefix root..t on live desktop harness M=8 times with NO perturbation
    record empirical outcome distribution D_emp(t) = {R_emp(t,m)}_{m=1..8}
    replay prefix root..t with K_ref=32 perturbed rollouts p_k ~ P
    record counterfactual distribution D_cf(t) = {R_cf(t,k)}_{k=1..32}
    compute two-sample KS statistic KS(t) = KS(D_emp(t), D_cf(t))
    compute variance ratio rho(t) = var(D_cf(t)) / (var(D_emp(t)) + 1e-8)
report median KS(t) and median rho(t); flag P as calibrated if median KS <= 0.20 and 0.5 <= median rho <= 2.0
if P is not calibrated: refit P's parameters (latency jitter sigma, focus/scroll offset range, render-noise seed rate)
    by matching the empirical replay variance on N_cal, then re-run Phase 0 once

PHASE 1 - OBSERVED CONTINUATION
for each turn node t at depth <= D in T:
    replay prefix root..t on live desktop harness
    record observed continuation outcome R_obs(t) from programmatic checker
    record the continuation policy used for the observed branch: pi_theta (frozen snapshot theta_obs)

PHASE 2 - COUNTERFACTUAL CONTINUATIONS (same prefix, perturbed transitions)
for each turn node t:
    for k in 1..K:
        replay prefix root..t, then apply perturbation p_k ~ P at transition t->t+1
        roll out pi_theta (same frozen snapshot theta_obs as Phase 1) to task end; record R_cf(t,k)
    mu_cf(t) = mean_k R_cf(t,k)
    var_cf_raw(t) = sample variance over k of R_cf(t,k)   # chi-square with K-1=3 df; unstable
    var_cf(t) = ((K-1) * var_cf_raw(t) + nu_0 * s_0^2) / ((K-1) + nu_0)   # empirical-Bayes shrinkage, nu_0=4

PHASE 3 - PREFIX-TREE ATTRIBUTION WITH COUNTERFACTUAL CORRECTION
for each node t (bottom-up over T):
    delta(t) = R_obs(t) - mu_cf(t)                # counterfactual causal contrast, policy held fixed
    A_raw(t) = delta(t) + gamma * sum_{c in children(t)} A_raw(c)   # prefix-tree propagation, gamma=0.99
    A_tilde(t) = A_raw(t) / (1 + lambda * var_cf(t))                # variance-penalized advantage

PHASE 4 - RL UPDATE
use A_tilde(t) to weight policy-gradient updates on turns in verified demonstrations
return A_tilde for all nodes
```

**(C) Why this design.** We chose a matched-perturbation counterfactual replay over simply increasing the number of logged trajectories because logged trajectories confound the turn's effect with the specific transition realization that happened to occur, accepting the cost of extra live-desktop replay compute (K=4 rollouts per node, depth-capped at D=12). We chose a bottom-up prefix-tree propagation of the counterfactual contrast over per-turn independent advantages because delayed effects mean an earlier turn's credit must flow through descendants, accepting the cost that early-turn advantages inherit noise from deep subtrees. We chose a variance penalty (1 + lambda * var_cf) over clipping or discarding high-variance turns because non-deterministic transitions are exactly where deterministic prefix-tree credit (as in Youtu-VL-GUI) is most wrong, accepting the cost that genuinely high-variance but high-impact turns are down-weighted. We chose an empirical-Bayes shrinkage estimate for var_cf over the raw K=4 sample variance because a 3-degree-of-freedom denominator is dominated by sampling noise and would down-weight turns essentially at random; the shrinkage prior (nu_0=4, s_0^2 pooled from the calibration set) stabilizes the denominator while preserving the variance signal. We chose to hold the continuation policy fixed (frozen snapshot theta_obs) across the observed and counterfactual branches because otherwise delta(t) conflates turn causality with policy-value error, which is the VinePPO-style quantity we claim to distinguish ourselves from. A domain expert would not describe this as VinePPO or per-step Monte-Carlo prefix rewards: those sample continuations from the policy's own prefix without an explicit transition perturbation matched to the observed realization, so they estimate policy value, not the counterfactual causal contrast under stochastic GUI transitions that VAC-PTC isolates.

**(D) Why it measures what we claim.** The computational quantity delta(t) = R_obs(t) - mu_cf(t) measures the causal necessity of turn t for the observed outcome because the matched perturbation assumption makes the counterfactual continuations differ from the observed one only through the transition at t; this assumption fails when the perturbation family P does not cover the actual stochasticity (e.g., an unmodeled server-side state change), in which case delta(t) reflects perturbation-induced drift rather than turn causality. The quantity var_cf(t) measures the non-determinism of turn t's downstream effect because the sample variance over K perturbed rollouts estimates transition-outcome spread; this assumption fails when K=4 is too small to cover rare but consequential branches, in which case var_cf understates true variance and the penalty is too weak. The bottom-up propagation A_raw(t) measures delayed credit because the prefix-tree structure encodes temporal ancestry; this assumption fails when the tree is shallow relative to the delay horizon, in which case delayed effects are truncated. The Phase 0 calibration check operationalizes the exchangeability assumption: median KS(D_emp, D_cf) <= 0.20 and variance ratio rho in [0.5, 2.0] are the concrete conditions under which the observed and perturbed continuations are treated as exchangeable; when these conditions fail, delta(t) is not trusted as a causal contrast and P is refit before Phase 1-4.

## Contribution

(1) A variance-aware counterfactual prefix-tree credit estimator (VAC-PTC) that replaces deterministic post-hoc turn attribution with matched-perturbation counterfactual contrasts and a variance-penalized advantage for GUI reinforcement learning. (2) A design principle that credit for an earlier GUI turn must be corrected by the spread of counterfactual continuations from the same prefix when transition effects are delayed or non-deterministic. (3) A replay protocol and perturbation family specification for live-desktop GUI RL that makes counterfactual turn attribution reproducible across macOS, Windows, and Ubuntu harnesses.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | macOSWorld (202 multilingual interactive tasks, 30 apps, 5 languages, safety subset) | Multilingual, interactive, macOS, includes safety subset |
| Dataset | OSWorld (desktop, multi-app) | Second GUI RL benchmark beyond macOSWorld |
| Dataset | AndroidWorld (mobile, interactive) | Third GUI RL benchmark beyond macOSWorld |
| Primary metric | Task success rate | Directly measures end-to-end GUI task completion |
| Secondary metric | Sample efficiency (success rate vs. RL updates, AUC) | Tests whether credit improves learning speed |
| Secondary metric | Calibration: median KS(D_emp, D_cf), variance ratio rho, K=4 vs K=32 var_cf correlation, false-downweighting rate | Tests the load-bearing exchangeability assumption |
| Baseline | Youtu-VL-GUI | Prefix-tree deterministic credit baseline |
| Baseline | UGround | Strong visual grounding agent baseline |
| Baseline | OS-Atlas | Cross-platform open foundation action model |
| Baseline | VinePPO-style (same prefix, no transition perturbation) | Isolates matched-perturbation component |
| Baseline | Standard PPO | Tests credit estimator vs. vanilla RL |
| Ablation-of-ours | VAC-PTC w/o variance penalty (lambda=0) | Isolates variance-penalization contribution |
| Ablation-of-ours | VAC-PTC with random (unmatched) perturbations | Tests whether matching is necessary |
| Ablation-of-ours | VAC-PTC with raw K=4 variance (no shrinkage) | Tests empirical-Bayes stabilization |
| Ablation-of-ours | VAC-PTC with policy not held fixed across branches | Tests policy-error decoupling |

### Why this setup validates the claim

The central claim is that matched-perturbation counterfactual credit with variance penalization improves GUI RL over deterministic prefix-tree credit, especially under stochastic transitions. macOSWorld is the right primary testbed because its interactive tasks, multilingual interfaces, and safety subset create exactly the transition uncertainty and multi-step delay that VAC-PTC targets; OSWorld and AndroidWorld test whether the gain is specific to macOS or holds across desktop and mobile GUI RL. Youtu-VL-GUI tests the sub-claim against deterministic prefix-tree credit, since it uses the same prefix-tree turn-level attribution without counterfactual perturbation; UGround tests whether gains survive against a strong visual-grounding agent; OS-Atlas tests generalization against a cross-platform foundation model. The VinePPO-style baseline (same prefix, no transition perturbation) isolates the matched-perturbation component: if VAC-PTC's delta(t) differs from VinePPO's policy-value estimate specifically on stochastic-transition subsets, the causal-contrast claim is supported. The variance-penalty ablation isolates whether the improvement comes from counterfactual correction or from variance down-weighting alone; the random-perturbation ablation tests whether matching is necessary; the raw-variance ablation tests whether empirical-Bayes shrinkage matters. The calibration experiment (K=4 vs K=32 reference variance on 200 stratified turn nodes, plus KS and variance-ratio checks) directly tests the load-bearing exchangeability assumption before delta(t) is trusted. Task success rate is the right primary metric because the method claims to improve final task completion, not intermediate grounding accuracy; any gain that does not reach success rate is not evidence for the claimed credit mechanism.

### Expected outcome and causal chain

**vs. Youtu-VL-GUI** — On a case where a click lands after a delayed focus shift or scroll offset, the baseline produces wrong turn credit because its prefix-tree attribution treats the observed transition as deterministic and assigns credit to the wrong turn. Our method instead replays the same prefix under matched perturbations and computes delta as observed minus counterfactual outcome, isolating the turn's causal contribution. We expect a noticeable success-rate gap concentrated on tasks with latency jitter or render nondeterminism, with near-parity on deterministic tasks.

**vs. UGround** — On a case where a visually correct grounding action is followed by a stochastic transition, the baseline produces a correct-looking action but poor downstream recovery because its visual grounding does not model transition variance in credit assignment. Our method instead down-weights high-variance turns via the variance penalty and propagates delayed credit bottom-up through the prefix tree. We expect UGround to remain strong on grounding-heavy subsets while VAC-PTC shows a larger gap on multi-step tasks with delayed effects and stochastic transitions.

**vs. OS-Atlas** — On a case where an unseen interface triggers an out-of-distribution transition, the baseline produces brittle recovery because its action model generalizes grounding but not transition-level credit. Our method instead uses counterfactual contrasts matched to the observed realization, so credit reflects causal necessity rather than policy value alone. We expect VAC-PTC to show a modest but consistent advantage on OOD and multi-step subsets, with parity on simple single-step tasks.

**vs. VinePPO-style (same prefix, no transition perturbation)** — On a case where a turn's effect is delayed through a stochastic transition, the baseline samples continuations from the same prefix without perturbing the transition, so its estimate reflects policy value rather than the turn's causal contrast. Our method instead applies matched perturbations at t->t+1 and holds the continuation policy fixed, so delta(t) isolates the turn's causal contribution. We expect VAC-PTC's delta(t) to differ from VinePPO's policy-value estimate specifically on stochastic-transition subsets, with near-identical estimates on deterministic subsets.

**vs. Standard PPO** — On a case where credit must flow through a long prefix tree with delayed effects, the baseline assigns credit from the realized trajectory alone and cannot distinguish causal from coincidental turns. Our method instead propagates counterfactual contrasts bottom-up through the prefix tree with variance penalization. We expect VAC-PTC to reach higher success rate at equal RL updates and to show a larger sample-efficiency AUC on multi-step tasks.

**Calibration and ablation expectations** — On the 200-node calibration set, we expect median KS(D_emp, D_cf) <= 0.20 and median variance ratio rho in [0.5, 2.0] after refitting P; if not, the exchangeability assumption is flagged and delta(t) is not trusted. We expect K=4 shrunk var_cf to correlate with K=32 reference variance (Spearman rho >= 0.6) and the false-downweighting rate for high-impact turns to be lower with shrinkage than with raw K=4 variance. We expect the random-perturbation ablation to underperform matched perturbations on stochastic subsets, and the lambda=0 ablation to underperform full VAC-PTC on high-variance subsets.

### What would falsify this idea

If the gain over Youtu-VL-GUI is uniform across deterministic and stochastic subsets rather than concentrated where transition perturbations are predicted to matter, the counterfactual causal-contrast claim is not supported. If removing the variance penalty produces the same improvement, then the variance-aware component is not doing the work we claim. If the Phase 0 calibration check fails (median KS > 0.20 or rho outside [0.5, 2.0]) even after refitting P, then the matched-perturbation exchangeability assumption is not satisfied and delta(t) cannot be interpreted as a causal contrast.

## References

1. Youtu-VL-GUI: A Compact GUI-Only Agent Toward High-Performance Computer Use
