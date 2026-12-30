# Confidence-Weighted Consequential Credit Identification under Partial Observability and Stochastic Continuations

## Motivation

FocalRL identifies consequential errors with an LLM locator and treats that point set as a sufficient statistic for credit assignment, then restores each state and samples bounded local continuations to form repair groups. This fails structurally when the agent's observation does not determine the underlying state or when stochastic future interactions make an error appear consequential in one continuation but not in another: the locator cannot distinguish a state that genuinely determines the outcome from one whose apparent effect is an artifact of a lucky or unlucky sampled future. The same reliance on an unverified selector recurs in VinePPO, where Monte Carlo value estimates replace the value network but still treat sampled continuations as faithful proxies for causal credit, so the field needs an identifiability-aware locator rather than a sharper point predictor.

## Key Insight

A state's credit is identifiable only if intervening on it changes the outcome distribution across all observationally equivalent histories and all stochastic futures consistent with the model, so the correct credit target is a confidence set over states whose intervention effect exceeds a threshold, not the locator's top-ranked point.

## Method

## CAGE-Focal: Confidence-set Action-credit via Gated Interventions

**(A) What it is.** CAGE-Focal takes a failed trajectory, a learned belief-state model of the agent's POMDP, and the FocalRL locator's candidate error states, and outputs a calibrated confidence set of consequential-credit states together with per-state weights that replace FocalRL's uniform repair-group weighting. It is a wrapper around FocalRL's local-repair stage: the locator still proposes candidates, but each candidate must pass a stochastic-intervention identifiability test before its repair group receives any weight.

**Load-bearing assumption (stated explicitly).** The pipeline assumes that the belief model B_phi produces particle posteriors over hidden states that are calibrated enough that the belief-marginalized intervention contrast `effect_i = sum_p w_p [E(y'|p,a'_i) - E(y|p,a_i)]` equals the true causal effect of candidate state i, and that the counterfactual action distribution `pi_repair` is a valid intervention on the same hidden state as the control. Under this assumption the conformal gate's rejection of H0 (`effect_i <= delta`) is a valid identifiability test. If B_phi is miscalibrated, `effect_i` reflects belief-model error rather than true credit, and the gate tests the wrong hypothesis. To make the gate robust to this failure rather than silently absorbing it, the gate is computed on the worst-case particle effect `min_p effect_p` (a lower confidence bound over belief particles) rather than the weighted mean, and the conformal quantile is calibrated on trajectories drawn from the same long-horizon distribution as the target rather than on short-horizon exhaustive branching alone.

**(B) How it works.**

```pseudocode
Input: failed trajectory tau = (o_1,a_1,...,o_T,a_T), outcome y in {0,1}
       belief model B_phi (particle filter, K=64 particles over hidden state s;
           small transformer-based particle filter, 2 layers, d_model=256, 4 heads,
           trained on the same trajectories with a next-observation likelihood loss)
       locator L (LLM) -> candidate error indices C = {i_1,...,i_m} with rubrics R
       threshold delta = 0.05, confidence level 1-alpha = 0.90, group size n=8

1. BELIEF RECONSTRUCTION
   for t = 1..T:
       particles[t] = B_phi.update(particles[t-1], o_t, a_t)   # K=64 weighted particles
   # particles[t] is the posterior over hidden states consistent with o_{<=t}
   # diagnostic: posterior predictive check on held-out trajectories with known
   # hidden states (synthetic POMDP) reports coverage of true hidden state

2. STOCHASTIC-INTERVENTION EFFECT FOR EACH CANDIDATE i in C
   for each particle p in particles[i] (K=64):
       sample a counterfactual action a'_i ~ pi_repair(. | particles[i], rubric R_i)
       run n=8 stochastic continuations from (p, a'_i) under the environment's
           transition kernel, recording outcomes y'_1..y'_8
       run n=8 continuations from (p, a_i) as the matched control
       effect_p = mean(y') - mean(y_control)
   # aggregate over particles: this marginalizes hidden state, not just observation
   effect_i = sum_p w_p * effect_p
   var_i    = sum_p w_p^2 * var(y'_p) / n + between-particle variance
   # worst-case (lower-confidence-bound) effect over belief particles:
   effect_lcb_i = min_p effect_p

3. IDENTIFIABILITY GATE (conformal confidence set)
   # null hypothesis H0: state i is NOT consequential (effect_i <= delta)
   # gate statistic uses the worst-case particle effect, not the weighted mean:
   z_i = (effect_lcb_i - delta) / sqrt(var_i + eps)
   # split-conformal calibration on a held-out set of trajectories drawn from the
   # SAME long-horizon distribution as the target (not short-horizon branching alone),
   # with known intervention effects from exhaustive branching on a small subset
   # (512 calibration trajectories; short-horizon branching used only to label H0)
   q = (1-alpha) quantile of {z_j : j in calibration, H0 true}
   include i in S iff z_i > q
   # S is the confidence set of consequential-credit states at level 1-alpha

4. CONFIDENCE-WEIGHTED REPAIR GROUPS
   for i in S:
       w_i = clip(z_i - q, 0, w_max=2.0) / sum_{j in S} clip(z_j - q, 0, w_max=2.0)
       G_i = FocalRL.repair_group(tau, i, rubric R_i)   # unchanged local sampling
   loss = FocalRL.outcome_loss(tau, y) + lambda * sum_{i in S} w_i * FocalRL.rubric_loss(G_i, R_i)
   # states outside S receive zero repair weight; S empty -> fall back to
   # outcome-only loss for this trajectory
```

**(C) Why this design.** We chose a particle-filter belief reconstruction over a point estimate of the hidden state because partial observability is the exact failure mode that makes a locator's index ambiguous, accepting the cost of K=64 forward passes per candidate. We chose an explicit stochastic-intervention contrast (sampled counterfactual vs. matched control under the environment kernel) over the locator's raw rubric score because FocalRL's rubric score measures whether a continuation looks repaired, not whether the state determines the outcome, accepting the cost of 2n=16 rollouts per candidate. We chose a split-conformal threshold over a fixed effect cutoff because calibration must be finite-sample valid for the confidence set to mean what it says, accepting the cost of holding out calibration trajectories. We chose to gate on the worst-case particle effect `min_p effect_p` rather than the weighted mean because the belief model is itself learned from the same sparse outcome signal being credited, so its errors are correlated with the failures being diagnosed; the worst-case effect makes the gate robust to belief miscalibration instead of silently absorbing it, accepting the cost that some true but weakly identified states are dropped. We chose to zero out non-identified candidates rather than down-weight them smoothly because a spurious credit target injects gradient noise that a small weight does not remove, accepting the cost that some true but weakly identified states are dropped. This is not a variant of VinePPO: VinePPO computes per-step Monte Carlo value estimates within a single observed trajectory and never tests whether the hidden state is identifiable or whether the effect survives stochastic futures, whereas CAGE-Focal's gate is a hypothesis test over the intervention effect marginalizing over belief states, and its output is a confidence set with calibrated coverage rather than a value estimate.

**(D) Why it measures what we claim.** The quantity `effect_i` measures consequential credit of state i because the assumption that the counterfactual action distribution `pi_repair` is a valid intervention on the same hidden state as the control makes the outcome difference equal to the state's causal effect; this assumption fails when the belief particles are miscalibrated and the counterfactual is evaluated on hidden states inconsistent with the observed history, in which case `effect_i` reflects belief-model error rather than true credit. The quantity `z_i` measures identifiability of consequential credit because the conformal quantile `q` is computed on calibration trajectories where H0 is known to hold, making `z_i > q` equivalent to rejection of non-consequentiality at level alpha; this assumption fails when calibration trajectories are distributionally different from the target long-horizon trajectories, in which case the confidence set reflects miscalibrated coverage rather than true identifiability. The weight `w_i` measures how much repair-group supervision state i deserves because clipping and normalizing `z_i - q` makes weight monotone in the margin by which identifiability is established; this assumption fails when several candidates are highly correlated through shared future stochasticity, in which case `w_i` reflects redundant evidence rather than independent credit. The quantity `effect_lcb_i = min_p effect_p` measures the belief-robust lower bound on consequential credit because taking the minimum over particles treats the particle set as a nuisance parameter and requires the effect to exceed delta under the worst-case belief particle; this assumption fails when the particle set is too narrow and misses the true hidden state, in which case `effect_lcb_i` reflects an over-confident lower bound rather than a valid worst-case effect.

## Contribution

["A confidence-set credit locator (CAGE-Focal) that replaces FocalRL's point-valued consequential-error set with a split-conformal confidence set over states whose stochastic-intervention effect exceeds a threshold, marginalizing hidden state through a particle-filter belief model.", "A confidence-weighted repair-group objective that gates FocalRL's rubric-scored local groups by identifiability margin and falls back to outcome-only loss when the confidence set is empty, preventing spurious states from receiving repair supervision.", 'An evaluation protocol that measures confidence-set coverage and repair-group credit precision under controlled partial observability and stochastic transition noise.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Long-horizon agentic failed trajectories (FocalRL setting) | Matches FocalRL's credit-assignment failure regime |
| Dataset (diagnostic) | Synthetic POMDP with known hidden states | Tests belief calibration and gate coverage |
| Primary metric | Test accuracy per unit training accuracy | Detects cleaner credit signal, not just fitting |
| Secondary metric | Gate coverage on synthetic POMDP (fraction of true consequential states in S) | Validates conformal confidence set |
| Secondary metric | Belief posterior predictive coverage of true hidden state | Validates load-bearing assumption |
| Baseline | GRPO | Trajectory-level advantage, no state-specific credit |
| Baseline | FocalRL | Unweighted local repair, no identifiability gate |
| Baseline | VinePPO | Monte Carlo step values, no belief marginalization |
| Ablation-of-ours | CAGE-Focal without conformal gate | Isolates calibration from intervention contrast |
| Ablation-of-ours | CAGE-Focal with weighted-mean effect_i (not min_p) | Isolates worst-case belief robustness |
| Ablation-of-ours | CAGE-Focal with short-horizon calibration set | Isolates calibration distribution shift |

### Why this setup validates the claim

The central claim is that gating repair groups by a calibrated, belief-marginalized intervention effect yields more reliable state-level credit than either trajectory-level advantage (GRPO), unweighted local repair (FocalRL), or per-step Monte Carlo values (VinePPO). GRPO tests whether any state-specific credit is needed at all; FocalRL tests whether our gate improves on its uniform repair weighting; VinePPO tests whether our belief-marginalized contrast differs from single-trajectory value estimation. The no-gate ablation separates the contribution of the conformal identifiability test from the intervention contrast itself. The weighted-mean ablation tests whether the worst-case particle effect `min_p effect_p` is doing the belief-robustness work the load-bearing assumption requires, and the short-horizon calibration ablation tests whether calibration-set distribution shift breaks the conformal gate. The synthetic POMDP with known hidden states provides a direct diagnostic: posterior predictive coverage of the true hidden state measures whether B_phi is calibrated enough for `effect_i` to equal true causal credit, and gate coverage measures whether the confidence set S contains the true consequential states at the nominal 1-alpha level. Test accuracy per unit training accuracy is the right primary metric because it measures generalization signal captured per sample rather than raw fitting, so a method that assigns cleaner credit should show a higher accuracy ratio even at matched training accuracy, while a method that merely overfits repair rubrics will not.

### Expected outcome and causal chain

**vs. GRPO** — On a case where a long failed trajectory contains one consequential error early and many benign steps, GRPO produces a uniform trajectory-level advantage that pushes all actions equally because it has no state-specific credit. Our method instead reconstructs the belief state at the locator's candidate indices, runs matched counterfactual and control continuations, and gates on the calibrated worst-case effect, so only the truly consequential state receives repair weight. We expect a noticeable gap on trajectories where sharp value changes are concentrated in a small fraction of actions, with parity on short or single-error trajectories where trajectory-level credit is already adequate.

**vs. FocalRL** — On a case where the locator proposes several plausible error states, some of which are observationally ambiguous due to hidden state, FocalRL produces uniform repair-group weighting because its rubric score measures whether a continuation looks repaired, not whether the state determines the outcome. Our method instead marginalizes over belief particles, requires the worst-case particle effect to pass the conformal identifiability gate, and calibrates the quantile on the same long-horizon distribution, so spurious candidates are zeroed out. We expect fewer repair groups per failed trajectory and a higher test-accuracy-per-training-accuracy ratio, with the largest gain on partially observable subsets where locator ambiguity is highest.

**vs. VinePPO** — On a case where a single observed trajectory admits multiple hidden-state explanations, VinePPO produces per-step Monte Carlo value estimates from that trajectory alone because it never tests hidden-state identifiability or stochastic future survival. Our method instead contrasts sampled counterfactual and control continuations across belief particles and gates on the worst-case particle effect, so an effect that is an artifact of one hidden-state realization is not credited. We expect a gap concentrated on stochastic, partially observable trajectories, with parity on fully observable deterministic ones where single-trajectory values are already unbiased.

**vs. no-gate ablation** — The no-gate ablation keeps the belief-marginalized intervention contrast but drops the conformal threshold, so it weights all locator candidates by their raw effect. We expect the full method to show higher test-accuracy-per-training-accuracy and lower spurious-repair-group count, with the gap largest on high-locator-ambiguity subsets.

**vs. weighted-mean ablation** — The weighted-mean ablation replaces `min_p effect_p` with the weighted mean `effect_i`, so it is vulnerable to belief miscalibration. We expect the full method to show higher gate coverage on the synthetic POMDP and higher test accuracy on partially observable subsets, with parity on fully observable ones.

**vs. short-horizon calibration ablation** — The short-horizon calibration ablation computes `q` on short-horizon exhaustive branching rather than long-horizon trajectories, so exchangeability is violated. We expect the full method to show better-calibrated gate coverage (closer to nominal 1-alpha) and higher test accuracy on long-horizon trajectories.

### What would falsify this idea

If the gain over FocalRL is uniform across subsets rather than concentrated on partially observable, high-locator-ambiguity trajectories, or if the no-gate ablation matches the full method, then the conformal identifiability gate is not doing the claimed work and the central claim is wrong. If the weighted-mean ablation matches the full method on the synthetic POMDP gate-coverage diagnostic, then the worst-case belief robustness is not doing the claimed work and the load-bearing assumption is not addressed.

## References

1. Focal Credit Assignment for Ultra Long-Horizon Agentic Reinforcement Learning
