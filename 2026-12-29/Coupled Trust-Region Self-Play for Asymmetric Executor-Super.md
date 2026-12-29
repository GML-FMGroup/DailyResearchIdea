# Coupled Trust-Region Self-Play for Asymmetric Executor-Supervisor Agents

## Motivation

SpeedCUA's Collaborative Self-Play schedules alternating frozen-parameter updates between a 4B executor and a 27B supervisor, so each round optimizes one policy while holding the other fixed under a shared success-plus-step-bonus reward. This alternating scheme structurally cannot certify that the coupled executor-supervisor pair improves monotonically or reaches a fixed point: the supervisor update is evaluated against a stale executor and the executor update against a newly changed supervisor, so the shared-reward objective can oscillate or regress even when every single-agent update is individually well-behaved. The same structural gap appears in MARL trust-region work such as 'Towards Principled Unsupervised Multi-Agent Reinforcement Learning', which provides decentralized trust-region policy search for a single joint objective but does not instantiate it over an asymmetric, role-split executor-supervisor pair with a shared reward.

## Key Insight

The coupled executor-supervisor pair admits a joint trust-region acceptance test on the shared reward that is simultaneously feasible for the frozen-parameter alternating schedule, because the shared reward decomposes into per-role advantages whose sum is bounded by the joint KL divergence from the previous pair, so accepting a round only when the joint surrogate improves and the joint KL stays within a radius yields a non-decreasing joint objective without requiring either role to be trained against a moving target.

## Method

## C-TRSP: Coupled Trust-Region Self-Play

**(A) What it is.** C-TRSP is a training procedure for an asymmetric executor-supervisor pair (4B executor $\pi_E$, 27B supervisor $\pi_S$) that replaces SpeedCUA's alternating frozen-parameter rounds with a coupled trust-region update on the joint policy $\pi_{ES}(a_E, a_S \mid s)$ under the shared reward $r = r_{\text{success}} + \lambda_{\text{speed}} r_{\text{step-bonus}}$. Inputs: collaborative rollouts from the current pair, the previous pair $(\pi_E^{t}, \pi_S^{t})$, and a trust radius $\delta$. Outputs: an accepted pair $(\pi_E^{t+1}, \pi_S^{t+1})$ and a per-round acceptance certificate.

**Load-bearing assumption (stated explicitly).** The acceptance test treats the sum of the two per-role surrogate terms as an estimate of the joint policy-gradient surrogate under the product policy $\pi_{ES}(a_E,a_S\mid s) = \pi_E(a_E\mid s)\,\pi_S(a_S\mid s)$, and treats $D_{joint} = D_E + D_S$ as the joint KL. Both hold only under conditional independence of the two roles' action distributions given the state. In SpeedCUA-style systems the supervisor's plan conditions the executor's action distribution, so the true joint KL obeys the chain rule $\mathrm{KL}(p\|q) = \mathrm{KL}(p_E\|q_E) + \mathbb{E}_{p_E}[\mathrm{KL}(p_S(\cdot\mid a_E)\|q_S(\cdot\mid a_E))] \ge D_E + D_S$; $D_{joint}$ is therefore a lower bound on the true joint shift, and $\Delta L_{joint} > 0$ is a first-order surrogate certificate, not a certificate on the true objective. The procedure below keeps the additive form and adds an explicit measurement of the gap (Step 4b) and a held-out verification of the accepted step (Step 5b) so the assumption is checked every round rather than assumed.

**(B) How it works.**

```pseudocode
# One C-TRSP round
1. ROLLOUT: collect N collaborative trajectories from (pi_E^t, pi_S^t)
   under the shared reward r = r_success + lambda_speed * r_step_bonus
   (lambda_speed = 0.1, N = 256 rollouts; N = 64 for the reduced-budget
   feasibility run with a 7B supervisor)

2. PER-ROLE ADVANTAGES: for each trajectory, compute
   A_E = r - V_E(s)   (executor advantage, executor actions only)
   A_S = r - V_S(s)   (supervisor advantage, supervisor actions only)
   where V_E, V_S are critic heads on the shared reward, fit on-policy
   on the same N rollouts (no off-policy replay buffer)

3. JOINT SURROGATE (one gradient step per role, simultaneous):
   L_joint(theta_E, theta_S) =
       E[ min(rho_E(theta_E) * A_E, clip(rho_E, 1-eps, 1+eps) * A_E) ]
     + E[ min(rho_S(theta_S) * A_S, clip(rho_S, 1-eps, 1+eps) * A_S) ]
   with eps = 0.2, rho_E = pi_E(theta_E)/pi_E^t, rho_S = pi_S(theta_S)/pi_S^t
   -> candidate pair (pi_E^cand, pi_S^cand) via Adam, lr = 1e-5 (executor), 5e-6 (supervisor)

4. JOINT TRUST REGION: compute joint KL from the previous pair
   D_joint = E_s[ KL(pi_E^t(.|s) || pi_E^cand(.|s))
                + KL(pi_S^t(.|s) || pi_S^cand(.|s)) ]

4b. FACTORIZATION GAP CHECK (measures the load-bearing assumption):
   on the same states, also compute the chain-rule joint KL
   D_chain = E_s[ KL(pi_E^t(.|s) || pi_E^cand(.|s))
                + E_{a_E ~ pi_E^t}[ KL(pi_S^t(.|s,a_E) || pi_S^cand(.|s,a_E)) ] ]
   record gap_ratio = D_chain / max(D_joint, 1e-8); if gap_ratio > 2.0,
   log the round as assumption-violating and tighten delta <- delta/2 for
   the next round (no change to the acceptance rule itself)

5. ACCEPTANCE TEST (monotone joint improvement):
   accept iff  L_joint(pi_E^cand, pi_S^cand) - L_joint(pi_E^t, pi_S^t) > 0
           and D_joint <= delta        (delta = 0.01)
   if rejected: bisect the step size (alpha <- alpha/2), retry step 3 (max 4 retries)

5b. HELD-OUT VERIFICATION OF THE ACCEPTED STEP:
   draw a fresh batch of M = 64 rollouts from (pi_E^cand, pi_S^cand) and
   M = 64 from (pi_E^t, pi_S^t); record mean shared reward difference
   dR_heldout = mean(r_cand) - mean(r_prev). The round is accepted only if
   dR_heldout >= 0; otherwise revert to (pi_E^t, pi_S^t) and halve delta.
   Record the Pearson correlation between Delta L_joint and dR_heldout
   across rounds as the surrogate-validity diagnostic.

6. CERTIFICATE: record (L_joint_before, L_joint_after, D_joint, D_chain,
   gap_ratio, dR_heldout, accepted, n_retries) as the round's fixed-point
   residual; if D_joint < delta/10 for 3 consecutive accepted rounds AND
   the mean n_retries over those rounds < 4 (i.e. the acceptance test is
   not vacuous), mark the pair as a certified approximate fixed point and stop.
```

**(C) Why this design.** We chose a *single simultaneous joint surrogate* over SpeedCUA's alternating frozen-parameter updates because the alternating schedule evaluates the supervisor's gradient against a stale executor and the executor's gradient against a changed supervisor, so no single objective is ever monotonically improved; accepting the cost that both roles must be stepped together and that the supervisor's larger parameter count makes a simultaneous step more expensive per round. We chose a *joint KL radius* $D_{joint} = D_E + D_S$ over separate per-role radii because the shared reward couples the two roles' advantages, so bounding only one role's movement lets the other role's change silently invalidate the surrogate; accepting the cost that a single conservative radius throttles the faster-moving role. We chose an *explicit accept/reject bisection test* over an unconstrained PPO-style clipped update because a clipped surrogate bounds per-sample ratios but does not certify that the joint objective improved; accepting the cost of up to 4 retry steps per round to obtain a per-round monotonicity certificate. We added the chain-rule gap check (Step 4b) and the held-out reward check (Step 5b) because the additive surrogate and additive KL are exact only under conditional independence of the two roles given the state, which the asymmetric executor-supervisor coupling violates; these two steps measure the violation and verify the accepted step on fresh rollouts rather than assuming the first-order bound holds at $\epsilon = 0.2$. This is not a variant of SpeedCUA's Collaborative Self-Play: SpeedCUA's mechanism is a schedule (freeze one role, update the other), whereas C-TRSP's mechanism is a joint acceptance invariant over the coupled pair; nor is it a variant of the decentralized trust-region policy search in 'Towards Principled Unsupervised Multi-Agent Reinforcement Learning', which optimizes a single state-entropy objective over homogeneous agents and has no asymmetric role split or shared success-plus-speed reward.

**(D) Why it measures what we claim.** The joint surrogate improvement $\Delta L_{joint}$ measures monotone joint-policy improvement because the per-role advantages $A_E, A_S$ are computed from the *same* shared reward on the *same* rollouts, so their sum is an unbiased estimate of the joint policy gradient under the assumption that the shared reward is the only objective, the critics $V_E, V_S$ are on-policy, and the two roles' action distributions are conditionally independent given the state; this assumption fails when the executor and supervisor advantages are estimated from different rollout subsets, when the speed bonus dominates task success, or when the supervisor's plan conditions the executor's action distribution, in which case $\Delta L_{joint} > 0$ reflects reward-shaping drift or a surrogate that is not the joint objective rather than genuine joint task improvement. The joint KL $D_{joint}$ measures proximity of the coupled pair to its previous fixed point because summing per-role KLs equals the KL of the product policy under the assumption that executor and supervisor action distributions are conditionally independent given the state; this assumption fails when supervisor guidance and executor actions are strongly correlated within a trajectory, in which case $D_{joint}$ understates the true joint policy shift (the gap is measured by $D_{chain}$ in Step 4b) and the trust region is looser than claimed. The fixed-point residual (consecutive small $D_{joint}$ with accepted rounds) measures convergence of the coupled pair because an accepted round with near-zero joint KL implies the joint surrogate gradient is near zero under the assumption that the acceptance test is not vacuous; this assumption fails when the bisection exhausts retries and accepts a tiny step, in which case the residual reflects step-size collapse rather than a true fixed point — which is why Step 6 additionally requires mean $n_{retries} < 4$. The held-out reward difference $dR_{heldout}$ measures whether the accepted step improved the true coupled objective because it is evaluated on fresh rollouts from both pairs under the same shared reward, under the assumption that $M = 64$ rollouts per pair has low enough variance to detect the step; this assumption fails on high-variance tasks, in which case $dR_{heldout} \ge 0$ can pass by noise and the correlation between $\Delta L_{joint}$ and $dR_{heldout}$ will be near zero.

## Contribution

(1) C-TRSP, a coupled trust-region self-play procedure for asymmetric executor-supervisor agents that replaces alternating frozen-parameter updates with a joint surrogate, a joint KL radius, and an explicit accept/reject monotonicity test on the shared success-plus-step-bonus reward. (2) A per-round acceptance certificate and fixed-point residual that operationalizes monotone joint improvement of the coupled pair, together with a bisection retry rule that keeps the pair inside the trust region when a candidate step is rejected. (3) A design principle for asymmetric multi-agent self-play: the trust region must be defined on the joint policy and the acceptance test must use a single shared-reward surrogate, because per-role radii and alternating schedules cannot certify joint improvement.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | OSWorld-Verified | Interactive GUI tasks with step-level speed signal |
| Dataset (second domain) | Cooperative navigation with role-split agents (executor moves, supervisor issues waypoints) | Tests the invariant beyond GUI tasks |
| Primary metric | cua-speedrun task score | Joint success-plus-speed objective, matches shared reward |
| Secondary metric | Held-out reward difference $dR_{heldout}$ and Pearson corr($\Delta L_{joint}$, $dR_{heldout}$) | Checks the surrogate actually tracks true improvement |
| Diagnostic metric | Chain-rule gap ratio $D_{chain}/D_{joint}$; reject rate; mean retries per round | Measures the conditional-independence assumption and test non-vacuity |
| Baseline | SpeedCUA alternating self-play | Tests whether frozen-role schedule is the bottleneck |
| Baseline | Unconstrained joint PPO | Tests whether trust-region acceptance adds value over clipping |
| Baseline | Per-role KL trust region | Tests whether joint radius beats separate radii |
| Ablation-of-ours | C-TRSP without acceptance test | Isolates monotonicity certificate from joint surrogate |
| Ablation-of-ours | C-TRSP without held-out verification (Step 5b) | Isolates the surrogate-validity check |
| Sensitivity sweep | $\delta \in \{0.003, 0.01, 0.03\}$, $\lambda_{speed} \in \{0.05, 0.1, 0.2\}$ | Pins down the two load-bearing hyperparameters |
| Feasibility run | $N = 64$ rollouts, 7B supervisor, report wall-clock and GPU memory per round | Demonstrates practical cost of the coupled step |

### Why this setup validates the claim

The claim is that a coupled trust-region acceptance invariant on the asymmetric executor-supervisor pair yields more reliable joint improvement than alternating frozen-role updates, and that this reliability shows up as better task speed at fixed success. OSWorld-Verified is the right arena because it supplies long interactive episodes where the supervisor's guidance and the executor's actions interact across many steps — exactly the coupling the method targets — and the cua-speedrun score integrates success with step efficiency, so it can detect improvements that pure success rate would hide. SpeedCUA's alternating schedule directly tests the sub-claim that stale-role gradients break joint monotonicity. Unconstrained joint PPO tests whether the accept/reject certificate is doing real work beyond ratio clipping. Per-role KL tests whether summing the radii is necessary rather than a single conservative bound. The no-acceptance ablation isolates the certificate from the joint surrogate itself, and the no-held-out-verification ablation isolates whether the first-order surrogate bound is trustworthy at $\epsilon = 0.2$. The chain-rule gap ratio and the correlation between $\Delta L_{joint}$ and $dR_{heldout}$ directly measure the load-bearing conditional-independence assumption rather than assuming it. The cooperative-navigation domain checks that the invariant is not specific to GUI tasks, and the $N = 64$ / 7B feasibility run reports the per-round wall-clock and memory cost of stepping both roles together. If the predicted failure modes are real, the gains should concentrate on the subset of tasks where role coupling is strongest, not appear uniformly.

### Expected outcome and causal chain

**vs. SpeedCUA alternating self-play** — On a case where the supervisor must revise its plan mid-episode after the executor's partial progress, the baseline produces oscillation: the executor is updated against a stale supervisor, then the supervisor against the new executor, so neither role's update is evaluated against the pair that will actually run. Our method instead computes both advantages on the same rollouts under the shared reward and accepts the pair only if the joint surrogate improves within the joint KL radius, so the plan revision and the action policy move together. We expect a noticeable gap on multi-phase, plan-revision-heavy tasks and near-parity on short single-phase tasks.

**vs. Unconstrained joint PPO** — On a case where the speed bonus is large relative to success on a few fast-but-failing trajectories, the baseline produces reward-shaping drift: clipped ratios bound per-sample change but nothing certifies that the joint objective improved, so a bad step can be accepted. Our method instead rejects any candidate whose joint surrogate does not improve or whose joint KL exceeds the radius, bisecting the step until it does, and additionally verifies the accepted step on a fresh batch of $M = 64$ rollouts per pair. We expect fewer catastrophic success regressions and a higher cua-speedrun score on tasks where fast failure is a tempting local optimum.

**vs. Per-role KL trust region** — On a case where the supervisor's guidance changes sharply while the executor barely moves, the baseline produces a silently invalidated surrogate: bounding only the supervisor's movement (or only the executor's) lets the other role's shift break the coupling the advantages assumed. Our method instead bounds the sum of both KLs, forcing the pair to move as a unit, and logs the chain-rule gap ratio $D_{chain}/D_{joint}$ so the amount by which the additive bound understates the true joint shift is visible per round. We expect the gap to appear specifically on tasks with asymmetric role movement, and parity where both roles move similarly.

**vs. C-TRSP without acceptance test** — On a case where a single gradient step on the joint surrogate happens to decrease the true objective, the ablation accepts it unconditionally. Our method rejects it and bisects. We expect the ablation to match C-TRSP on easy tasks and diverge on tasks where the surrogate-to-true-objective correlation (measured by corr($\Delta L_{joint}$, $dR_{heldout}$)) is low.

**vs. C-TRSP without held-out verification** — On a case where the first-order surrogate bound is loose at $\epsilon = 0.2$ and the chain-rule gap ratio exceeds 2, the ablation accepts steps that pass $\Delta L_{joint} > 0$ on the training batch but do not improve held-out reward. Our method reverts those steps. We expect the ablation's advantage to shrink as the gap ratio grows, which is the direct test of the load-bearing assumption.

### What would falsify this idea

If C-TRSP's gain over SpeedCUA and over unconstrained joint PPO is uniform across task subsets rather than concentrated on the plan-revision-heavy and fast-failure-tempting subsets where the predicted coupling failure modes occur, the central claim that joint acceptance fixes a coupling-specific defect is wrong. Likewise, if the no-acceptance ablation matches C-TRSP, or if the correlation between $\Delta L_{joint}$ and $dR_{heldout}$ is near zero while the chain-rule gap ratio exceeds 2 on most rounds, the monotonicity certificate is not certifying the joint objective we attribute to it.

## References

1. Real-Time Computer Use Agents with Asymmetric Self-Play
