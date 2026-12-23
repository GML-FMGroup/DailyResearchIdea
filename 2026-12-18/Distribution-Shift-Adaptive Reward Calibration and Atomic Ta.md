# Distribution-Shift-Adaptive Reward Calibration and Atomic Task Decomposition for Robot-Use Agents

## Motivation

PEAR-Go's Thinking Allowance Reward and Atomic-Task Training are fixed hyperparameter and decomposition choices validated only on LIBERO and RoboLab, so under a shifted manipulation distribution or new embodiment the per-turn allowance can silently absorb task difficulty and the fixed atomic split can misalign with the new horizon structure, turning calibrated credit assignment into an artifact of the evaluated settings. The root cause is structural: the allowance and decomposition are treated as constants rather than as quantities whose calibration must be re-identified from the shifted task population before the reward remains informative. This is the shared residual gap across the PEAR-Go lineage, where transferability of the calibrated reward beyond the original benchmarks is unestablished.

## Key Insight

Because a reward that separates reasoning cost from task difficulty is only identifiable when the allowance is anchored to a difficulty-conditional reference distribution estimated on the target task population, adapting the allowance and atomic split by matching a per-difficulty quantile of the target population's turn-cost distribution restores the separation invariant under distribution shift rather than merely retuning a scalar.

## Method

**What it is.** We introduce ADAPT-PEAR (Adaptive Decomposition and Allowance Post-Training), a meta-adaptation layer over PEAR-Go's post-training loop. It takes as input a target task distribution (demonstrations or rollouts from held-out horizons/embodiments) and outputs (i) a shift-conditioned atomic decomposition tree and (ii) a per-turn thinking allowance function `a(d)` indexed by an estimated task-difficulty stratum `d`, both used inside the Thinking Allowance Reward and Atomic-Task Training.

**Load-bearing assumption (stated explicitly).** The method assumes that the difficulty descriptor `phi(traj)` induces a well-separated, semantically meaningful partition of the target rollout population, so that the per-stratum 0.75 quantile of successful per-turn tokens is a difficulty-normalized anchor for competent reasoning cost rather than an artifact of an arbitrary clustering. To keep this assumption testable rather than imported, `phi` excludes per-turn token count and its direct proxies (horizon_length, contact_richness) and is instead built from externally anchored difficulty signals; the partition is gated by a measured separation diagnostic, and falls back to a continuous difficulty-conditioned allowance when the gate fails.

**How it works.**
```pseudocode
# Phase 1: difficulty-stratified reference estimation on target population
Input: target rollouts R = {(traj, success, per_turn_tokens, subtask_progress)}
1. Extract difficulty descriptor phi(traj) = [heldout_success_rate_of_fixed_reference_policy,
   human_or_simulator_difficulty_annotation, partial_observability_score,
   embodiment_id_onehot]
   # per_turn_tokens, horizon_length and contact_richness are EXCLUDED from phi
   # so that q_d is not a restatement of the token distribution it quantiles
2. Fit a 2-component Gaussian mixture over phi on target rollouts -> difficulty strata d in {easy, hard}
   (fixed K=2 chosen to match PEAR-Go's two-regime binary-reward failure analysis)
   Gate: compute silhouette score of the K=2 partition on phi and held-out classification
   accuracy of d from phi (5-fold, logistic regression). If silhouette < 0.25 or accuracy < 0.70,
   skip step 2 and use the continuous fallback in step 4b.
3. For each stratum d, compute the reference turn-cost quantile
   q_d = Quantile_{0.75}( per_turn_tokens | success=1, stratum=d )
   using only successful trajectories so q_d reflects competent reasoning cost, not failure cost
4. Set allowance a(d) = q_d  (per-turn token budget before discounting)
4b. Fallback when the gate fails: fit quantile regression (linear in phi, tau=0.75) on
   per_turn_tokens | success=1 and set a(phi) = predicted 0.75 quantile; no hard strata.

# Phase 2: adaptive atomic decomposition
5. Segment each successful trajectory at points where subtask_progress jumps by >= delta_progress=0.1
   AND the segment's action entropy (estimated from action-token distribution) is below tau_ent=0.5
   -> candidate atomic segments
6. Score each candidate boundary by verifiability: a segment is atomic iff its terminal state
   has a binary success predicate computable from simulator state within <= 3 checks
7. Merge adjacent segments whose verifiability score < 0.6 to avoid unverifiable atoms;
   output decomposition tree T_target

# Phase 3: reward with adapted allowance
8. For each successful turn t with thinking tokens n_t in stratum d:
   r_t = 1 - lambda * max(0, n_t - a(d)) / a(d),  lambda=0.5
   (discount only excess reasoning, normalized by stratum allowance)
9. Train RUA with PPO on r_t over T_target atoms; every 500 updates, re-estimate q_d
   from the latest successful rollouts (online-adapted allowance)

# Phase 4: calibration-invariance evaluation
10. Report separation statistic S = AUC( n_t ; predict difficulty stratum d )
    computed within the success-conditioned population, plus success rate and token cost
```

**Why this design.** We chose a difficulty-conditional quantile allowance over a single global allowance because a global scalar conflates task difficulty with reasoning cost—the exact failure PEAR-Go's binary reward exhibited—and a per-stratum quantile anchors the discount to the target population's competent-cost distribution, accepting the cost that stratum assignment can be noisy when the target mixture is poorly separated. We chose a verifiability-scored boundary merge over a fixed-length subtask split because fixed splits misalign with shifted horizons and produce unverifiable atoms that corrupt the binary success predicate, accepting the cost of a slightly more complex segmentation step. We chose periodic online re-estimation of `q_d` over one-shot meta-learning because online quantile updates track non-stationary rollouts without requiring a meta-training task family, accepting the cost of slower adaptation at the start of training. Unlike PEAR-Go, which fixes the allowance and atomic decomposition as constants, and unlike standard retrieval-style task-matching approaches that pick a nearest prior decomposition, ADAPT-PEAR computes a counterfactual reference distribution on the target population and re-derives the allowance from it, so a domain expert would not describe it as a variant of PEAR-Go with retuned hyperparameters.

**Why it measures what we claim.** The stratum-conditional quantile `q_d` measures competent reasoning cost for difficulty `d` because the assumption that successful trajectories in a stratum share a stable turn-cost distribution makes the 0.75 quantile a difficulty-normalized reference; this assumption fails when success is achieved by heterogeneous reasoning styles within a stratum, in which case `q_d` reflects the dominant style rather than a difficulty anchor. The separation statistic `S = AUC(n_t; d)` measures whether the allowance preserves reasoning-cost/task-difficulty separation because the assumption that difficulty strata are identifiable from `phi` makes a well-calibrated allowance yield low within-success AUC; this assumption fails when `phi` is a poor difficulty proxy, in which case `S` reflects descriptor quality rather than reward calibration. The verifiability score measures whether a segment is an atomic task because the assumption that simulator-state predicates capture task completion makes the score equivalent to atomicity; this assumption fails when completion is only observable through delayed effects, in which case the score reflects predicate computability rather than task atomicity.

## Contribution

(1) ADAPT-PEAR, a shift-conditioned adaptation layer that re-derives PEAR-Go's per-turn thinking allowance from a difficulty-stratified quantile of the target population's successful turn-cost distribution and re-segments atomic tasks by a verifiability-scored boundary rule. (2) A calibration-invariance evaluation protocol based on the within-success separation statistic AUC(turn tokens; difficulty stratum), which operationalizes whether the reward preserves reasoning-cost/task-difficulty separation across held-out horizons and embodiments. (3) An online quantile re-estimation schedule that adapts the allowance during training without a meta-training task family.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | LIBERO plus shifted-horizon RoboLab rollouts | Matches PEAR-Go evaluation and adds distribution shift |
| Dataset | One additional embodiment (second robot arm/hand) and one real-world manipulation task | Tests adaptation beyond LIBERO/RoboLab |
| Primary metric | Success rate at matched reasoning-token budget | Isolates reward quality from raw token spend |
| Baseline | PEAR-Go fixed allowance | Tests whether adaptive allowance beats a constant |
| Baseline | Binary success reward | Tests whether decomposition improves over sparse reward |
| Baseline | Global quantile allowance | Tests whether difficulty conditioning is necessary |
| Baseline | Random-descriptor control (phi replaced by random vector) | Tests whether S is not trivially low |
| Ablation-of-ours | ADAPT-PEAR without online re-estimation | Tests whether periodic re-estimation drives gains |
| Ablation-of-ours | ADAPT-PEAR with continuous quantile-regression fallback | Tests the gate-failure path |

### Why this setup validates the claim

The central claim is that a difficulty-conditional allowance and a verifiability-scored decomposition make the Thinking Allowance Reward and Atomic-Task Training track competent reasoning cost under target-population shift, rather than conflating task difficulty with reasoning style. LIBERO plus shifted-horizon RoboLab rollouts give both the in-distribution regime where PEAR-Go was validated and a regime where its fixed allowance and fixed decomposition are known to misalign; the additional embodiment and real-world task test whether the adaptation is not tied to the original two benchmarks. Comparing against PEAR-Go's fixed allowance isolates the allowance sub-claim; comparing against binary success reward isolates the decomposition sub-claim; comparing against a single global quantile isolates the difficulty-conditioning sub-claim. The random-descriptor control establishes that the separation statistic S is not trivially low for any descriptor, so a low S under the real phi is evidence of calibration rather than of descriptor quality. The ablation removes only online re-estimation, so any gain it loses is attributable to tracking non-stationary rollouts rather than to the static parts of the method. Success rate at a matched reasoning-token budget is the right primary metric because it forces the comparison to be about where the budget is spent, not how much is spent, which is exactly what the allowance function is supposed to control. A method that merely spends more tokens would not show a gain under this metric, so the metric can detect the predicted effect and cannot be satisfied by the trivial alternative.

### Expected outcome and causal chain

**vs. PEAR-Go fixed allowance** — On a shifted-horizon RoboLab task where successful reasoning is longer than the LIBERO-derived fixed allowance, the baseline discounts almost every successful turn and so learns to truncate reasoning, producing premature actions and lower success. Our method instead re-estimates the per-stratum 0.75 quantile on the target rollouts, so the allowance rises with the stratum's competent cost and the discount applies only to genuinely excessive turns. We expect a noticeable success gap concentrated on long-horizon, high-contact strata, with near-parity on short LIBERO tasks where the fixed allowance was already calibrated.

**vs. Binary success reward** — On a contact-rich task where a near-success trajectory and a no-progress trajectory receive the same zero reward, the baseline cannot separate them and its policy gradient mixes informative and uninformative failures, slowing learning and producing brittle behavior. Our method instead splits demonstrations into verifiable atoms and assigns per-turn discounted rewards, so near-success atoms still receive partial credit and the gradient is concentrated on recoverable segments. We expect faster success-rate rise on contact-rich strata and a larger fraction of successful rollouts whose reasoning stays within the stratum allowance.

**vs. Global quantile allowance** — On a mixed-difficulty batch where easy tasks dominate, the baseline's single allowance is pulled toward easy-task costs, so hard tasks are over-discounted and easy tasks are under-constrained, producing the same difficulty-versus-reasoning conflation the binary reward exhibited. Our method instead estimates separate quantiles per difficulty stratum, so hard tasks receive a larger allowance and easy tasks a tighter one. We expect the separation statistic S to fall within the success-conditioned population and success rate to improve specifically on the hard stratum, with little change on the easy stratum.

**vs. Random-descriptor control** — With phi replaced by a random vector, the strata carry no difficulty information, so the per-stratum quantiles are near-identical and the allowance behaves like a global scalar; S computed against the random strata should be near chance (AUC ≈ 0.5). If S under the real phi is also near chance, the separation statistic is not measuring calibration and the claim is unsupported.

### What would falsify this idea

If the gain over PEAR-Go's fixed allowance is uniform across strata rather than concentrated on the long-horizon, high-contact, partially observable strata where the fixed allowance is predicted to misalign, the difficulty-conditional mechanism is not doing the work. Likewise, if the ablation without online re-estimation matches the full method on shifted rollouts, then periodic re-estimation is not the source of adaptation and the central claim about tracking non-stationary competent cost is wrong; and if the stratum-separation gate fails (silhouette < 0.25 or held-out accuracy < 0.70) on the target population, the hard-strata allowance is not identifiable and the continuous fallback must be used instead.

## References

1. PEAR-Go: Learning to Use Robots Efficiently
