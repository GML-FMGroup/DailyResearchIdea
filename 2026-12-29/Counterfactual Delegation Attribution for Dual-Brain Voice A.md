# Counterfactual Delegation Attribution for Dual-Brain Voice Agents

## Motivation

Chronicle's WavAgentBench and multi-stage post-training pipeline introduce a real-time full-duplex front-brain coordinated with an asynchronous generalist back-brain, yet its harness-agnostic evaluation decouples standalone front-brain, cross-model generalization, and full-system performance without ever intervening on the delegation policy itself. Consequently, observed gains in end-to-end task success or latency cannot be attributed to the dual-brain coordination policy rather than to the fixed back-brain's generalist capability, because the shared lineage assumption that component-level improvements compose additively into end-to-end conversational competence has never been tested. This is a meta-level attribution gap: decoupled component evaluation isolates the parts but leaves the composition operator unidentified, so any reported full-system improvement is confounded by whatever back-brain happens to be paired with the front-brain.

## Key Insight

Holding the back-brain model, sandbox instances, and user simulator fixed while swapping the front-brain delegation policy creates a matched potential-outcomes pair in which the only varying quantity is the delegation decision, so the average treatment effect on end-to-end success and latency is an unbiased attribution of the coordination policy rather than of the back-brain's generalist capability.

## Method

## Counterfactual Delegation Attribution (CDA)

**(A) What it is.** CDA is an evaluation-and-attribution protocol that takes a WavAgentBench instance set, a fixed asynchronous back-brain generalist model $B$, and a set of front-brain delegation policies $\{\pi_0, \pi_1, \dots\}$, and outputs per-instance potential outcomes $(Y_i(\pi), L_i(\pi))$ for end-to-end success and latency, from which it estimates the average treatment effect $\mathrm{ATE}(\pi_1,\pi_0)$ of the delegation policy itself. It does not train a new router; it intervenes on an existing one.

**Explicit exchangeability assumption (load-bearing).** CDA's paired estimate is valid only under the assumption that, conditional on the pinned manifest $(B, I, U)$, the user simulator's first-person appraisal and asynchronous timing decisions are a deterministic function of the instance and seed schedule and do not react to the front-brain's arm-specific speech timing or delegation behavior. In plain language: fixing the seed must fix the simulator's trajectory, so that the only quantity varying between arms is the delegation rule. This assumption is not asserted; it is tested by the null-policy replay described in step 22 below, and the ATE is reported only after that test is shown to be null.

**(B) How it works.**

```pseudocode
# Inputs: instances I (1,007 WavAgentBench live sandboxes),
#         fixed back-brain B (weights frozen, checkpoint hash pinned),
#         delegation policies pi_0 (baseline) and pi_1 (candidate),
#         user simulator U (fixed seed schedule, first-person appraisal)
# Hyperparameters: K=5 paired repetitions per instance, alpha=0.05,
#                  latency window W=250ms, bootstrap B_boot=2000,
#                  null-replay tolerance eps_null=0.02 (success) / 0.05 (log-latency)

1. PIN: hash(B), hash(I), hash(U_seed_schedule) -> manifest M
2. for each instance i in I:
3.     for k in 1..K:
4.         seed <- U_seed_schedule(i, k)          # same seed for both arms
5.         run arm0: (Y_i0k, L_i0k) <- Rollout(i, pi_0, B, U, seed)
6.         run arm1: (Y_i1k, L_i1k) <- Rollout(i, pi_1, B, U, seed)
7.         # Rollout logs every delegation event d_t in {delegate, local, chat}
8.         # with timestamp t_d and back-brain invocation latency l_d
9.     tau_i  <- mean_k(Y_i1k - Y_i0k)            # paired success effect
10.    lam_i  <- mean_k(log(L_i1k) - log(L_i0k))  # paired log-latency effect
11.    # Decompose latency: direct back-brain time vs. coordination overhead
12.    oh_i   <- mean_k( sum_d (t_{d+1} - t_d) - sum_d l_d )
13.    # Ablate: replace pi_1 with pi_1_abl (delegation disabled -> local only)
14.    (Y_i_abl, L_i_abl) <- Rollout(i, pi_1_abl, B, U, seed)
15.    # Necessity check: does back-brain invocation causally matter?
16.    nec_i  <- Y_i1k - Y_i_abl
17. ATE_succ <- mean_i tau_i ; CI via paired bootstrap (B_boot)
18. ATE_lat  <- mean_i lam_i ; CI via paired bootstrap
19. OH       <- mean_i oh_i  ; CI via paired bootstrap
20. NEC      <- mean_i nec_i ; CI via paired bootstrap
21. # Exchangeability diagnostic: null-policy replay (pi_0 vs pi_0)
22. for each instance i in I:
23.     for k in 1..K:
24.         seed <- U_seed_schedule(i, k)
25.         (Y_i0k_a, L_i0k_a) <- Rollout(i, pi_0, B, U, seed)
26.         (Y_i0k_b, L_i0k_b) <- Rollout(i, pi_0, B, U, seed)  # same policy, same seed
27.     tau_null_i <- mean_k(Y_i0k_a - Y_i0k_b)
28.     lam_null_i <- mean_k(log(L_i0k_a) - log(L_i0k_b))
29. ATE_null_succ <- mean_i tau_null_i ; ATE_null_lat <- mean_i lam_null_i
30. # If |ATE_null_succ| > eps_null or |ATE_null_lat| > eps_null, the pairing
31. # assumption is violated: report the null ATE distribution, flag the
32. # affected instances, and exclude them from the primary ATE estimate.
33. return {ATE_succ, ATE_lat, OH, NEC, ATE_null_succ, ATE_null_lat,
34.         per_domain breakdown, per-instance tau_i, lam_i, oh_i, nec_i}
```

**(C) Why this design.** We chose paired, seed-matched rollouts over independent-arm sampling because the user simulator's first-person appraisal and asynchronous timing decisions introduce high variance across seeds, and pairing cancels that variance so the delegation effect is not swamped by simulator stochasticity, accepting the cost that each instance must be run $2K$ times and that any seed-dependent simulator drift becomes a shared confound rather than a random one. We chose to pin the back-brain checkpoint by hash and freeze it rather than re-randomize back-brain weights across arms because the attribution claim is specifically about the coordination policy holding generalist capability constant, accepting the cost that the estimate is conditional on one back-brain and does not generalize to other back-brains without re-running. We chose a log-latency transform over raw latency because the latency distribution across code and generalist domains is heavy-tailed and raw means are dominated by a few long back-brain calls, accepting the cost that the reported effect is multiplicative and must be exponentiated for interpretation. We chose an explicit delegation-disabled ablation arm over a learned counterfactual model because a learned surrogate would reintroduce the very confounding the protocol is meant to remove; this is not a variant of the router-training methods that dominate dual-brain work, because CDA never optimizes a delegation policy—it constructs a matched potential-outcomes pair for an existing one, which is a structural property no router-training method produces. We chose a null-policy replay (pi_0 vs pi_0 under the same seed) over asserting exchangeability because the simulator is an interactive agent whose observations include the front-brain's timing, so the replay is the only direct test of whether fixing the seed fixes the trajectory; accepting the cost that the replay doubles the rollout budget for the baseline arm and that instances failing the null test must be excluded rather than analyzed.

**(D) Why it measures what we claim.** The paired success effect $\tau_i$ measures the causal contribution of the delegation policy to end-to-end task success because the seed-matched design assumes that, conditional on the pinned manifest $(B, I, U)$, the only difference between arms is the delegation rule; this assumption fails when the user simulator's first-person appraisal reacts to the front-brain's timing in a way that makes the two arms non-exchangeable, in which case $\tau_i$ reflects simulator reactivity rather than delegation policy effect. The null-policy replay operationalizes this assumption: if $\pi_0$ vs $\pi_0$ under the same seed yields a nonzero $\tau_{\text{null},i}$, the simulator trajectory is not seed-deterministic and the pairing assumption is violated. The log-latency effect $\lambda_i$ measures the coordination overhead attributable to delegation because it isolates the difference in end-to-end latency while back-brain invocation latency is held fixed by the shared checkpoint; this assumption fails when back-brain load varies across arms due to concurrent sandbox scheduling, in which case $\lambda_i$ reflects infrastructure contention rather than policy overhead. The coordination overhead $oh_i$ measures the latency cost of the delegation mechanism itself because it subtracts measured back-brain invocation times from inter-delegation intervals; this assumption fails when delegation events are not cleanly timestamped or when local tool use overlaps with back-brain calls, in which case $oh_i$ reflects measurement noise rather than coordination cost. The necessity term $nec_i$ measures whether back-brain delegation is causally necessary for success because the ablation arm disables delegation while holding everything else fixed; this assumption fails when the front-brain can compensate for disabled delegation through local tool use, in which case $nec_i$ reflects front-brain capability rather than delegation necessity.

## Contribution

(1) A counterfactual delegation-intervention protocol that extends WavAgentBench with matched potential-outcomes rollouts, a delegation-disabled ablation arm, and a coordination-overhead decomposition, turning decoupled component evaluation into a causal attribution mechanism for dual-brain coordination policies. (2) A design principle that holding the back-brain checkpoint, sandbox instances, and user-simulator seed schedule fixed while swapping only the delegation policy yields identifiable policy-level effects, with explicit failure modes for simulator reactivity, infrastructure contention, timestamp ambiguity, and front-brain compensation. (3) An open evaluation harness that logs per-delegation-event timestamps and back-brain invocation latencies so that coordination overhead can be separated from generalist-model latency across code and generalist domains.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | WavAgentBench (1,007 live sandboxes) | Live sandboxes expose real delegation timing and latency |
| Primary metric | Paired ATE_succ with seed-matched rollouts | Cancels simulator stochasticity, isolates policy effect |
| Baseline | Naive independent-arm evaluation | Tests whether pairing is what reveals the effect |
| Baseline | Unpinned back-brain checkpoint | Tests whether freezing B is what isolates policy |
| Baseline | Learned counterfactual surrogate | Tests whether direct ablation beats modeled counterfactuals |
| Ablation-of-ours | Delegation-disabled arm (NEC) | Tests whether back-brain invocation causally matters |
| Diagnostic | Null-policy replay (pi_0 vs pi_0, same seed) | Tests whether seed fixes simulator trajectory |

### Why this setup validates the claim

The central claim is that CDA produces a matched potential-outcomes estimate of a delegation policy's causal effect, not merely a correlated performance difference. WavAgentBench's live sandboxes are the right substrate because they contain the failure triggers CDA is meant to isolate—asynchronous timing decisions, first-person appraisal, and real back-brain invocation latency—so a policy difference can actually manifest. The naive independent-arm baseline tests the sub-claim that seed-matched pairing is necessary: if pairing is doing real work, the independent-arm estimate should be noisier and occasionally sign-flipped relative to the paired estimate on the same instances. The unpinned-checkpoint baseline tests the sub-claim that holding generalist capability constant is what licenses attributing the effect to coordination policy; if back-brain variation is not controlled, the estimate should inflate. The learned-surrogate baseline tests the sub-claim that direct ablation removes confounding a surrogate reintroduces. The delegation-disabled ablation is the necessity probe: it is the only arm that can distinguish "delegation helped" from "the front-brain could have solved it locally." The null-policy replay is the exchangeability probe: it is the only arm that can distinguish a genuine delegation-policy effect from simulator reactivity to arm-specific timing, because it holds the policy fixed and varies only the seed, so any nonzero effect is pure simulator nondeterminism. Paired ATE_succ is the right primary metric because it is a difference of potential outcomes on the same instance and seed, so it detects a policy effect even when instance difficulty and simulator stochasticity are large—precisely the regime where an unpaired mean difference would be swamped.

### Expected outcome and causal chain

**vs. Naive independent-arm evaluation** — On a case where the user simulator's first-person appraisal and asynchronous timing decisions produce a large seed-to-seed swing in task success, the baseline produces a noisy, sometimes sign-flipped delegation effect because it compares arms drawn from different simulator draws, so simulator variance enters the estimate as if it were policy variance. Our method instead holds the seed schedule fixed across arms, so the same appraisal trajectory is replayed under both policies and the difference reflects only the delegation rule. We expect the paired estimate to be stable in sign across instances where the unpaired estimate flips, with a visibly tighter spread and a nonzero ATE_succ concentrated on instances where delegation timing actually differs between arms.

**vs. Unpinned back-brain checkpoint** — On a case where the back-brain's generalist capability shifts between arms because the checkpoint is re-randomized or reloaded, the baseline produces an inflated delegation effect because the "policy" difference is contaminated by a capability difference in the back-brain itself. Our method instead pins the back-brain hash in the manifest and freezes its weights, so both arms invoke an identical generalist, and any residual difference is attributable to the coordination policy. We expect the unpinned estimate to exceed the pinned estimate on generalist-domain instances where back-brain calls dominate, while the two estimates converge on instances where delegation is rare—a pattern that directly diagnoses capability contamination.

**vs. Learned counterfactual surrogate** — On a case where the surrogate was trained on observational logs in which delegation was already correlated with instance difficulty, the baseline produces a biased counterfactual that reproduces the confounding it was meant to remove, because the surrogate never observes the delegation-disabled world. Our method instead runs an explicit delegation-disabled ablation arm, so the necessity term is measured rather than modeled. We expect the surrogate's estimated effect to track the observed correlation (high on hard instances) while the ablation-based NEC is lower and concentrated on instances where local tool use cannot compensate—showing the surrogate over-attributes success to delegation.

**vs. Null-policy replay (exchangeability diagnostic)** — On a case where the user simulator's first-person appraisal reacts to the front-brain's arm-specific timing (e.g., interrupting earlier under pi_1), the seed-matched pairing assumption fails and tau_i reflects simulator reactivity rather than delegation policy. Our method instead replays pi_0 against pi_0 under the same seed schedule and reports the null ATE distribution; if |ATE_null_succ| > 0.02 or |ATE_null_lat| > 0.05, the affected instances are flagged and excluded from the primary ATE estimate. We expect the null ATE to be near zero on instances where the simulator's trajectory is seed-deterministic, and nonzero on instances where timing-sensitive appraisal dominates—identifying exactly which instances the pairing assumption cannot support.

### What would falsify this idea

If the paired ATE_succ is indistinguishable from the naive independent-arm estimate and the delegation-disabled ablation shows no drop in success on instances where delegation is frequent, then the central claim—that CDA isolates a causal policy effect from simulator stochasticity and back-brain capability—is wrong. A second falsifying pattern would be a uniform effect across all domains and instances rather than concentration on the predicted failure triggers, which would indicate the measured signal is infrastructure contention or simulator reactivity rather than delegation policy.

## References

1. Chronicle: A Unified Data, Post-Training, and Evaluation Framework for Real-Time Dual-Brain Voice Agents
