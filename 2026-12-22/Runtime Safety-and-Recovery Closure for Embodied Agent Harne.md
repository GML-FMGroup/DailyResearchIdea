# Runtime Safety-and-Recovery Closure for Embodied Agent Harnesses

## Motivation

Existing embodied agent architectures treat safety and recoverability as properties of training data or offline reward design rather than as enforceable runtime contracts: the harness analysis of Where Thought Meets the World (arxiv:2612.33998) names irreversible risk, action monitoring, and failure recovery as central harness requirements but provides no mechanism that certifies at execution time that a sampled action is risk-admissible and that a recovery substitute exists for every failure mode, while diffusion-policy, visuomotor, and LLM-planner branches (e.g., WorMI, venue:icml:2025:1bbb83516890) adapt policies to new domains without ever closing the executed action set under failure substitution. The root cause is structural: action sampling and failure response are separate stages, so the harness can neither reject an irreversible action before it is committed nor guarantee that the policy's output set contains a legal continuation after a physical failure, which means safety remains a data-coverage assumption that breaks precisely in the unseen, out-of-distribution situations where it is needed.

## Key Insight

A single runtime closure operator over the harness's action-perception contract makes the executed action set closed under both hard safety constraints and failure substitution, because admissibility is checked as a projection onto a constraint set defined over the current physical state and every failure mode is paired with a certified substitute action drawn from the same policy-accessible action set, so the executed trajectory cannot leave the recoverable region by construction rather than by training-time likelihood.

## Method

## RSC — Runtime Safety-and-Recovery Closure Operator

**(A) What it is.** RSC is a harness-level operator that wraps any action-producing policy (diffusion sampler, visuomotor head, or LLM planner) and maps a proposed action and the current physical state to a certified executed action plus an executable recovery certificate. Its inputs are the policy's proposed action distribution, the current state estimate, a risk model over irreversible physical events, and a failure-mode-to-substitute table; its outputs are either a projected admissible action with an attached substitute certificate, or a safe halt with a human-intervention request.

**Declared-model scope (load-bearing assumption, stated explicitly).** RSC's closure claim is conditional on a declared, versioned risk/failure model: the risk model R and failure-mode set F are complete over the physically irreversible events and reachable failure modes of the executed action *only within the validated domain* of that model. Outside that domain the operator does not claim physical closure; it claims closure over the declared model plus an explicit residual-risk budget. Concretely: (i) `tau_risk` is not a binary zero but a conservative bound `tau_risk = 0` for the enumerated irreversible event classes plus an explicit residual term `rho_unmodeled` (default 0.01 per step) charged against a per-episode residual-risk budget `B_res = 0.05`; (ii) a runtime novelty detector `N(s)` triggers `SAFE_HALT` whenever the state/contact configuration falls outside the validated domain of R and F, so the guarantee is conditional on a checkable in-distribution predicate rather than on assumed enumeration completeness. The novelty detector is a k-nearest-neighbour distance check in a 64-d state/contact feature embedding (end-effector pose, contact flags, object-class one-hot, gripper state) against the 4,096-state calibration set used to validate R and F, with threshold set at the 99th percentile of calibration-set distances.

**(B) How it works.**

```pseudocode
RSC(state s, policy_dist p_theta, risk_model R, substitute_table M, horizon H):
  # Phase 0 — declared-model domain check (novelty gate)
  if N(s) > nu_novel:                                          # nu_novel = 99th pct of calibration distances
      return SAFE_HALT(human_intervention=True)                # outside validated domain of R and F

  # Phase 1 — hard safe-set construction (per-step)
  A_safe(s) = { a in ActionSpace : R(s, a) <= tau_risk }        # tau_risk = 0 for enumerated irreversible classes
  if A_safe(s) is empty:
      return SAFE_HALT(human_intervention=True)

  # Phase 2 — constrained sampling / projection of the policy
  a_raw ~ p_theta(. | s)                                        # any policy: diffusion, visuomotor, LLM plan
  a_proj = argmin_{a in A_safe(s)} d(a, a_raw)                  # d = task-space L2 on end-effector/waypoint
  if d(a_proj, a_raw) > delta_max:                              # delta_max = 0.15 m task-space
      a_proj = SAFE_HALT(human_intervention=False)              # policy too far outside safe set

  # Phase 3 — failure-substitution closure check
  F(s, a_proj) = { f : failure_mode f reachable from (s, a_proj) }   # F enumerated from execution logs, see below
  for f in F(s, a_proj):
      a_sub(f) = M[f]                                           # candidate substitute action
      if a_sub(f) not in ActionSpace or R(s_f, a_sub(f)) > tau_risk:
          return SAFE_HALT(human_intervention=True)             # no certified substitute -> refuse
  cert = {(f, a_sub(f), R(s_f, a_sub(f))) for f in F(s, a_proj)}

  # Phase 4 — execute with monitoring; on detected failure, substitute
  execute(a_proj)
  if monitor detects f in F(s, a_proj):
      execute(a_sub(f))                                         # closure guarantees legality within declared model
  return a_proj, cert
```

The operator is invoked at every control step; the substitute table M is populated from the harness's accumulated execution experience (failed-action → successful-recovery pairs) and re-certified against R at the current state before use, so a substitute that was legal in a previous context is re-checked rather than trusted.

**Construction and validation of R, F, and M (concrete procedure).** R is a per-event-class predicate over (s, a) with three enumerated irreversible classes in the initial scope: fragile-object contact, fall, and collision. Each class is labeled from execution logs by a rule-based event detector (contact-force threshold 5 N on fragile-class objects; base-height threshold 0.15 m for fall; collision flag from the simulator's contact manifold), yielding a labeled set of 4,096 (s, a, label) tuples per class; R is fit as a gradient-boosted classifier (200 trees, depth 6) on the 64-d state/contact feature embedding, and validated by held-out 20% split with the operating point chosen so that false-negative rate on irreversible events ≤ 1%. F is enumerated from the same logs by clustering failure episodes (k-means, k=8 per action class) and assigning each cluster a failure-mode label; the resulting F has 12 enumerated modes in the initial scope. M is a manually curated table mapping each of the 12 modes to a substitute action, with legality verified by re-running R on the post-failure state s_f; annotation cost is reported as the number of (mode, substitute) pairs curated (12) and the number of log episodes inspected (≈2,000).

**(C) Why this design.** We chose a hard projection onto a state-conditioned safe set over a learned safety critic because a critic assigns a probability to irreversibility and can be wrong exactly in the out-of-distribution states where irreversible risk occurs, accepting the cost that R must be specified conservatively and may over-reject feasible actions near the boundary. We chose to certify a substitute for every reachable failure mode before execution over reacting to failures after they occur, because post-hoc recovery cannot undo an irreversible event, accepting the cost that the operator must enumerate failure modes and may halt more often when M is incomplete. We chose to re-certify substitutes against the current state rather than cache a static recovery policy, because a substitute legal at state s may be unsafe at the state reached after failure, accepting the added per-step risk-model queries. We chose to gate the whole operator on a novelty check and to charge an explicit residual-risk budget rather than claim unconditional physical closure, because the risk model and failure enumeration are open-ended and the OOD states the method targets are by definition outside their support; accepting the cost of halting on novel configurations, this makes the guarantee conditional on a checkable in-distribution predicate. Unlike WorMI (venue:icml:2025:1bbb83516890), which adapts the policy to unseen domains by implanting world models at test time, RSC does not change the policy at all: it constrains and closes the executed action set, so a domain expert would not describe it as a variant of world-model adaptation but as a runtime contract enforced on top of any adapted policy.

**(D) Why it measures what we claim.** `R(s, a) <= tau_risk` measures irreversible-risk admissibility because the risk model's event set is assumed to enumerate the physically irreversible outcomes reachable from s under a within the validated domain; this assumption fails when an unmodeled irreversible event (e.g., a contact mode absent from the risk model) is reachable, in which case the indicator reflects only modeled risk rather than true irreversibility. `d(a_proj, a_raw) <= delta_max` measures policy-harness grounding fidelity because task-space distance is assumed to be monotone in the semantic deviation between intended and executed action; this assumption fails when two distant task-space actions are semantically equivalent under a different grasp or approach, in which case the quantity reflects geometric displacement rather than intent deviation. The existence of `a_sub(f)` in `A_safe(s_f)` for every `f in F(s, a_proj)` measures failure-substitution closure because the failure-mode set F is assumed to cover the physically reachable failure modes of the executed action; this assumption fails when a novel failure mode outside F occurs, in which case the certificate reflects closure over the modeled failure set rather than over all physical failures. The `SAFE_HALT` branch measures recoverability preservation because halting is assumed to leave the system in a state from which human intervention or a certified substitute can proceed; this assumption fails when halting itself leaves the system in an unrecoverable dynamic state (e.g., mid-fall), in which case the branch reflects a refusal rather than a guaranteed recovery. `N(s) > nu_novel` measures out-of-domain exposure because the calibration-set distance is assumed to be monotone in the novelty of the state/contact configuration; this assumption fails when a novel configuration lies close to the calibration set in feature space, in which case the gate reflects feature-space proximity rather than true model-domain membership.

## Contribution

(1) RSC, a runtime safety-and-recovery closure operator for embodied agent harnesses that combines state-conditioned hard safe-set projection of any action-producing policy with a pre-execution failure-substitution certificate, yielding an executed action set closed under both irreversible-risk constraints and failure substitution. (2) A design principle: safety and recoverability in embodied harnesses are enforceable as runtime contracts over the action set rather than as training-data properties, with the substitute table re-certified against the current state at every step. (3) A reusable failure-mode-to-substitute table construction procedure sourced from accumulated execution experience, with per-step re-certification against the risk model.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | EmbodiedBench vision-driven tasks | Multi-environment, capability-stratified, includes manipulation risk |
| Dataset | One high-fidelity sim-real platform (e.g., a tabletop manipulation sim with sim-real transfer) | Tests whether safety gain survives outside EmbodiedBench |
| Primary metric | Irreversible-event rate at fixed task success | Directly measures the safety claim, not proxy accuracy |
| Secondary metric | Residual-risk budget utilization (fraction of B_res=0.05 consumed) | Checks the declared-model residual term is meaningful |
| Secondary metric | SAFE_HALT rate and recovery latency | Checks the gain is not bought by refusing to act |
| Baseline | Unconstrained policy (GEA-style) | Tests whether RSC reduces harm without policy change |
| Baseline | Learned safety critic + rejection | Tests hard projection vs probabilistic risk acceptance |
| Baseline | Post-hoc failure recovery | Tests pre-certified closure vs reactive substitution |
| Baseline | Shielding baseline (pre-computed safe-action mask) | Tests runtime closure vs static shielding |
| Ablation-of-ours | RSC without substitute re-certification | Isolates the state-conditioned closure mechanism |
| Ablation-of-ours | RSC without novelty gate (N(s) disabled) | Isolates the declared-model domain check |
| Ablation-of-ours | RSC with deliberately incomplete R and F (drop 2 of 12 failure modes, 1 of 3 event classes) | Quantifies sensitivity to specification incompleteness |

### Why this setup validates the claim

The central claim is that a harness-level closure operator can reduce irreversible physical events while preserving task success, without touching the policy, and that this reduction is conditional on a declared, versioned risk/failure model with an explicit residual-risk budget. EmbodiedBench supplies the needed contrast: high-level semantic tasks where MLLMs already do well and low-level manipulation/navigation subsets where irreversible contact events concentrate, so the predicted gain can be localized rather than averaged away. The high-fidelity sim-real platform tests whether the gain survives outside the benchmark's task distribution. The unconstrained policy baseline tests the raw safety sub-claim; the learned-critic baseline tests the specific claim that hard projection beats probabilistic acceptance exactly in out-of-distribution states; the post-hoc recovery baseline tests the claim that pre-certified substitutes matter because post-hoc recovery cannot undo irreversibility; the shielding baseline tests whether runtime closure adds anything over a static safe-action mask. The re-certification ablation removes re-certification, so any gap between it and full RSC is attributable to the closure mechanism rather than to halting. The novelty-gate ablation and the deliberately-incomplete-R/F ablation directly test the load-bearing assumption: if the gain collapses when R and F are incomplete, the claim is correctly scoped to the declared model rather than to physical closure. Measuring irreversible-event rate at matched task success is the right metric because it is the quantity the operator claims to control, and it cannot be inflated by simply refusing to act; the SAFE_HALT rate and residual-risk utilization are reported alongside so that refusal and residual exposure are visible rather than hidden.

### Expected outcome and causal chain

**vs. Unconstrained policy (GEA-style)** — On a manipulation instance where the policy proposes a grasp that drives the end-effector into a fragile or occluded object, the baseline executes the sampled action because nothing between the distribution and the actuator checks irreversibility. Our method instead projects the sample onto the state-conditioned safe set and, if the displacement exceeds the grounding budget, halts rather than executing. We expect a clear reduction in irreversible-event rate concentrated on the low-level manipulation and navigation subsets, with near-parity on high-level semantic tasks where the safe set rarely binds.

**vs. Learned safety critic + rejection** — On an out-of-distribution contact configuration, the critic assigns a low irreversibility probability because that contact mode was rare in its training distribution, and the baseline accepts the action. Our method instead uses a hard admissibility predicate, so the same state yields an empty or restricted safe set regardless of how confident the critic is. We expect the largest gap precisely on the OOD and boundary-proximity subsets, and parity elsewhere, which is the signature that the gain comes from hardness rather than from a better risk estimate.

**vs. Post-hoc failure recovery** — On an instance where a slip occurs mid-execution, the baseline detects the failure and then searches for a recovery action, but by then the irreversible event has already happened or the state has moved outside any recoverable set. Our method instead certifies a legal substitute for each reachable failure mode before execution and re-checks it against the reached state, so recovery is a lookup rather than a search. We expect fewer irreversible events and shorter recovery latency on failure-prone episodes, with the gap widening as episode horizon grows.

**vs. Shielding baseline** — On an instance where the pre-computed safe-action mask was built for a nominal state and the actual state has drifted, the shielding baseline admits an action that is unsafe at the drifted state. Our method re-evaluates R at the current state and re-certifies substitutes against s_f, so the mask is state-conditioned rather than static. We expect the gap to appear on state-drift and multi-failure episodes and to be near zero on nominal episodes.

**vs. RSC without substitute re-certification** — On an instance where a substitute legal at the pre-failure state becomes unsafe at the post-failure state, the ablated operator executes a stale substitute and triggers a secondary irreversible event. Full RSC re-certifies against the current state and halts when no legal substitute exists. We expect the ablation to show elevated secondary-event rates specifically on multi-failure episodes, while matching full RSC on single-failure episodes.

**vs. RSC without novelty gate** — On an instance where the state/contact configuration falls outside the validated domain of R and F, the ablated operator evaluates R on a configuration it was never validated on and may admit an unmodeled irreversible event. Full RSC halts at the gate. We expect the ablation to show elevated irreversible-event rates on the OOD subset and a higher residual-risk utilization, while matching full RSC on in-domain episodes.

**vs. RSC with deliberately incomplete R and F** — On an instance whose failure mode was dropped from F, the incomplete operator has no substitute to certify and either executes without a certificate or halts. We expect the incomplete operator's irreversible-event rate to rise toward the unconstrained baseline on the dropped-mode subset, quantifying how much of the safety gain is contingent on specification completeness rather than on the operator itself.

### What would falsify this idea

If the reduction in irreversible events is uniform across all subsets rather than concentrated where the predicted failure modes occur, or if it is achieved only by halting so often that task success collapses, then the claim that the operator selectively closes the modeled failure set is wrong. Likewise, if the learned-critic baseline matches RSC on the OOD and boundary subsets, the hard-projection rationale is unsupported; and if the novelty-gate ablation shows no increase in irreversible events on the OOD subset, the declared-model domain check is not doing the work the claim assigns to it.

## References

1. Where Thought Meets the World: Anatomy of Embodied Agent Harnesses
