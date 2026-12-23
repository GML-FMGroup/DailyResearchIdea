# Predicate-Realizability Certificates for Unifying Abstract Goals with Low-Level Control in Embodied Benchmarks

## Motivation

Embodied benchmarks systematically factor abstraction from execution: EmbodiedBench (E2) scores capability subsets such as commonsense reasoning and spatial awareness in isolation, while ARC-AGI-3D (E3) scores High-Level cognitive decisions and Native joint/gripper control on separate axes, so neither protocol ever checks whether an abstract goal predicate is actually achievable through the low-level action interface. This structural split means a high abstraction score can coexist with an unverified or unrealizable goal, and a Native control score says nothing about whether the abstract predicate was the thing achieved; the root cause is that predicate satisfaction is evaluated on a discrete navigation/pose surface while executability is evaluated on a different continuous control surface, with no shared certificate tying them together.

## Key Insight

Because every abstract goal predicate is a finite conjunction of grounded state predicates, its closure under the Native joint/gripper/sensor interface can be certified by an explicit action-sequence witness whose final simulator state satisfies the predicate, making realizability a checkable object rather than an inferred correlation between two evaluation axes.

## Method

**What it is.** We introduce PRC (Predicate-Realizability Certificate), a protocol that takes an ARC-AGI-3D task's abstract prompt (a conjunction of grounded predicates over scene state) and the Native open interface (base, joint, gripper, sensor channels) and outputs, for each task variant, a certificate `(predicate set P, executable trace τ, terminal state s_T, per-predicate satisfaction verdicts)` plus a three-valued certified-realizability label `R ∈ {certified, refuted, unknown}`. `certified` requires a replay-consistent Native trace whose terminal state satisfies every grounded predicate; `refuted` requires an explicit infeasibility argument over the grounded predicate (a reachability/kinematic or energy-budget proof, or exhaustive search over a discretized action abstraction); `unknown` is emitted whenever the witness search exhausts its budget without finding a trace and no infeasibility argument is available. Success on a variant is scored only when the agent's own executed Native trace satisfies all predicates in P, not when a High-Level discrete policy reaches a pose. **Load-bearing assumption (stated explicitly):** PRC assumes that a bounded best-first search over the Native interface (2000 simulator steps, depth 40 macro-actions) finds a replay-consistent witness trace for the grounded predicate set of essentially every ARC-AGI-3D variant, so that `uncertified` reliably means the goal is unrealizable rather than that the search failed. Because this assumption is not guaranteed under contact-rich physics, we report certified-realizability as a lower bound on achievability with the search budget and macro-action set as declared parameters, and we separate `unknown` (search-exhausted) from `refuted` (infeasibility-argued) so that the negative label never conflates 'no witness found' with 'no witness exists'.

**How it works.**
```pseudocode
# Phase 1: predicate grounding (per task variant, offline, once)
P = parse_abstract_prompt(task.abstract_prompt)        # finite set of state predicates
for p in P: p.ground(scene_id, object_ids, coordinate_frame)  # bind to simulator state vars
# grounding audit: log parse_success, |P|, and grounding_ambiguity per variant

# Phase 2: witness search over the Native interface
for each predicate p in P (ordered by estimated difficulty):
    tau_p = best_first_control_search(
        interface = Native(base, joint, gripper, sensor),
        start = task.matched_start_state,
        goal_test = lambda s: p(s),
        budget = 2000 simulator steps, depth_limit = 40 macro-actions,
        macro_actions = {reach_pose, grasp, move_base_to, release, push})
    if tau_p is None:
        # distinguish search exhaustion from infeasibility
        if infeasibility_argument(p, interface, start) is not None:
            mark p refuted; continue
        else:
            mark p unknown; continue
    verify tau_p by replaying in simulator and asserting p(s_T)

# Phase 3: compositional stitching with interference-triggered replanning
# predicates are checked for interference: execute tau_p1 then tau_p2 from resulting state
tau = []
for p in P:
    tau_p = replan_from(current_state, p)   # re-search if interference detected
    tau = tau + tau_p
    current_state = replay(current_state, tau_p)
    # re-verify ALL previously satisfied predicates after each appended trace
    for q in P[:index(p)]:
        if not q(current_state):
            tau_p = replan_from(current_state, q)  # re-search on any violation
            tau = tau + tau_p
            current_state = replay(current_state, tau_p)

# Phase 4: certificate emission and scoring
cert = {P, tau, s_T, verdicts = [p(s_T) for p in P]}
R = certified iff all(verdicts) and replay_consistent(cert)
R = refuted   iff infeasibility_argument(P, interface, start) is not None
R = unknown   otherwise
agent_score(variant) = 1 iff agent_native_trace.end_state satisfies P
                       AND agent_native_trace is replay-consistent
```
The certificate is emitted per variant alongside the existing standard/abstract prompt pair, so the same `P` is reused across both prompts and across the High-Level and Native tracks; the High-Level track is additionally annotated with whether its discrete plan is liftable to a certified Native trace. Certified-realizability is reported as a lower bound on achievability, with the search budget (2000 simulator steps, depth 40 macro-actions) and macro-action set declared as parameters of the certificate.

**Why this design.** We chose an explicit witness trace over a learned feasibility classifier because a classifier would reproduce the same unverifiable split the benchmark already has—its feasibility judgment would live on yet another surface—accepting the cost that witness search is expensive and incomplete for hard predicates. We chose compositional stitching with replanning over independent per-predicate search because predicates in a conjunction interfere through shared object state, accepting the cost of longer traces and occasional re-search; a non-compositional search would certify predicates that cannot hold simultaneously. We chose replay consistency as the certificate validity condition over trusting the search's own terminal-state report because simulator nondeterminism and contact-rich physics can make a reported success non-reproducible, accepting the cost that some valid traces are rejected. We chose to score only Native executed traces rather than accept a High-Level pose match because the motivation is precisely that pose-level satisfaction does not establish low-level realizability. Unlike a capability-factored suite such as EmbodiedBench (E2) or a track-separated protocol such as ARC-AGI-3D (E3), a domain expert would not describe PRC as a variant of either: the unit of evaluation is a replayable certificate coupling a predicate set to a control trace, not a per-capability score or a per-track score.

**Why it measures what we claim.** The certified-realizability label `R` measures abstract-goal realizability under low-level control because the assumption that a replay-consistent Native trace whose terminal state satisfies every grounded predicate is equivalent to the abstract goal being achievable through the control interface; this assumption fails when predicate grounding mis-binds an object or coordinate frame, in which case `R` reflects grounding correctness rather than control realizability. The per-predicate verdict vector measures compositional satisfaction because the assumption that sequential execution with replanning preserves earlier predicates is equivalent to conjunction satisfaction; this assumption fails when a later action undoes an earlier predicate without triggering replan, in which case the verdict vector reflects ordering luck rather than true compositionality. The replay-consistency check measures trace authenticity because the assumption that deterministic replay reproduces terminal state is equivalent to the trace being an actual executable control sequence; this assumption fails under unrecorded simulator stochasticity, in which case the check reflects replay determinism rather than executability. The liftability annotation on High-Level plans measures the abstraction-to-control gap because the assumption that a discrete plan can be refined into a certified Native trace is equivalent to the plan being realizable; this assumption fails when macro-action granularity hides contact constraints, in which case the annotation reflects macro-action coverage rather than the true gap. The three-valued label `R` measures the distinction between search failure and infeasibility because the assumption that `refuted` requires an explicit infeasibility argument (reachability/kinematic or energy-budget proof, or exhaustive search over a discretized action abstraction) rather than mere search exhaustion is equivalent to the negative label being trustworthy; this assumption fails when the infeasibility argument itself is incomplete, in which case `refuted` reflects the argument's coverage rather than true unrealizability.

## Contribution

['PRC, a predicate-realizability certificate protocol that pairs each abstract goal predicate set with a replay-verified Native-interface action trace and scores success only on executed traces satisfying the grounded predicates.', 'A compositional stitching-and-replanning procedure with replay-consistency validation that produces certificates for conjunctive abstract goals under contact-rich physics, together with a liftability annotation that exposes which High-Level plans admit certified Native refinements.', 'A per-variant certificate corpus and scoring harness over the ARC-AGI-3D task set that reports certified-realizability rates alongside existing track scores, enabling direct comparison of abstraction and control performance on a shared predicate surface.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | ARC-AGI-3D Native track, 96 variants (pilot scoped to manipulation variants first) | Matched starts and predicates enable paired comparison |
| Primary metric | Certified Native success rate (reported as lower bound with declared budget) | Scores only replay-consistent predicate-satisfying traces |
| Secondary metric | Fraction of variants labeled `unknown` (search-exhausted) vs `refuted` (infeasibility-argued) | Separates search failure from unrealizability |
| Baseline | High-Level pose-match scoring | Tests whether pose success implies low-level realizability |
| Baseline | Reported terminal-state satisfaction | Tests whether unverified search reports are trustworthy |
| Baseline | Capability-subset scoring (EmbodiedBench-style) | Tests whether per-capability scores miss realizability gaps |
| Ablation-of-ours | No-replay-consistency PRC | Isolates replay check contribution to certificate validity |
| Pilot audit | Grounding audit on sample of abstract prompts: parse success rate, predicate count distribution, grounding ambiguity | Validates that the certificate is checkable before claiming divergence |
| Pilot audit | Replay-determinism measurement: fraction of traces whose terminal state reproduces bit-exactly | Validates replay-consistency check before attributing score gaps |

### Why this setup validates the claim

The design pits PRC against three baselines that each embody one of the gaps the method claims to close. High-Level pose-match scoring tests whether discrete pose satisfaction overstates low-level achievability; reported terminal-state satisfaction tests whether trusting a search's own success report inflates scores under contact-rich physics; capability-subset scoring tests whether aggregated per-capability numbers hide per-variant unrealizability. The ablation removes replay consistency, so any score difference between full PRC and the ablation is attributable to the authenticity check rather than to predicate grounding or witness search. Certified Native success rate is the right primary metric because it is the only one that requires the agent's own executed trace to be replay-consistent and to satisfy every grounded predicate, so it directly operationalizes the central claim that abstract-goal realizability must be certified through low-level control rather than inferred from a higher-level surface. The three-valued label and the two pilot audits are included so that any divergence from the baselines can be attributed to hidden unrealizability rather than to search exhaustion, grounding mis-binding, or replay nondeterminism; the pilot is scoped to manipulation variants with a fixed macro-action library and a pre-registered step budget so that search success rate and wall-clock cost per variant are empirically bounded rather than asserted.

### Expected outcome and causal chain

**vs. High-Level pose-match scoring** — On a variant where a discrete navigation-and-interact plan reaches the correct pose but contact constraints prevent the gripper from actually achieving the predicate, the baseline reports success because its mechanism only checks pose match. Our method instead replays the Native trace and tests each grounded predicate at the terminal state, so the same variant is scored as unrealizable (or `unknown` if the search exhausts its budget without an infeasibility argument). We expect a noticeable gap concentrated on Native-track manipulation variants, with near-parity on High-Level variants where pose and predicate coincide.

**vs. Reported terminal-state satisfaction** — On a contact-rich variant where the search reports a satisfying terminal state that does not reproduce under replay, the baseline counts it as solved because it trusts the search's own report. Our method instead requires replay consistency before emitting a certificate, so the non-reproducible trace is rejected and the variant is marked uncertified. We expect the baseline to overstate success by a modest margin overall, with the discrepancy concentrated in variants involving pushing, grasping, and joint control.

**vs. Capability-subset scoring (EmbodiedBench-style)** — On a variant that nominally exercises planning but whose predicates cannot be simultaneously satisfied under low-level control, the baseline assigns credit through its capability subset without checking joint satisfiability. Our method instead stitches per-predicate witnesses with replanning and verifies the conjunction at the terminal state, so interference is detected and the variant is marked uncertified. We expect the baseline to show higher apparent scores on long-horizon subsets while PRC reveals a concentrated shortfall there, with parity on single-predicate tasks.

### What would falsify this idea

If PRC's certified success rate is uniformly close to the baselines across all variant types rather than diverging specifically where pose-level, reported-state, and capability-subset mechanisms are predicted to fail, the central claim that those surfaces hide unrealizability is wrong. Likewise, if removing replay consistency produces no change in certified scores, the authenticity component is not doing the work claimed; and if the `unknown` (search-exhausted) fraction is large on manipulation variants, the divergence cannot be attributed to unrealizability rather than search failure.

## References

1. ARC-AGI-3D: Benchmarking Task Execution from Abstract Goals in Simulated 3D Environments
