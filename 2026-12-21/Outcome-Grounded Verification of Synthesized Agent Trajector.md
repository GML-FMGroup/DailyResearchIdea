# Outcome-Grounded Verification of Synthesized Agent Trajectories via Replayable State Checks

## Motivation

Across trajectory-synthesis pipelines the quality gate is a post-hoc, form-level audit: Web2LongTraj accepts a trajectory when its observations take machine-output form and are constrained by the source, AgentTrek relies on a VLM evaluator judging correctness of simulated executions, and APIGen-MT relies on LLM reviewer committees over blueprints. This auditing paradigm is structurally unable to separate trajectories that merely look executable from trajectories that actually achieve the task, because the accepted quantity (surface form of observations) is not coupled to the task's success condition; the gap compounds when AnchorStretch and ArtifactStitch splice episodes, since inserted episodes can preserve machine-output form while breaking the dependency the splice was meant to lengthen.

## Key Insight

A trajectory's task success is a property of the final environment state reached by the recorded action sequence, so if each task's success condition is compiled into an executable predicate over a replayable environment state rather than over the observation text, acceptance becomes a deterministic function of replayed state and is invariant to how plausible the observations look in form.

## Method

**What it is.** OGVer (Outcome-Grounded Verifier) takes as input a source-grounded trajectory record (task goal, action sequence, observation sequence, and the source record it was compiled from) and outputs one of three labels — ACCEPT, REJECT, or UNVERIFIABLE — plus, for REJECT, a failure certificate naming the first action index at which a compiled outcome predicate is falsified. It replaces Web2LongTraj's machine-output-form audit with replay-then-assert verification, and it re-verifies spliced trajectories produced by AnchorStretch and ArtifactStitch rather than inheriting the audit status of their constituent episodes. **Load-bearing assumption, stated explicitly:** OGVer's acceptance label is a claim about task success only for source records that admit a runnable, deterministic, state-instrumentable environment; for records where the stated success condition cannot be compiled into an executable predicate over instrumentable state, or where replay determinism cannot be established, OGVer emits UNVERIFIABLE rather than silently falling back to a surface-observable proxy, and the precision claim is reported only over the state-verified subset.

**How it works.**

```pseudocode
# Phase 1: predicate compilation (per source record, once)
for record r in source_corpus:
    goal, steps = parse_goal_and_steps(r)          # steps = recorded action/outcome pairs
    env_r = instantiate_env(r)                     # may be None if no runnable env exists
    pred_set = []
    for s in steps:
        assertion = compile_state_assertion(s, r)  # LLM compiles s into a predicate
        if env_r is None or not is_executable(assertion, env_r):
            assertion = compile_outcome_predicate(s, r)  # fallback: predicate over
                                                         # observable env state only
            assertion.is_proxy = True
        pred_set.append((s.index, assertion))
    P[r] = pred_set
    # record-level verifiability flag, set once per source record
    r.verifiable = (env_r is not None) and all(not a.is_proxy for (_, a) in pred_set)

# Phase 2: replay-and-assert verification (per trajectory)
def verify(traj, P):
    if not traj.source_record.verifiable:
        return UNVERIFIABLE, cert=(None, "no_state_verified_predicate")
    env = instantiate_env(traj.source_record, seed=traj.seed)
    env.reset_to(traj.initial_state)
    # determinism check: replay the action sequence twice; if observations diverge
    # between the two replays, replay determinism cannot be established
    obs_a = replay_actions(env, traj.actions)
    obs_b = replay_actions(env, traj.actions)
    if not all(obs_matches(a, b, tol=0.0) for a, b in zip(obs_a, obs_b)):
        return UNVERIFIABLE, cert=(None, "replay_nondeterministic")
    for i, action in enumerate(traj.actions):
        obs_actual = env.step(action)              # real execution, not replay of
                                                   # recorded observation text
        if not env.action_legal(action):
            return REJECT, cert=(i, "illegal_action")
        if not obs_matches(obs_actual, traj.observations[i], tol=0.0):
            return REJECT, cert=(i, "observation_divergence")
        for (idx, assertion) in P[traj.source_record]:
            if idx == i and not assertion(env.state()):
                return REJECT, cert=(i, "outcome_unmet")
    if not all(a(env.state()) for (_, a) in P[traj.source_record] if a.is_terminal):
        return REJECT, cert=(len(traj.actions), "terminal_unmet")
    return ACCEPT, cert=None

# Phase 3: splice-aware re-verification (AnchorStretch / ArtifactStitch)
def verify_splice(traj_long, P):
    # AnchorStretch: premise at i, dependent step at j, inserted episode E between
    # Re-verify: (a) E's own predicates hold in the spliced state,
    #            (b) the specific premise-to-dependent-step predicate pair (i, j)
    #                that AnchorStretch claims to lengthen still holds after E.
    # ArtifactStitch: shared artifact must be in the same state at stitch point.
    for (i, j, E) in traj_long.splices:
        if not premise_dependent_pair_holds(traj_long, i, E, j):
            return REJECT, cert=(i, "dependency_broken")
        if not artifact_state_matches(traj_long, i, E, j):
            return REJECT, cert=(i, "artifact_context_mismatch")
    return verify(traj_long, P)
```

**Why this design.** We chose to re-execute actions in a fresh environment instance rather than compare recorded observations to a replayed observation log, because a log comparison can only detect internal inconsistency, not task success, accepting the cost that execution requires a runnable environment per source record. We chose deterministic state assertions over an LLM or VLM correctness judge (as in AgentTrek's VLM evaluator and APIGen-MT's reviewer committee) because a judge's verdict is a function of surface plausibility and cannot be audited, accepting the cost that predicates must be compiled per source record and will be brittle on state spaces that are not instrumentable. We chose to re-verify spliced trajectories from scratch rather than propagate the audit status of audited episodes, because AnchorStretch and ArtifactStitch change the state context in which a dependent step executes, accepting a roughly linear increase in verification cost per expanded token. We chose to emit UNVERIFIABLE rather than a silent proxy fallback because the Web2LongTraj corpus is mined from natural web corpora rather than manually engineered executable environments, so a proxy predicate would convert the outcome-grounded check back into the surface-observable audit it is meant to replace; restricting the precision claim to the state-verified subset keeps the label's meaning intact. A domain expert would not describe OGVer as a variant of Web2LongTraj's audit: Web2LongTraj's audit is a filter over observation strings applied before expansion, whereas OGVer is a state-level assertion checked after execution and re-checked across splice boundaries, so the two produce different acceptance sets on the same corpus.

**Why it measures what we claim.** The acceptance label measures task success because the compiled outcome predicate is assumed to be a faithful encoding of the source record's stated success condition; this assumption fails when the source record describes an outcome that is not observable in the instantiated environment state, in which case the predicate reflects only the observable proxy rather than the task's true success condition — which is why such records are labelled UNVERIFIABLE and excluded from the precision claim. The observation-divergence check measures trajectory faithfulness to the source record because re-executed observations are assumed to be deterministic given the action sequence and initial state; this assumption fails when the environment is stochastic or depends on unrecorded external state, in which case divergence reflects environment nondeterminism rather than a fabricated trajectory — which is why a two-replay determinism check is run before the divergence check and a nondeterministic record is labelled UNVERIFIABLE. The premise-dependent-pair check at splice points measures dependency preservation across AnchorStretch and ArtifactStitch because the specific premise-to-dependent-step predicate pair (i, j) is assumed to be the dependency the splice claims to lengthen; this assumption fails when the dependency is carried by a non-predicate channel such as ordering or timing, in which case the check reflects predicate-pair consistency only. The failure certificate index measures where executability breaks because the first falsified predicate is assumed to be the causal point of failure; this assumption fails when an earlier illegal action is masked by a permissive environment, in which case the certificate reflects the first detectable rather than the first causal violation.

## Contribution

(1) OGVer, an execution-grounded verifier that compiles per-task state assertions and outcome predicates from source-grounded records and accepts a synthesized trajectory only when replayed execution satisfies them, with splice-aware re-verification for AnchorStretch and ArtifactStitch. (2) The design principle that acceptance of synthesized trajectories should be a deterministic function of replayed environment state rather than of observation surface form, together with failure certificates that localize the first falsified predicate. (3) An audit of how many Web2LongTraj-audited and splice-expanded trajectories fail execution-grounded verification, and a set of predicate-compilation templates reusable across source records.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | Stratified sample of 1,000 source records from Web2LongTraj audited pool + their AnchorStretch and ArtifactStitch expansions | Tractable sample with reported environment-instantiation coverage |
| Primary metric | Precision of ACCEPT labels against human-audited ground truth, reported over the state-verified subset | Directly tests whether acceptance means task success |
| Secondary metric | Fraction of source records labelled UNVERIFIABLE (no runnable env, proxy-only predicate, or nondeterministic replay) | Quantifies the load-bearing assumption's coverage |
| Secondary metric | Predicate-compilation fidelity: agreement between compiled predicates and human-labelled success conditions on a 200-record calibration sample | Quantifies assumption A |
| Secondary metric | Replay determinism rate: fraction of records where two identical replays produce identical observations | Quantifies assumption B |
| Baseline | Web2LongTraj machine-output-form audit | Isolates string-form filtering from state-level assertion |
| Baseline | AgentTrek VLM evaluator | Tests deterministic assertion against LLM plausibility judging |
| Baseline | APIGen-MT reviewer committee | Tests single executable predicate against committee verdicts |
| Ablation-of-ours | OGVer without splice re-verification | Isolates the splice-aware re-checking contribution |
| Ablation-of-ours | OGVer with silent proxy fallback (no UNVERIFIABLE label) | Isolates the effect of the explicit verifiability gate |

### Why this setup validates the claim

The central claim is that acceptance should mean task success, not surface plausibility, and that splice boundaries must be re-verified rather than inherited. Holding the corpus fixed at a stratified 1,000-record sample of the Web2LongTraj audited pool plus its AnchorStretch and ArtifactStitch expansions makes every baseline and the ablation face identical trajectories, so any difference in accepted set is attributable to the verification mechanism alone. The form audit baseline tests whether string-level observation filtering is sufficient; the VLM evaluator and reviewer committee test whether plausible-looking judgments can substitute for executable state assertions. The splice ablation tests whether re-verification from scratch, rather than propagating constituent audit status, is what catches broken dependency chains. The silent-proxy ablation tests whether the explicit UNVERIFIABLE label is what keeps the precision claim honest. Precision of ACCEPT labels against human-audited ground truth, reported over the state-verified subset, is the right primary metric because the claim is about the meaning of the label, not about coverage: a method that accepts fewer trajectories but whose accepts are correct is exactly the predicted signature, whereas recall alone would reward the permissive baselines. The three secondary metrics quantify the load-bearing assumption directly: environment-instantiation coverage, predicate-compilation fidelity, and replay determinism rate each bound how much of the corpus the precision claim can speak to.

### Expected outcome and causal chain

**vs. Web2LongTraj machine-output-form audit** — On a trajectory whose observations are well-formed strings but whose action sequence leaves the environment in a state where the stated goal is unmet, the baseline accepts because its audit checks only machine-output form and never executes the actions. Our method replays the actions and evaluates the compiled outcome predicate on the resulting state, rejecting with an outcome_unmet certificate at the first falsified index. We expect a noticeable precision gap concentrated on trajectories that pass form checks but fail state assertions, with near-parity on trajectories whose observations are malformed and caught by both. We expect the UNVERIFIABLE fraction to be non-trivial (reported explicitly) and the precision gap to be computed only over the state-verified subset.

**vs. AgentTrek VLM evaluator** — On a trajectory where a plausible-looking final observation is presented but the preceding action was illegal or diverged from the recorded observation, the VLM evaluator tends to accept because its verdict is a function of surface plausibility across the rendered sequence. Our method executes each action in a fresh environment and rejects at the first illegal_action or observation_divergence index with a certificate naming that index. We expect our accepts to be more precise on the subset containing subtle state violations, while the VLM baseline may accept a larger set with a higher false-accept rate. We expect the two-replay determinism check to label nondeterministic records UNVERIFIABLE rather than falsely rejecting them as observation_divergence.

**vs. APIGen-MT reviewer committee** — On a spliced trajectory where an inserted episode changes the state of a shared artifact so a later dependent step no longer holds, the committee baseline tends to accept because it reviews the blueprint and interaction text rather than re-executing the spliced state context. Our method's splice-aware re-verification checks the premise-to-dependent-step predicate pair (i, j) at the stitch point and re-runs the dependency predicate at the later index, rejecting with dependency_broken or outcome_unmet. We expect the gap to concentrate on AnchorStretch and ArtifactStitch expansions, with parity on unspliced trajectories.

**vs. OGVer without splice re-verification** — On a spliced trajectory whose constituent episodes each pass their own predicates but whose splice breaks the premise-to-dependent-step dependency, the ablation accepts because it inherits constituent audit status. Our method re-checks the (i, j) predicate pair and rejects with dependency_broken. We expect the ablation to match full OGVer on unspliced trajectories and diverge only on spliced ones.

**vs. OGVer with silent proxy fallback** — On a source record whose success condition is not observable in the instantiated environment state, the silent-fallback ablation emits a proxy predicate and may ACCEPT a trajectory that does not actually achieve the task. Our method labels the record UNVERIFIABLE and excludes it from the precision claim. We expect the silent-fallback ablation to show lower precision on the proxy-predicate subset, confirming that the explicit verifiability gate is what keeps the label's meaning intact.

### What would falsify this idea

If OGVer's precision gain over the form audit and judge baselines is uniform across spliced and unspliced subsets rather than concentrated where splice-context and state-violation failure modes occur, or if the ablation without splice re-verification matches full OGVer, then the claimed mechanism is not what produces acceptance correctness and the central claim is wrong. Additionally, if the UNVERIFIABLE fraction is so large that the state-verified subset is too small to support a precision estimate, or if predicate-compilation fidelity on the calibration sample is low, then the load-bearing assumption is not met and the precision claim does not hold.

## References

1. Web2LongTraj: Scaling Long-Horizon Agent Trajectories from Natural Web Corpora for Mid-Training
