# Whole-Trajectory Programmatic Checking for Compositionally Verifiable Stitched Agent Sessions

## Motivation

Existing trajectory-synthesis pipelines validate individual units and assume validity transfers to composed behavior: Web2LongTraj audits each episode's observation form before AnchorStretch inserts episodes and ArtifactStitch composes sessions through shared artifacts, but provides no whole-session check that inserted or composed steps preserve the dependency and artifact-state obligations of the original episodes. The structural root cause is that per-episode auditing is a local predicate over a single observation, whereas composition introduces cross-episode preconditions, postconditions, and artifact-state transitions that no individual audit ever observes. The same gap recurs across related synthesis lines such as blueprint-to-trajectory generation in APIGen-MT, refinement-based synthesis in AgentRefine, and compositional task generators in tau2-Bench, all of which verify components rather than the composed sequence.

## Key Insight

A stitched session is compositionally valid exactly when the composed sequence of per-episode precondition/postcondition/artifact-transition contracts is satisfiable as a single symbolic execution, so validity is a property of the whole session's state-transition trace rather than an inheritance from per-episode observation-form audits.

## Method

## Whole-Trajectory Contract Checking (WTCC)

**What it is.** WTCC takes a stitched multi-task session produced by Web2LongTraj's AnchorStretch and ArtifactStitch operators together with the source-grounded episodes it was assembled from, compiles each episode into a checkable task specification (preconditions, postconditions, and artifact-state transitions), and validates the composed session as one symbolic state-transition trace, emitting a per-session verdict plus the minimal violating step index and obligation when invalid.

**Load-bearing assumption (stated explicitly).** WTCC's verdict is only as faithful as its contracts: we assume that an LLM-extracted, typechecked per-episode contract (pre/post/artifact transitions) faithfully encodes the source-grounded episode's real state-transition semantics, so that SMT satisfiability over the composed symbolic trace is equivalent to the stitched session's true executability. This assumption can fail when the LLM contract compiler omits a precondition that the source episode implicitly relied on (or adds an unmodeled external-state predicate), in which case the SMT check certifies consistency of a lossy abstraction rather than executability. WTCC therefore does not report a bare "valid" verdict: every verdict is reported as "valid modulo contract soundness" together with the measured contract-soundness bound from the calibration step in PHASE 0, and any obligation whose verdict is UNKNOWN or whose predicate is under-specified is treated as a failure (not a pass).

**How it works.**

```pseudocode
INPUT: session S = [e_1, ..., e_n]  (stitched episode sequence)
       source-grounded episodes E_src  (audited Web2LongTraj pool)
       artifact graph G  (nodes=artifacts, edges=shared-artifact links used by ArtifactStitch)
       calibration set C_cal  (N_cal = 200 audited episodes with recorded execution outcomes)

PHASE 0 — Contract-soundness calibration (once, before any session verdict is reported)
# Contracts are derived from the episode's recorded execution trace, not free-form extraction:
#   - postconditions and artifact writes are read off the recorded action/observation log
#   - preconditions are the predicates that the recorded first action actually required
for each episode e in C_cal:
    spec[e] = compile_contract(e)          # same compiler as PHASE 1
    replay_ok = replay_episode_against_contract(e, spec[e])
    # false-accept: contract says valid, replay fails
    # false-reject: contract says invalid, replay succeeds
report contract_soundness = {false_accept_rate, false_reject_rate,
                             n_cal=200, per_error_class_breakdown}
# Every downstream verdict is emitted as Verdict(valid=..., modulo=contract_soundness)

PHASE 1 — Per-episode contract compilation (once per audited episode, cached)
for each episode e in E_src:
    spec[e] = compile_contract(e)
    # compile_contract reads the episode's recorded action/observation trace:
    #   pre  = predicates required by the first recorded action (typed from the trace)
    #   post = predicates satisfied by the last recorded observation (typed from the trace)
    #   artifacts = {name -> (read|write|transform)} read off recorded tool/UI actions
    #   depends_on = set of earlier-step ids referenced by the recorded action arguments
    # Contract = {pre: set of state predicates,
    #             post: set of state predicates,
    #             artifacts: {name -> (read|write|transform)},
    #             depends_on: set of earlier-step ids}
    spec[e] = repair_until_typecheck(spec[e], max_rounds=3)
    # any predicate that fails to typecheck after 3 rounds is marked UNDER_SPECIFIED
    # and is treated as a failure obligation in PHASE 3 (never silently dropped)

PHASE 2 — Composition into a symbolic trace
state = fresh_symbolic_state()          # artifact-name -> symbolic value
obligations = []
for i, e_i in enumerate(S):
    c = spec[e_i]
    # 2a. precondition discharge against current symbolic state
    for p in c.pre:
        obligations.append(Implication(state |= p, origin=i))
    # 2b. apply artifact transitions
    for (name, op) in c.artifacts:
        state[name] = apply(op, state[name])   # symbolic term, not a value
    # 2c. postcondition assertion
    for q in c.post:
        obligations.append(Assert(state |= q, origin=i))
    # 2d. under-specified predicates become explicit failure obligations
    for u in c.under_specified:
        obligations.append(Fail(origin=i, reason=u))

PHASE 3 — Whole-trajectory satisfiability check
for each obligation o in obligations:
    verdict[o] = SMT_check(conjunction(obligations up to o))
# SMT solver: Z3 over the artifact-state theory (strings, sets, ints)
# timeout = 2s per obligation; unresolved -> UNKNOWN (reported, not silently passed)
# UNKNOWN and UNDER_SPECIFIED obligations are counted as failures in the validity rate

PHASE 4 — Minimal violation localization
invalid_steps = {o.origin for o in obligations if verdict[o] in {UNSAT, UNKNOWN, FAIL}}
if invalid_steps:
    k = min(invalid_steps)
    emit Verdict(valid=False, first_violation=k,
                 obligation=argmin_unsat_core(k), modulo=contract_soundness)
else:
    emit Verdict(valid=True, modulo=contract_soundness)

# PHASE 5 — Gated resynthesis (only for invalid sessions)
if not valid:
    S' = ArtifactStitch_resample(S, exclude_edge=violating_artifact_edge)
    re-run PHASES 2-4 on S'  (max 2 resamples)
```

**Why this design.** We chose symbolic SMT checking over an LLM judge of the whole session because the evaluator must be deterministic and localizable to a step index, accepting that symbolic checking requires a typed contract schema and cannot verify semantic qualities that have no predicate representation. We chose per-episode contract compilation cached once over the audited pool rather than re-deriving contracts per stitched session because AnchorStretch and ArtifactStitch reuse audited episodes many times (the abstract reports a 1.90B-token pool expanded to 10.6B tokens), accepting the cost that a stale or mis-compiled contract propagates to every session that reuses that episode. We chose to gate resynthesis on the minimal violating step and artifact edge rather than rejecting the whole session, because ArtifactStitch's graph walk is the operation that introduces cross-episode obligations, accepting the risk that resampling can loop on a structurally infeasible edge (bounded at 2 resamples). Because the contract-faithfulness assumption is load-bearing and cannot be guaranteed by typechecking alone, we derive contracts from the recorded execution trace rather than free-form extraction and calibrate them on 200 episodes with known execution outcomes, reporting every verdict as valid modulo that measured bound. This is not a variant of per-episode observation-form auditing (Web2LongTraj) nor of blueprint-level LLM review (APIGen-MT): those check a single unit's surface form, whereas WTCC discharges cross-episode implications over a symbolic trace that no single-episode check can construct.

**Why it measures what we claim.** `SMT_check` over the accumulated obligation conjunction measures compositional verifiability of the stitched session because the assumption that each compiled contract faithfully encodes its source-grounded episode's pre/post/artifact obligations makes the symbolic trace equivalent to the session's real state-transition semantics; this assumption fails when the LLM contract compiler omits a precondition that the source episode implicitly relied on, in which case the check reflects the compiled contract's consistency rather than the session's true executability — which is why PHASE 0 measures false-accept and false-reject rates on 200 episodes with known outcomes and every verdict is reported modulo that bound. `first_violation` (the minimum origin index among UNSAT/UNKNOWN/FAIL obligations) measures the locus of compositional failure because the assumption that obligations are appended in execution order and that an earlier UNSAT obligation is the causal antecedent of later ones makes the minimum index the earliest broken dependency; this assumption fails when a later step's postcondition is unsatisfiable only due to an unmodeled external state, in which case the index reflects an artifact of the symbolic encoding rather than the true failure point. `invalid_steps` fraction over sessions measures the prevalence of compositional invalidity because the assumption that the audited pool is representative of Web2LongTraj's stitched output makes the sample rate an estimate of the pipeline's compositional validity rate; this assumption fails when the audited pool is biased toward episodes with easily typed contracts, in which case the fraction reflects schema coverage rather than true validity — which is why under-specified predicates are counted as failures and the contract-soundness bound is reported alongside the rate.

## Contribution

(1) WTCC, a whole-trajectory programmatic checker that compiles source-grounded episodes into precondition/postcondition/artifact-transition contracts and validates stitched sessions as a single symbolic state-transition trace with minimal violation localization. (2) The design principle that compositional verifiability of stitched agent trajectories is a satisfiability property of the composed obligation sequence, not an inheritance from per-episode observation-form audits, with violation-gated resynthesis of ArtifactStitch edges. (3) A contract-compilation and checking harness applicable to Web2LongTraj's AnchorStretch and ArtifactStitch operators, reporting per-session validity verdicts and first-violation step indices.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | Web2LongTraj stitched sessions (500 sampled sessions; 200-episode calibration set with recorded execution outcomes) | Directly targets AnchorStretch and ArtifactStitch compositions |
| Primary metric | Compositional validity rate (UNKNOWN and UNDER_SPECIFIED counted as failures) | Measures whole-session satisfiability, the claimed property |
| Secondary metric | Contract-soundness bound: false-accept and false-reject rates on the 200-episode calibration set | Quantifies the load-bearing contract-faithfulness assumption |
| Baseline | Web2LongTraj observation-form audit | Existing single-episode surface-form screening |
| Baseline | LLM whole-session judge | Non-symbolic, non-localized alternative evaluator |
| Baseline | Per-episode precondition check only | Tests whether cross-episode obligations matter |
| Ablation-of-ours | WTCC without SMT, typecheck only | Isolates symbolic discharge from schema typing |
| Ablation-of-ours | WTCC with free-form LLM contract extraction (no trace-derived contracts, no PHASE 0 calibration) | Isolates the contribution of trace-derived contracts and calibration |

### Why this setup validates the claim

The central claim is that stitched sessions fail for compositional reasons that unit-level checks cannot see, and that symbolic whole-trajectory discharge detects and localizes those failures. Web2LongTraj's own stitched output is the only dataset where AnchorStretch and ArtifactStitch actually introduce cross-episode obligations, so it is the right testbed. The observation-form audit baseline tests the sub-claim that surface-form auditing is insufficient; the LLM whole-session judge tests whether determinism and step localization add value beyond a plausible semantic evaluator; the per-episode precondition baseline tests whether the gain comes specifically from cross-episode composition rather than from stricter per-episode checking. The typecheck-only ablation removes SMT discharge while keeping the typed schema, so any residual gap is attributable to symbolic reasoning rather than contract compilation. The free-form-extraction ablation removes trace-derived contracts and PHASE 0 calibration, so any gap between it and full WTCC is attributable to contract fidelity rather than to the SMT check itself. The 200-episode calibration set with recorded execution outcomes is the only place where the load-bearing assumption — that compiled contracts faithfully encode source-episode semantics — can be measured directly, via false-accept and false-reject rates, and every WTCC verdict is reported modulo that measured bound. Compositional validity rate is the right primary metric because it directly operationalizes the property WTCC claims to measure, and it is computed identically for every baseline, with UNKNOWN and UNDER_SPECIFIED obligations counted as failures so that unresolved checks cannot inflate the rate.

### Expected outcome and causal chain

**vs. Web2LongTraj observation-form audit** — On a session where AnchorStretch inserts a topically similar episode between an early premise and a later dependent step, the audit passes each episode because each is individually well-formed, yet the inserted episode overwrites the artifact the later step reads. Our method compiles the write and read into symbolic transitions and finds the postcondition unsatisfiable at the later step. We expect a clear gap in compositional validity rate concentrated on sessions with long dependency distances, with near-parity on short single-episode sessions.

**vs. LLM whole-session judge** — On a long session with many artifact transitions, the judge attends to salient surface anomalies and misses a silent state mismatch several steps back, or flags a spurious issue without a stable index. Our method discharges obligations in execution order and returns the minimum violating origin plus an unsat core. We expect WTCC to agree with the judge on obviously broken sessions but to diverge on subtle cross-episode mismatches, yielding higher validity precision and consistently localized step indices.

**vs. Per-episode precondition check only** — On a session where each episode's preconditions hold against its own local context but the stitched ordering violates a shared-artifact dependency, the per-episode check passes every unit. Our method carries symbolic state across episode boundaries, so the violated cross-episode implication surfaces. We expect a noticeable gap specifically on ArtifactStitch-composed sessions and parity on sessions built by AnchorStretch alone, where obligations stay within a single artifact lineage.

**vs. WTCC without SMT (typecheck only)** — On a session whose contracts all typecheck but whose composed artifact transitions contradict a later postcondition, the typecheck-only variant passes the session because no predicate is discharged against symbolic state. Our method's SMT check finds the contradiction. We expect full WTCC to exceed the typecheck-only ablation on compositional validity rate, with the gap concentrated on sessions containing cross-episode artifact writes.

**vs. WTCC with free-form LLM contract extraction (no trace-derived contracts, no PHASE 0 calibration)** — On a session where an episode implicitly relied on a precondition that free-form extraction omits, the free-form variant reports valid while the trace-derived variant either recovers the precondition from the recorded action or marks it UNDER_SPECIFIED and counts it as a failure. We expect the free-form variant to show a higher false-accept rate on the 200-episode calibration set and a correspondingly inflated compositional validity rate, while full WTCC's validity rate is reported modulo the measured contract-soundness bound.

### What would falsify this idea

If WTCC's gain over the observation-form audit is uniform across short and long dependency-distance sessions rather than concentrated where cross-episode obligations arise, the compositional-failure explanation is wrong. If the typecheck-only ablation matches full WTCC on validity rate, the symbolic SMT discharge is not doing the claimed work; and if the 200-episode calibration set shows a false-accept rate high enough that the contract-soundness bound overlaps the gap over baselines, the verdicts are not measuring session executability.

## References

1. Web2LongTraj: Scaling Long-Horizon Agent Trajectories from Natural Web Corpora for Mid-Training
