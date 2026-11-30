# Execution-Grounded Spec Auditing for Lean-Verified Robot Action Families

## Motivation

LEAP (arxiv:2611.36564) verifies that a selected action satisfies a Lean 4 action family before execution, but the check 'covers only what the family states'; because the verify-then-act ordering structurally blocks any internal certificate of completeness, the feasible set can be sound relative to the written axioms yet unsound relative to unmodeled physical laws, contact preconditions, or embodiment limits. This residual spec-relative gap recurs across verification-first planners (e.g., UniDomain's PDDL domains, E3/E7, are likewise validated only against their own symbolic grounding), so the field's trajectory toward executable verified specifications lacks any mechanism that treats the specification itself as a falsifiable hypothesis rather than closed-world ground truth.

## Key Insight

A specification's closed-world assumption can be falsified only by an oracle that lives outside the spec, so execution outcomes of boundary-seeking commands act as a world-relative soundness certificate whose violations are, by construction, missing axioms rather than planner failures.

## Method

**What it is.** SPECAUDIT (Specification Audit) takes a LEAP-style Lean 4 action family `F` (goal/physics/embodiment constraints over a shared law library), a high-fidelity simulator or robot, and produces (i) a set of execution-witnessed spec violations, each mapped to a candidate missing axiom or precondition, and (ii) a coverage metric over `F`'s declared constraint surface. Inputs: `F`, a sampler budget `N`, a boundary-perturbation radius `ε`, a violation-clustering threshold `τ`, and a cross-oracle agreement threshold `K` (default `K=2`). Outputs: ranked candidate axioms `A*`, per-constraint coverage scores, and a soundness report.

**How it works.**
```pseudocode
Input: action family F (Lean 4), simulator S, budgets N, ε; threshold τ; cross-oracle threshold K
1. Parse F into constraint set C = {c_1..c_m} (goal, physics, embodiment, preference)
2. Sample x ~ F via LEAP-Harness joint-command sampler  # verified-by-construction
3. For each sampled x: run S(x); record outcome o(x) ∈ {success, violation-type}
4. Boundary probe: for each c_k, generate x' = argmax_{||δ||≤ε} [d(x, ∂c_k)]
   s.t. x' ∈ F  (max-margin interior point against c_k); run S(x')
5. Collect V = {(x, o(x)) : o(x) ≠ predicted-by-F}; cluster V by τ
   into violation modes M_1..M_r
6. For each mode M_j: localize the constraint c* whose boundary is
   crossed in M_j (via interval-arithmetic sensitivity of F's check)
7. Emit candidate axiom a_j = 'c* must additionally enforce <predicate>
   observed in M_j'; rank by |M_j| and boundary-margin
8. Coverage: for each c_k, coverage(c_k) = |{x' probes near ∂c_k that
   S accepted}| / |probes|; report min-coverage constraints
9. Cross-oracle check: for each candidate axiom a_j, re-run the same
   boundary probes in K independently-implemented physics backends
   (e.g., MuJoCo and Isaac Gym, or simulator plus a small set of
   real-robot probes). Emit a_j only if all K backends disagree with F
   in the same direction (same violation-type). If backends disagree
   with each other but not with F, flag as simulator-defect and do not
   emit an axiom.
Return A* (ranked, cross-oracle-validated), coverage vector, soundness report
```

**Why this design.** We chose *boundary-maximizing probes* over uniform sampling because uniform samples almost never land near a constraint boundary where the closed-world assumption is load-bearing, accepting the cost that boundary probes are more likely to damage hardware and thus require simulator-first deployment. We chose *interval-arithmetic sensitivity of F's own check* to localize the violated constraint over a learned classifier because it reuses LEAP's exact-arithmetic verifier as the localization instrument, accepting the cost that localization fails when multiple constraints are simultaneously active. We chose *clustered violation modes* over per-sample axiom proposals because a single missing contact axiom typically manifests as a family of violations, accepting the cost that `τ` becomes a sensitive hyperparameter. We chose *cross-oracle agreement* over single-simulator witnessing because a single simulator can share the spec's unmodeled physics, accepting the cost that each candidate axiom must be replayed in `K` backends. A domain expert would not describe this as a variant of LEAP: LEAP only checks membership in `F`; SPECAUDIT treats `F` as a hypothesis and searches for its counterexamples, so the two operate on opposite sides of the verify-then-act ordering. Nor is it a variant of active learning or conformal prediction over a fixed model class, because the output is a *specification edit* (a new axiom), not a calibrated score on a fixed predictor.

**Why it measures what we claim.** `coverage(c_k)` measures *world-relative soundness of constraint c_k* because the assumption is that simulator outcomes near `∂c_k` are representative of the physical regime the axiom is meant to govern; this assumption fails when the simulator itself shares the same unmodeled physics as the spec, in which case coverage reflects simulator-spec agreement rather than world-spec agreement. A *violation mode* `M_j` measures *a missing axiom* because the assumption is that clustered boundary violations share a single causal precondition absent from `F`; this fails when a mode is a mixture of two independent omissions, in which case the emitted axiom is a partial predicate. The *rank* of `a_j` measures *axiom necessity* because the assumption is that frequency and boundary-margin jointly proxy for how often the missing precondition binds in deployment; this fails under distribution shift toward rare contacts, in which case the rank reflects training-distribution frequency rather than deployment necessity. The *cross-oracle agreement* of `a_j` measures *world-relative soundness of the emitted axiom* because the assumption is that if `K` independently-implemented backends all disagree with `F` in the same direction, the disagreement is attributable to a missing axiom rather than to a single simulator's physics; this fails when all `K` backends share the same unmodeled law (e.g., all use the same friction model), in which case agreement reflects shared simulator bias rather than world truth.

## Contribution

["A specification-auditing loop, SPECAUDIT, that couples LEAP's Lean 4 action-family verifier with boundary-maximizing execution probes and emits ranked candidate missing axioms, turning the verify-then-act pipeline into a falsification loop over the specification itself.", 'A boundary-margin coverage metric over declared constraints that distinguishes constraints whose closed-world assumption is execution-witnessed from those that are merely kernel-accepted.', 'An execution-grounded localization procedure that uses interval-arithmetic sensitivity of the Lean check to attribute a violation mode to the specific constraint whose boundary was crossed.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | RoboCasa365 with 12 pre-registered injected missing axioms (friction threshold, joint singularity shell, contact compliance, etc.) | Ground-truth axioms enable automatic recovery scoring |
| Primary metric | Fraction of injected axioms recovered as correct emitted axioms (cross-oracle validated) | Directly tests whether spec edits match world |
| Baseline | LEAP membership-only verification | Tests whether checking F alone misses boundary violations |
| Baseline | Uniform-sampling violation mining | Tests whether boundary-maximizing probes are necessary |
| Baseline | Learned violation classifier localization | Tests whether interval-arithmetic localization is superior |
| Baseline | Single-simulator SPECAUDIT (no cross-oracle step) | Tests whether cross-oracle agreement filters simulator artifacts |
| Ablation-of-ours | SPECAUDIT without boundary probes (interior-only sampling) | Isolates the contribution of boundary-maximizing probing |

### Why this setup validates the claim

The central claim is that treating a LEAP action family as a falsifiable hypothesis — and actively searching its boundary for counterexamples — surfaces missing axioms that membership-only verification, uniform sampling, and learned localization cannot. The dataset choice is deliberate: RoboCasa365 is a benchmark where LEAP-Harness already samples verified joint commands, and we pre-register 12 injected missing axioms so that any execution-witnessed violation is unambiguously a spec defect rather than a sampling artifact. LEAP membership-only verification tests the sub-claim that verify-then-act is insufficient because it never leaves the interior of `F`. Uniform-sampling violation mining tests the sub-claim that boundary-maximizing probes are load-bearing, since uniform draws rarely land where the closed-world assumption binds. The learned-classifier baseline tests the localization sub-claim, since it can only attribute a violation to a constraint it has seen during training. The single-simulator baseline tests the cross-oracle sub-claim: if cross-oracle agreement does not improve recovery of injected axioms over a single simulator, then the simulator-as-oracle assumption is not load-bearing and the repair is unnecessary. The interior-only ablation isolates the probe mechanism itself. The primary metric — recovery of injected axioms as correct emitted axioms — is the right one because it is the only quantity that couples the emitted spec edit back to physical ground truth; a method that scores well here must have both found the right boundary and named the right missing predicate, which is precisely the claim under test.

### Expected outcome and causal chain

**vs. LEAP membership-only verification** — On a case where a grasp succeeds in `F`'s interval-arithmetic check but the object slips because contact friction below a threshold is unmodeled, LEAP accepts the command because it only checks membership in `F`, which has no friction axiom. Our method instead probes the friction-constraint boundary, observes repeated slip outcomes clustered into one violation mode, and emits a candidate friction axiom. We expect a large gap in recovered violations on contact-rich subsets (slippery objects, compliant surfaces) and near-parity on free-space motion subsets, which is the signature that the gain comes from boundary counterexamples rather than from sampling volume.

**vs. Uniform-sampling violation mining** — On a case where the missing axiom governs a narrow kinematic limit (e.g., a joint nearing singularity only in a thin shell of configuration space), uniform sampling draws almost no points in that shell, so the baseline reports near-zero violations and proposes no axiom. Our method instead maximizes margin against the singularity constraint, lands probes inside the shell, and clusters the resulting failures into a mode. We expect the baseline to recover only high-frequency omissions while ours recovers both high- and low-frequency ones, producing a visible gap concentrated on rare-contact and thin-shell subsets.

**vs. Learned violation classifier localization** — On a case where two constraints are simultaneously active at a violation, a learned classifier attributes the failure to whichever constraint dominated its training distribution, producing a mislocalized axiom. Our method instead uses interval-arithmetic sensitivity of `F`'s own check to localize, which is exact for the constraints `F` encodes, so it names the crossed boundary correctly whenever a single constraint dominates. We expect higher axiom-localization accuracy on single-constraint modes and a known degradation on multi-constraint mixtures, which is exactly the failure mode we have declared rather than hidden.

**vs. Single-simulator SPECAUDIT** — On a case where the simulator's friction model shares the spec's omission (e.g., both assume Coulomb friction with a fixed coefficient), the single-simulator method emits an axiom that encodes the simulator's error, and re-verification in the same simulator cannot detect this. Our cross-oracle step requires agreement across two independently-implemented backends (MuJoCo and Isaac Gym), so a simulator-specific artifact is flagged as a simulator defect rather than emitted as an axiom. We expect the single-simulator baseline to recover injected axioms at a lower rate on contact-rich subsets where simulator bias is strongest, and to produce false-positive axioms that our method filters out.

### What would falsify this idea

If SPECAUDIT's gain over uniform sampling is uniform across subsets rather than concentrated on thin-shell and rare-contact subsets, then boundary-maximizing probes are not doing the causal work and the central claim collapses. Likewise, if emitted axioms fail to reduce execution-witnessed violations when re-verified in the simulator, the specification-edit output is not sound.

## References

1. LEAP: Lean as Policy for Verifiable Robot Control
