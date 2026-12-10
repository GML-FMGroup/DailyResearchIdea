# Oracle-Adequacy Auditing for Repository-Level Code Generation Benchmarks

## Motivation

Repository-level code-generation benchmarks such as Spec2Repo and Commit0 treat a fixed unit-test suite as a ground-truth oracle, yet Spec2Repo's 16,597 tests are explicitly constrained to exercise only the declared public interface, so a submission can pass every capability test while its internal modules are arbitrarily coupled, order-dependent, or silently sharing hidden state. The root cause is structural: the benchmark's oracle is a finite set of externally visible assertions, and no property of that set can certify interface closure under hidden implementation coupling, because the tests never intervene on the implementation. This is a meta-level gap that recurs across the benchmark family (Spec2Repo, Commit0), not a defect of any single suite.

## Key Insight

Interface closure under hidden coupling is only observable through implementation-level interventions that the original suite never performs, so augmenting each capability with mutation-generated and cross-module coupling probes yields a closure certificate that is a causally grounded property of the submission rather than a re-reading of the same public-interface evidence.

## Method

**What it is.** CLOSURE-AUDIT is an oracle-adequacy auditing layer that wraps a repository-level code-generation benchmark. Its inputs are (i) a submission's source tree produced for a Spec2Repo-style task, (ii) the task's behavioral specification and declared public interface, and (iii) the original capability test suite; its output is, per capability, a closure certificate `C_cap ∈ {closed, open, indeterminate, indeterminate_spec}` plus a diagnostic list of coupling faults, reported alongside the original FCR as `FCR_closed`.

**Load-bearing assumption (stated explicitly).** A spec-derived coupling probe that the submission fails while the original capability suite passes is treated as a genuine hidden-coupling fault in the submission rather than an artifact of the behavioral specification under-determining the probe's expected outcome. This assumption is load-bearing: the entire `open` certificate class and the FCR_closed gap depend on it. It is operationalized (not merely asserted) by Phase 2b below, which requires each probe's expected outcome to be entailed by the specification and demotes non-entailed probes to a separate `indeterminate_spec` bucket that never counts as `open`.

**How it works.**
```pseudocode
for each capability c in task.capabilities:            # 1,962 per Spec2Repo task
    # Phase 1: mutation-based adequacy probes (implementation-level)
    mutants = []
    for each mutation operator m in {state-order swap, hidden-dependency injection,
                                     cross-module state aliasing, return-value coupling}:
        for each candidate site s in submission.internal_modules(c):
            mutants.append(apply(m, s, budget=K_mut=20))
    detected = [mu for mu in mutants if original_suite(c).fails_on(mu)]
    mutation_adequacy(c) = |detected| / |mutants|

    # Phase 2: cross-module coupling probes (spec-derived, not suite-derived)
    probes = synthesize_coupling_probes(spec(c), interface(c), n=K_probe=10)
        # state-ordering: call public API in permutations not in original suite
        # hidden-dependency: inject a spy on module-internal shared state

    # Phase 2b: spec-entailment gate (operationalizes the load-bearing assumption)
    entailed_probes = []
    rejected_probes = []
    for each probe p in probes:
        derivation = derive_expected_outcome(spec(c), p)
            # derivation must cite an explicit spec clause fixing ordering /
            # shared-state / aliasing behavior; returns (expected_outcome, clause_id)
        if derivation.expected_outcome is not None and derivation.clause_id is not None:
            entailed_probes.append((p, derivation))
        else:
            rejected_probes.append(p)          # under-determined by spec
    spec_entailment_rate(c) = |entailed_probes| / |probes|

    coupling_faults = [p for (p, d) in entailed_probes
                       if submission_fails_probe(p, expected=d.expected_outcome)
                       and original_suite(c).passes(submission)]

    # Phase 3: closure certificate
    if mutation_adequacy(c) >= tau_mut (=0.6) and coupling_faults == []:
        certificate(c) = closed
    elif coupling_faults != []:
        certificate(c) = open          # suite missed a real, spec-entailed coupling fault
    elif spec_entailment_rate(c) < tau_entail (=0.5):
        certificate(c) = indeterminate_spec  # spec too silent to decide
    else:
        certificate(c) = indeterminate # suite too weak to decide

FCR_closed = (# capabilities with certificate == closed and original suite passes)
             / (# capabilities)
FCR_closed_entailed = (# capabilities with certificate == closed and original suite passes
                        and spec_entailment_rate(c) >= tau_entail)
                       / (# capabilities with spec_entailment_rate(c) >= tau_entail)
report(FCR, FCR_closed, FCR_closed_entailed, per-capability certificates,
       coupling-fault diagnostics, spec_entailment_rate per capability,
       fraction of probes rejected as under-determined)
```

**Why this design.** We chose implementation-level mutation operators over specification-level test generation because the property under audit—hidden implementation coupling—is invisible at the specification level, accepting the cost that mutants are syntactically tied to the submission's module structure and may not transfer across submissions. We chose spec-derived coupling probes over randomly generated extra tests because random tests would mostly duplicate the public-interface evidence the original suite already provides, accepting the cost that probe synthesis requires a parseable behavioral specification and cannot handle capabilities whose spec is purely prose. We chose a three-valued certificate (`closed`/`open`/`indeterminate`) over a scalar adequacy score because conflating 'suite missed a fault' with 'suite is too weak to decide' would let weak suites masquerade as strong ones, accepting the cost that `FCR_closed` is not directly comparable to `FCR` and must be reported alongside it; the Phase 2b entailment gate adds a fourth value (`indeterminate_spec`) precisely so that spec under-determination is a measured outcome rather than a silent confound in `open`. A domain expert would not describe this as a variant of mutation testing (Jia & Harman) because standard mutation testing scores a suite against a fixed mutant set, whereas CLOSURE-AUDIT uses mutants only as one of two probe families and, critically, treats a suite that passes a coupling-fault probe as *evidence of oracle inadequacy*, not as a score to maximize—the output is a property of the benchmark oracle, not of the submission alone.

**Why it measures what we claim.** `mutation_adequacy(c)` measures the original suite's sensitivity to implementation-level faults because the named assumption is that a suite which detects state-order and hidden-dependency mutants is one whose assertions are causally tied to internal behavior; this assumption fails when a mutant is semantically equivalent to the original (a known mutation-testing hazard), in which case the metric reflects mutant-equivalence noise rather than suite sensitivity. `coupling_faults(c)` measures hidden interface-closure violations because the named assumption is that a spec-derived probe exercising a permutation or dependency not present in the original suite, which the submission fails while the suite passes, is a genuine coupling fault rather than a spec ambiguity; this assumption fails when the behavioral specification under-determines the probe's expected outcome, in which case the metric reflects spec incompleteness rather than implementation coupling—Phase 2b's entailment gate and the `indeterminate_spec` class are the operationalization of this assumption, and `spec_entailment_rate(c)` is the first-class diagnostic of how often it fails. The certificate `closed` measures interface closure because the named assumption is that passing both a high-adequacy suite and all spec-entailed coupling probes entails no hidden coupling detectable at the module level; this assumption fails for coupling that only manifests under load or concurrency, in which case `closed` reflects single-threaded closure only.

## Contribution

['A benchmark-auditing framework, CLOSURE-AUDIT, that augments repository-level code-generation benchmarks with implementation-level mutation and cross-module coupling probes and emits per-capability closure certificates and an FCR_closed metric alongside the original FCR.', "A design principle for oracle adequacy in code-generation benchmarks: a finite public-interface test suite can be certified only by interventions the suite itself does not perform, formalized as the three-valued closure certificate that separates 'suite missed a fault' from 'suite too weak to decide'.", 'A diagnostic protocol and probe taxonomy (state-ordering, hidden-dependency injection, cross-module state aliasing, return-value coupling) applicable to Spec2Repo and Commit0-style benchmarks.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Spec2Repo Python subset: 30 stratified tasks / ~400 capabilities (stratified by number of declared public-interface methods per capability: 1, 2–3, ≥4) | Behavioral specs plus declared interface expose oracle gaps; bounded scope |
| Dataset (cross-family) | Commit0 Python subset: 10 libraries / ~300 capabilities | Tests whether the gap is family-wide |
| Primary metric | FCR_closed and FCR_closed_entailed, alongside original FCR | Separates genuinely-closed capabilities from suite-passing ones |
| Secondary metric | spec_entailment_rate per capability; fraction of probes rejected as under-determined | Converts the spec-under-determination confound into a measured quantity |
| Secondary metric | Mutation-equivalence-corrected mutation_adequacy (from 200-mutant calibration) | Bounds mutant-equivalence noise in the headline gap |
| Baseline | Raw FCR (no audit) | Tests whether oracle inadequacy is measurable at all |
| Baseline | Mutation-adequacy-only gate (Jia & Harman-style mutation score, tau_mut=0.6) | Tests whether coupling probes add beyond mutation score |
| Baseline | Spec-based metamorphic-testing baseline (Chen et al. metamorphic relations derived from the same spec clauses) | Tests whether CLOSURE-AUDIT's certificate disagrees with an established spec-based oracle |
| Baseline | Random extra-test augmentation (K_probe=10 random tests per capability) | Tests whether spec-derived probes beat undirected testing |
| Ablation-of-ours | CLOSURE-AUDIT without Phase 2 probes | Isolates contribution of spec-derived coupling probes |
| Ablation-of-ours | CLOSURE-AUDIT without Phase 2b entailment gate (all probes count as `open` candidates) | Isolates the effect of spec under-determination on the headline gap |
| Calibration | 200 mutants stratified across the four operators, manually labeled equivalent vs. non-equivalent | Reports false-positive rate of mutation_adequacy |

**Probe-synthesis grammar (pre-registered, fixed).** State-ordering template: for each pair of public methods (m1, m2) declared in the capability's interface, emit a probe that calls m1 then m2 and asserts the spec-declared postcondition; hidden-dependency template: for each module-internal shared-state symbol referenced by ≥2 public methods, emit a spy-injection probe asserting the spec-declared aliasing behavior. K_probe=10 probes per capability, drawn from these two templates only. Capabilities for which neither template applies (no multi-method interface, no shared-state symbol) are reported as probe-synthesis failures and excluded from FCR_closed_entailed, with the coverage fraction reported.

### Why this setup validates the claim

The central claim is that repository-level code-generation benchmarks overstate submission correctness because their capability test suites are inadequate oracles, and that a two-family probe audit can identify which capabilities are genuinely closed. Raw FCR establishes the headline number that current practice reports; if FCR_closed tracks raw FCR almost exactly, the claim that the oracle is inadequate is falsified for this benchmark. The mutation-adequacy-only baseline tests the sub-claim that implementation-level suite weakness is a real contributor, while the random-augmentation baseline tests the sub-claim that spec-derived coupling probes are not merely equivalent to adding arbitrary tests. The metamorphic-testing baseline tests the novelty sub-claim: if CLOSURE-AUDIT's certificate agrees with the metamorphic oracle on nearly all capabilities, the coupling-probe mechanism is not adding a distinct signal. The Phase-2-ablated variant is the sharpest test: it holds the mutation family fixed and removes only the coupling probes, so any gap between it and full CLOSURE-AUDIT is attributable to the mechanism we claim is novel. The Phase-2b-ablated variant and the 200-mutant equivalence calibration are the two confound bounds: the former measures how much of the FCR-to-FCR_closed gap is spec under-determination, the latter how much is mutant-equivalence noise. FCR_closed_entailed is the right primary metric because it is the only quantity that separates 'the suite passed' from 'the suite could have caught a spec-entailed fault', which is exactly the distinction the idea asserts is missing from existing benchmarks. The Commit0 subset tests whether the gap is a family-wide phenomenon rather than a Spec2Repo artifact.

### Expected outcome and causal chain

**vs. Raw FCR (no audit)** — On a capability where the submission passes all original test cases but orders internal state differently than the spec implies, raw FCR records a pass because the suite never exercises the permutation. Our method instead synthesizes a state-ordering coupling probe from the declared interface, checks that the spec entails the expected postcondition (Phase 2b), observes the submission fail it while the suite passes, and marks the capability `open`. We expect FCR_closed to sit noticeably below raw FCR on the subset of capabilities whose specs declare multi-step public interfaces (≥2 methods), with near-parity on single-call capabilities. We expect FCR_closed_entailed to sit between FCR_closed and raw FCR, with the gap between FCR_closed and FCR_closed_entailed equal to the fraction of `open` capabilities that are `indeterminate_spec` under the entailment gate.

**vs. Mutation-adequacy-only gate** — On a capability whose suite detects most state-order mutants but whose submission still aliases shared state across modules, the mutation-only gate assigns high adequacy and certifies closure, because mutants are generated from the submission's own module structure and cannot express cross-module dependency injection the suite never calls. Our Phase 2 probes inject spies on shared internal state from the spec side, catching the fault the mutant family misses. We expect the mutation-only baseline to recover perhaps half of the raw-FCR-to-FCR_closed gap, with the remainder concentrated in capabilities spanning multiple modules (≥3 public methods).

**vs. Spec-based metamorphic-testing baseline** — On capabilities where the spec declares an explicit ordering or aliasing clause, the metamorphic baseline and CLOSURE-AUDIT should agree; the novelty claim rests on disagreement elsewhere. We expect certificate disagreement on a non-trivial subset (target ≥15% of capabilities), concentrated on capabilities where the metamorphic relations derivable from the spec are weaker than the coupling probes (e.g., spec fixes a postcondition but not the call permutation that exercises it).

**vs. Random extra-test augmentation** — On a capability with a simple public interface, randomly generated additional tests mostly re-exercise the same calls the original suite already covers, so the augmented oracle gains little and still certifies the capability as passing. Our spec-derived probes deliberately target permutations and dependencies absent from the original suite, so on the same capability they surface a coupling fault that random tests miss. We expect random augmentation to show small and roughly uniform movement in FCR, whereas our method shows a larger drop concentrated where the specification declares internal ordering or shared state.

**vs. Phase-2b-ablated variant** — The ablated variant counts every probe failure as `open`, so capabilities whose specs are silent on ordering are marked `open` even though the submission made a legal design choice. We expect the ablated variant to over-report `open` capabilities relative to full CLOSURE-AUDIT, with the excess equal to the `indeterminate_spec` fraction; this bounds the spec-under-determination confound in the headline gap.

**vs. Mutation-equivalence calibration** — On the 200-mutant stratified sample, we expect a non-trivial fraction (target ≤20%) to be labeled semantically equivalent, and the equivalence-corrected mutation_adequacy to shift the `closed`/`indeterminate` boundary on a small subset of capabilities. We report FCR_closed both with and without the equivalence correction to bound how much of the headline gap is mutant-equivalence noise.

### What would falsify this idea

If FCR_closed_entailed is essentially equal to raw FCR across all capability subsets, or if the Phase-2-ablated variant matches full CLOSURE-AUDIT, then the coupling-probe mechanism adds nothing and the claim that these benchmarks have inadequate oracles is wrong. A uniform, subset-independent gain would also falsify the causal story, since the predicted effect must concentrate where hidden implementation coupling is plausible; and if the `indeterminate_spec` fraction is so large that FCR_closed_entailed is computed over a negligible capability subset, the audit's headline claim is not established at this benchmark.

## References

1. Spec2Repo: Benchmarking Coding Agents on Software Generation from Behavioral Specifications
