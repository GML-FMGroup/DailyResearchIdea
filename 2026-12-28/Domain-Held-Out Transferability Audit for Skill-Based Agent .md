# Domain-Held-Out Transferability Audit for Skill-Based Agent Benchmark Generators

## Motivation

Existing automated benchmark generators treat benchmark validity as a property of a fixed annotation or verification schema tied to a task family: Agent-as-a-Judge relies on manually annotated hierarchical requirements within code-generation tasks (E1), SetUpAgent automates execution-environment setup but still inherits repository-level test-suite semantics (E2, E6), and OmniBench synthesizes graph-structured tasks within a predefined virtual-agent capability space (E9). BenchSage represents the current frontier by distilling 269 reusable skills from 1167 sources across 15 domains and pairing them with a four-role plan-review and execution-verification pipeline (E5), yet its validity claims are established only on two domain families, Coding and Scientific Discovery, so it remains unknown whether the distilled skill library and verifier roles carry a domain-invariant verification contract or merely a schema calibrated to those two families. The structural root cause is that no existing work separates the skill library and verification roles from the domains used to build them, making domain-transferability of benchmark validity untestable by construction.

## Key Insight

If BenchSage's 269-skill library and four-role pipeline encode a domain-invariant verification contract rather than a domain-specific schema, then holding out entire source domains from distillation and reconstructing executable benchmarks in those unseen domains must preserve task validity, discrimination, and split-half reliability without any domain-specific re-annotation, because the contract is a property of the skill-to-task instantiation and independent review/verification roles rather than of the source-domain corpus.

## Method

**What it is.** We introduce DITSA (Domain-Invariant Transferability Audit), a protocol and diagnostic that takes BenchSage's skill library and four-role pipeline as input, partitions the 1167-source corpus by domain, holds out entire domains from distillation, and then constructs and verifies executable benchmarks in those unseen domains from plain-language requests. It outputs a per-held-out-domain transferability vector of validity, discrimination, split-half reliability, and verifier-agreement metrics, plus a domain-invariant verification-contract score. The load-bearing assumption is stated explicitly: BenchSage's 269-skill library and four-role pipeline encode a domain-invariant verification contract that survives provenance-severed domain holdout, so that a library rebuilt without domain h still yields executable, discriminating, reliable benchmarks in h with no domain-specific re-annotation. DITSA is designed to test this assumption, not to presuppose it.

**How it works.**

```pseudocode
# Phase 0: Scope and pre-registration (before any held-out construction)
Input: corpus C = 1167 papers/repos, domain labels D = {d_1..d_15}
H = {h_1}                                  # 1 held-out domain, disjoint from Coding & Scientific Discovery
R_h = 25 plain-language requests in h      # written by domain-expert requesters, no skill/annotation leakage
Solver pool = 3 solvers x 50 tasks         # stratified subset for rank correlation (not all 14 solvers)
Stopping rule: stop construction when 50 accepted tasks are reached or 25 requests are exhausted,
               whichever comes first; report acceptance rate = accepted / attempted as a first-class outcome
Pre-register: tau_h derived from within-domain reference (see Phase 4), not from Coding/Sci-Discovery

# Phase 1: Domain-partitioned distillation (intervention on BenchSage)
C_train = C \ {sources labeled h}
S_h = distill_skills(C_train)              # 269-skill library rebuilt WITHOUT domain h
assert no source in S_h provenance traces to h

# Phase 2: Unseen-domain benchmark construction from plain-language requests
For each request r in R_h:
    P  = role_plan(r, S_h)                 # role 1: plan from skill library
    P' = role_review(P, S_h)               # role 2: independent plan review, may reject
    T  = role_construct(P', r)             # role 3: executable task construction
    V  = role_verify(T)                    # role 4: execution-based verification
    accept T iff V executes and passes all checks
    record (T, V, skill_instantiations used)

# Phase 3: Transferability invariant measurements (per accepted benchmark B_h)
validity           = LLM_judged_validity(B_h) + human_spot_check(B_h, n=20% of accepted tasks)
discrimination     = Spearman rank_correlation(solver_scores(B_h, 3 solvers x 50 tasks), human_rankings)
reliability        = split_half_reliability(B_h)   # 100 random 50/50 splits, Spearman-Brown corrected
verifier_agreement = agreement(role_verify, human_verifier) on 20% sampled tasks
skill_reuse        = fraction of S_h skills instantiated in B_h
acceptance_rate    = accepted / attempted

# Phase 4: Two-arm calibration and invariant test
For each h in H:
    Arm A (provenance-severed): S_h as above, no domain-specific re-annotation
    Arm B (domain-expert re-annotation): S_h plus h-specific verification criteria added by a domain expert
    tau_h = lower 95% CI of Arm B's scores on h (within-domain reference), fixed BEFORE Phase 2
    Invariant holds for h iff:
        validity(h) >= tau_v  AND discrimination(h) >= tau_d
        AND reliability(h) >= tau_r AND verifier_agreement(h) >= tau_a
    Contribution = gap(Arm B - Arm A) on each component; report per-component vector as primary result,
                   composite scalar only as secondary summary
```

**Why this design.** We chose to hold out entire source domains from distillation rather than merely evaluate on unseen tasks within seen domains, because only a domain-level holdout can expose whether the skill library encodes a schema tied to its source corpus, accepting the cost that the rebuilt library S_h may have fewer than 269 skills and lower coverage. We chose to derive the acceptance thresholds (tau_v, tau_d, tau_r, tau_a) from a within-domain reference — the domain-expert re-annotation arm's own held-out-domain scores — rather than from BenchSage's published Coding/Scientific Discovery metrics, because thresholds imported from two seen domains would make the invariant test measure rubric-domain mismatch rather than contract invariance; this accepts the cost that the reference arm itself carries human-annotation noise. We chose to keep all four roles (plan, independent review, construct, execution-verify) unchanged and to forbid domain-specific re-annotation in Arm A, rather than allowing a domain expert to patch the pipeline, because the research question is precisely whether the existing roles carry the contract; this accepts that some held-out domains may yield few accepted tasks and that low acceptance becomes a finding rather than a bug. We chose to report the gap between Arm B and Arm A as the contribution rather than a single pass/fail threshold, because a gap is falsifiable even when the absolute threshold is noisy. This is not a variant of BenchSage's original evaluation, which constructs and verifies tasks only within Coding and Scientific Discovery using a library distilled from all 15 domains; DITSA's structural intervention is the provenance-severed, domain-held-out rebuild of the skill library coupled with a two-arm calibration and pre-registered invariant test, a property BenchSage's pipeline never establishes and that retrieval-style skill matching cannot produce because retrieval cannot reveal whether a skill's verification contract survives removal of its source domain.

**Why it measures what we claim.** The quantity `validity(h)` measures domain-invariant task validity because the assumption that LLM-judged validity plus a 20% human spot check is a faithful proxy for executable task correctness holds when the spot-check sample is drawn uniformly from accepted tasks and the judge rubric is held fixed across domains; this assumption fails when a held-out domain has idiosyncratic correctness criteria the fixed rubric cannot express, in which case validity reflects rubric-domain mismatch rather than a broken verification contract. The quantity `discrimination(h)` measures whether the benchmark separates solver capability in an unseen domain because the assumption that rank correlation with human rankings captures task discrimination holds when the 3-solver stratified pool spans a wide capability range; this assumption fails when held-out-domain tasks are uniformly easy or hard for all solvers, in which case discrimination reflects solver-pool saturation rather than loss of the verification contract. The quantity `reliability(h)` measures split-half stability of the benchmark because the assumption that random task splits are exchangeable within a domain holds when tasks are independently constructed; this assumption fails when tasks share a common skill instantiation template, in which case reliability reflects template redundancy rather than contract invariance. The quantity `verifier_agreement(h)` measures whether the execution-verification role preserves its contract across domains because the assumption that human verifier labels are the ground truth for executable correctness holds when human verifiers can execute the tasks; this assumption fails when held-out-domain environments are not reproducible, in which case agreement reflects environment noise rather than verifier-role transfer. The quantity `skill_reuse(h)` measures whether the distilled library actually carries transferable skills because the assumption that instantiation frequency indicates genuine skill applicability holds when requests are not biased toward a few skills; this assumption fails when request writers unconsciously mirror seen-domain phrasing, in which case reuse reflects request bias rather than domain-invariant skills. The composite contract score measures domain-invariant verification contract because the assumption A that the four components are conjunctively necessary and commensurable holds when each component is standardized to the within-domain reference arm before combination; this assumption fails when a high scalar masks a collapsed component (e.g., high validity with near-zero discrimination), in which case the scalar reflects component compensation rather than contract invariance — therefore the per-component vector is the primary result and the scalar is a secondary summary only.

## Contribution

(1) DITSA, a domain-held-out transferability audit protocol that severs skill-library provenance from held-out domains and pre-registers an invariant test over validity, discrimination, split-half reliability, and verifier agreement for skill-based agent benchmark generators. (2) A diagnostic decomposition separating failures of the distilled skill library from failures of the four-role verification pipeline, via provenance-severed library rebuilds and role-level agreement measurements. (3) A reusable held-out-domain request and benchmark suite spanning three unseen domains with frozen thresholds, enabling reproducible transferability comparisons across benchmark-generation systems.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | BenchSage corpus; 1 held-out domain h, 25 plain-language requests, 50 accepted tasks (stopping rule) | Provenance-severed holdout tests true domain transfer at feasible scope |
| Primary metric | Per-component transferability vector (validity, discrimination, reliability, verifier_agreement, acceptance_rate); composite scalar secondary | Vector prevents a high scalar masking a collapsed component |
| Baseline | BenchSage full-library pipeline (Arm B: domain-expert re-annotation) | Within-domain reference for tau_h; tests whether shared-corpus distillation inflates apparent transfer |
| Baseline | Retrieval-style skill matching | Tests whether retrieval alone yields verification-contract invariance |
| Baseline | Agent-from-scratch construction | Tests whether role structure matters beyond agentic generation |
| Ablation-of-ours | DITSA without independent review role | Isolates contribution of the four-role verification contract |

### Why this setup validates the claim

The design makes the central claim falsifiable because the held-out-domain rebuild severs provenance between the skill library and the domain being tested: if the contract is genuinely domain-invariant, a library distilled without domain h should still produce executable, discriminating, reliable benchmarks in h. The full-library BenchSage pipeline is the direct comparison because it shares the same roles and requests but retains domain h sources, so any advantage it shows over DITSA is attributable to leakage rather than to a better contract; it also serves as the within-domain reference from which tau_h is derived, so the invariant test measures contract invariance rather than rubric-domain mismatch. The retrieval-style baseline tests the narrower sub-claim that matching skills from a shared pool is insufficient without provenance-severed distillation, while the agent-from-scratch baseline tests whether the four-role structure contributes anything beyond unconstrained agentic generation. The ablation isolates the independent-review role, which is the mechanism most likely to carry the verification contract. The per-component vector is the primary metric because the claim asserts that four properties must survive domain transfer; a method that improves only one property while degrading others would not validate the claim, and reporting the vector alongside the scalar prevents a high scalar from masking a collapsed component. Acceptance rate is reported as a first-class outcome so that low acceptance is not silently absorbed into the composite score.

### Expected outcome and causal chain

**vs. BenchSage full-library pipeline** — On a held-out domain whose tasks hinge on a verification convention absent from Coding and Scientific Discovery, the full-library baseline appears to succeed because its skill library still contains provenance traces from that domain, so its verification contract is effectively in-domain. Our method instead rebuilds the library without that domain and must construct the same tasks from genuinely unseen skills, so we expect the full-library baseline to show higher contract scores on held-out domains than on truly unseen ones, while DITSA shows a flatter profile across domains — a gap concentrated precisely where leakage is possible. Because tau_h is derived from this baseline's own held-out-domain scores, the gap between Arm B and Arm A is the primary reported quantity.

**vs. Retrieval-style skill matching** — On a request whose correct verification depends on composing several skills rather than retrieving one, retrieval-style matching returns a superficially relevant skill and the construction role produces tasks that execute but check the wrong property, so validity and verifier agreement drop. Our method instead runs the plan, independent review, and execution-verify roles over a provenance-severed library, so rejected plans are caught before construction and the verifier checks the composed contract. We expect retrieval to show acceptable validity but markedly lower discrimination and verifier agreement on composition-heavy requests.

**vs. Agent-from-scratch construction** — On a request where the domain's correctness criteria are idiosyncratic, an agent constructing and checking tasks from scratch tends to accept easy tasks that pass its own self-check, reproducing the easy-task pattern where most solvers score high and ranking reliability collapses. Our method instead constrains construction through the skill library and an independent review role, so tasks are anchored to a verification contract rather than the constructing agent's self-assessment. We expect the from-scratch baseline to show high acceptance but near-zero discrimination, while DITSA trades some acceptance for substantially higher discrimination and split-half reliability.

### What would falsify this idea

If DITSA's contract scores on the held-out domain are uniformly close to the full-library baseline's rather than showing a gap concentrated in domains with provenance leakage, or if the ablation removing independent review produces no drop in verifier agreement, then the claimed domain-invariant verification contract is not being carried by the proposed mechanism and the central claim is wrong.

## References

1. BenchSage: Building Executable Agent Benchmarks from Plain-Language Requests
