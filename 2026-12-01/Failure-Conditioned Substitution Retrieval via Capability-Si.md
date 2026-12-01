# Failure-Conditioned Substitution Retrieval via Capability-Signature Equivalence Classes

## Motivation

Agent-oriented skill and tool retrieval systems such as Skill-Venus and ToolGen assume that a single retrieval decision per sub-goal suffices, so when a loaded skill fails an execution check the agent has no principled way to obtain a functionally equivalent alternative — the retrievable action set is not closed under failure substitution. This is structural rather than incidental: Skill-Venus trains its searcher only on queries derived from successful task trajectories, so its query distribution and its notion of relevance carry no signal about which skills can stand in for a failed one, and ToolGen's generative tool-token vocabulary likewise encodes no substitutability relation among tools. The result is that any failure either cascades or forces a restart from the original user request, discarding the execution context that identified the fault.

## Key Insight

If skills are partitioned into equivalence classes by a capability signature that is invariant to implementation details, then a failure-conditioned query restricted to the failed skill's class is guaranteed to return a candidate that satisfies the same sub-goal contract, which makes the retrievable action set closed under substitution without any re-derivation from the original request.

## Method

**What it is.** We present CAGE (Capability-signature Aggregated Graph Equivalence), a substitution layer over Skill-Venus's skill-search meta-skill. Its inputs are the failed skill, the execution trace up to the failure, and the precomputed substitutability graph; its outputs are a re-issued search query, a constrained candidate set, and a selected substitute skill.

**How it works.**

```pseudocode
# Offline: build substitutability graph
for each skill s in library L:
    sig(s) = (normalized input schema, output type,
               side-effect class, precondition set)   # capability signature
    desc(s) = mean-pooled embedding of skill docs + 3 synthesized exemplar calls
for each pair (s, s'):
    edge(s, s') if sig(s) == sig(s')            # equivalence class = connected component
    weight(s, s') = cos(desc(s), desc(s'))       # tie-break within class

# Offline: behavioral conformance probe per class (validates substitutability)
for each equivalence class C (connected component under exact sig match):
    probes = sample 32 input/output pairs from Skill-Venus trajectories whose
             sub-goal matches sig(C) and whose execution trace passes the checker
    for each pair (s, s') in C x C:
        run s and s' on probes; compare outputs (exact match for structured types,
        normalized string match for free text) and side-effect traces
        if disagreement rate > 0.05: remove edge(s, s') from graph
    recompute connected components; classes may split

# Online: failure-triggered substitution loop (inside meta-skill)
while sub_goal not satisfied:
    s = current_loaded_skill
    trace = execute(s, args)
    if execution_check(trace) == PASS: break
    fault = diagnose(trace)                       # returns violated precondition / output-type mismatch
    C = equivalence_class(s) in graph            # substitution-closed candidate set
    q' = compose_query(sub_goal, fault, s)        # failure-conditioned, NOT original request
    ranked = skill_searcher(q', constrained_to=C) # Skill-Venus searcher, masked to C
    s = argmax_{s' in ranked} weight(s, s') * rel(q', s')
    # Post-hoc verification: re-run execution check on substitute
    trace' = execute(s, args)
    if execution_check(trace') == FAIL:
        demote edge(s_prev, s) in graph (set weight to 0, remove from class)
    log (s, fault, q', s') into failure-trajectory buffer

# Train re-retrieval policy on failure trajectories
loss = masked_contrastive(q', positives=substitutes_that_passed,
                          negatives=class_members_that_failed_same_fault)
```

Hyperparameters: equivalence classes are connected components at exact signature match (no threshold); within-class ranking uses cosine weight with temperature 0.1; the failure-trajectory buffer retains the last 50K substitution events; masked contrastive training uses in-class negatives only. Behavioral conformance probes: 32 per class, disagreement threshold 0.05, sampled from Skill-Venus trajectories matching the class signature.

**Why this design.** We chose exact capability-signature matching over a learned similarity threshold because signature equality is the only relation that guarantees the substitute satisfies the same sub-goal contract, accepting the cost that skills with slightly different schemas are never substituted. We chose to condition the query on the diagnosed fault rather than on the original user request because the fault localizes which precondition failed, accepting the cost that fault diagnosis must be a separate, imperfect classifier. We chose to constrain the searcher's candidate set to the equivalence class rather than re-ranking the full library because full-library re-ranking is exactly what Skill-Venus already does and is what produces the non-closure, accepting the cost that a class with a single member yields no substitute and forces a fallback. A domain expert would not describe this as a variant of Skill-Venus or of Gorilla-style descriptor retrieval: Skill-Venus retrieves from the whole library on step-specific queries, and Gorilla retrieves by descriptor nearest-neighbor; neither restricts the candidate set by a structural equivalence relation induced by capability signatures, and neither trains on failure-conditioned queries.

**Why it measures what we claim.** The capability signature measures functional substitutability because exact equality of input schema, output type, side-effect class, and precondition set is assumed to imply that any member satisfies the same sub-goal contract; this assumption fails when two skills share a signature but differ in semantic output (e.g., both return a 'date' but in different calendars), in which case the signature reflects interface compatibility rather than functional equivalence. The behavioral conformance probe measures substitutability because agreement on 32 sampled input/output pairs and side-effect traces is assumed to indicate that class members are behaviorally interchangeable for the sub-goal; this assumption fails when the probe set does not cover the input distribution of the actual failure, in which case the probe reflects agreement on sampled inputs rather than on the failing input. The diagnosed fault measures the violated precondition because the execution checker is assumed to localize failures to a single precondition; this assumption fails when a failure is caused by an interaction of two preconditions, in which case the fault reflects the first-checked precondition rather than the true cause. The within-class cosine weight measures substitutability quality because description embedding proximity is assumed to correlate with behavioral similarity among same-signature skills; this assumption fails when documentation is sparse, in which case the weight reflects lexical overlap rather than behavior.

## Contribution

(1) A substitutability graph over skills built from capability signatures that partitions a skill library into equivalence classes closed under failure substitution, together with a failure-conditioned re-retrieval policy trained on failure trajectories. (2) A design principle showing that closing the retrievable action set under substitution requires constraining retrieval to a structurally defined class rather than improving query formulation over the full library. (3) A failure-trajectory dataset construction procedure that pairs diagnosed faults with successful substitutes to supervise re-retrieval.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Skill-Venus synthesized task trajectories (~100K) | Same distribution the meta-skill is trained on |
| Primary metric | Sub-goal recovery rate after injected failure | Directly measures substitution success |
| Baseline | Skill-Venus searcher (unconstrained re-query) | Tests whether class constraint matters |
| Baseline | Gorilla-style descriptor nearest-neighbor | Tests whether signature structure beats embedding retrieval |
| Baseline | Full-library re-ranking on fault-conditioned query | Isolates effect of conditioning vs constraint |
| Ablation-of-ours | CAGE with query conditioned on original request | Isolates fault-conditioned query contribution |
| Ablation-of-ours | CAGE without behavioral conformance probes (exact-signature only) | Isolates effect of behavioral validation |
| Ablation-of-ours | CAGE with post-hoc verification disabled | Isolates effect of online edge demotion |
| Diagnostic metric | False-positive rate of signature equality vs behavioral substitutability | Measures how often interface match implies behavior match |
| Diagnostic metric | Fraction of failures eligible for substitution (multi-member class) | Quantifies applicability of the method |

### Why this setup validates the claim

The central claim is that substituting within a capability-signature equivalence class, on a fault-conditioned query, recovers sub-goals that unconstrained retrieval cannot. The Skill-Venus searcher baseline tests the constraint sub-claim: if it already lands on a substitutable skill when re-queried, the equivalence-class restriction adds nothing. The Gorilla-style descriptor baseline tests the structural sub-claim: if embedding nearest-neighbor alone matches signature-class restriction, the signature graph is redundant. The full-library fault-conditioned baseline disentangles conditioning from constraining — it gets the better query but not the closure guarantee, so any gap between it and CAGE isolates the graph's contribution. The ablation (original-request conditioning inside the class) isolates the fault signal. The ablation without behavioral conformance probes isolates the contribution of validating substitutability rather than assuming it from exact signature match. The ablation with post-hoc verification disabled isolates the effect of online edge demotion. The diagnostic metrics measure the load-bearing assumption directly: the false-positive rate of signature equality vs behavioral substitutability quantifies how often interface match implies behavior match, and the fraction of failures eligible for substitution quantifies how often the method can even apply. Sub-goal recovery rate after injected failure is the right metric because the claim is specifically about recovering from a diagnosed fault, not about average retrieval quality on clean requests; a metric aggregated over all queries would dilute exactly the effect we predict.

### Expected outcome and causal chain

**vs. Skill-Venus searcher (unconstrained re-query)** — On a case where a skill fails because a precondition (e.g., required auth token) is violated, the baseline re-queries the whole library and returns a semantically similar skill that shares the same violated precondition, because it has no structural notion of which candidates are contract-compatible. Our method instead restricts candidates to the signature equivalence class and conditions the query on the diagnosed precondition fault, so we expect a clear recovery-rate gap concentrated on multi-member-class failure cases and near-parity on single-member classes where no substitute exists.

**vs. Gorilla-style descriptor nearest-neighbor** — On a case where two skills share an input schema and output type but differ in side-effect class (one writes, one reads), descriptor proximity ranks them adjacently, so the baseline substitutes a read-only skill for a write sub-goal and the sub-goal silently fails the execution check. Our method excludes it by signature mismatch before ranking, so we expect the gap to appear specifically on side-effect-mismatched pairs and to vanish on pairs where signatures already agree, confirming the graph rather than embedding quality drives the gain.

**vs. Full-library fault-conditioned re-ranking** — On a case where the fault is localized but the library contains a superficially matching skill outside the true class, the baseline's unconstrained ranking picks it and produces an output-type mismatch downstream, because conditioning improves the query but does not enforce closure. Our method's class mask removes it, so we expect a modest but consistent gap on cases with near-miss distractors and parity where no distractors exist — the signature of constraint doing work rather than query quality.

**vs. CAGE without behavioral conformance probes (exact-signature only)** — On a case where two skills share the same four-field signature but differ in output semantics (e.g., date in different calendars), the exact-signature-only variant admits the edge and substitutes the semantically wrong skill, causing a downstream failure. Our method's behavioral probes remove that edge offline, so we expect a recovery-rate gap concentrated on signature-equal but behaviorally-different pairs, and near-parity on pairs where behavior agrees.

**vs. CAGE with post-hoc verification disabled** — On a case where a substitute passes the initial class mask but fails the execution check, the disabled variant keeps the edge and may repeatedly select the same failing substitute, while our method demotes the edge after one failure and selects an alternative. We expect a gap on cases where the first-ranked substitute fails, with our method recovering faster (fewer repeated failures).

### What would falsify this idea

If CAGE's recovery gain over the full-library fault-conditioned baseline is uniform across subsets rather than concentrated on cases with multi-member equivalence classes and near-miss distractors, then the equivalence-class constraint is not the causal mechanism and the central claim is wrong. Likewise, if the original-request ablation matches CAGE, fault-conditioned querying contributes nothing and the design rationale collapses. If the behavioral conformance probes do not reduce the false-positive rate of signature equality vs behavioral substitutability, then the load-bearing assumption remains unvalidated and the method's closure guarantee is vacuous.

## References

1. Skill-Venus: Towards Agent-Oriented Skill Search
