# Witnessed-Dependency Gating for Composed Long-Horizon Agent Trajectories

## Motivation

Corpus-first trajectory synthesis scales by composing audited records, but composition operators do not preserve the evidential relations that made each record useful: Web2LongTraj's AnchorStretch inserts topically similar episodes between an early premise and a later dependent step without checking that the premise-to-step relation survives, and ArtifactStitch walks a graph of shared artifacts without checking whether the artifact actually mediates the stitched tasks. The root cause is structural: both operators are defined over surface similarity and artifact co-occurrence, so the dependency edge is an unverified claim produced at composition time rather than a witnessed relation extracted from the source corpus. This gap recurs across long-horizon synthesis pipelines that assemble short grounded records into longer supervision, where no post-composition gate audits whether the assembled trajectory's claimed dependencies are supported by the underlying records.

## Key Insight

A composed trajectory is dependency-sound only if every premise-to-step and artifact-mediation edge it asserts is reconstructible as a witnessed relation in the source-grounded records, so verification must be an edge-witness test over the composition graph rather than a plausibility judgment over the rendered trajectory.

## Method

**What it is.** WDG (Witnessed-Dependency Gate) is a post-composition verifier for Web2LongTraj-style pipelines. Its input is a composed trajectory plus the audited record pool it was built from; its output is a verdict per claimed dependency edge (witnessed / unwitnessed / repairable) and a filtered or repaired trajectory set. It never runs inside AnchorStretch or ArtifactStitch generation.

**Load-bearing assumption (stated explicitly).** WDG assumes that the audited record pool's explicit produced/consumed/precondition fields and normalized identifier strings faithfully encode the real premise-to-step and artifact-mediation dependency structure, so that a deterministic record-field lookup is a sound and complete witness test for claimed edges. This assumption is not stipulated as true: it is measured before the gate is evaluated by a corpus audit (see Phase 0) that reports, on a random sample of 1,000 audited Web2LongTraj records, the fraction exposing machine-parseable `produced`, `consumed`, and `precondition` fields and the parser agreement on those fields, and every witness-rate result is reported stratified by that schema-completeness score. Where the assumption fails (implicit prerequisites omitted from the field, artifact identifiers renamed across records), the gate's verdict reflects schema coverage rather than true dependency, and the human-annotated gold set in the experiment is the external criterion used to separate the two.

**How it works.** Each composed trajectory carries a composition trace emitted by the operators: for AnchorStretch, the triple (premise record p, inserted episode set I, dependent step s); for ArtifactStitch, the triple (record a, record b, shared artifact x). WDG reconstructs the claimed edges from these triples and tests each against the audited pool. Witnesses are typed: a strict witness is record-field plus normalized-identifier equality; a typed-alias witness resolves entity identity through a canonicalization map built from the pool itself (produced/consumed entity co-occurrence, type signatures, quoted-value matching); an implicit-dependency witness is a typed chain of length >1 whose links are each strict or typed-alias witnesses. Severance is checked by comparing the dependent step's stated precondition set before and after insertion, not only by identifier collision.

```pseudocode
INPUT: composed trajectory T, composition trace tau(T), audited record pool P
OUTPUT: verdicts V, accepted set A, repaired set R, rejected set X

# Phase 0: corpus audit (run once, before gating)
# sample 1,000 records uniformly at random from P; for each record parse
# produced / consumed / precondition fields; report schema_completeness(r)
# in {0,1,2,3} = number of parseable fields, and parser agreement on a
# 200-record double-parsed subset. All later rates are stratified by this.

# Phase 1: edge reconstruction (no generation, no LLM)
E_claim = []
for (p, I, s) in tau(T).anchor_stretch:
    E_claim.append(Edge(kind="premise_to_step", src=p, dst=s, inserted=I))
for (a, b, x) in tau(T).artifact_stitch:
    E_claim.append(Edge(kind="artifact_mediation", src=a, dst=b, artifact=x))

# Phase 2: witness extraction from source-grounded records
# Witness = an explicit textual/structural relation in the record itself:
#   premise_to_step: record s contains a reference to p's outcome entity
#     (named artifact, identifier, or quoted value) AND p's outcome is
#     a stated precondition of s's action (matched by the record's own
#     prerequisite/step-order field or explicit anaphoric reference).
#   artifact_mediation: artifact x appears as a produced output in a AND
#     as a consumed input in b, with matching type and identifier string.
# Witness tiers:
#   strict      : exact normalized identifier equality on the record fields
#   typed_alias : identity resolved via canonicalization map C built from P
#                 (produced/consumed co-occurrence, type signature, quoted value)
#   implicit    : typed chain of length 2..max_hops whose links are strict/alias
W = extract_witnesses(P, required_kinds=["produced", "consumed", "precondition"])
C = build_canonicalization_map(P)   # from produced/consumed co-occurrence + type sigs

# Phase 3: edge-witness test
for e in E_claim:
    if e.kind == "premise_to_step":
        w = lookup(W, src=e.src, dst=e.dst)
        if w is None:
            # repair attempt: search P for an audited record r whose
            # produced entity matches e.src's outcome and whose consumed
            # entity matches e.dst's precondition; r must be in P and
            # pass the same machine-output audit as the pool.
            cand = search_witness_record(P, e.src, e.dst, max_hops=3)
            if cand is not None and is_audited(cand):
                V[e] = "repairable"; R.append(replace_span(T, e, cand))
            else:
                V[e] = "unwitnessed"; X.append(T)
        else:
            # inserted episodes must not sever the witness: compare the
            # dependent step's stated precondition set before and after
            # insertion, and check identifier collision with the carrier.
            pre_before = preconditions(e.dst, T_before_insertion)
            pre_after  = preconditions(e.dst, T)
            if (pre_before != pre_after) or any(collides(i, w.carrier) for i in e.inserted):
                V[e] = "unwitnessed"; X.append(T)
            else:
                V[e] = w.tier   # strict | typed_alias | implicit
    if e.kind == "artifact_mediation":
        w = lookup(W, src=e.src, dst=e.dst, artifact=e.artifact)
        V[e] = w.tier if w is not None else "unwitnessed"
        if w is None: X.append(T)

A = [T for T in all_T if all(V[e] in {"strict","typed_alias","implicit"} for e in E_claim(T))]
return V, A, R, X
```

Thresholds are fixed, not learned: `max_hops=3` (a repair may insert at most three witness records, preserving the corpus-first scale budget while not substituting a weaker single-hop relation), identifier matching is exact string equality after normalization for the strict tier and canonicalization-map lookup for the typed-alias tier, and `collides` is exact identifier overlap between an inserted episode's produced/consumed entities and the witness carrier, supplemented by the precondition-set diff. The canonicalization map C is built deterministically from the pool (no LLM), and the implicit tier records a typed chain rather than rejecting it.

**Why this design.** We chose a post-composition edge-witness test over a pre-generation constraint on AnchorStretch/ArtifactStitch because constraining generation would require re-running the operators over the 1.90B-token pool and would couple verification to operator internals, whereas a post-hoc gate leaves the fivefold scaling of Web2LongTraj untouched and makes dependency preservation an auditable property of the output set, accepting the cost that some already-composed trajectories are rejected after the fact. We chose record-field and canonicalization-map matching over an LLM judge because the audited records already contain machine-output-form observations and explicit produced/consumed entities, so a deterministic witness test is reproducible and cannot be gamed by plausible-sounding text; the cost is that genuinely implicit dependencies expressed only in prose will be marked unwitnessed, which is why the implicit tier records typed chains and why the corpus audit reports schema completeness before any gate result is read. We chose bounded multi-hop repair over full re-synthesis because replacing the span with at most three audited witness records preserves the composition trace and keeps the token budget predictable, accepting that some unwitnessed edges cannot be repaired and must be rejected. Unlike AgentTrek's VLM-based evaluator, which judges the correctness of a whole simulated trajectory, WDG makes no correctness claim about task success and instead tests a specific graph-theoretic property — edge witnessability — that a holistic evaluator does not compute.

**Why it measures what we claim.** The fraction of claimed edges with a witnessed verdict measures dependency preservation under composition because it counts edges whose premise-to-step or artifact-mediation relation is literally present in the source-grounded records; this assumes that the record's explicit produced/consumed/precondition fields are a faithful encoding of the task's real dependency structure, and this assumption fails when a record's stated prerequisite omits an implicit dependency or when an artifact identifier is renamed across records, in which case the metric reflects surface identifier overlap rather than true dependency. The precondition-diff plus identifier-collision check measures whether inserted episodes sever the witness because an inserted episode that overwrites the witness carrier's artifact or alters the dependent step's stated preconditions cannot leave the premise-to-step relation intact; this assumes that severance manifests as a precondition-set change or identifier reuse, and it fails when an inserted episode alters the dependent step's precondition without reusing the identifier and without a stated-field change, in which case the check misses the severance. The repair rate measures recoverability because it counts unwitnessed edges for which an audited witness record exists in the pool; this assumes that a bounded multi-hop witness chain is an adequate substitute for the original premise, and it fails when the dependency requires a chain longer than `max_hops`, in which case the repair substitutes a weaker relation than the one claimed. Because these quantities are computed by the gate's own matcher, they are validated against an independent human-annotated dependency-soundness label on a stratified sample of 500 composed trajectories, so that 'unwitnessed' is shown to mean 'unsupported' rather than 'unencoded'.

## Contribution

(1) WDG, a post-composition dependency-graph verifier that reconstructs claimed premise-to-step and artifact-mediation edges from composition traces and tests each against witnesses extracted from the source-grounded audited record pool, with bounded single-record repair. (2) The design principle that dependency preservation in corpus-first trajectory scaling should be enforced as an edge-witness property of the composition graph rather than as a generation-time constraint or a holistic trajectory-quality judgment. (3) An auditable acceptance criterion (witnessed-edge fraction, collision-severed rate, repair rate) that can be reported alongside Web2LongTraj's scale statistics without re-running the synthesis operators.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | Web2LongTraj composed trajectories (stratified sample of 5,000) | Native target of the post-composition gate |
| Corpus audit | 1,000 random audited records; schema-completeness + 200-record double-parse agreement | Grounds the witness-extraction assumption empirically |
| Primary metric | Edge-witness rate after gating, stratified by schema completeness | Directly measures claimed dependency preservation |
| External criterion | Human-annotated dependency-soundness label on 500 stratified composed trajectories | Validates gate verdicts against independent ground truth |
| Baseline | No gate (raw AnchorStretch/ArtifactStitch output) | Tests whether gating adds any signal |
| Baseline | AgentTrek-style VLM trajectory evaluator | Tests edge-level vs holistic correctness judgment |
| Baseline | LLM-judge edge witnessability | Tests deterministic vs plausible-text matching |
| Ablation-of-ours | WDG without precondition-diff / collision check | Isolates the insertion-severance mechanism |
| Ablation-of-ours | WDG strict tier only (no typed-alias, no implicit chain) | Isolates the alias/implicit coverage contribution |
| Downstream | Train agent on WDG-accepted vs ungated trajectories; held-out task success + dependency-following accuracy | Ties gate significance to supervision quality |

### Why this setup validates the claim

The central claim is that a deterministic, post-composition edge-witness test can certify dependency preservation in Web2LongTraj-style composed trajectories without touching the operators' fivefold scaling. The corpus audit runs first and reports the fraction of records that actually expose machine-parseable produced/consumed/precondition fields, so the witness-extraction assumption is measured rather than stipulated, and every witness-rate result is stratified by that schema-completeness score. The ungated baseline establishes the ceiling on apparent scale but leaves the preservation question unanswered, so any gap between it and WDG is exactly the set of edges the operators claimed but did not ground. The AgentTrek-style VLM evaluator tests the sub-claim that holistic trajectory correctness is the wrong object: it should accept plausible-looking compositions that fail the edge test, which is the failure mode WDG is built to catch. The LLM-judge baseline tests the sub-claim that deterministic record-field matching is necessary, since a judge can be satisfied by surface plausibility where identifier and precondition fields disagree. The no-collision ablation isolates the specific mechanism by which inserted episodes sever a witness, and the strict-tier-only ablation isolates how much of the witness rate comes from alias and implicit-chain coverage rather than exact string equality. The 500-trajectory human-annotated dependency-soundness label is the external criterion that separates 'unwitnessed because unsupported' from 'unwitnessed because unencoded', so the primary metric is shown to track real dependency preservation rather than identifier overlap. The downstream training comparison ties the gate's significance to measurable supervision quality rather than only to an internal edge-witness rate.

### Expected outcome and causal chain

**vs. No gate (raw AnchorStretch/ArtifactStitch output)** — On a case where AnchorStretch inserts a topically similar episode between a premise and a later dependent step, the ungated pipeline emits the composed trajectory with the dependency edge implicitly assumed because the operator only checks topical similarity, not record-level produced/consumed linkage. Our method instead reconstructs the premise-to-step edge from the composition trace and looks up an explicit witness in the audited pool, so it flags the edge as unwitnessed or repairable. We expect the ungated set to show a substantial share of claimed edges lacking witnesses, concentrated in long-horizon expansions, while WDG-accepted trajectories show near-complete witness coverage at a modest acceptance cost.

**vs. AgentTrek-style VLM trajectory evaluator** — On a case where an inserted episode overwrites the artifact carrying the witness but the overall trajectory still reads as a coherent task, the VLM evaluator accepts it because it judges whole-trajectory correctness and has no representation of the specific claimed edge. Our method instead performs an exact identifier-collision check and a precondition-set diff between the dependent step before and after insertion, so it marks the edge unwitnessed. We expect the VLM evaluator to accept a large fraction of trajectories that WDG rejects on collision or precondition-diff grounds, with the disagreement concentrated on multi-insertion AnchorStretch cases rather than on short or single-insertion ones.

**vs. LLM-judge edge witnessability** — On a case where a record's prose implies a dependency but its stated prerequisite field omits it, or where an artifact identifier is renamed across records, the LLM judge marks the edge witnessed because the text reads as plausible. Our method instead requires exact normalized identifier equality, canonicalization-map alias resolution, or a typed chain, so it marks the edge unwitnessed unless one of those tiers holds. We expect the judge to show higher apparent witness rates than WDG, with the gap concentrated on renamed-artifact and implicit-prerequisite subsets, while the two agree on records with clean produced/consumed fields; the human-annotated gold set is used to determine which side is correct on those subsets rather than assuming the disagreement favors WDG.

**vs. WDG strict tier only (no typed-alias, no implicit chain)** — On renamed-artifact and implicit-prerequisite subsets, the strict tier marks edges unwitnessed that the full lattice marks witnessed via canonicalization or a typed chain. We expect the strict tier to under-report witness rate on exactly those subsets, and the human-annotated gold set to show that the full lattice's additional witnesses are mostly genuine dependencies rather than spurious matches.

**vs. Downstream training (WDG-accepted vs ungated)** — We expect agents trained on WDG-accepted trajectories to show higher held-out task success and long-horizon dependency-following accuracy than agents trained on ungated trajectories, with the gap largest on long-horizon and multi-insertion subsets.

### What would falsify this idea

If WDG's edge-witness rate is uniformly high across all subsets rather than concentrated where the predicted failure modes occur (long-horizon insertions, renamed artifacts, implicit prerequisites), or if the collision-check ablation shows no difference from full WDG, or if the human-annotated dependency-soundness label shows that WDG's unwitnessed verdicts are mostly genuine dependencies the schema failed to encode rather than spurious edges, then the gate is not detecting the dependency-severance mechanism it claims to detect and the central claim is wrong.

## References

1. Web2LongTraj: Scaling Long-Horizon Agent Trajectories from Natural Web Corpora for Mid-Training
