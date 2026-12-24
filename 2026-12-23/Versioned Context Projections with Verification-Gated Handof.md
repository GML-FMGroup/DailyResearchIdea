# Versioned Context Projections with Verification-Gated Handoff for Hybrid Cloud-Edge LLM Inference

## Motivation

Hybrid cloud-edge serving systems such as WorkX and SpecEdge switch between on-device and cloud models by transferring model-specific working contexts, but neither establishes a verifiable closure property over the shared execution history: WorkX selects a model per turn and updates contexts incrementally under different token budgets without checking that the migrated state remains semantically valid on the receiving tier, and SpecEdge exchanges only token outputs while assuming the server side can reconstruct a consistent draft state. Structurally, this gap arises because each tier's context is an unversioned, budget-dependent truncation of a shared history, so there is no cross-tier invariant that a handoff preserves task-state equivalence; repeated handoffs therefore accumulate silent divergence that hybrid-versus-cloud-only comparisons cannot attribute to the switching mechanism. Sim-LLM's KV-reuse optimization at the edge compounds this, since reused caches are not tied to any shared history version.

## Key Insight

If every tier's working context is a versioned, content-addressed projection of one shared execution history and each handoff must pass a digest-and-divergence gate before committing, then semantic equivalence of task state across tiers becomes a checkable invariant rather than an unstated assumption, so cost and privacy differences between hybrid and cloud-only runs are attributable to the switching mechanism itself.

## Method

**What it is.** VCP-Gate (Versioned Context Projection with Verification-Gated Handoff) is a cross-tier state-consistency layer for hybrid cloud-edge LLM agents. Its inputs are the shared execution history H (append-only log of turns, tool calls, and artifact references), the two tiers' model-specific working contexts, and each tier's token budget B_t; its outputs are content-addressed context projections P_t, a per-handoff verification verdict (commit or reject with a repair action), and an auditable handoff ledger.

**Load-bearing assumption (stated explicitly).** The gate's equality test certifies that the receiving tier can continue the task identically only if the structured surface it digests — open tool preconditions, artifact references, and structured plan steps — is a sufficient statistic for task-state equivalence. This assumption fails when task-relevant state lives in free-text prose constraints (e.g., a constraint stated in an observation that no precondition extractor flags) or in unlogged side effects of tool calls; in those cases digest equality reflects agreement between two lossy extractions rather than between two states. To keep this assumption checkable rather than asserted, the digest is computed over the full retained unit set (content-addressed unit IDs plus a normalized rendering), not only over extracted fields, and every unit dropped by truncation is recorded as an explicit ledgered divergence.

**How it works.**

```pseudocode
# Shared state
H = append_only_history()            # entries: (turn_id, role, content, tool_call, artifact_ref)
ledger = []                          # committed handoff records

function project(H, model_t, B_t, pin=set()):
    # Deterministic, budget-bounded projection of shared history
    units = segment(H)               # turn + tool-call + artifact-ref units; each unit gets a
                                     # content-addressed unit_id = sha256(normalized_rendering(unit))
    keep  = select_units(units, model_t, B_t, pin)   # priority: pinned preconditions > open tool
                                     # preconditions > artifact refs > recent turns
    dropped = units - keep           # explicit, ledgered divergence set
    P = canonicalize(keep, model_t)  # fixed serialization per model family
    return P, sha256(P), dropped

function state_digest(P, model_t):
    # Digest over the full retained unit set, not only extracted fields
    return sha256(canonical_json({
        'retained_unit_ids': sorted(unit_id(u) for u in P.units),
        'normalized_rendering': sha256(normalize(P.units)),   # tier-agnostic normalization
        'open_preconditions': extract_tool_preconditions(P),
        'artifact_refs':     extract_artifact_refs(P),
        'reasoning_state':   extract_structured_plan(P),   # plan/step list, not free text
        'model_family':      model_t.family
    }))

function verify_handoff(P_src, P_dst, B_dst, tau, dropped_dst):
    d_src = state_digest(P_src, src_tier.model)
    d_dst = state_digest(P_dst, dst_tier.model)
    # Bounded divergence check: re-derive projections from H and compare
    div = divergence(P_src, P_dst, H)   # set-symmetric-difference over retained unit IDs,
                                        # preconditions/refs + plan edit distance
    # Any unit dropped by truncation is an explicit divergence, never silent
    if dropped_dst and not all(u in pin_set(P_src) for u in dropped_dst):
        div = div + len(dropped_dst)
    if d_src == d_dst and div <= tau:
        return COMMIT
    # Repair: re-project at dst budget with preconditions pinned
    P_dst2, _, dropped2 = project(H, dst_tier.model, B_dst, pin=extract_tool_preconditions(P_src))
    if state_digest(P_dst2, dst_tier.model) == d_src:
        return COMMIT_WITH_REPAIR(P_dst2, dropped2)
    # If repair still drops units, log an unverified continuation flag rather than a silent commit
    return REJECT(reason=div, dropped=dropped_dst)

function handoff(H, src_tier, dst_tier, B_dst, tau):
    P_src, _, _ = project(H, src_tier.model, src_tier.budget)
    P_dst, _, dropped_dst = project(H, dst_tier.model, B_dst)
    verdict = verify_handoff(P_src, P_dst, B_dst, tau, dropped_dst)
    if verdict is COMMIT or COMMIT_WITH_REPAIR:
        ledger.append((H.version, d_src, d_dst, div, verdict, dropped_dst))
        return P_dst
    else:
        # escalate to cloud tier without switching state
        return P_src
```

Hyperparameters: `tau` (divergence threshold, default 0 = exact precondition/artifact/retained-unit match, plan edit distance allowed up to 1 step); `B_t` per-tier token budget; `pin` set of open tool preconditions that must survive projection; digest granularity = content-addressed unit IDs over the full retained set plus structured plan steps and artifact IDs (not raw token strings). Each committed handoff appends `(H.version, d_src, d_dst, div, verdict, dropped_dst)` to the ledger, so repeated handoffs compose: the next handoff's source digest must equal the last committed destination digest for the same history version, closing the loop across multiple switches. Any unit dropped by truncation is recorded in `dropped_dst` and counted in `div`; a dropped unit that is not in the pinned set forces a repair or a logged unverified-continuation flag rather than a silent commit.

**Why this design.** We chose content-addressed digests over raw context equality because the two tiers use different tokenizers and quantization levels (WorkX's mixed-precision and speculative decoding), so byte-level equality is unattainable and would reject every legitimate handoff; accepting that hashes certify only the semantic surface (preconditions, artifact refs, plan steps) rather than full token content, which is the cost of making the invariant checkable at all. We chose a bounded divergence check with a repair path over a hard reject because a strict gate on a small edge budget would starve hybrid runs and collapse them to cloud-only behavior; the trade-off is that repair re-projection can exceed the destination budget, which we bound by pinning preconditions and dropping lowest-priority units. We chose an append-only ledger over per-handoff stateless checks because the motivation requires composition across repeated handoffs — without the ledger, a sequence of individually passing handoffs can still drift; the cost is O(handoffs) storage and digest recomputation. This is not a variant of SpecEdge's token-exchange speculative decoding or Sim-LLM's KV-reuse: those transfer or reuse model state, whereas VCP-Gate verifies that the *shared history projection* is equivalent before any state transfer commits, and it is not a router like WorkX's turn-level model selector because the gate can reject or repair a switch rather than merely choose a model.

**Why it measures what we claim.** The digest equality `d_src == d_dst` measures task-state equivalence across tiers because we assume the retained unit set plus the structured plan, open tool preconditions, and artifact references are a sufficient statistic for what the receiving tier needs to continue the task; this assumption fails when the receiving model's reasoning depends on free-text context that the structured surface omits (e.g., a subtle constraint stated in prose), in which case digest equality reflects surface agreement rather than true semantic equivalence. The divergence quantity `div` measures bounded cross-tier drift because we assume set-symmetric-difference over retained unit IDs, preconditions/refs plus plan edit distance is monotone in the semantic gap introduced by budget truncation; this assumption fails when truncation removes a unit that is not in the precondition set but changes plan feasibility, in which case `div` under-reports divergence. The ledger's chained digest check measures closure over repeated handoffs because we assume each committed destination digest is a faithful checkpoint of the shared history version; this assumption fails when a tier mutates state outside the projection (e.g., a tool call with side effects not logged to H), in which case the chain certifies consistency of an incomplete history. The commit/reject verdict measures attribution of hybrid gains to the switching mechanism because we assume holding the gate fixed across hybrid and cloud-only runs isolates the switching contribution; this assumption fails when rejection forces cloud fallback that changes the cost profile, in which case the verdict reflects routing rather than state consistency.

## Contribution

(1) VCP-Gate, a cross-tier state-consistency layer that represents each tier's working context as a versioned, content-addressed projection of a shared execution history and enforces a verification gate (digest equality plus bounded divergence check with repair) before any on-device/cloud handoff commits, with an append-only handoff ledger that composes the invariant across repeated switches. (2) A design principle for attributing hybrid-inference gains: holding the gate fixed across hybrid and cloud-only runs yields a per-handoff audit trail that separates state-consistency failures from routing or simulation effects, operationalized as rejection rate, repair rate, and divergence at commit. (3) An open handoff-ledger format and digest specification for structured plan/precondition/artifact surfaces that can be attached to existing hybrid serving stacks.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Multi-turn agent tasks with tool calls and artifacts | Exercises preconditions, artifact refs, and plan state |
| Primary metric | Task success rate under fixed token budget | Directly measures whether state survives handoffs |
| Baseline | Cloud-only inference | Isolates value of hybrid switching |
| Baseline | Unverified projection switching | Tests whether verification gate adds value |
| Baseline | Stateless per-handoff digest check | Tests whether ledger composition matters |
| Ablation-of-ours | VCP-Gate without ledger chaining | Isolates closure across repeated handoffs |
| Ablation-of-ours | VCP-Gate with extractor-only digest (no retained-unit IDs) | Isolates the sufficiency-assumption repair |
| Diagnostic metric | Digest false-accept rate under injected free-text constraints | Measures coverage of the structured surface |
| Diagnostic metric | Gate overhead (digest latency, ledger bytes per handoff) | Checks practical cost of verification |

### Why this setup validates the claim

The central claim is that VCP-Gate makes cross-tier context handoffs semantically safe enough that hybrid inference preserves task success while retaining its cost and latency advantages. The dataset must therefore contain multi-turn tasks whose continuation depends on open tool preconditions, artifact references, and structured plan state, since those are exactly the surfaces the digest certifies. Cloud-only inference tests the sub-claim that hybrid switching, not merely stronger cloud capability, drives the result; unverified projection switching tests whether the verification gate itself contributes beyond naive re-projection; the stateless digest baseline tests whether chaining across repeated handoffs matters rather than isolated checks. The ablation removes ledger composition, so any gap between it and full VCP-Gate is attributable to closure over handoff sequences. The extractor-only-digest ablation removes retained-unit IDs from the digest, so any gap between it and full VCP-Gate is attributable to the sufficiency-assumption repair rather than to the gate itself. Task success under a fixed token budget is the right primary metric because it detects the predicted failure mode—state loss at the handoff—rather than measuring proxy quantities that could improve while the task still fails. The false-accept diagnostic injects free-text constraints that the structured surface omits and reports the fraction of handoffs the gate commits despite a behavioral mismatch, giving a measured coverage bound rather than an asserted sufficiency claim.

### Expected outcome and causal chain

**vs. Cloud-only inference** — On a case where a long-horizon task exceeds the edge budget and requires several tier switches, cloud-only inference succeeds but pays full cloud cost and latency on every turn. Our method instead commits verified projections at each switch, so the edge tier handles the budget-feasible portions and the cloud tier receives a certified state digest rather than a re-derived context. We expect task success parity with cloud-only on these tasks, with the observable signal concentrated in reduced cloud token consumption and lower inter-token latency on switch-heavy subsets, and near-parity on cloud-trivial subsets.

**vs. Unverified projection switching** — On a case where the destination budget truncates a unit that carries an open tool precondition, unverified switching drops that precondition silently, and the receiving tier issues a malformed or redundant tool call. Our method instead detects the divergence through the state digest, repairs by re-projecting with preconditions pinned, and commits only after the digest matches. We expect a noticeable success-rate gap on precondition-heavy tasks and parity on tasks whose state is dominated by recent turns, which is the signature of the predicted failure mode rather than a uniform gain.

**vs. Stateless per-handoff digest check** — On a case where each individual handoff passes its digest check but a sequence of switches accumulates small plan edits, the stateless baseline certifies each step locally and lets drift compound until the final task fails. Our method instead requires the next handoff's source digest to equal the last committed destination digest for the same history version, so drift is caught at the step that introduced it. We expect the gap to grow with the number of handoffs per task, appearing on long-switch sequences and vanishing on single-switch tasks.

**vs. VCP-Gate with extractor-only digest** — On a case where a free-text constraint is dropped by truncation but no precondition extractor flags it, the extractor-only digest matches on both sides and commits a state that has lost the constraint. Our method instead digests the full retained unit set, so the dropped unit appears in `dropped_dst` and forces a repair or an unverified-continuation flag. We expect the gap to concentrate on tasks with injected prose constraints and to vanish on tasks whose state is fully captured by preconditions, artifact refs, and plan steps.

### What would falsify this idea

If VCP-Gate's advantage over unverified switching and the stateless baseline is uniform across all task subsets rather than concentrated on precondition-heavy and long-switch-sequence tasks, the claimed causal mechanism is wrong. Equally, if the ledger-free ablation matches full VCP-Gate on multi-handoff tasks, then closure across repeated handoffs is not doing the work we claim; and if the extractor-only-digest ablation matches full VCP-Gate on prose-constraint tasks, then the retained-unit digest is not repairing the sufficiency assumption.

## References

1. WorkX: A Privacy-first and Cost-efficient AI Assistant
