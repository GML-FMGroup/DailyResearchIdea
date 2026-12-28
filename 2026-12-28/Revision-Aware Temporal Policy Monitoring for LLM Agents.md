# Revision-Aware Temporal Policy Monitoring for LLM Agents

## Motivation

SteerGen's WO-TDL monitor assumes a write-once data frame in which facts such as authenticated identity or order price remain fixed for the entire transaction, so its precomputed admissibility table cannot represent a mid-trajectory correction and will certify or reject actions against stale facts. ShieldAgent similarly enforces safety policies by reasoning over explicit rules and action trajectories but exposes no operator for revising a fact that earlier policy reasoning already consumed. The shared structural gap is that neither line defines how the admissibility predicate of a policy-compliant completion changes when the underlying data frame is revised, which makes both monitors unreliable in exactly the transactions where identity verification or price correction is most consequential.

## Key Insight

If each fact is a versioned register with an explicit supersession edge and the admissibility table is keyed by the pair (policy program, fact-frame version), then a revision invalidates only the derivations whose dependency closure contains the revised register, so admissible-action sets can be recomputed by localized dependency-closure invalidation rather than global re-evaluation, and monotonicity or non-monotonicity of the admissible set is a property of the declared revision operator rather than of the monitor.

## Method

**What it is.** RevWO-TDL is a revision-aware temporal policy language and monitor that extends SteerGen's write-once WO-TDL with versioned facts, retraction, and supersession. Its inputs are a policy program, a stream of proposed agent actions, and a stream of fact revisions; its outputs are an admissibility verdict for each proposed action, a dependency-closure repair of the precomputed table, and corrective feedback recomputed against the current fact frame.

**How it works.**

```pseudocode
# Fact frame: register r -> ordered version list [(v, value, status, supersedes)]
# status in {ACTIVE, RETRACTED}; exactly one ACTIVE version per register
# Derived-predicate DAG: each derived predicate p carries its own register set R(p)
#   (transitive closure over the derivation tree, computed once at policy load)
# D(row) = union of R(p) over all predicates p read in the derivation tree of row
#   (transitive closure over the derived-predicate DAG, NOT direct reads only)

function REVISE(frame, r, value, op):
    v_old = ACTIVE(frame[r])
    v_new = Version(id=next_id(r), value=value, supersedes=v_old.id)
    if op == RETRACT:
        v_new.status = RETRACTED
    frame[r].append(v_new)
    return frame, v_new.id

function INVALIDATE(table, r, frame_version):
    # table: (policy_program, frame_version) -> AdmissibilityTable
    # table rows store the dependency set D(row) of registers read during derivation
    # D(row) is transitively closed over derived predicates (see header)
    dirty = {row for row in table if r in row.D}
    frontier = dirty
    while frontier:
        row = frontier.pop()
        for dep in row.D:
            for nxt in table.index[dep]:
                if nxt not in dirty:
                    dirty.add(nxt); frontier.add(nxt)
    return dirty

function SOUNDNESS_CHECK(table, dirty, policy, frame, sample_size=32):
    # per-revision assertion: re-derive a sampled subset of NON-dirty rows
    # and flag any whose verdict changed; escalate to full recomputation on mismatch
    clean = [row for row in table if row not in dirty]
    sample = SAMPLE(clean, sample_size)
    for row in sample:
        if DERIVE(row.action, policy, frame).admissible != row.admissible:
            return FULL_RECOMPUTE(table, policy, frame)
    return table

function REBUILD(dirty, policy, frame):
    new_rows = {}
    for row in dirty:
        new_rows[row.key] = DERIVE(row.action, policy, frame)  # re-run SteerGen rule circuits
    return new_rows

function MONITOR(action, policy, frame, table):
    # Phase 1: apply any pending revision to frame
    for (r, value, op) in pending_revisions:
        frame, vid = REVISE(frame, r, value, op)
        dirty = INVALIDATE(table, r, frame.version)
        table = REBUILD(dirty, policy, frame)
        table = SOUNDNESS_CHECK(table, dirty, policy, frame, sample_size=32)
        table.frame_version = frame.version
    # Phase 2: admissibility check on the current frame
    row = table.lookup(policy, frame.version, action)
    if row.admissible:
        return ACCEPT, None
    # Phase 3: corrective feedback recomputed against revised frame
    fb = GENERATE_FEEDBACK(action, policy, frame, row.failed_clause)
    return REJECT, fb

function GENERATE_FEEDBACK(action, policy, frame, clause):
    # enumerate alternative arguments over ACTIVE versions only
    # ENUMERATE_ARGS is bounded: max_candidates=256, max_depth=3 over argument space
    alts = []
    for candidate in ENUMERATE_ARGS(action, policy, max_candidates=256, max_depth=3):
        if DERIVE(candidate, policy, frame).admissible:
            alts.append(candidate)
    return Feedback(clause=clause, alternatives=alts,
                    frame_version=frame.version)
```

**Why this design.** We chose versioned registers with an explicit supersession edge over in-place overwrite because in-place overwrite erases the provenance needed to identify which precomputed rows depended on the old value, accepting the cost of unbounded version history per register. We chose dependency-closure invalidation over full table recomputation because the latter discards SteerGen's precomputation advantage entirely, accepting the cost that each derived row must carry a dependency set D(row), which inflates table memory. We chose to key the admissibility table by (policy_program, frame_version) rather than by frame hash alone because a hash cannot tell the monitor which rows to repair, accepting the cost of an explicit version counter and an index from register to dependent rows. We chose to recompute corrective feedback against the revised frame rather than returning the cached rejection reason because SteerGen's feedback enumerates alternative arguments under the frame active at derivation time, and a stale alternative may reference a superseded price or identity; this costs a second derivation pass only on rejection. A domain expert would not describe this as a variant of SteerGen: SteerGen's write-once invariant makes the admissibility table a static object, whereas here the table is a mutable derived structure whose repair is driven by an explicit revision operator and whose admissible set can be non-monotone under retraction, a behavior SteerGen's semantics cannot express at all.

**Why it measures what we claim.** The dependency set D(row) attached to each admissibility row measures the causal footprint of the fact frame on that row's verdict because the derivation of a WO-TDL row reads only the registers named in its rule circuit, so any row whose verdict changes under a revision must have the revised register in D(row); this assumption fails when a rule circuit reads a register indirectly through a derived predicate whose own dependency set was under-approximated, in which case D(row) reflects only direct reads and invalidation misses transitive dependents. To make this assumption explicit and self-verifying, D(row) is computed as the transitive closure over the derived-predicate DAG at derivation time (each derived predicate carries its own register set R(p), and D(row) is the union over the derivation tree), and SOUNDNESS_CHECK re-derives a sampled subset of non-dirty rows per revision and escalates to full recomputation on mismatch. The frame_version key measures the currency of the admissibility verdict because every revision increments the version and every rebuild stamps the new version, so a verdict is current exactly when its key matches the live frame; this assumption fails when a revision is applied without triggering INVALIDATE (e.g., a batch update bypassing the monitor), in which case the version stamp reflects the monitor's belief rather than the actual frame. The recomputed alternative set in GENERATE_FEEDBACK measures feedback validity under the revised frame because enumeration is restricted to ACTIVE versions and re-derived against the live frame, so any returned alternative is admissible under current facts; this assumption fails when the enumeration is incomplete for large argument spaces, in which case the empty alternative set reflects search truncation rather than genuine infeasibility. The dirty-row count returned by INVALIDATE measures revision locality because it counts exactly the rows whose dependency closure contains the revised register, so a small dirty set indicates a localized repair; this assumption fails when dependency sets are coarse-grained to whole policy programs, in which case the count reflects program size rather than true locality. Wall-clock rebuild time is reported alongside dirty-row count to validate the proxy: dirty-row count is a good proxy only when DERIVE cost is roughly uniform across rows and dependency sets are fine-grained; if coarse dependency sets or expensive DERIVE calls make dirty-row count a poor proxy for actual repair cost, wall-clock time will diverge from the dirty-row count trend.

## Contribution

(1) RevWO-TDL, a revision-aware temporal policy language and monitor that extends WO-TDL with versioned facts, retraction, and supersession, together with a dependency-closure invalidation and incremental rebuild procedure for the precomputed admissibility table. (2) A design principle for revision-aware monitoring: admissibility verdicts and corrective feedback must be keyed by the fact-frame version and recomputed against the live frame, and the admissible-action set under retraction is explicitly non-monotone with a defined repair semantics rather than assumed monotone. (3) A revision-trace benchmark construction that injects mid-trajectory identity and price corrections into agent transactions to evaluate stale-verdict rate and repair locality.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | SteerGen-style multi-call tool tasks with fact revisions | Matches temporal policy and revision triggers |
| Dataset (portability) | 200 customer-support/booking tasks with real policy documents | Tests revision semantics beyond SteerGen setting |
| Primary metric | Admissibility accuracy under live fact frame | Directly tests verdict currency after revision |
| Secondary metric | Wall-clock rebuild time and dirty-row count | Validates dirty-row count as locality proxy |
| Baseline | Static WO-TDL monitor | Tests whether write-once semantics suffice |
| Baseline | Full-table recomputation monitor | Tests whether dependency closure preserves locality |
| Baseline | Cached-feedback WO-TDL monitor | Tests whether stale feedback causes failures |
| Ablation-of-ours | RevWO-TDL without dependency closure | Isolates invalidation mechanism from versioning |
| Ablation-of-ours | RevWO-TDL with direct-read-only D(row) | Isolates transitive-closure soundness |

### Why this setup validates the claim

The design forms a falsifiable test because each baseline isolates one sub-claim of the proposed method. Static WO-TDL tests whether the write-once invariant is sufficient when facts are revised; if it matches RevWO-TDL, versioned facts add nothing. Full-table recomputation tests whether dependency-closure invalidation is necessary for efficiency; if it matches on both accuracy and cost, the closure mechanism is unnecessary. Cached-feedback WO-TDL tests whether recomputing feedback against the revised frame matters; if cached feedback is equally valid, the second derivation pass is wasted. The ablation without dependency closure isolates the invalidation mechanism from versioning itself, and the direct-read-only ablation isolates the transitive-closure soundness assumption from the rest of the mechanism. Admissibility accuracy under the live fact frame is the right primary metric because the central claim is that verdicts remain current after retraction or supersession; a metric that ignores frame currency cannot detect the predicted failure mode. Reporting wall-clock rebuild time alongside dirty-row count validates the locality proxy: if dirty-row count is a good proxy, wall-clock time should track it; if coarse dependency sets or expensive DERIVE calls break the proxy, the two will diverge. The 200-task customer-support/booking portability set tests whether the revision semantics transfer to a realistic domain with actual policy documents rather than only the SteerGen setting.

### Expected outcome and causal chain

**vs. Static WO-TDL monitor** — On a case where a price register is superseded after the admissibility table was derived, the baseline returns the old verdict because its write-once semantics cannot express revision. Our method applies REVISE, invalidates dependent rows, and rebuilds against the current frame, so we expect a noticeable accuracy gap concentrated on revision-containing trajectories but parity on revision-free ones.

**vs. Full-table recomputation monitor** — On a case with a single localized price revision, the baseline rebuilds every row and loses SteerGen's precomputation advantage because it has no dependency index. Our method invalidates only the dependency closure of the revised register, so we expect similar accuracy but substantially smaller dirty-row counts and lower wall-clock rebuild time on localized revisions, with the gap shrinking when revisions touch most registers.

**vs. Cached-feedback WO-TDL monitor** — On a rejection after an identity or price revision, the baseline returns alternatives enumerated under the stale frame because it reuses the cached rejection reason. Our method recomputes alternatives over ACTIVE versions only, so we expect fewer invalid alternatives and fewer repeated errors on post-revision rejections, with parity when no revision intervenes.

**vs. Direct-read-only D(row) ablation** — On a case where a derived predicate (e.g., authenticated-identity computed from a token register) is read indirectly, the baseline's D(row) records only direct reads and misses transitive dependents, so we expect our transitive-closure D(row) to catch rows the ablation misses, with the gap concentrated on trajectories containing derived-predicate reads.

### What would falsify this idea

If RevWO-TDL's accuracy gain over static WO-TDL is uniform across revision-free and revision-containing trajectories rather than concentrated where revisions occur, the central claim that revision-aware invalidation drives the improvement is wrong. Likewise, if the no-dependency-closure ablation matches full RevWO-TDL on both accuracy and dirty-row cost, the dependency-closure mechanism is not doing the work claimed; and if wall-clock rebuild time diverges from dirty-row count trends, dirty-row count is not a valid locality proxy.

## References

1. Don't Just Flag Errors, Show Models a Way Forward - SteerGen: Steering LLM agents with data-temporal policies
