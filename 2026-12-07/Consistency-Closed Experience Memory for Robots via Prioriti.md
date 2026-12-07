# Consistency-Closed Experience Memory for Robots via Prioritized Default Revision

## Motivation

Experience-memory systems for robot learning, such as SnowBall (Robots Should Not Start Over), revise conditional cases locally from execution feedback but impose no global closure condition, so a memory agent can simultaneously retain two cases whose applicability conditions conflict on the same scene. Because the frozen VLM queries the case base as a whole and cannot adjudicate which of two contradictory retrieved cases is authoritative, the recursive loop can amplify rather than correct a bad revision. This is the same structural failure that recurs across experience-reuse trees: Primitive Prompt Learning accumulates prompts from old skills without a retirement rule, and EgoBridge aligns latent spaces without tracking which source-domain evidence has been superseded. The root cause is that revision is treated as an append/overwrite operation on individual records rather than as belief revision over a jointly constrained knowledge base.

## Key Insight

If every conditional case carries provenance and a default-logic priority, feedback-driven revision can be made a globally closed operator in which a new case may only enter the base when it is consistent with all retained non-retired evidence, so the frozen VLM is never queried against a contradictory case base.

## Method

**What it is.** CCEM (Consistency-Closed Experience Memory) is a memory agent that ingests execution records from a frozen-VLM robot loop and outputs a *globally consistent* case base: a set of conditional cases, each annotated with provenance, priority, and a retirement status, such that no two active cases have overlapping applicability conditions with conflicting action prescriptions. The frozen VLM queries only this closed base. **Load-bearing assumption (stated explicitly):** the frozen VLM's action choice is monotone in the consistency of its retrieved context — i.e., removing contradictory cases and annotating provenance/priority actually changes what the VLM does, so that a globally consistent case base yields better actions than a locally revised one. To make this assumption testable rather than assumed, QUERY performs deterministic arbitration in the memory agent (not in the VLM): for any overlapping applicability region, exactly one active case is passed to the VLM, and a calibration check verifies the VLM's action is invariant to the presence of retired cases in context.

**How it works.**

```pseudocode
# Inputs: execution record r = (scene s, action a, outcome o in {success, failure}, measurements m)
# State: case base B = {(c_i, prov_i, prio_i, retired_i)}
# Output: revised B' with closure audit log

1. EXTRACT(r) -> candidate case c* = (applies_if(s), do(a), support=prov_r)
   provenance prov_r = (episode_id, timestamp, measurement_ids, outcome)
   applies_if(s) is a conjunction of scene predicates (object identity, spatial relation, required measurement ids)

2. PRIORITY(c*) = 1 if o == success else 0.5      # successes outrank failures as defaults

3. CONFLICT_SCAN(c*, B):
     C = { c_i in B : NOT retired_i AND OVERLAP(applies_if(c*), applies_if(c_i))
                     AND CONFLICT(do(c*), do(c_i)) }
     # CONFLICT is precondition-aware: two cases conflict if their action verbs mismatch
     # OR if they share an action verb but require incompatible measurement sets
     # (i.e., the measurement_ids in applies_if are not jointly satisfiable)

4. REVISION_OPERATOR(c*, C, B):
     if C is empty:
         B <- B union {(c*, prov_r, PRIORITY(c*), False)}
     else:
         # prioritized default logic: higher priority survives; ties broken by recency
         loser = argmin_{c in C union {c*}} (prio_c, -timestamp_c)
         if loser == c*:
             B <- B union {(c*, prov_r, PRIORITY(c*), retired=True)}   # recorded, not active
         else:
             B <- (B \\ {loser}) union {(loser, prov_loser, prio_loser, retired=True)}
                  union {(c*, prov_r, PRIORITY(c*), False)}

5. MONOTONICITY_AUDIT(B):
     for each pair (c_i, c_j) in active B with OVERLAP(applies_if) and CONFLICT(do):
         FLAG pair; revert most recent revision; log audit entry
     return B if no flags else B_reverted

6. QUERY(frozen VLM, scene s, B):
     # Deterministic arbitration in the memory agent, not in the VLM:
     # retrieve active cases whose applies_if(s) holds;
     # if multiple active cases overlap on s, select exactly ONE by (prio, -timestamp)
     # and pass only that case to the VLM, together with its provenance and priority.
     # Retired cases are never passed to the VLM.
     return VLM(s, selected_case, selected_case.prov, selected_case.prio)

7. CALIBRATION_CHECK(B, s, selected_case):
     # Verify the VLM's action is invariant to the presence of retired cases in context:
     # run VLM(s, selected_case) and VLM(s, selected_case + retired_cases_in_s)
     # if action differs, log a calibration failure and fall back to the single-case query
```

Hyperparameters: priority gap success/failure = 0.5; conflict threshold on action-prescription distance = exact symbolic mismatch on the action verb plus object binding, OR incompatible required-measurement sets (precondition-aware); audit runs after every revision, not batched. Applicability-condition index: spatial hashing on scene predicates (object identity + spatial relation buckets) to bound CONFLICT_SCAN to O(|B_active|) in the bucket, with wall-clock overhead reported per revision.

**Why this design.** We chose prioritized default logic over a flat append-and-overwrite store because SnowBall's local revision has no way to express that a success-derived case should override a failure-derived case when they overlap, accepting the cost that priority must be hand-set per outcome type rather than learned. We chose a retirement flag over deletion because provenance must remain auditable for the monotonicity audit and for the VLM's authority signal, accepting the cost of a monotonically growing log. We chose a post-hoc monotonicity audit that reverts the most recent revision over a pre-execution consistency check on every retrieved case because the audit is O(|B|^2) only over active cases and catches conflicts introduced by pairs of revisions that were individually consistent, accepting the cost that a single bad revision can be executed once before the audit reverts it. We chose deterministic arbitration in QUERY (selecting exactly one active case per overlapping region) over relying on the VLM to interpret authority annotations, because frozen VLMs are known to be sensitive to irrelevant context and to fail to reliably use metadata such as provenance; this converts the load-bearing assumption from 'VLM respects priority' to 'VLM executes the single arbitrated case', which is testable via the calibration check. This differs from retrieval-style memory (standard RAG over experience, as in the fixed-library baseline of SnowBall) because the operator computes a *retirement* decision that retrieval cannot: retrieval never removes a case, so it cannot establish the closure invariant. A domain expert would not describe this as a variant of SnowBall's memory agent because SnowBall revises cases locally without a global conflict scan or retirement semantics.

**Why it measures what we claim.** The conflict-scan set size |C| measures *contradiction pressure* on the case base because we assume that overlapping applicability conditions with mismatched action prescriptions (including precondition-aware mismatches) are the only way two cases can jointly mislead the VLM; this assumption fails when two cases prescribe the same action verb but incompatible preconditions (e.g., different required measurements), in which case |C| undercounts genuine inconsistency and the audit reflects only surface action conflicts. The retirement count measures *evidence supersession* because we assume that a higher-priority case is strictly more reliable evidence than the lower-priority one it retires; this assumption fails when a success case was collected under a scene distribution that no longer holds, in which case the retirement count reflects stale-priority churn rather than genuine belief revision. The audit revert count measures *closure violations caught* because we assume the audit's pairwise overlap test is a sufficient certificate of global consistency; this assumption fails when three or more cases are pairwise consistent but jointly inconsistent, in which case the revert count reflects only pairwise violations. The held-out success rate measures the downstream effect of consistency because we assume the frozen VLM's action choice is monotone in the consistency of its retrieved context; this assumption fails when the VLM ignores provenance annotations, in which case success reflects retrieval relevance rather than closure. The calibration-check failure rate measures *VLM authority sensitivity* because we assume the VLM's action is invariant to retired cases in context; this assumption fails when the VLM is swayed by retired cases, in which case the failure rate reflects in-context distraction rather than memory closure.

**Contribution.** (1) A consistency-closed experience memory operator, CCEM, that treats feedback-driven case revision as prioritized default revision with explicit retirement, producing a case base that satisfies a global non-contradiction invariant before any VLM query. (2) A monotonicity audit that detects and reverts revisions which introduce pairwise conflicts, together with a provenance-and-priority annotation scheme and deterministic arbitration that lets a frozen VLM see which evidence is authoritative. (3) An analysis of how closure violations accumulate in SnowBall-style local revision, expressed as the conflict-pressure and retirement-churn quantities above, plus a calibration check that empirically verifies the VLM's action is invariant to retired cases in context.

## Contribution

(1) A consistency-closed experience memory operator, CCEM, that treats feedback-driven case revision as prioritized default revision with explicit retirement, producing a case base that satisfies a global non-contradiction invariant before any VLM query. (2) A monotonicity audit that detects and reverts revisions which introduce pairwise conflicts, together with a provenance-and-priority annotation scheme that lets a frozen VLM see which evidence is authoritative. (3) An analysis of how closure violations accumulate in SnowBall-style local revision, expressed as conflict-pressure and retirement-churn quantities.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | RoboDojo simulation + real-robot held-out tasks | Same arena as SnowBall, enables direct comparison |
| Primary metric | Held-out task success rate on conflict-prone task subsets | Isolates where closure invariant should matter |
| Baseline | SnowBall memory agent (local revision) | Tests whether global closure beats local revision |
| Baseline | Fixed experience library (retrieval-only) | Tests whether retirement/closure beats no revision |
| Baseline | Flat append-and-overwrite store | Tests whether priority+retirement beats naive overwrite |
| Ablation-of-ours | CCEM without monotonicity audit | Tests whether the audit, not just the operator, drives gains |
| Ablation-of-ours | CCEM with surface-only conflict predicate (no precondition-aware check) | Isolates the precondition-aware conflict predicate |
| Diagnostic | Annotation-swap test on identical case sets | Measures whether frozen VLM conditions on provenance/priority |
| Diagnostic | Calibration check: VLM action with vs. without retired cases in context | Verifies VLM action invariance to retired cases |

### Why this setup validates the claim

The central claim is that a globally consistency-closed case base helps a frozen VLM act better than locally revised or non-revised memory, specifically on scenes where overlapping cases would otherwise conflict. RoboDojo plus real held-out tasks is the right arena because SnowBall already reports success there (27.3% → 35.5% for fixed libraries), giving a calibrated reference point rather than an invented one. The three baselines each isolate a different sub-claim: the fixed library tests whether *any* revision matters (closure vs. none), the flat overwrite store tests whether *priority and retirement* matter beyond naive replacement, and SnowBall itself tests whether *global conflict scan plus retirement* beats *local revision*. The ablation (no audit) is the decisive control: if CCEM's gain disappears without the audit, the gain is attributable to the closure invariant rather than to incidental changes. The precondition-aware ablation isolates the contribution of the expanded conflict predicate beyond surface action-verb mismatch. The two diagnostics directly test the load-bearing assumption: the annotation-swap test swaps provenance/priority annotations on identical case sets and measures action change rate, and the calibration check compares VLM actions with and without retired cases in context; if the VLM ignores annotations or is swayed by retired cases, these diagnostics will show it, and the causal chain from closure to success is empirically grounded rather than assumed. Held-out success rate is the right metric because the predicted effect is downstream behavioral — the VLM should choose better actions when its retrieved context is non-contradictory, and that shows up as success on held-out scenes, not as a memory-internal statistic. Restricting the primary readout to conflict-prone subsets (scenes whose active-case applicability conditions overlap) makes the test falsifiable: a mechanism-specific gain should be concentrated there.

### Expected outcome and causal chain

**vs. SnowBall memory agent** — On a held-out scene where a success-derived case and a failure-derived case share overlapping applicability conditions but prescribe different action verbs, SnowBall's local revision keeps both active and the frozen VLM retrieves contradictory prescriptions, producing an action that follows the stale failure case because nothing marks authority. Our method instead runs CONFLICT_SCAN, retires the lower-priority failure case, and QUERY deterministically passes only the surviving success case with provenance and priority, so the VLM sees one authoritative prescription. We expect a noticeable success gap on conflict-prone subsets and near-parity on conflict-free subsets.

**vs. Fixed experience library** — On a scene requiring adaptation beyond the library's stored cases, the fixed library retrieves the nearest case and executes its action unchanged because retrieval never removes or supersedes entries, so accumulated experience cannot correct a wrong default. Our method instead records each new execution as a candidate case and retires the conflicting default, letting the base track the current scene distribution. We expect a moderate overall gain concentrated on tasks the library's cases only partially cover, with the largest gap on later episodes after several revisions have accumulated.

**vs. Flat append-and-overwrite store** — On a scene where a recent failure overwrites an older success that remains valid under a narrower condition, the flat store loses the success case entirely and the VLM falls back to the failure prescription because overwrite has no priority semantics or retirement record. Our method instead keeps the success case active at priority 1, records the failure as retired at 0.5, and QUERY passes only the active success case with authority annotations. We expect fewer regressions on previously solved task variations and a smaller variance in per-task success across revisions.

**vs. CCEM without monotonicity audit** — On a scene where two individually consistent revisions jointly introduce a pairwise conflict, the no-audit variant leaves both active and the VLM receives a contradictory case base. Our method's audit reverts the most recent revision, restoring consistency. We expect the audit to reduce success on conflict-prone subsets, with the gap concentrated where multi-revision conflicts occur.

**vs. CCEM with surface-only conflict predicate** — On a scene where two cases share an action verb but require incompatible measurement sets, the surface-only variant fails to flag the conflict, while our precondition-aware predicate retires the lower-priority case. We expect a success gap on tasks requiring different measurements, isolating the precondition-aware contribution.

### What would falsify this idea

If CCEM's gain over SnowBall is uniform across conflict-prone and conflict-free subsets rather than concentrated where overlapping-case conflicts occur, the closure invariant is not the causal driver and the central claim is wrong. Likewise, if removing the monotonicity audit leaves success unchanged, the audit is not doing the work we attribute to it; and if the annotation-swap diagnostic shows no action change or the calibration check shows the VLM is swayed by retired cases, the load-bearing assumption that the VLM executes the single arbitrated case is false.

## References

1. Robots Should Not Start Over
