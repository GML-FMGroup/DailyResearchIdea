# Rubric-Anchored Attribution Traces for Auditable Application-Generation Benchmark Scoring

## Motivation

Existing end-to-end application benchmarks such as MiaodaBench evaluate delivered applications with an interactive dual-axis reward agent that maps an application to usability and aesthetics scores, but the score is not decomposed into the specific PRD acceptance-rubric items that drove it, so identical scalar scores can arise from different rubric-item profiles and cannot be audited or compared across rubric revisions. The root cause is structural: the rubric is an implicit, unversioned input to the reward agent, and no per-item evidence record is required, so the scoring function is not identifiable from its output. This identifiability gap recurs across the application-benchmark lineage, including Arena-style leaderboards referenced by MiaodaBench, where scalar or two-axis rankings similarly hide which criteria were satisfied.

## Key Insight

If every rubric item is scored only after the agent emits a structured, evidence-referenced satisfaction claim for that item, and the rubric itself is content-addressed and versioned, then the two-axis score becomes an explicit, reproducible aggregation of item-level contributions whose provenance can be re-derived and audited rather than an opaque scalar judgment.

## Method

## Rubric-Anchored Attribution Protocol (RAAP)

**(A) What it is.** RAAP is a scoring protocol layered on MiaodaBench's dual-axis reward agent: it takes a sealed application artifact, its versioned Product Requirements Document (PRD) with acceptance-rubric items, and the agent's per-item attribution trace, and outputs (i) a content-addressed rubric version, (ii) a per-item satisfaction record with evidence references and confidence, and (iii) usability and aesthetics scores that are explicit aggregations of those records.

**(B) How it works.**

```pseudocode
INPUT: artifact A (sealed, restored in fresh per-category runtime R),
       PRD P with rubric items I = {i_1..i_n}, raw_rubric_text
OUTPUT: rubric_version v, attribution trace T, axis scores (S_use, S_aes)

PHASE 1 — RUBRIC VERSIONING
  v <- SHA256(canonical_json(raw_rubric_text, item_ids, axis_labels))
  store (v, raw_rubric_text) in immutable rubric registry
  for each item i_k in I:
      axis(i_k) in {usability, aesthetics}   # fixed by PRD schema
      weight(i_k) = 1.0                      # uniform; exposed as config, not learned
      predicate(i_k) = acceptance condition parsed from item text
                       # e.g. "user can add an item to cart and see it in the cart list"
                       # -> required event pattern: (screen_id, action_trace_id, state_transition)

PHASE 2 — PER-ITEM ATTRIBUTION (reward agent, forced structured output)
  for each item i_k in I:
      claim_k <- agent.emit(
          item_text = i_k,
          predicate = predicate(i_k),
          artifact = A,
          runtime = R,
          required_fields = {satisfied: bool,
                             evidence_refs: list of (screen_id, action_trace_id, timestamp),
                             discharging_event: (screen_id, action_trace_id, timestamp),
                             confidence: float in [0,1]}
      )
      # evidence_refs must point to concrete recorded interactions in R
      # discharging_event must be the single log event the agent claims entails predicate(i_k)
      validate(claim_k.evidence_refs against interaction log of R)
      if any ref invalid:
          claim_k.satisfied <- False; flag_k <- INVALID_EVIDENCE
      else:
          # decisiveness check: does the cited event entail the item's acceptance condition?
          # operationalized as: the referenced action trace contains the specific UI state
          # transition named in predicate(i_k) (e.g. cart list length increases by 1 after add)
          decisive_k <- predicate_evaluator(predicate(i_k), claim_k.discharging_event, log(R))
          if decisive_k == TRUE:
              flag_k <- DECISIVE
          else:
              flag_k <- NON_DECISIVE
              claim_k.satisfied <- False   # non-decisive evidence does not discharge the item

PHASE 3 — AGGREGATION
  S_use <- sum_{k: axis(i_k)=usability} weight(i_k) * 1[claim_k.satisfied and flag_k=DECISIVE] / sum_{k: axis=usability} weight(i_k)
  S_aes <- sum_{k: axis(i_k)=aesthetics} weight(i_k) * 1[claim_k.satisfied and flag_k=DECISIVE] / sum_{k: axis=aesthetics} weight(i_k)
  T <- {(v, i_k, claim_k.satisfied, claim_k.evidence_refs, claim_k.discharging_event, claim_k.confidence, flag_k)}
  # non-decisive and invalid claims are recorded in T but contribute 0 to axis scores
  return (v, T, S_use, S_aes)

PHASE 4 — DECOMPOSITION / AUDIT
  contribution(i_k) = weight(i_k) * 1[claim_k.satisfied and flag_k=DECISIVE] / axis_total_weight
  # score is exactly sum of contributions; no residual term
  # non-decisive items are reported as a separate, explicitly unscored residual list
```

**(C) Why this design.** We chose to force the reward agent to emit per-item structured claims with concrete evidence references rather than letting it produce a holistic score, because a holistic score cannot be decomposed into rubric-item contributions and therefore cannot support audit or cross-version comparison, accepting the cost that the agent's structured-output compliance becomes a new failure surface that must be validated. We chose content-addressed rubric versioning over free-form rubric labels because scores are only comparable when the rubric text is byte-identical, accepting the cost that any rubric edit produces a new version and breaks naive longitudinal aggregation. We chose uniform item weights over learned weights because learned weights would reintroduce an opaque parameter into an otherwise transparent aggregation, accepting the cost that item importance is not task-adapted. We chose deterministic evidence-reference validation against the recorded interaction log over trusting the agent's citations, because unvalidated citations would let the trace assert satisfaction without runtime support, accepting the cost that valid evidence must be logged during the fresh-runtime restoration. We chose a decisiveness check over a membership-only validator because a real-but-non-decisive interaction (e.g., a screen that exists but does not exhibit the required behavior) would otherwise be accepted as proof of satisfaction, accepting the cost that the predicate evaluator must be specified per rubric item and may itself be wrong. This differs from a holistic LLM-as-judge or Arena-style preference scoring (the closest prior approach, as used by Code Arena-style leaderboards referenced in MiaodaBench) because those produce a scalar judgment with no item-level attribution or rubric version; a domain expert would not describe RAAP as a variant of preference scoring, since the load-bearing mechanism is forced per-item evidence-grounded attribution plus immutable rubric versioning, not a better judge.

**(D) Why it measures what we claim.** The per-item satisfaction indicator `1[claim_k.satisfied and flag_k=DECISIVE]` measures rubric-item satisfaction because we assume the reward agent's structured claim is grounded in the artifact's runtime behavior when its evidence references validate against the interaction log and the discharging event entails the item's acceptance condition; this assumption fails when the agent marks an item satisfied with valid-looking but non-decisive evidence references, in which case the indicator reflects citation plausibility rather than actual rubric satisfaction. The evidence-reference validation flag measures trace trustworthiness because we assume recorded interaction-log entries are faithful records of what the restored runtime exhibited; this assumption fails when runtime logging omits a relevant interaction, in which case validation reflects log completeness rather than claim correctness. The decisiveness flag measures whether the cited event discharges the item's acceptance condition because we assume the predicate evaluator correctly maps the item text to a required event pattern; this assumption fails when the predicate is under-specified (e.g., an item whose acceptance condition is aesthetic rather than behavioral), in which case the flag reflects predicate-evaluator coverage rather than actual satisfaction. The rubric version hash `v` measures rubric identity because we assume SHA256 over canonicalized rubric text is collision-resistant and canonicalization is deterministic; this assumption fails when rubric text is semantically edited without changing canonical form (e.g., whitespace-insensitive edits that alter meaning), in which case the version reflects textual rather than semantic identity. The axis decomposition `contribution(i_k)` measures score attribution because we assume the axis score is exactly the weighted sum of item contributions with no residual; this assumption fails when the reward agent applies any holistic adjustment outside the item loop, in which case the decomposition reflects only the itemized portion of the score.

## Contribution

["A rubric-anchored attribution protocol (RAAP) that extends MiaodaBench's dual-axis reward agent with forced per-PRD-item structured satisfaction claims, evidence references validated against the restored-runtime interaction log, and content-addressed rubric versioning, making two-axis scores exactly decomposable into rubric-item contributions.", 'A design principle for application-generation benchmarks: score identifiability requires that the rubric be an explicit versioned input and that every score component be traceable to a validated per-item claim, so that identical scores with different rubric-item profiles are distinguishable and rubric revisions are comparable.', 'An auditable scoring trace format and rubric registry schema that can be released alongside the benchmark for independent re-derivation of scores from item-level records.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | MiaodaBench 184 tasks, D1–D4; first experiment scoped to a 40-task subset (10 per difficulty) with pre-registered interaction-log instrumentation spec (screen IDs, action-trace IDs, timestamps, exact fields the validator reads) | Real product requirements with versioned rubrics; 40-task subset confirms harness exposes required fields before full run |
| Primary metric | Evidence-validated attribution rate: fraction of rubric items whose satisfaction claim is backed by a validated, decisive interaction-log reference (flag_k = DECISIVE) | Detects unsupported satisfaction claims directly |
| Secondary metric | Decisiveness false-positive rate on a human-adjudicated subset of 50 items (annotators label whether the cited event entails the item's acceptance condition) | Estimates gap between citation validity and claim correctness |
| Baseline | Holistic dual-axis reward agent | Closest prior scoring, no item attribution |
| Baseline | Unvalidated per-item rubric agent | Isolates evidence-validation contribution |
| Baseline | Free-form rubric label scoring | Tests content-addressed versioning necessity |
| Ablation-of-ours | RAAP with uniform weights replaced by holistic residual | Tests decomposition completeness assumption |
| Ablation-of-ours | RAAP with membership-only validator (no decisiveness check) | Isolates decisiveness check contribution |

### Why this setup validates the claim

The central claim is that forced per-item, evidence-grounded attribution with immutable rubric versioning produces scores that are auditable and comparable in a way holistic scoring cannot be. Each baseline isolates one load-bearing mechanism. The holistic reward agent tests whether item-level attribution adds anything beyond a scalar judgment; the unvalidated per-item agent tests whether evidence-reference validation against the interaction log is doing real work rather than being decorative; the free-form rubric label baseline tests whether content-addressed versioning is necessary for cross-version comparability. The ablation, which reintroduces a holistic residual outside the item loop, tests the decomposition-completeness assumption directly: if the score is no longer exactly the sum of contributions, the attribution claim fails. The membership-only ablation tests whether the decisiveness check—not merely citation existence—is what makes the trace a faithful indicator of rubric satisfaction. The primary metric—the fraction of rubric items whose satisfaction claim is backed by a validated, decisive interaction-log reference—is the right detector because RAAP's whole value proposition is that satisfaction is traceable, not merely asserted; a metric of score accuracy alone would not distinguish a correct holistic score from a correct decomposable one. The human-adjudicated subset of 50 items estimates the false-positive rate of the decisiveness check, closing the gap between citation validity and claim correctness.

### Expected outcome and causal chain

**vs. Holistic dual-axis reward agent** — On a case where a task's usability rubric contains both a satisfied and an unsatisfied item but the delivered app looks polished overall, the holistic agent produces a single mid-range score with no indication of which requirement failed, because it has no item loop and no evidence references. Our method instead forces a per-item claim with a validated interaction-log reference, so the unsatisfied item is flagged and its contribution is visibly zero. We expect a noticeable gap in evidence-validated attribution rate on multi-item rubrics (roughly a third of items unbacked for the holistic baseline versus most items backed under RAAP), with parity on single-item or trivially satisfied tasks.

**vs. Unvalidated per-item rubric agent** — On a case where the agent marks a complex interaction requirement satisfied but cites a screen or action trace that never occurred in the restored runtime, the unvalidated agent accepts the claim and inflates the axis score, because it trusts citations without checking them against the interaction log. Our method instead validates every reference against the recorded log and flips invalid claims to unsatisfied with an INVALID_EVIDENCE flag. We expect RAAP to show a clear drop in claimed-but-unbacked satisfaction on the harder D3–D4 tasks, while both methods agree on D1 tasks where evidence is easy to produce.

**vs. Free-form rubric label scoring** — On a case where the rubric text is lightly edited between two evaluation rounds, the free-form baseline treats the two scores as comparable because labels are not versioned, so longitudinal aggregation silently mixes different rubrics. Our method instead computes a content-addressed hash over canonical rubric text, so any edit produces a new version and blocks naive aggregation. We expect RAAP to surface version-boundary breaks that the free-form baseline hides, with the divergence concentrated exactly at rubric-edit boundaries rather than spread uniformly across all tasks.

**vs. RAAP with membership-only validator (no decisiveness check)** — On a case where the agent cites a real screen that exists in the log but does not exhibit the required behavior (e.g., a cart screen that never shows the added item), the membership-only validator accepts the claim because the reference exists, inflating the axis score. Our method instead runs the predicate evaluator and flags the claim NON_DECISIVE, contributing zero. We expect the membership-only ablation to show a higher claimed-but-unbacked satisfaction rate on D3–D4 tasks and a higher false-positive rate on the 50-item human-adjudicated subset, while both agree on D1 tasks where the cited event is trivially decisive.

### What would falsify this idea

If RAAP's gain over the unvalidated per-item baseline is uniform across all difficulty subsets rather than concentrated on D3–D4 tasks where evidence is hard to produce, then evidence validation is not the causal mechanism and the central claim is wrong. Likewise, if the holistic baseline's scores correlate with RAAP's axis scores as tightly as RAAP's own item decomposition predicts, item-level attribution adds nothing and the decomposition claim fails. If the decisiveness check's false-positive rate on the 50-item human-adjudicated subset is high (e.g., >20%), then validated evidence references are not a faithful indicator of rubric-item satisfaction and the auditability claim fails.

## References

1. MiaodaBench: Benchmarking End-to-End Application Construction
