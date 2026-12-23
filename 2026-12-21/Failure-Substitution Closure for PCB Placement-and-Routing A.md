# Failure-Substitution Closure for PCB Placement-and-Routing Agents

## Motivation

PrimePCB (E5/E7) evaluates agents under a static conjunctive acceptance gate across Builds, Works, Fits, and Craft, but its same-board paired audits show that 44.1% of submissions passing 2D manufacturing DRC still catastrophically fail physical constraints. The root cause is structural: the benchmark scores a terminal layout rather than closure of the placement-and-routing action set under post-DRC constraint violations, and it defines no repair operator that can propagate a violated constraint back into a revised spatial and routing action sequence. Consequently, the post-DRC cliff is only a reported diagnostic, not a measurable, repairable property of the agent's design process.

## Key Insight

A layout is physically closed only if every post-DRC violation can be mapped to a bounded, executable placement-and-routing edit whose re-evaluation restores all four pillars, so repair-substitution closure—not terminal pass/fail—is the correct invariant for physical design agents.

## Method

## What it is
We introduce **FSC-PCB** (Failure-Substitution Closure for PCBs), a closed-loop benchmark protocol and repair-operator interface. Its inputs are an unrouted, scrambled board, an agent's initial placement-and-routing action sequence, and the four-pillar evaluator (Builds, Works, Fits, Craft); its outputs are a repair trace, a per-violation substitution record, and a closure score measuring whether failed action subsequences can be replaced by executable repairs that conjunctively re-satisfy all pillars.

**Load-bearing assumption (stated explicitly):** FSC-PCB assumes that every post-DRC violation witness (DRC polygon/net, SPICE node/edge, 3D collision pair, craft rule) has a dependency cone small enough that a bounded edit script touching only that cone can restore conjunctive satisfaction of all four pillars. This assumption is not taken as given: the cone is an evaluator-derived, per-violation output (Step 4b), its radius is measured in a calibration study on PrimePCB boards (Experiment, `### Evaluation Setup`), and `C_substitution` is reported conditioned on cone size so that non-repairability due to task difficulty is separated from agent failure. On boards where the cone exceeds the edit budget, we do not claim `C_substitution` measures repairability.

## How it works

```pseudocode
# FSC-PCB evaluation loop for one board
1. Agent emits initial action sequence A0 = [place, route, ...]
2. Evaluate E(A0) -> pillar vector p0 = (Builds, Works, Fits, Craft)
3. If all(p0): record CLOSURE_0 = 1.0; stop
4. Else for each violated pillar v in p0:
     a. Extract violation witness w_v from evaluator:
        - Builds: DRC rule id + offending polygon/net
        - Works: SPICE node/edge + failing metric (e.g., IR drop, return path)
        - Fits: 3D collision pair + enclosure constraint
        - Craft: rule id + local geometry window
     b. Compute the violation-specific dependency cone D_v as an evaluator
        output, not a global hyperparameter:
        - Builds: DRC rule's geometric dependency set (polygons/nets whose
          clearance or connectivity relation to w_v is non-zero)
        - Works: SPICE sensitivity set = nets/components with |d(metric)/d(edit)|
          above threshold tau_sens (default 1e-3 relative) for the failing
          metric, plus the return-path/IR-drop reachability set
        - Fits: 3D clearance-graph reachability set from the collision pair
        - Craft: local geometry window of the rule id
        Cone radius r_v = max graph distance in the placement/routing graph
        from w_v to any element of D_v; record r_v per violation.
        Construct constrained repair context
        C_v = (w_v, frozen_region = complement of D_v, budget = B_edits(r_v))
        where B_edits(r_v) = min(B_max, B_base * max(1, r_v)) with
        B_base = 8 primitive edits, B_max = 32.
     c. Agent must emit repair operator R_v: a bounded edit script
        (move/swap component, rip-up-and-reroute net, resize/reshape polygon)
        that touches only D_v and <= B_edits(r_v) actions
     d. Execute A1 = apply(A0, R_v); evaluate E(A1) -> p1
     e. Record substitution record: (v, w_v, r_v, R_v, p0 -> p1, delta_pillars)
     f. If all(p1): CLOSURE_1 = 1.0; stop
     g. Else set A0 = A1, p0 = p1 and repeat at most K repair rounds
5. Compute scores:
   - C_pass = 1 if conjunctive acceptance reached within K rounds else 0
   - C_repair = (# violations with a valid bounded R_v that reduces its
                own witness severity without creating new violations) / (# violations)
   - C_closure = mean over rounds of (1 if all pillars satisfied else 0)
                 weighted by 1/(1+round_index) (earlier closure weighted higher)
   - C_substitution = fraction of failed action subsequences for which a
                repaired subsequence re-satisfies all pillars conjunctively
   - C_substitution(r) = C_substitution restricted to violations with cone
                radius r, reported for r in {0-1, 2, 3-4, >=5} hops, so that
                non-repairability due to task difficulty is separated from
                agent failure
6. Report per-pillar pass/fail AND closure/substitution scores; a submission
   that passes statically but has C_substitution < 1 is marked POST_DRC_CLIFF.
```

Hyperparameters: edit budget `B_base` (default 8 primitive edits per violation, scaled by cone radius up to `B_max` = 32), max repair rounds `K` (default 4), sensitivity threshold `tau_sens` (default 1e-3 relative), and round weighting decay (1/(1+r)). The dependency-cone radius is no longer a global hyperparameter: it is a per-violation evaluator output `r_v`, calibrated on PrimePCB boards before the main evaluation.

## Why this design
We chose a **bounded, witness-conditioned repair operator** over free-form regeneration because PrimePCB's post-DRC cliff arises from localized physical violations that a full re-placement would obscure; bounding edits to the violation's dependency cone makes the repair attributable and executable, accepting the cost that some violations requiring global re-layout are scored as non-repairable. We chose **explicit substitution records** over a single terminal score because closure is a property of the action set, not the final layout; recording each `p0 -> p1` transition lets us distinguish genuine constraint propagation from lucky re-rolls, accepting higher annotation overhead. We chose a **round-weighted closure score** over binary pass/fail because it rewards agents that close failures in fewer repair rounds, accepting the cost that the weighting is a design choice rather than a physical quantity. Unlike PrimePCB's static four-pillar gate or a generic iterative-refinement loop, FSC-PCB does not merely re-run the evaluator; it requires the agent to emit an executable, cone-bounded edit that substitutes a specific failed action subsequence, which is the structural property a domain expert would not describe as a variant of PrimePCB or of standard DRC-fix heuristics.

## Why it measures what we claim
`C_substitution` measures **repairable constraint propagation** because we assume that a violation witness plus its evaluator-derived dependency cone is a sufficient localization of the failed action subsequence; this assumption fails when a dynamic SPICE failure (e.g., return-path coupling) has a non-local dependency cone that the sensitivity threshold truncates, in which case `C_substitution` reflects local editability rather than true global repairability. We report `C_substitution(r)` by cone radius and the calibration fraction of violations whose repair requires edits outside the cone, so this failure mode is quantified rather than hidden. `C_repair` measures **constraint-respecting edit validity** because we assume that reducing the named witness severity without new violations is equivalent to progress toward conjunctive acceptance; this assumption fails when a repair trades one pillar's violation for a latent violation in another pillar not re-triggered by the evaluator, in which case `C_repair` reflects witness-local progress rather than pillar-global progress. `C_closure` measures **action-set closure under failure substitution** because we assume that reaching all-pillar acceptance within K bounded rounds implies the agent's action set is closed under the defined repair operator; this assumption fails when an agent succeeds only by exploiting the round budget or evaluator ordering, in which case `C_closure` reflects budget-limited search success rather than closure. The `POST_DRC_CLIFF` flag measures **the gap between static DRC pass and dynamic/physical closure** because we assume that DRC-passing submissions with `C_substitution < 1` are exactly those that fail post-DRC physics; this assumption fails when a submission is genuinely unrepairable due to board-level infeasibility rather than agent failure, in which case the flag reflects task difficulty rather than agent capability.

### (D) Equivalence and failure-mode block
- **Equivalence measured by `C_repair`:** witness-local severity reduction is treated as equivalent to pillar-global progress.
- **Assumption A:** the four-pillar evaluator is complete and re-triggers all latent violations after each bounded edit.
- **Failure mode F:** a repair trades one pillar's violation for a latent violation in another pillar that the evaluator does not re-trigger.
- **Audit:** after each bounded repair, re-run all four pillars with randomized evaluator ordering (3 random orders per repair) and record any latent violation that appears only under a different order; report the cross-pillar latent-violation rate alongside `C_repair`.

## Contribution

["FSC-PCB, a closed-loop benchmark protocol and repair-operator interface that replaces PrimePCB's static four-pillar acceptance gate with bounded, witness-conditioned placement-and-routing substitution operators and per-violation repair traces.", 'A closure scoring formulation (C_substitution, C_repair, C_closure) that operationalizes action-set closure under post-DRC failure substitution and distinguishes repairable from unrepairable post-DRC cliffs.', 'A reproducible evaluation harness that pairs each violation witness with its dependency cone and frozen region, enabling attribution of repairs to specific failed action subsequences.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | PrimePCB open-hardware boards (pilot: 15 boards; main: all boards) | Real boards with four-pillar conjunctive acceptance |
| Primary metric | C_substitution, reported overall and conditioned on cone radius r_v | Directly measures repairable constraint propagation, not terminal pass |
| Secondary metrics | C_pass, C_repair, C_closure, per-pillar flags, POST_DRC_CLIFF, cross-pillar latent-violation rate | Diagnostics separating repairability from task difficulty |
| Calibration study | Measure true dependency-cone radius r_v per violation type on 15 pilot boards; report fraction of violations whose repair requires edits outside the cone | Quantifies the localization assumption's failure rate |
| Baseline | PrimePCB four-pillar gate | Static conjunctive gate without repair-operator interface |
| Baseline | Free-form regeneration loop | Iterative refinement without witness-conditioned bounded edits |
| Baseline | Standard DRC-fix heuristics | Local rule repair without multi-pillar substitution records |
| Ablation-of-ours | FSC-PCB without cone freezing (frozen_region = empty) | Tests whether bounded attribution drives the effect |
| Ablation-of-ours | FSC-PCB with fixed 2-hop cone (original hyperparameter) vs. evaluator-derived cone | Tests whether per-violation cone derivation changes C_substitution |

### Why this setup validates the claim

The central claim is that failure-substitution closure is a distinct, measurable property of an agent's action set, not merely a re-run of the four-pillar evaluator. PrimePCB supplies the right substrate because it already enforces conjunctive Builds/Works/Fits/Craft acceptance and exposes the post-DRC cliff the idea targets. The static four-pillar gate tests whether a terminal score alone captures closure; the free-form regeneration loop tests whether unbounded iteration already achieves the same repairability; the DRC-fix heuristic tests whether generic local repair suffices. The cone-freezing ablation isolates the attribution mechanism: if removing it collapses C_substitution while C_pass stays similar, the gain comes from bounded witness-conditioned substitution rather than extra search. The calibration study on 15 pilot boards measures the true dependency-cone radius of each violation type and the fraction of violations whose repair requires edits outside the cone, so the localization assumption is quantified before the main evaluation and the default cone derivation is set from measured radii rather than a fixed 2-hop rule. C_substitution is the right primary metric because it counts failed subsequences that become conjunctively re-satisfiable, which is exactly the property claimed; C_pass, per-pillar flags, and the cross-pillar latent-violation audit are secondary diagnostics.

### Expected outcome and causal chain

**vs. PrimePCB four-pillar gate** — On a board that passes 2D manufacturing DRC but fails dynamic SPICE return-path or 3D enclosure constraints, the gate produces only a terminal pass/fail vector and no record of which action subsequence failed, because it has no witness-conditioned repair interface. Our method instead extracts the SPICE node or collision pair, computes its evaluator-derived dependency cone, freezes the complement, and requires a bounded edit script, so we expect a clear gap in C_substitution and POST_DRC_CLIFF detection on post-DRC-failing boards, with parity on boards that pass all four pillars initially. We expect the gap to be largest on violations with cone radius r_v ≤ 2 and to shrink as r_v grows, which the C_substitution(r) breakdown will show.

**vs. Free-form regeneration loop** — On a case where a localized DRC violation sits inside an otherwise valid layout, free-form regeneration re-places and re-routes globally, producing a different layout whose terminal pass may be lucky and whose failed subsequence is never substituted, because it lacks cone-bounded attribution. Our method instead confines the edit to the violation's dependency cone and records the p0→p1 transition, so we expect higher C_substitution and fewer lucky re-rolls on localized-violation boards, while free-form regeneration may match or exceed us on boards requiring global re-layout (large r_v).

**vs. Standard DRC-fix heuristics** — On a case where fixing a manufacturing DRC rule creates a latent dynamic SPICE or enclosure violation, the heuristic reduces the named witness but does not re-check conjunctive pillars, because it optimizes one rule locally. Our method instead evaluates all four pillars after each bounded repair and records delta_pillars, so we expect higher C_repair without new violations and a lower rate of repairs that trade one pillar for another, concentrated on boards with cross-pillar coupling. The cross-pillar latent-violation audit (3 randomized evaluator orders per repair) is expected to detect trades that the heuristic's single-pillar check misses.

### What would falsify this idea

If C_substitution gains are uniform across all boards rather than concentrated on the predicted post-DRC, localized-violation, and cross-pillar-coupling subsets, or if the cone-freezing ablation shows no drop in C_substitution while C_pass is unchanged, then the claimed mechanism of witness-conditioned bounded substitution is not what produces the effect and the central claim is wrong. Additionally, if the calibration study shows that a large fraction of violations require edits outside their evaluator-derived cone, then C_substitution on those boards reflects local editability rather than repairability and the claim must be restricted to violations within the cone budget.

## References

1. PrimePCB: Can Autonomous Agents Achieve Physical Design Closure for Circuit Boards?
