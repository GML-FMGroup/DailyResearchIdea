# Compositional Feasibility Closure for Multi-Turn Instruction-Based Image Editing

## Motivation

Existing instruction-based image editing systems judge feasibility per instruction or per plan: CAMILA (E1) masks non-executable instructions via context-aware masking, and DOMINO (E5) has Sentinel review a single plan for physical plausibility. Neither establishes that a sequence of individually feasible edits remains jointly feasible, so silent infeasibility accumulates across turns — exactly the failure mode DOMINO-Bench is built to expose. The root cause is structural: feasibility is treated as a predicate on one operator, not as a closure property of the composed operator sequence over the scene graph's physical state.

## Key Insight

Feasibility of a multi-turn edit sequence is a closure property of the composed precondition-effect operators over the scene graph, so it can be decided by static symbolic forward propagation plus a conflict check on the composed effect set — a judgment that per-instruction masking and per-plan review cannot make because neither ever composes operators.

## Method

**What it is.** We introduce **CFC (Compositional Feasibility Closure)**, a training-free planner-side wrapper around DOMINO's two-stage pipeline. Inputs: the current scene graph `G_t`, the user's turn instruction `u_t`, and the accumulated edit-operator history `H_{t-1}`. Outputs: a repaired, jointly feasible operator `op_t` together with a conflict certificate `C_t` that names any contradictory state updates or violated preservation constraints; if repair fails, a refusal with the minimal infeasible sub-sequence. CFC replaces Sentinel's per-plan plausibility review with a sequence-level closure check, while leaving Weaver, Forecaster, and CRA untouched.

**Load-bearing assumption (stated explicitly).** CFC assumes that the scene-graph state atoms are closed under the edit operators: every physically meaningful consequence of an edit — including relational effects such as support, contact, containment, and occlusion — is expressible as a truth assignment over a fixed atom vocabulary, so that a contradiction in the composed effect set `Eff_all` is equivalent to an infeasible composition. This assumption is load-bearing because the closure check returns 'feasible' whenever a relational consequence is not representable as an atom. To keep the assumption off the critical path, we make the operator language open and relation-typed (see Phase 1b) and make the closure check conservative: any edit whose relational consequences cannot be grounded to atoms is flagged `unverified` and routed to a CRA-probe witness rather than silently passing.

**How it works.**

```pseudocode
# Inputs: scene graph G_t, instruction u_t, operator history H_{t-1}
# Hyperparameters: MAX_REPAIR_ROUNDS = 3, PRESERVATION_WEIGHT = 1.0,
#                 RELATION_TYPES = {support, contact, containment, occlusion},
#                 CRA_PROBE_BUDGET = 1

# Phase 1 — Ground to operators (Forecaster, unchanged)
plan_t   = Forecaster(G_t, u_t)                 # attributes to update / preserve
op_t     = Ground(plan_t, G_t)                  # op_t = (Pre, Eff, Preserve, Rel)
                                                # Pre  : state atoms required true
                                                # Eff  : state atoms set true / false
                                                # Preserve: atoms that must stay invariant
                                                # Rel  : relation-typed predicates
                                                #        (support, contact, containment, occlusion)
                                                #        grounded by a perception module on G_t

# Phase 1b — Relational grounding and unverified flag
for r in op_t.Rel:
    if not Groundable(r, G_t):                  # no atom-level grounding exists
        op_t.unverified = True                  # route to CRA-probe witness

# Phase 2 — Sequence closure check (replaces Sentinel)
seq      = H_{t-1} + [op_t]                      # compose across turns
S_0      = state_atoms(G_t)
S        = S_0
conflicts = []
for i, op in enumerate(seq):
    if not Satisfied(op.Pre, S):
        conflicts.append((i, 'precondition', op.Pre - S))
    # preservation check against the per-turn conditioned reference state S_{t-1}
    S_ref = state_atoms(G_{t-1}) if i == len(seq)-1 else state_atoms(G_i)
    violated = op.Preserve & (S ^ S_ref)        # atoms changed contrary to Preserve
    if violated:
        conflicts.append((i, 'preservation', violated))
    S = Apply(S, op.Eff)                         # symbolic forward propagation

# Phase 3 — Joint-consistency check on composed effect set
Eff_all  = union(op.Eff for op in seq)
contra   = {a for a in Eff_all if a in Eff_all and neg(a) in Eff_all}
if contra:
    conflicts.append(('contradiction', contra))

# Phase 3b — Conservative unverified routing
if op_t.unverified:
    witness = CRA_probe(op_t, G_t, budget=CRA_PROBE_BUDGET)
    if not WitnessConsistent(witness, op_t.Rel):
        conflicts.append(('unverified', op_t.Rel))

# Phase 4 — Repair loop (only if conflicts non-empty)
for r in range(MAX_REPAIR_ROUNDS):
    if not conflicts: break
    feedback = Summarize(conflicts)              # minimal conflict set, not full log
    op_t     = Forecaster(G_t, u_t, feedback)     # re-plan conditioned on conflicts
    conflicts = Recheck(H_{t-1} + [op_t], G_t)   # same closure check

if conflicts:
    return Refuse(minimal_infeasible_subsequence(conflicts, seq))

# Phase 5 — Execute (CRA, unchanged)
img_t = CRA(op_t, G_t)
G_{t+1} = UpdateSceneGraph(G_t, img_t)
H_t   = H_{t-1} + [op_t]
return op_t, img_t, G_{t+1}, C_t = conflicts
```

**Why this design.** We chose a symbolic precondition-effect operator algebra over DOMINO's natural-language Sentinel review because closure is a property of composed effect sets, and natural-language review of one plan cannot compute a union over the operator history; the cost is that the operator language must be hand-specified for the physical predicates DOMINO-Bench exercises. We chose forward symbolic propagation over sampling-based rollouts of the frozen editor because a rollout gives one witness, not a guarantee, and the closure we need is a universal statement over the operator sequence; the cost is that symbolic propagation only reasons about predicates the scene graph exposes, not pixel-level physics. We chose conflict-directed repair (re-planning from the minimal conflict set, capped at `MAX_REPAIR_ROUNDS = 3`) over unconditional re-planning because the conflict set is the only signal that localizes which turn's effect is responsible; the cost is that repair can fail on conflicts whose resolution requires backtracking more than one turn, in which case CFC refuses rather than silently proceeding. A domain expert would not describe CFC as "DOMINO + a checker": DOMINO's Sentinel is a per-plan review module, whereas CFC is a closure operator over the accumulated history whose output is a certificate, and the repair loop is driven by that certificate rather than by Sentinel's free-form feedback.

**Why it measures what we claim.** The composed-effect union `Eff_all` measures joint physical consistency because the assumption that scene-graph state atoms are closed under the edit operators (every physically meaningful update is expressible as an atom assignment) makes a contradiction in `Eff_all` equivalent to an infeasible composition; this assumption fails when an edit's physical consequence is a relational effect not representable as an atom (e.g., a support relation that changes only under pixel-level contact), in which case `Eff_all` reflects only the atom-level projection and misses the relational conflict — which is why Phase 1b flags such edits `unverified` and Phase 3b routes them to a CRA-probe witness rather than letting them pass silently. The preservation-violation set `op.Preserve & (S ^ S_ref)` measures cross-turn state preservation because the assumption that `S_ref` is the correct reference state for each turn's `Preserve` set (i.e., no earlier turn legitimately mutates a later turn's preserved atom) makes any deviation from `S_ref` a preservation failure; this assumption fails when an earlier turn legitimately changes an atom that a later turn's `Preserve` set should have been conditioned on, in which case the check reports a false violation — which is why we replace the global `S_0` reference with the per-turn conditioned reference state `S_ref = state_atoms(G_{t-1})` for the current turn and `state_atoms(G_i)` for earlier turns. The precondition-satisfaction check `Satisfied(op.Pre, S)` measures per-turn executability because the assumption that `Pre` captures all conditions the frozen editor needs makes symbolic satisfaction equivalent to executable; this assumption fails when the editor's behavior depends on visual conditions not in `Pre`, in which case the check passes but CRA produces an off-plan image. The conflict certificate `C_t` measures the minimal infeasible sub-sequence because the assumption that conflicts are independent across turns makes the union of local conflicts the minimal explanation; this assumption fails when two individually benign edits jointly violate a preservation constraint through interaction, in which case `C_t` names both turns rather than the interaction.

## Contribution

["A compositional feasibility closure operator (CFC) that represents each edit as a precondition-effect operator over DOMINO's scene graph and decides joint feasibility of an entire multi-turn sequence by symbolic forward propagation plus a composed-effect conflict check, producing a conflict certificate rather than a scalar plausibility score.", "A conflict-directed repair loop that conditions Forecaster on the minimal conflict set and re-checks closure, replacing Sentinel's per-plan free-form review with a certificate-driven re-planning signal.", 'A refusal-with-witness output mode that returns the minimal infeasible sub-sequence when repair fails, making silent cross-turn infeasibility observable rather than masked.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | DOMINO-Bench multi-turn subset (151 cases) | Real-world multi-turn physical edits with state dependencies. |
| Primary metric | Physical-plausibility rate on conflicting-turn cases | Directly targets joint feasibility, not per-turn fidelity. |
| Secondary metric | Fraction of DOMINO-Bench cases in the locally-feasible-but-jointly-infeasible class (two-turn minimal pair) | Quantifies the empirical footprint of the mechanism gap. |
| Secondary metric | Atom-closure coverage statistic: rate at which relational (non-atom) physical consequences occur, from a 50-turn annotated subset | Validates the load-bearing atom-closure assumption. |
| Baseline | DOMINO (Sentinel per-plan review) | Tests whether sequence-level closure beats per-plan review. |
| Baseline | DOMINO without Sentinel | Tests whether any feasibility checking is needed at all. |
| Baseline | Unconditional re-planning (no conflict certificate) | Tests whether conflict-directed repair matters. |
| Ablation-of-ours | CFC with preservation check disabled | Isolates the cross-turn preservation sub-claim. |
| Ablation-of-ours | CFC with `S_0` global reference instead of per-turn `S_ref` | Tests whether the per-turn conditioned reference state matters. |
| Ablation-of-ours | CFC with Phase 1b/3b unverified routing disabled | Tests whether conservative routing of relational consequences matters. |

### Why this setup validates the claim

The central claim is that joint feasibility is a property of the composed operator sequence, so a per-plan reviewer (Sentinel) and a no-checker baseline should both fail precisely on turns whose infeasibility only emerges from accumulated effects. DOMINO with Sentinel tests the sub-claim that per-plan review is insufficient; DOMINO without Sentinel tests that feasibility checking is load-bearing; unconditional re-planning tests that the conflict certificate, not merely retrying, drives repair. The preservation-disabled ablation isolates the cross-turn preservation sub-claim from the contradiction sub-claim, and the `S_0`-vs-`S_ref` ablation isolates the per-turn conditioned reference state. The unverified-routing ablation isolates the conservative handling of relational consequences that the atom-closure assumption cannot capture. Physical-plausibility rate on conflicting-turn cases is the right metric because it conditions on exactly the subset where the mechanism gap should bite, so a uniform gain across all turns would be uninformative while a concentrated gain is diagnostic. The atom-closure coverage statistic on the 50-turn annotated subset directly measures how often the load-bearing assumption is exercised, bounding the scope of the claim.

### Expected outcome and causal chain

**vs. DOMINO (Sentinel per-plan review)** — On a case where turn 2 requests a support relation that turn 1's edit silently invalidates, Sentinel reviews turn 2's plan in isolation and approves it because the local plan is plausible; the composed effect set is never unioned, so the conflict surfaces only as a rendered physical implausibility. Our method composes `H_{t-1} + [op_t]`, detects the contradiction in `Eff_all` (or flags it `unverified` and routes it to a CRA-probe witness when the support relation is not atom-groundable), and repairs before execution. We expect a noticeable gap on conflicting-turn cases and near-parity on single-turn or non-interacting turns.

**vs. DOMINO without Sentinel** — On the same interacting case, the no-checker baseline executes the off-plan operator directly because nothing gates it, producing an image whose state graph diverges from physical expectation. Our method's precondition and preservation checks halt or repair that path, so we expect the largest gap on multi-turn subsets with state dependencies and essentially no difference on isolated edits.

**vs. Unconditional re-planning (no certificate)** — On a case where the conflict is localized to one turn's effect, unconditional re-planning resamples the whole plan and often reintroduces the same conflict or drifts unrelated attributes, since it has no signal about which turn is responsible. Our conflict-directed repair conditions Forecaster on the minimal conflict set, so we expect fewer repair rounds needed and a higher post-repair plausibility rate concentrated on cases with a single localized conflict.

**vs. CFC with `S_0` global reference** — On a case where turn 1 legitimately changes an atom that turn 2's `Preserve` set should be conditioned on, the `S_0`-referenced check reports a false preservation violation and triggers unnecessary repair, while the per-turn `S_ref` check does not. We expect the `S_ref` variant to show fewer false violations and fewer wasted repair rounds on such cases, with no difference on cases where no earlier turn mutates a later preserved atom.

**vs. CFC with unverified routing disabled** — On a case whose physical consequence is a relational effect not representable as an atom (e.g., support changing only under pixel-level contact), the disabled-routing variant lets the edit pass the closure check silently and produces a rendered implausibility, while the full CFC flags it `unverified` and routes it to a CRA-probe witness. We expect the full CFC to show higher plausibility on the subset of cases where the atom-closure coverage statistic indicates relational consequences occur.

### What would falsify this idea

If the gain over DOMINO-with-Sentinel is uniform across all turns rather than concentrated on multi-turn cases with interacting effects, the claim that sequence-level closure is the operative mechanism is wrong. Likewise, if disabling the preservation check changes nothing on cross-turn preservation cases, the sub-claim that `S_ref`-referenced preservation detects real failures is unsupported; and if the atom-closure coverage statistic shows relational consequences dominate DOMINO-Bench and the unverified-routing ablation shows no effect, the load-bearing assumption is not adequately handled.

## References

1. DOMINO: A Cause-and-Effect-Aware Graph-based Agent and Real-World Benchmark for Physically Plausible Multi-Turn Image Editing
