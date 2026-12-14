# Substitution-Closed Semantic Action Contracts for Embodiment-Invariant Robot Manipulation

## Motivation

Across the Magma and Robota-RSI lineages, the mapping from visually grounded actions to executable tool calls is never shown to preserve task semantics under embodiment or platform remapping: Magma ties Set-of-Mark/Trace-of-Mark grounding to observed visual objects and traces in its training distribution, while Robota-RSI assumes a platform adapter can remap the same strategy and tools (e.g., its LIBERO-Long transfer explicitly requires an adapter), so neither establishes that a grounded action means the same thing after physical realization changes. The root cause is structural: both systems treat grounding and executable tool calls as platform-specific artifacts rather than instances of a shared semantic action schema whose meaning is fixed independently of the embodiment that realizes it, leaving adapter remapping unconstrained and unverifiable.

## Key Insight

A grounded visual action and a consolidated executable tool call denote the same task semantics across embodiments if and only if the semantic schema admits a substitution-closed rewrite relation under which every embodiment-remapping preserves the pre/post-condition entailment of the action, making semantic invariance a checkable closure property of the action contract rather than an empirical hope about adapter transfer.

## Method

**What it is.** We introduce **SAC-Contract** (Substitution-closed Action Contract), a semantics-preserving action grounding contract that takes as input (i) a Magma-style grounded action triple `(SoM object region, ToM motion trace, verbal intent)` and (ii) a Robota-RSI consolidated executable tool library, and outputs a typed semantic action record plus a substitution-closure verdict certifying that every embodiment remapping of the record's physical realization preserves its task semantics. The verdict is explicitly **conditional on a declared effect-completeness certificate**: the contract states in plain language that its invariance claim holds only if the predicate set covers every task-relevant effect of the action, and it reports the certificate alongside the verdict rather than asserting unconditional semantic invariance.

**How it works.**

```pseudocode
# Phase 1: Semantic action schema (embodiment-invariant layer)
# Predicate ontology: 12 predicates, fixed enum, each with an operational
# simulator evaluator (MuJoCo state query, tolerance eps=1e-3 unless noted):
#   GRASPABLE(role)        - gripper closure on role yields contact force > 0.5 N
#   CLEAR_PATH(role)       - swept-volume collision check over trace, 0 contacts
#   IN(role, receptacle)   - role centroid inside receptacle AABB, margin 2 cm
#   ON(role, surface)      - contact normal within 15 deg of surface normal
#   SUPPORTED(role)        - net vertical contact force >= weight(role)
#   FREE(role)             - no contact with any body except gripper
#   ALIGNED(role, axis)    - role axis within 10 deg of target axis
#   INSERTED(role, slot)   - penetration depth >= 0.8 * slot depth
#   CONTAINED(fluid, rec.) - fluid particle fraction in receptacle >= 0.9
#   DEFORMED(role, delta)  - shape delta within 10% of target delta
#   STABLE(role)           - role velocity < 0.01 m/s for 0.5 s
#   CONTACT_FORCE(role, f) - peak contact force within [0.5*f, 1.5*f] N
SCHEMA = {
  action_type:   enum{PICK, PLACE, PUSH, PULL, ROTATE, INSERT, POUR, TOOL_USE},
  target_role:   RoleRef,          # typed role, NOT a pixel region
  source_role:   RoleRef,
  preconditions: [Predicate],      # subset of the 12-predicate ontology
  postconditions:[Predicate],      # subset of the 12-predicate ontology
  effect_class:  enum{TRANSLATE, DEFORM, FLUID_TRANSFER, CONTACT_STABILIZE},
  effect_signature: EffectSig      # simulator-observed deltas: contact-force
                                   # profile (N), slip displacement (m), fluid
                                   # volume transferred (mL), object pose delta
}

# Phase 2: Grounding lift (SoM/ToM -> semantic record)
def lift(grounded_action, scene_graph):
    obj   = bind_region_to_role(grounded_action.SoM, scene_graph)   # region -> RoleRef
    trace = abstract_trace(grounded_action.ToM, obj)                # trace -> effect_class + delta
    pre, post = infer_predicates(obj, trace, grounded_action.intent) # VLM-inferred, simulator-checked
    # Predicate set is a HYPOTHESIS: run the action in MuJoCo, record the
    # effect_signature, and add any ontology predicate whose simulator
    # evaluator fires on the observed effect but is absent from pre/post.
    sig = simulate_effect_signature(obj, trace)
    pre, post = close_predicates_under_effect(pre, post, sig)
    return SemanticRecord(SCHEMA, obj, trace, pre, post, sig)

# Phase 3: Tool binding (semantic record -> consolidated tool call)
def bind(record, tool_library):
    candidates = [t for t in tool_library if t.effect_class == record.effect_class]
    for t in candidates:
        # bind by precondition/postcondition entailment, NOT descriptor similarity
        if entails(t.preconditions, record.preconditions) and \
           entails(record.postconditions, t.postconditions):
            return ToolCall(t.name, map_roles(record, t.arg_schema))
    raise UnbindableAction(record)

# Phase 4: Substitution-closure check (the load-bearing operation)
# substitution_variants: enumerated by structural substitution on the tool
# library's physical-realization slots (gripper type, DOF, link lengths,
# actuator limits). Curated swap set of 5 variants per embodiment map:
#   parallel-jaw <-> suction, 6-DOF <-> 7-DOF, 2-finger <-> 3-finger,
#   rigid <-> compliant gripper, short <-> long link. Enumeration bound:
#   |variants| <= 5 * (#realization slots) <= 20 per record.
def substitution_closure(record, tool_call, embodiment_map):
    # embodiment_map: RoleRef -> concrete physical realization (kinematics, gripper, DOF)
    base = simulate(record.preconditions, record.postconditions, embodiment_map)
    base_sig = simulate_effect_signature(record, embodiment_map)
    for alt in substitution_variants(tool_call, embodiment_map):
        # alt replaces physical realization while keeping semantic roles fixed
        alt_sim = simulate(alt.preconditions, alt.postconditions, alt.embodiment)
        alt_sig = simulate_effect_signature(alt, alt.embodiment)
        # Closure requires BOTH predicate-entailment equivalence AND
        # effect-signature equivalence (contact-force profile within 20%,
        # slip displacement within 1 cm, fluid volume within 10%, pose delta
        # within 5 mm / 5 deg).
        if not equivalent_entailment(base, alt_sim) or \
           not equivalent_effect_signature(base_sig, alt_sig):
            return ClosureVerdict(False, witness=alt,
                                  broken_predicate=diff(base, alt_sim),
                                  broken_effect=diff_sig(base_sig, alt_sig))
    return ClosureVerdict(True, certificate=effect_completeness_certificate(record))
```

The contract is accepted only when `substitution_closure` returns `True` for the full set of `substitution_variants` generated from the target embodiment map (e.g., swapping a parallel-jaw gripper for a suction cup, or a 6-DOF arm for a 7-DOF arm, while holding `RoleRef` bindings fixed). Variants are enumerated by structural substitution on the tool library's physical-realization slots, not by sampling. The `effect_completeness_certificate` records which of the 12 ontology predicates fired on the simulated effect signature and which effect classes (contact force, slip, fluid volume, pose delta) were observed; a verdict of `True` is reported as conditional on that certificate, and any effect class with no covering predicate is flagged as a certificate gap.

**Why this design.** We chose a typed semantic schema with explicit pre/post-condition predicates over a free-form natural-language action description because predicates are the only representation that can be mechanically checked for entailment across embodiments, accepting the cost that predicate inference from SoM/ToM grounding is noisy and must be simulator-validated. We chose substitution-closure over a learned invariance head because closure is a property of the rewrite relation itself and cannot be manufactured by a classifier trained on correlated embodiment pairs, accepting the cost that variant enumeration grows with the number of physical-realization slots. We chose precondition/postcondition entailment for tool binding over descriptor nearest-neighbor retrieval (the operation underlying Toolformer/Gorilla-style tool selection) because entailment certifies that the bound tool achieves the grounded action's postcondition, accepting the cost of a stricter bindability requirement that rejects some actions. We chose to pair the predicate check with a simulator-observed effect signature and an explicit completeness certificate because the predicate ontology alone cannot express contact-force, slip, or fluid-volume effects, so the verdict must be reported as conditional on the certificate rather than as an unconditional invariance claim. A domain expert would not describe SAC-Contract as a variant of Magma or Robota-RSI because neither defines a semantic layer whose invariance is a checkable closure property: Magma grounds into pixels/traces and Robota-RSI binds through a platform adapter, whereas SAC-Contract makes the adapter's correctness a verdict produced by the contract.

**Why it measures what we claim.** `substitution_closure` measures semantic invariance because the assumption that pre/post-condition entailment equivalence under role-preserving physical substitution is equivalent to task-semantic preservation holds when the predicates are a complete specification of the action's task-relevant effects; this assumption fails when an action has task-relevant effects not captured by the predicate set (e.g., contact-force side effects), in which case the verdict reflects predicate coverage rather than true semantic invariance. The effect-signature comparison and the `effect_completeness_certificate` are the operational check on that assumption: they record which effect classes were observed and which predicates fired, so a verdict of `True` is reported as conditional on the certificate and a certificate gap is surfaced rather than hidden. `entails(t.preconditions, record.preconditions)` measures binding faithfulness because the assumption that tool preconditions are necessary and sufficient for the grounded action's applicability holds when the tool library's metadata is accurate; this assumption fails when tool metadata is stale or embodiment-specific, in which case the metric reflects metadata quality rather than semantic match. The `broken_predicate` witness measures the locality of a closure failure because the assumption that the first differing predicate identifies the semantic break holds when predicates are independent; this assumption fails when predicates are jointly coupled, in which case the witness reflects an arbitrary first difference rather than the root cause, and the `broken_effect` field reports the corresponding effect-signature difference.

## Contribution

(1) SAC-Contract, a typed semantic action schema with a substitution-closure verdict that certifies embodiment-invariant mapping from Magma-style SoM/ToM grounded actions to Robota-RSI consolidated executable tool calls. (2) A design principle: semantic invariance of grounded-to-executable action mapping is a checkable closure property of the action contract, not an empirical property of adapter transfer. (3) A substitution-variant enumeration procedure over tool-library physical-realization slots that produces concrete broken-predicate witnesses for closure failures.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | LIBERO-Long unseen initial states (pilot: 25 tasks) | Tests transfer under embodiment remapping |
| Dataset | RoboDojo configurations (34 configs from Robota-RSI) | Second embodiment-remapping benchmark |
| Dataset | Real-robot gripper-swap setup (parallel-jaw vs. suction, 10 tasks) | Physical validation of closure verdict |
| Primary metric | Closure-verified task success rate | Measures semantic preservation across substitutions |
| Secondary metric | Raw task success rate | Separates execution success from verdict |
| Secondary metric | Verdict-vs-execution agreement (precision/recall of closure verdict against ground-truth execution failures) | Calibrates the verdict itself |
| Baseline | Magma | Grounded action without contract layer |
| Baseline | Robota-RSI | Consolidated tools without semantic closure |
| Baseline | Tool retrieval | Nearest-neighbor binding without entailment |
| Ablation-of-ours | SAC-Contract without closure check | Isolates closure verdict contribution |
| Ablation-of-ours | SAC-Contract without effect-signature check (predicate entailment only) | Isolates effect-completeness contribution |

### Why this setup validates the claim

LIBERO-Long with unseen initial states forces the agent to generalize beyond memorized trajectories, and it is the exact transfer setting where Robota-RSI's platform adapter already reports gains, so it provides a demanding but calibrated testbed for semantic preservation under embodiment remapping. RoboDojo's 34 configurations and the real-robot gripper-swap setup extend the test beyond a single benchmark so the contract can be assessed as a general certification tool rather than a LIBERO-Long artifact. The three baselines isolate distinct sub-claims: Magma tests whether grounded pixel/trace actions alone suffice, Robota-RSI tests whether consolidated tool libraries without an explicit closure layer suffice, and tool retrieval tests whether descriptor-similarity binding can substitute for precondition/postcondition entailment. The ablation, SAC-Contract with the closure check removed, is the load-bearing control: if removing closure does not degrade the primary metric, then the contract's central mechanism is not doing the work we claim. The second ablation, predicate entailment without the effect-signature check, isolates whether the effect-completeness certificate is doing real work. Closure-verified task success rate is the right primary metric because it jointly requires that the bound tool achieves the grounded postcondition and that the verdict certifies invariance across the enumerated substitution variants; a metric that only measured raw success would not distinguish semantic preservation from lucky embodiment-specific execution. Reporting raw success and verdict-vs-execution agreement separately prevents the two quantities from being conflated: agreement precision/recall tells us whether the closure verdict actually predicts execution failures, which is the direct test of the predicate-completeness assumption.

### Expected outcome and causal chain

**vs. Magma** — On a case where the same verbal intent must be realized by a different gripper geometry after an embodiment swap, Magma produces a pixel-and-trace action conditioned on the observed embodiment because its grounding has no explicit role or predicate layer. Our method instead lifts the SoM/ToM triple into typed roles and predicates, then binds a tool whose preconditions entail the record's, so we expect a noticeable gap on the embodiment-swapped subset but rough parity on in-distribution tasks where the original embodiment is unchanged.

**vs. Robota-RSI** — On a case where a consolidated skill's platform adapter silently assumes a parallel-jaw gripper but the target has a suction cup, Robota-RSI produces a successful-looking call whose physical realization breaks the intended effect because its adapter is a translation layer, not a checked contract. Our method instead enumerates substitution variants and rejects the binding with a broken-predicate and broken-effect witness, so we expect fewer silent failures and a higher closure-verified success rate concentrated on cross-embodiment layouts, with parity on same-embodiment layouts.

**vs. Tool retrieval** — On a case where two tools share a descriptor but differ in a precondition such as CLEAR_PATH, retrieval produces a nearest-neighbor binding that fails at execution because descriptor similarity does not entail applicability. Our method instead binds only when preconditions and postconditions entail, so we expect a clear advantage on ambiguous-library subsets and a slightly higher rejection rate on genuinely unbindable actions, which is the intended stricter behavior.

### What would falsify this idea

If the closure-verified success gain is uniform across all subsets rather than concentrated on the embodiment-swapped and ambiguous-library subsets where the predicted failure modes occur, or if the no-closure ablation matches the full method, then the central claim that substitution-closure is the load-bearing mechanism is wrong. Additionally, if verdict-vs-execution agreement precision/recall is near chance, or if the effect-signature ablation matches the full method, then the closure verdict is measuring predicate coverage rather than semantic invariance and the effect-completeness certificate is not doing the work we claim.

## References

1. Robota-RSI: Toward Unified Harness Pre-Training, Consolidation, and Post-Training for Robot-Use Agents
