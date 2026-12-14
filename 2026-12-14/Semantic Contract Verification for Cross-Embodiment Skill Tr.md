# Semantic Contract Verification for Cross-Embodiment Skill Transfer

## Motivation

OpenSauce separates platform-agnostic task skills from platform-bound MCPs and reports strong aggregate transfer success, but it provides no invariant tying a skill's semantics to the target embodiment's action space, sensor frames, or success predicate; the MCP is trusted to bridge them. This structural gap recurs across skill-transfer systems: SRSA predicts transfer success and retrieves skills by aggregate performance, and STAR/GO-Skill abstract skills without embodiment-indexed semantic specifications, so a skill can appear to transfer while its preconditions, object roles, or action-effect relations are silently re-interpreted by the target platform. The root cause is that transfer is gated by outcome-level success rather than by a checkable correspondence between the skill's semantic specification and the target embodiment's operational interface.

## Key Insight

A skill transfers to a new embodiment only if there exists a verified simulation relation between the skill's embodiment-indexed semantic contract and the target MCP's exposed action, frame, and predicate interfaces, which is a structural equivalence condition that aggregate success rates cannot certify because they conflate semantic mismatch with execution noise.

## Method

**What it is.** We introduce **SCV (Semantic Contract Verification)**, a layer that augments each OpenSauce-style distilled task skill with an explicit embodiment-indexed semantic contract and requires every target environment MCP to expose a conformance interface. Given a skill contract `C_s` and a target MCP `M_t`, SCV produces a transfer decision `{accept, reject, repair}` together with a set of violated contract clauses and, when repairable, a translated contract `C_s^t` bound to the target's action space, sensor frames, and success predicate.

**Load-bearing assumption (stated explicitly).** SCV's certificate is only as sound as the audited interface: we assume that `M_t.conformance_probe`, `M_t.entity_resolver`, and `M_t.success_predicate_impl` are faithful and complete specifications of the target embodiment's true state, frame, and success semantics, so that a returned witness or an empty violation set certifies true semantic correspondence rather than merely probe coverage. This assumption is not taken on trust: step 5 audits probe soundness by injecting known semantic perturbations into `M_t` and measuring the probe's sensitivity and specificity, and any clause whose witness cannot be re-validated against an embodiment-independent channel is recorded as `UNKNOWN` rather than `HOLDS`.

**How it works.**

```pseudocode
# Inputs: skill contract C_s, target MCP M_t
# C_s fields: preconditions, postconditions, object_role_bindings,
#             action_effect_relations, success_predicate_schema
# M_t exposes: action_space, sensor_frames, success_predicate_impl,
#              conformance_probe(contract_clause) -> {holds, witness},
#              raw_state_log() -> embodiment-independent state/sensor trace
# Ground-truth channel G_t (outside M_t.success_predicate_impl):
#   physics-simulator ground truth in sim, human-labeled episode
#   outcomes in real; used only to re-validate witnesses and audit probes

1. NORMALIZE(C_s, M_t):
     map each object_role_binding to a target entity via
       M_t.entity_resolver(role)  # must return unique entity or NONE
     map each precondition/postcondition atom to a target
       predicate over M_t.sensor_frames and M_t.state
     map each action_effect_relation (a, e) to a target
       (a_t, e_t) pair using M_t.action_space.affordance_map(a)

2. STRUCTURAL_EQUIVALENCE_CHECK(C_s, M_t):
     for each clause c in normalized contract:
       result = M_t.conformance_probe(c)
       if result.witness is empty:
         record violation(c, result)
       else:
         # witness must be re-validatable against the independent channel
         if not revalidate(result.witness, M_t.raw_state_log(), G_t):
           record UNKNOWN(c, result)   # probe coverage, not HOLDS
     # action-effect correspondence is checked by counterfactual
     # intervention: execute a_t in a sandboxed reset state and
     # verify e_t holds within tolerance tau, where tau is derived per
     # target platform from measured sensor noise (tau = 2 * sigma_noise,
     # sigma_noise estimated from 10 repeated no-op resets; tau=0.05 is
     # the fallback when noise estimation is unavailable)
     for each (a_t, e_t) in mapped action_effect_relations:
       w = sandbox_execute(M_t, a_t)
       if not holds(e_t, w, tau):
         record violation(action_effect, a_t, e_t)

3. PREDICATE_CORRESPONDENCE_CHECK:
     # compare success_predicate_schema against M_t.success_predicate_impl
     # via active boundary search rather than a fixed 20-state sample:
     # start from 20 seeded states drawn from M_t, then run 5 rounds of
     # targeted sampling around states where the two predicates disagree
     # (perturb the state by +/- 0.1 in the task-relevant coordinates),
     # reporting the mismatch rate as a function of probe budget
     # (20, 40, 80, 160 states) with a 95% Wilson confidence interval
     for state in active_probe_states(M_t, seed_n=20, rounds=5, budget_max=160):
       if C_s.success_predicate_schema(state) != M_t.success_predicate_impl(state):
         record violation(predicate_mismatch, state)

4. DECISION_RULE (closed-form, no learned router):
     if violations == empty and UNKNOWN == empty: return ACCEPT, C_s
     if all violations are in {object_role_binding, frame_mapping}
        and M_t.entity_resolver has a unique repair candidate:
          return REPAIR, TRANSLATE(C_s, M_t, violations)
     else: return REJECT, violations

5. PROBE_SOUNDNESS_AUDIT (run once per target MCP before gating):
     # inject known semantic perturbations into M_t and require the probe
     # to flag them; a silent probe is detected instead of trusted
     perturbations = [swap two object_role_bindings,
                      rotate a sensor frame by 90 degrees,
                      shift the success threshold by +/- 0.1,
                      alias an affordance name to a different action]
     for p in perturbations:
       M_t_p = inject(M_t, p)
       flagged = (conformance_probe(M_t_p, p.clause).witness is empty)
       record probe_sensitivity / probe_specificity for p
     # report sensitivity and specificity alongside the violation set;
     # if sensitivity < 0.8 on any perturbation class, mark all clauses
     # of that class as UNKNOWN rather than HOLDS
```

Execution of the skill on `M_t` is gated: the skill runs only on `ACCEPT` or on a `REPAIR` contract that re-passes steps 2–3.

**Why this design.** We chose an explicit, clause-level contract with an MCP-exposed conformance probe over a learned transfer-success predictor (as in SRSA) because a predictor only ranks skills by expected aggregate success and cannot localize which semantic clause fails; accepting the cost that contract authoring requires the distilling agent to emit structured clauses rather than free-form skill text. We chose counterfactual sandbox intervention for action-effect correspondence over static schema matching because action names and sensor frames differ arbitrarily across embodiments and only an executed witness can confirm that `a_t` produces `e_t`; accepting the cost of a small number of target-platform rollouts per skill. We chose a closed-form decision rule over a learned router because the accept/repair/reject boundary is fully determined by the violation set and the presence of a unique entity repair, removing the controller-as-hard-problem failure mode of two-module architectures; accepting the cost that ambiguous multi-candidate repairs are conservatively rejected. We chose to re-validate every probe witness against an embodiment-independent ground-truth channel and to audit probe soundness by perturbation injection, because the probe is authored by the same agent that authored the skill and the MCP, so an unchecked probe would certify its own coverage rather than true semantic correspondence; accepting the cost of a small labeled ground-truth set per target platform. A domain expert would not describe SCV as a variant of SRSA or OpenSauce: SRSA retrieves and fine-tunes by predicted transfer success, and OpenSauce assumes the MCP bridges semantics, whereas SCV certifies a structural correspondence between the skill's semantic contract and the target MCP's interfaces before any execution.

**Why it measures what we claim.** The structural-equivalence violation set measures semantic transferability because we assume that a clause holds on the target embodiment if and only if the MCP's conformance probe returns a witness under the target's own state and frame definitions, and that the witness is re-validatable against an embodiment-independent ground-truth channel; this assumption fails when the MCP's probe is itself an incomplete or mis-specified interface, in which case the violation set reflects probe coverage rather than true semantic mismatch, which is why step 5 reports probe sensitivity and specificity and why un-revalidatable witnesses are recorded as UNKNOWN rather than HOLDS. The counterfactual action-effect check measures required action-effect correspondence because we assume that executing `a_t` in a sandboxed reset state is a faithful intervention on the target dynamics; this assumption fails when sandbox dynamics differ from deployment dynamics (e.g., contact-rich assembly), in which case the check reflects sandbox fidelity rather than deployed effect correspondence. The predicate-correspondence mismatch count measures success-predicate equivalence because we assume the active boundary search finds states representative of the target's success region; this assumption fails when the success region is narrow or discontinuous, in which case the mismatch count reflects probe sampling rather than predicate divergence, which is why the mismatch rate is reported as a function of probe budget with confidence intervals.

## Contribution

['A semantic contract schema and MCP conformance interface (SCV) that makes the skill-to-embodiment correspondence explicit and checkable via clause-level witnesses, counterfactual action-effect interventions, and success-predicate probe agreement.', 'A closed-form transfer decision rule (accept/repair/reject) that gates skill execution on verified structural equivalence rather than aggregate success, with contract translation for repairable role and frame mismatches.', 'An analysis of how aggregate-success transfer evaluation conflates semantic mismatch with execution noise, operationalized as the violation-set decomposition produced by SCV.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | OpenSauce transfer suite, scoped first to sim-to-sim across the eight simulation platforms; one real-robot case study on a single embodiment | Matches the skill-transfer target and embodiment variation |
| Primary metric | Gated transfer success rate | Directly tests whether contracts certify usable transfers |
| Secondary metric | Violation-set precision/recall against ground-truth labels on a deliberately mismatched MCP benchmark (frame swaps, predicate inversions, affordance aliasing) | Tests whether violation sets recover true semantic mismatches |
| Secondary metric | Probe sensitivity/specificity from the perturbation audit; predicate-mismatch rate vs. probe budget (20/40/80/160 states) with 95% Wilson CI | Tests the probe-faithfulness assumption directly |
| Baseline | OpenSauce without SCV | Isolates the value of contract verification |
| Baseline | SRSA-style transfer-success predictor | Tests clause localization versus aggregate ranking |
| Baseline | Learned accept/repair/reject router | Tests closed-form rule versus learned routing |
| Ablation-of-ours | SCV without sandbox action-effect check | Isolates counterfactual intervention contribution |
| Ablation-of-ours | SCV without probe-soundness audit and witness re-validation | Isolates the contribution of breaking the self-reference |
| Cost metric | Contract-authoring time (LLM auto-generation with fixed schema + human spot-checks) and probe-implementation effort | Makes the authoring cost explicit |

### Why this setup validates the claim

The central claim is that clause-level semantic contracts certified against a target MCP before execution make skill transfer more reliable than either unverified MCP bridging or aggregate transfer-success prediction. OpenSauce without SCV tests whether verification itself matters: it is the same distilled-skill pipeline with the gate removed. The SRSA-style predictor tests a different sub-claim, namely that a scalar transfer-success score cannot localize which semantic clause fails and therefore cannot support repair. The learned router tests whether the closed-form decision rule is sufficient, or whether routing must be learned. The ablation removes the executed action-effect witness, isolating the contribution of counterfactual sandbox intervention from static clause checking. The second ablation removes the probe-soundness audit and witness re-validation, isolating the contribution of breaking the self-reference between the audited interface and the certificate. The deliberately mismatched MCP benchmark supplies ground-truth violation labels so that violation-set precision and recall can be measured directly rather than inferred from success rates. Gated transfer success rate is the right primary metric because it measures exactly the quantity SCV claims to improve: the fraction of attempted transfers that are accepted or repaired and then succeed, rather than merely ranked as promising. A gain concentrated on transfers where the baselines accept semantically mismatched skills would support the mechanism; a uniform gain would not.

### Expected outcome and causal chain

**vs. OpenSauce without SCV** — On a case where the target MCP exposes a superficially similar action name but a different sensor frame or success predicate, the baseline accepts the skill and executes it, producing silent failure or a wrong-object grasp because the MCP bridges names without certifying clause-level correspondence. Our method instead runs the structural-equivalence and predicate-correspondence checks, records the violated frame or predicate clause, and rejects or repairs before execution. We expect a noticeable success gap on frame- and predicate-mismatched transfers, with near-parity on transfers whose MCPs already match the source semantics.

**vs. SRSA-style transfer-success predictor** — On a case where a skill library contains a high-scoring skill whose object-role binding is wrong for the new task, the predictor ranks it first and fine-tunes it, wasting samples and converging to a locally plausible but semantically wrong policy because its aggregate score cannot localize the failing clause. Our method instead reports the specific object-role violation and either repairs the binding or rejects the skill, so it avoids the mis-ranked fine-tuning path. We expect fewer wasted adaptation attempts and a larger success gap on multi-candidate libraries where ranking is ambiguous, with parity on single-skill libraries.

**vs. Learned accept/repair/reject router** — On a case where the violation set is small and unambiguous but the learned router has not seen that embodiment, the router misclassifies the transfer because its decision boundary is fit to training embodiments rather than to the violation structure. Our method instead applies the closed-form rule, so the same violation set deterministically yields accept, repair, or reject. We expect the learned router to match us on familiar embodiments but to degrade on held-out embodiments, while our method stays stable, with the gap concentrated on unseen-embodiment transfers.

**vs. SCV without probe-soundness audit and witness re-validation** — On a deliberately mismatched MCP whose probe checks only action names (a frame-swapped MCP), the unaudited variant returns a spurious witness and accepts the skill, so its false-accept rate on the mismatched-MCP benchmark should be higher than full SCV's. Full SCV's perturbation audit should report low sensitivity for that perturbation class and mark the affected clauses UNKNOWN, and its violation-set precision/recall against the ground-truth labels should exceed the unaudited variant's. We expect the gap to be concentrated on the perturbation classes where the probe is silent, with parity on MCPs whose probes are faithful.

### What would falsify this idea

If SCV's gain over OpenSauce without SCV is uniform across matched and mismatched MCP transfers, or if the sandbox-free ablation performs identically to full SCV on contact-rich assembly transfers, then the claimed clause-level and counterfactual mechanisms are not what produce the effect and the central claim is wrong. Likewise, if the probe-soundness audit reports high sensitivity and specificity on all perturbation classes yet full SCV's false-accept rate on the mismatched-MCP benchmark is no lower than the unaudited variant's, then the probe-faithfulness assumption is not what the certificate depends on and the self-reference repair is ineffective.

## References

1. From My Robot to Yours: Turning Local Experience into Transferable Robot Skills
