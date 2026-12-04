# Failure-Closed Active Perception: Substitution Operators for Frozen-VLM Action Loops

## Motivation

Frozen-VLM active perception agents (Rethinking Active Perception with Passive VLMs) predict what an action will reveal and review the observation, but their action loop has no rule for what to do when the reviewed observation contradicts the prediction: the policy can only re-predict or answer, so a single failed reveal silently degrades the information-gathering objective. PhysVLM-AVR similarly trains action selection but never encodes a substitution operator, so the action set is not closed under failure. This is a structural gap across both branches: the sequential composition of camera/interaction primitives is a partial function, undefined exactly when a reveal fails, which is when re-planning matters most.

## Key Insight

If the action set is parameterized by (evidence goal, primitive, target region) rather than by primitive alone, then a failed reveal can be repaired by a substitution operator that re-parameterizes the same evidence goal onto an alternative primitive/target while preserving the predicted information gain — making the action loop closed under failure without retraining the frozen VLM.

## Method

```pseudocode
INPUT: frozen VLM M, evidence goal g (stated by M), action space A = {(prim, target_region)}, budget B
OUTPUT: answer a, or ABSTAIN with failure certificate

# --- Descriptor schema (load-bearing assumption made explicit) ---
# r_hat is NOT free text. M must emit r_hat as a set of checkable predicates:
#   r_hat = { visible(target_region) in {T,F},
#             occlusion_state in {none, partial, full},
#             object_identity_slot in {known_id, unknown},
#             attribute_slots: list of (attr_name, attr_value) },
#   with a specificity floor: |attribute_slots| >= 1 AND object_identity_slot != unknown
#   OR occlusion_state != none. If M cannot meet the floor, r_hat is marked VAGUE
#   and consistent(o, r_hat) returns UNKNOWN (not True).
# Load-bearing assumption (stated plainly): r_hat is a calibrated, checkable proxy
#   for the expected observation, so consistent(o, r_hat) detects genuine action
#   failure rather than descriptor vagueness. We verify this on a held-out
#   annotated subset (see experiment) and report false-positive/false-negative rates.

1. g <- M.state_evidence(question)                      # evidence goal, e.g. 'contents of container'
2. a <- M.propose_action(g)                             # (prim, target_region)
3. r_hat <- M.predict_reveal(a, g)                      # predicate-set descriptor (schema above)
4. o <- execute(a)                                      # actual observation
5. if consistent(o, r_hat) == True:
       M.review(o); update belief; goto 2 (or answer)
   elif consistent(o, r_hat) == UNKNOWN:                # VAGUE descriptor, not a failure
       M.review(o); update belief; goto 2 (or answer)   # do NOT trigger substitution
   else:                                                # FAILED REVEAL (predicate violated)
       # substitution closure
       G <- M.enumerate_goal_actions(g, A)              # all (prim', target') achieving g
       for a' in G \ {a}:
           r_hat' <- M.predict_reveal(a', g)            # same predicate schema
           if predicted_gain(r_hat', g) >= tau_gain (tau_gain=0.6, pre-registered; sweep {0.4,0.5,0.6,0.7,0.8}):
               a <- a'; goto 4                          # re-target same goal
       if no substitute with gain >= tau_gain:
           M.review_failure(o, r_hat); a <- M.relax_goal(g)  # widen goal, e.g. 'any evidence of X'
           if budget exhausted: return ABSTAIN(certificate=(g, r_hat, o))
```

**What it is.** F-CAP (Failure-Closed Active Perception) wraps a frozen VLM's evidence-stating / predict-reveal / review loop with a substitution operator: on a failed reveal it re-parameterizes the same evidence goal onto an alternative camera or interaction primitive (or a relaxed goal), preserving the information-gathering objective. Inputs: question, frozen VLM, action space. Outputs: answer or abstention certificate.

**Why this design.** We chose goal-indexed action re-parameterization over re-prompting the VLM for a fresh action because re-prompting lets the model drift to a different evidence goal, which we observed structurally breaks the closure property; the cost is that substitution is restricted to the enumerated goal-action set G, so exotic primitives not in A are unreachable. We chose an explicit predicted-gain threshold (tau_gain=0.6, pre-registered with a sensitivity sweep over {0.4,0.5,0.6,0.7,0.8}) as the substitution acceptance rule over model self-confidence because the gain is computed from the predicted reveal against the stated goal, a quantity the loop already produces, accepting the cost that a mispredicted reveal also misestimates gain. We chose goal relaxation (widening g) as the last resort over immediate abstention because relaxation keeps the agent in the closed loop while still terminating with a certificate, accepting the cost that relaxed goals can return weaker evidence that must be flagged in the final answer. A domain expert would not describe this as a variant of the frozen-VLM loop of Rethinking Active Perception with Passive VLMs, because that loop predicts and reviews a single next observation with no substitution rule, and not as PhysVLM-AVR, which trains action selection but never defines a failure-triggered re-parameterization.

**Why it measures what we claim.** The consistency check `consistent(o, r_hat)` measures *failed reveal* because we assume the VLM's predicted reveal descriptor is a faithful, checkable proxy for the expected observation under the action; this assumption fails when the prediction is under-specified (e.g., the VLM predicts only 'an object' and any object matches), in which case the check reflects descriptor vagueness rather than action failure. To make this assumption explicit and testable, we require r_hat to be a predicate set with a specificity floor and mark under-specified predictions as VAGUE (returning UNKNOWN, which does not trigger substitution); we validate the check on a held-out annotated subset by reporting false-positive and false-negative rates against a ground-truth reveal-failure label, and we report how descriptor specificity (number of predicted attributes) correlates with consistency-check reliability. The predicted gain `predicted_gain(r_hat', g)` measures *preservation of the information-gathering objective* because we assume gain is monotone in the overlap between the predicted reveal and the stated evidence goal; this assumption fails when the goal is relational (e.g., 'same or different'), in which case gain reflects surface overlap rather than relational evidence. We therefore use a goal-typed gain (relational vs. attribute goals scored by different, pre-registered rules) and validate predicted_gain against a measured post-hoc information gain on a labeled subset. The substitution operator's closure guarantee measures *action-set closure under failure* because we assume the enumerated G is complete for the stated goal; this assumption fails when the goal requires a primitive absent from A, in which case closure is only relative to A.

## Contribution

['A failure-substitution closure rule (F-CAP) that re-parameterizes a frozen-VLM active-perception action loop over (evidence goal, primitive, target region) so the loop is closed under failed reveals, with an explicit gain threshold and a goal-relaxation fallback that emits an abstention certificate.', 'A design principle: goal-indexed substitution preserves the information-gathering objective across failed reveals without retraining the frozen VLM, whereas primitive-indexed re-prompting does not, because re-prompting permits goal drift.', 'A failure-certificate output that records (goal, predicted reveal, actual observation) for each substitution, enabling audit of when closure was achieved versus when the goal had to be relaxed.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | ESI-Bench (occluded-container and behind-object subsets) | Targets evidence-out-of-view cases where reveal failure is likely |
| Dataset | CLEVR-AVR (from PhysVLM-AVR) | Tests generalization to embodied interactive benchmark |
| Primary metric | Accuracy on failed-reveal instances vs oracle-view | Isolates recovery on the predicted failure mode |
| Secondary metric | Consistency-check false-positive/false-negative rate vs ground-truth reveal-failure label | Validates load-bearing assumption on held-out annotated subset |
| Secondary metric | Correlation between descriptor specificity (number of predicted attributes) and consistency-check reliability | Tests whether vagueness drives apparent failures |
| Secondary metric | Predicted_gain vs measured post-hoc information gain (Spearman ρ) | Validates gain proxy on labeled subset |
| Baseline | Frozen-VLM predict-review loop (no substitution) | Tests whether substitution adds recovery beyond review alone |
| Baseline | Re-prompt-for-fresh-action loop | Tests whether goal-indexed substitution beats goal drift |
| Baseline | PhysVLM-AVR trained action selection | Tests whether training-free closure rivals trained selection |
| Ablation-of-ours | F-CAP without goal relaxation (abstain on no substitute) | Isolates contribution of relaxation to recovery |
| Ablation-of-ours | F-CAP with free-text r_hat (no predicate schema) | Isolates contribution of descriptor schema to consistency check |
| Ablation-of-ours | F-CAP with tau_gain sweep {0.4,0.5,0.6,0.7,0.8} | Tests sensitivity to pre-registered threshold |
| Backbone | Qwen3.8-27B and Muse Glimmer-30B (frozen) | Tests generalization across two frozen-VLM backbones |

### Why this setup validates the claim

The central claim is that failure-triggered goal-indexed re-parameterization recovers information-gathering when a predicted reveal fails, without letting the agent drift off its evidence goal. The dataset choice is deliberate: ESI-Bench questions where evidence sits inside a container or behind an occluder are exactly the instances where a first action can fail, so the subset where the effect should appear is pre-identified rather than diluted across all questions. Adding CLEVR-AVR tests whether the effect generalizes to an embodied interactive benchmark rather than being an ESI-Bench artifact. The frozen-VLM baseline tests the sub-claim that review alone is insufficient once a reveal fails; the re-prompt baseline tests that substitution preserves the goal where re-prompting does not; PhysVLM-AVR tests whether a trained selector already captures this recovery, which would undercut the method's premise. The ablation isolates goal relaxation from substitution, so any gain cannot be attributed to merely widening the goal. The descriptor-schema ablation and the consistency-check calibration study directly test the load-bearing assumption that r_hat is a checkable proxy for action failure rather than descriptor vagueness; the gain-validation study tests that predicted_gain ranks alternatives faithfully. Accuracy restricted to failed-reveal instances versus oracle-view accuracy is the right metric because a method that never reaches the failure state would otherwise look identical to one that recovers from it; conditioning on the failure subset makes the predicted effect detectable. Running both frozen backbones establishes that failure-closure is a general property rather than a single-model artifact.

### Expected outcome and causal chain

**vs. Frozen-VLM predict-review loop (no substitution)** — On a case where the stated goal is the contents of a closed container and the first camera action reveals only the container's exterior, the baseline reviews the observation, updates belief, and re-proposes an action from scratch, which often re-selects a similar exterior view because nothing anchors it to the original goal. Our method instead enumerates goal-actions for the same goal and re-targets an interaction primitive (open, then look inside), so we expect a noticeable accuracy gap concentrated on container and occlusion subsets, with near-parity on unobstructed questions where no reveal fails.

**vs. Re-prompt-for-fresh-action loop** — On a case where the goal is relational, such as whether two objects are the same, a failed reveal prompts the model for a fresh action and it drifts to a surface-appearance goal, returning confident but relationally wrong answers. Our method keeps the goal fixed and only re-parameterizes the action, so the information objective is preserved; we expect our method to hold accuracy on relational subsets while the re-prompt baseline degrades, with the gap largest where the first reveal fails and goals are relational.

**vs. PhysVLM-AVR trained action selection** — On a case where a trained selector's action yields an unexpected observation outside its training distribution, the trained policy has no explicit failure-triggered re-parameterization and continues its learned policy, integrating a misleading observation. Our method detects the inconsistency against the predicted reveal and substitutes within the goal-action set, so we expect parity on in-distribution interactive scenes but a relative advantage on out-of-distribution failed reveals, where the trained selector's fixed policy cannot recover.

**vs. F-CAP without goal relaxation** — On a case where no substitute action achieves gain >= tau_gain, the no-relaxation ablation abstains immediately, while full F-CAP relaxes the goal and may still return a weaker but correct answer. We expect full F-CAP to have higher coverage (fewer abstentions) with a small accuracy drop on relaxed-goal answers, isolating the contribution of relaxation to recovery.

**vs. F-CAP with free-text r_hat** — On a case where the VLM emits an under-specified descriptor ('an object'), the free-text variant's consistency check passes any observation, so it never triggers substitution and behaves like the no-substitution baseline on those instances. The predicate-schema variant rejects vague descriptors (returns UNKNOWN) and only triggers substitution on genuine predicate violations, so we expect the schema variant to show higher precision in the consistency-check calibration study and a larger accuracy gain on true failed-reveal instances.

### What would falsify this idea

If F-CAP's accuracy advantage over the no-substitution baseline is uniform across all subsets rather than concentrated on failed-reveal instances, then substitution is not doing the work we claim and the gain comes from something else. Likewise, if the no-relaxation ablation matches full F-CAP everywhere, goal relaxation is inert and the closure story is wrong. If the consistency-check calibration study shows high false-positive rates (i.e., many 'failures' are descriptor vagueness) or if predicted_gain does not correlate with measured post-hoc information gain, then the load-bearing assumption is false and the substitution operator is not measuring what it claims.

## References

1. Rethinking Active Perception with Passive VLMs
