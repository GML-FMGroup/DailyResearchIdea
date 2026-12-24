# Contract-Certified Reflective Policy Updates for Vision-Language-Action Models

## Motivation

Across the vision-language-action literature, action representations are repeatedly made more expressive or better preserved — CoT-VLA adds visual chain-of-thought goals, OTTER freezes aligned encoders, and knowledge insulation protects the VLM backbone — yet none of these branches establishes certified action-to-execution closure under distribution shift. AuroRUA's ReF^2T is the sharpest instance of the residual gap: it resumes exploration from the failure-root turn and uses audit-agent reflections to produce corrected trajectories, but it never certifies that the audited failure-to-corrected-policy mapping is sound, so a reflection that looks promising in the nominal simulation can still commit a policy whose actions violate executable preconditions once objects, arms, or dynamics shift. The root cause is structural: conversational action tokens are treated as a faithful proxy for executable control, with no intermediate layer that maps a failure trajectory to a checkable precondition/postcondition contract over robot primitives before any policy update is committed.

## Key Insight

A failure-to-policy update is sound exactly when the corrected trajectory's symbolic contract is certified by a runtime monitor under perturbation and distribution-shift tests, so the reflective loop's acceptance decision can be grounded in executable pre/postcondition closure rather than in the plausibility of conversational action tokens.

## Method

## CEPRA: Contract-Enforced Policy Reflective Adaptation

**(A) What it is.** CEPRA is a verifiable execution-semantics layer inserted between AuroRUA's ReF^2T reflective loop and its policy update. Its inputs are an audited failure trajectory (turn sequence, failure-root turn, audit-agent reflection, candidate corrected trajectory) and a library of executable robot primitives with declared preconditions and postconditions; its outputs are either a committed policy update (a fine-tuning batch accepted into the VLA's training set), a rejected reflection with a counterexample trace that is fed back to the audit agent, or an explicit `uncertified` label when the executed states fall outside the declared validity envelope of the synthesized contracts. The primitive library is a closed set of 10 primitives covering the LIBERO task suite (grasp, lift, move_to, place, push, open_gripper, close_gripper, rotate_wrist, release, retract); each primitive schema is authored by the domain expert as a first-order predicate template over the state variables (object pose x,y,z, yaw; gripper aperture; contact flag; arm joint configuration) and is versioned in a single YAML file.

**(B) How it works.**

```pseudocode
# Phase 1: Contract synthesis from the audited failure
# Input: failure trajectory tau_fail, failure-root turn r, audit reflection rho,
#        candidate corrected trajectory tau_corr, primitive library P (10 primitives)
# Predicate language: first-order conjunctions over state variables
#   pose(obj) in [x_min,x_max] x [y_min,y_max] x [z_min,z_max],
#   gripper in {open, closed}, contact(obj, gripper) in {0,1},
#   arm_config in joint-limit box; each predicate carries a validity envelope
#   (the state region over which it is asserted to hold) and a margin eps=0.5cm.
for each primitive call p in tau_corr:
    # inference rule: take the observed state delta (s_before, s_after) at p in
    # tau_corr, intersect with P's declared schema template, and keep the minimal
    # conjunction of predicates that is satisfied by s_before (for Pre_p) and
    # s_after (for Post_p) and that is violated at the failure-root turn r in
    # tau_fail; predicates not touched by the delta are dropped.
    contract[p] = (Pre_p, Post_p, envelope_p)   # envelope_p = declared validity region
    # worked example (LIBERO pick-and-place, primitive 'grasp'):
    #   Pre_grasp  = pose(obj) in [x0-3cm,x0+3cm] x [y0-3cm,y0+3cm] x [z0-2cm,z0+2cm]
    #                AND gripper == open AND contact(obj,gripper) == 0
    #   Post_grasp = contact(obj,gripper) == 1 AND gripper == closed
    #   envelope_grasp = the same pose box expanded by 1cm, z in [z0-3cm,z0+3cm]

# Phase 2: Runtime monitor certification (adaptive, boundary-seeking)
certified = True
uncertified = False
counterexamples = []
for each perturbation delta in D_perturb:          # base set: object pose jitter +-2cm,
                                                   # mass/friction scaling 0.8-1.2x,
                                                   # camera viewpoint shift +-10deg
    for each primitive call p in tau_corr:
        s_pre = execute_prefix(tau_corr, before=p, perturb=delta)
        if not inside_envelope(s_pre, envelope_p, eps=0.5cm):
            uncertified = True
            counterexamples.append((p, delta, 'outside_envelope', s_pre))
        if not Pre_p(s_pre):
            certified = False
            counterexamples.append((p, delta, 'precondition_violated', s_pre))
        s_post = execute_primitive(p, s_pre, perturb=delta)
        if not Post_p(s_post):
            certified = False
            counterexamples.append((p, delta, 'postcondition_violated', s_post))
# boundary-seeking extension: for each predicate in contract[p], run a 20-step
# coordinate search on the perturbation axis (pose x/y/z, mass, friction) that
# maximizes the predicate margin violation; record the boundary state and add
# it to counterexamples if the boundary lies inside envelope_p.

# Phase 3: Distribution-shift stress test (held-out shift suite)
for each shift sigma in D_shift:                    # unseen object instances,
                                                   # unseen arm (AgileX Piper),
                                                   # lighting/texture shift
    rollout = execute_under_shift(tau_corr, sigma)
    if not contract_holds_along(rollout, contract):
        certified = False
        counterexamples.append(('shift', sigma, 'contract_broken', rollout))

# Phase 4: Commit, reject, or abstain
if certified and not uncertified and len(counterexamples) == 0:
    commit_policy_update(tau_corr)                  # add to VLA fine-tuning batch
elif uncertified:
    abstain_and_feedback(rho, counterexamples)      # emit 'uncertified', audit agent re-reflects
else:
    reject_and_feedback(rho, counterexamples)       # audit agent re-reflects
```

The monitor's perturbation set `D_perturb` and shift suite `D_shift` are fixed before training and held out from the reflective loop; certification is a deterministic predicate over executed traces, not a learned score. The load-bearing assumption is stated explicitly: a trajectory that satisfies the synthesized contracts under every perturbation in `D_perturb` and every shift in `D_shift`, with all executed states inside the declared validity envelopes, is treated as executably sound for the purpose of committing a policy update; this is a statement about the tested suite and the declared envelopes, not about the full deployment distribution, and the `uncertified` label plus the reported envelope boundary make the scope of the claim explicit rather than assumed.

**(C) Why this design.** We chose symbolic precondition/postcondition contracts over a learned success classifier because a classifier's decision is itself an unverified proxy for executability, which would reproduce the very gap CEPRA is meant to close, accepting the cost that contract synthesis must be hand-specified per primitive schema. We chose deterministic runtime-monitor certification over a learned verifier or a self-confidence gate because calibrated correctness probabilities for action tokens are an open problem, accepting the cost that certification is conservative and rejects some genuinely correct reflections. We chose to run perturbation and distribution-shift tests before committing any policy update rather than after deployment because a post-hoc filter cannot prevent a bad reflection from contaminating the VLA's fine-tuning batch, accepting the cost of extra simulation rollouts per accepted update. We chose to attach declared validity envelopes and an explicit `uncertified` abstention label rather than a bare binary accept because a finite suite certifies only the traces it executes, accepting the cost that some reflections are neither accepted nor rejected and must be re-reflected. A domain expert would not describe CEPRA as a variant of AuroRUA's ReF^2T or of LLaRA-style conversational action tuning: those methods decide what to explore and how to represent actions, whereas CEPRA changes the acceptance semantics of the reflective loop itself by requiring executable contract closure, a property neither ReF^2T nor LLaRA produces.

**(D) Why it measures what we claim.** The certification predicate `certified` measures action-to-execution soundness because the assumption that a trajectory satisfying Pre_p/Post_p under every perturbation in `D_perturb` and every shift in `D_shift`, with states inside the declared envelopes, will satisfy them under deployment conditions holds only if `D_perturb` and `D_shift` cover the deployment distribution's support; this assumption fails when deployment contains a shift mode absent from the suite (e.g., a novel contact geometry), in which case `certified` reflects robustness to the tested suite rather than true executable closure. The counterexample count measures the specificity of a reflection's failure diagnosis because the assumption that a violated predicate localizes the failure-root turn holds only if the primitive schema's predicates are causally tied to the observed failure; this assumption fails when a failure is caused by a latent state not represented in the schema (e.g., cable tension), in which case the counterexample reflects a schema-level mismatch rather than the true failure cause. The rejection-and-feedback loop measures whether ReF^2T's reflective exploration is being steered toward contract-satisfying corrections because the assumption that audit-agent reflections respond to counterexample traces holds only if the reflection mechanism conditions on them; this assumption fails when the audit agent ignores the trace and re-proposes a similar trajectory, in which case the loop reflects reflection inertia rather than contract-guided search. The certified-update acceptance rate measures reduction in unsound reflection injection because the assumption that accepted contract-satisfying updates translate into higher downstream deployment success under shift holds only if the accepted set is not overfit to the fixed perturbation suite and the conservative gate does not discard correct reflections; this assumption fails when accepted updates overfit `D_perturb` or when the gate's conservatism dominates, in which case the acceptance rate reflects suite coverage and gate strictness rather than downstream soundness, which is why it is reported jointly with a held-out never-tuned shift probe, an abstention rate, and a downstream deployment-success metric.

## Contribution

(1) CEPRA, a verifiable execution-semantics layer that maps audited failure trajectories to symbolic precondition/postcondition contracts over executable robot primitives and gates ReF^2T policy updates on runtime-monitor certification under perturbation and distribution-shift suites. (2) A design principle for reflective VLA training: acceptance of a corrected action policy should be conditioned on executable contract closure rather than on the plausibility of conversational action tokens, with rejected reflections returning counterexample traces to the audit agent. (3) A contract-schema specification and certification protocol for single-arm manipulation primitives that can be reused as a test harness for any reflective VLA loop.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | LIBERO simulation + real AgileX Piper transfer | Matches AuroRUA's simulation-to-real shift regime |
| Primary metric | Certified-update acceptance rate | Directly measures contract closure of committed updates |
| Co-primary metric | Downstream deployment success on held-out shift probe | Validates acceptance rate as proxy for soundness |
| Secondary metric | Abstention rate (`uncertified` fraction) and reported envelope boundary | Makes suite coverage and gate strictness explicit |
| Baseline | AuroRUA ReF^2T | Unguarded reflective self-training reference |
| Baseline | LLaRA | Conversational action tuning without execution semantics |
| Baseline | Knowledge-Insulated VLA | Strong backbone-preserving VLA comparison |
| Baseline | Learned success classifier gate | Non-symbolic acceptance filter comparison |
| Ablation-of-ours | CEPRA without shift stress test | Isolates distribution-shift certification contribution |
| Ablation-of-ours | CEPRA without validity envelopes (binary accept only) | Isolates envelope/abstention contribution |

### Why this setup validates the claim

The central claim is that requiring executable contract closure before committing a reflective policy update reduces the injection of unsound reflections into the VLA's fine-tuning batch while preserving the generalization that reflective self-training provides. AuroRUA's ReF^2T is the right primary baseline because it shares the reflective exploration loop but lacks any acceptance semantics, so any gap between it and CEPRA isolates exactly the layer we add. LLaRA tests the alternative sub-claim that action representation, not acceptance semantics, drives robustness; if CEPRA's advantage over LLaRA is no larger than AuroRUA's, the contract layer is not doing the work. Knowledge-Insulated VLA tests whether gains are merely backbone-preservation effects. The learned success classifier gate tests whether the symbolic contract layer is interchangeable with an existing non-symbolic acceptance filter; if the classifier gate matches CEPRA, the symbolic contract is not doing the work. The ablation removes the shift suite, so if certification without shift testing matches full CEPRA, the distribution-shift component is inert. The envelope ablation removes the `uncertified` label, so if binary accept matches full CEPRA on the held-out shift probe, the envelope/abstention semantics are inert. Certified-update acceptance rate is the right primary metric because it is a deterministic predicate over executed traces, so it detects the predicted effect (fewer unsound commits) directly rather than through a noisy downstream success proxy; because it is partly a measure of suite coverage, it is reported jointly with the abstention rate, the reported envelope boundary, and a downstream deployment-success metric on a held-out shift probe that is never used for tuning, so coverage is measured rather than assumed.

### Expected outcome and causal chain

**vs. AuroRUA ReF^2T** — On a case where the audit agent proposes a correction that succeeds under nominal object poses but fails when an object is displaced near the gripper's reach boundary, the baseline commits the reflection unguarded because ReF^2T accepts any self-generated recovery trajectory without executing it under perturbation. Our method instead synthesizes preconditions over object pose and contact, then rejects the reflection when the +2cm pose jitter violates a precondition, returning a counterexample trace. We expect a clear gap in certified-update acceptance rate on the perturbation-sensitive subset, with near-parity on nominal-only tasks, and a corresponding gap in downstream deployment success on the held-out shift probe.

**vs. LLaRA** — On a case where a novel object instance breaks the pixel-coordinate action mapping learned from behavior-cloning conversations, the baseline produces plausible-looking action tokens whose execution silently violates postconditions because LLaRA's visuo-textual policy has no execution-semantics check. Our method instead certifies the corrected trajectory against declared postconditions under the held-out shift suite, rejecting the mapping before it enters the fine-tuning batch. We expect CEPRA to show a larger certified-acceptance advantage over LLaRA on unseen-instance tasks than on in-distribution tasks, confirming the contract layer rather than representation is the differentiator.

**vs. Knowledge-Insulated VLA** — On a case where a reflective update would degrade the pretrained VLM's semantic alignment, the baseline preserves the backbone but still admits the unsound trajectory because insulation constrains training dynamics, not update acceptance. Our method instead blocks the update at the certification gate, so the backbone never sees the bad batch. We expect CEPRA to match the insulated baseline on knowledge-preservation metrics while exceeding it on certified-update acceptance rate, indicating the gain is orthogonal to backbone insulation.

**vs. Learned success classifier gate** — On a case where a reflection succeeds under nominal conditions but violates a precondition under +2cm pose jitter, the classifier gate accepts it because its decision is a learned score over the same nominal distribution and has no symbolic predicate to check. Our method instead rejects it with a counterexample trace naming the violated predicate and the perturbation axis. We expect CEPRA to exceed the classifier gate on certified-update acceptance rate on the perturbation-sensitive subset while the classifier gate shows a higher false-accept rate on the held-out shift probe.

### What would falsify this idea

If CEPRA's certified-update acceptance advantage is uniform across nominal, perturbation-sensitive, and unseen-shift subsets rather than concentrated where the predicted contract violations occur, or if removing the shift stress test leaves acceptance rate unchanged, or if the held-out shift probe shows no downstream deployment-success gap despite an acceptance-rate gap, then the contract layer is not enforcing executable closure and the central claim is wrong.

## References

1. AuroRUA: Training VLMs into Open-Source Robot-Use Agents with Reflective Fine-Tuning
