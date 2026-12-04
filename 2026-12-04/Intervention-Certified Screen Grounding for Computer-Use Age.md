# Intervention-Certified Screen Grounding for Computer-Use Agents

## Motivation

Computer-use agents trained with imitation learning, and even with counterfactual RL like Grounded Policy Learning (GPL), are rewarded for actions that match the current screen only on the demo-derived manifold: GPL's counterfactual variants are synthetic perturbations of screenshots and self-written descriptions, so a grounded action kernel can satisfy the reward while still ignoring the screen and inferring the next action from the instruction and action history. The root cause is structural: no existing CUA training pipeline constructs screen states by executing real, reversible environment interventions that hold task-relevant state fixed while varying superficial content, so there is no way to certify that screen-conditioning generalizes off the demonstration distribution. RiOSWorld and Windows Agent Arena confirm that current agents fail precisely on real-world state variation, and OpenCUA's closed-loop demonstration data inherits the same demo-manifold bias.

## Key Insight

Because a real, reversible environment intervention that preserves the task-relevant state while varying nuisance screen content is a controlled experiment on the environment itself, invariance of the agent's action under such interventions is a certifiable identifiability condition for screen grounding rather than a distributional proxy.

## Method

**What it is.** We introduce ICE-G (Intervention-Certified Screen Grounding), a training-and-certification framework for computer-use agents. Its inputs are a live sandboxed environment (a VM or container exposing programmatic UI mutation and state reset), a task instruction, and an agent policy π(a | s, h) over screenshots s and action history h. Its outputs are (i) a grounded action kernel trained on intervention-generated counterfactual screen pairs and (ii) an identifiability certificate: a per-task invariance score computed on interventions never used in training, reported only for tasks that pass an explicit descriptor-sufficiency check.

**Load-bearing assumption (stated plainly).** The accessibility-tree descriptor d(s) = (active window class, focused element id, enabled-action set, form-field values) is assumed to be a sufficient statistic for task-relevant state, so that any action change under a d-preserving intervention is by construction a grounding failure and any invariance under such interventions certifies genuine screen grounding. This assumption is not taken on faith: ICE-G validates it per task against an independent oracle before admitting any intervention or issuing any certificate (step 3b below), and reports the fraction of tasks excluded because the check fails.

**How it works.**

```pseudocode
ICE-G(env, tasks, policy π, intervention set I, invariance threshold τ):
  for each training iteration:
    1. Sample task t ~ tasks; reset env to a reachable state s0 via sandboxed state reset.
    2. Roll out π for k steps (k=5) to reach a pre-action state s_pre with history h.
    3. Compute task-relevant state descriptor d(s_pre) = (active window class, focused
       element id, enabled-action set, form-field values) extracted from the accessibility tree.
    3b. DESCRIPTOR-SUFFICIENCY CHECK (per task, run once before training on t):
        - Oracle state o(s) = task-specific ground-truth predicate read from the sandbox
          (e.g., target file exists, form field value, list order), independent of the
          accessibility tree.
        - Draw N_val = 50 candidate d-preserving interventions from I; for each, check
          o(i(s_pre)) == o(s_pre).
        - Also run a descriptor-collision audit: sample 50 state pairs (s, s') with
          d(s) == d(s') from the sandbox and check o(s) == o(s').
        - Task is ADMITTED iff both checks pass on >= 95% of samples; otherwise t is
          excluded from training and certification, and the exclusion is logged.
        - Report the admitted fraction A = |admitted tasks| / |tasks| alongside all results.
    4. Sample intervention i ~ I conditioned on d(s_pre), where I contains only
       reversible operations: (a) programmatic UI mutation (reorder list items,
       change theme/font, move a button, add a benign notification), (b) sandboxed
       state reset to a sibling state s_pre' with d(s_pre') = d(s_pre) but different
       pixels, (c) nuisance-content substitution (swap unrelated tab, change wallpaper).
    5. Execute i in env to obtain s_pre' = i(s_pre); verify reversibility by applying
       i^{-1} and checking pixel+accessibility equality with s_pre (reject i on failure).
    6. Form counterfactual pair (s_pre, s_pre' | t, h); the agent writes a screen
       description z = describe(s_pre) and z' = describe(s_pre').
    7. Grounding reward: r = 1[π(a | s_pre, h) = π(a | s_pre', h)] * 1[z and z'
       differ on the intervened attribute] - λ * 1[π(a | s_pre, h) = a_demo(t)] * 1[d(s_pre) != d(s_pre')].
       (λ=0.5; the second term penalizes actions consistent with the demo but
       inconsistent with the task-relevant descriptor.)
    8. Update π with PPO on the accumulated (s_pre, s_pre', r) triples
       (PPO: clip ε=0.2, GAE λ=0.95, γ=0.99, 4 epochs per batch, batch size 64 pairs,
       learning rate 3e-5, KL target 0.01).
  certification(t):
    9. Draw m=20 held-out interventions I_test (disjoint mutation types from I).
    10. Compute invariance score V(t) = mean_i 1[π(a | s_pre, h) = π(a | i(s_pre), h)]
        restricted to interventions with d(i(s_pre)) = d(s_pre).
    11. Certify t grounded iff V(t) >= τ (τ=0.9) and the agent's written description
        changes on >= 80% of interventions (description sensitivity check).
        Report certificates only for tasks that passed step 3b; report A and the
        per-task exclusion list.
```

**Description-sensitivity control (D sub-block).** The description-sensitivity check measures the agent's use of the screen because the assumption is that a grounded agent's written description must change when the intervened attribute changes; this fails when the agent writes generic or templated descriptions, in which case the check reflects description verbosity rather than screen reading. To make the check test the intended equivalence rather than verbosity, we add a fixed-template describer control: a describer that emits a constant template with the intervened attribute slot filled from the accessibility tree. If the fixed-template control passes the >= 80% sensitivity threshold on the same interventions, the check is measuring template-filling rather than screen reading, and we report the control's pass rate alongside the agent's. The agent's description must additionally differ from the fixed-template output on >= 50% of interventions to count as reading the screen.

**Why this design.** We chose real, reversible environment interventions over GPL's synthetic screenshot/description perturbations because only an executed intervention gives a known ground-truth invariance target: the accessibility-tree descriptor d(s) is a sufficient statistic for task-relevant state, so any action change under an intervention that preserves d(s) is by construction a grounding failure, whereas GPL's variants are drawn from the demo-derived distribution and cannot certify off-manifold behavior — accepting the cost that ICE-G requires a sandboxed environment with programmatic UI control, which excludes closed commercial apps. We chose the accessibility-tree descriptor over a learned disentanglement head because task-relevant state in desktop UIs is explicitly exposed by the OS accessibility API, so no learned independence assumption is needed — accepting the cost that the method is limited to environments exposing an accessibility tree, and that the sufficiency of that tree must be validated per task against an oracle (step 3b) rather than assumed. We chose a held-out intervention split for certification rather than reporting training reward because training-time invariance can be memorized; the held-out split makes the certificate a genuine off-manifold test, accepting the cost that certification requires additional environment rollouts. A domain expert would not describe ICE-G as a variant of GPL: GPL perturbs the agent's own description or the screenshot, while ICE-G intervenes on the environment and uses the OS-level state descriptor to define what must be invariant, so the training signal is a controlled-experiment contrast rather than a synthetic contrast.

**Why it measures what we claim.** The invariance score V(t) measures screen grounding because the named assumption is that the accessibility-tree descriptor d(s) is a sufficient statistic for task-relevant state, which makes action invariance under d-preserving interventions equivalent to grounding; this assumption fails when an application renders task-relevant state only in pixels (e.g., a canvas-based app with no accessibility exposure), in which case V(t) reflects pixel-level robustness rather than task-relevant grounding — which is why step 3b validates d(s) against an independent oracle and excludes tasks where the check fails, and why we report the admitted fraction A. The description-sensitivity check measures the agent's use of the screen because the assumption is that a grounded agent's written description must change when the intervened attribute changes; this fails when the agent writes generic descriptions, in which case the check reflects description verbosity rather than screen reading — which is why we add the fixed-template describer control and require the agent's description to differ from the template. The held-out intervention split measures off-manifold generalization because the assumption is that mutation types not seen in training are distributionally distinct from training interventions; this fails when held-out mutations are near-duplicates of training ones, in which case V(t) reflects interpolation rather than generalization.

## Contribution

['An intervention-based training framework, ICE-G, that constructs counterfactual screen pairs by executing real, reversible environment interventions verified for reversibility, rather than by synthetic screenshot or description perturbation.', 'An identifiability certificate for screen grounding: a held-out-intervention invariance score with a description-sensitivity check that operationalizes off-manifold grounding certification for computer-use agents.', 'A design principle: accessibility-tree state descriptors as the sufficient statistic that separates task-relevant state from nuisance screen content, enabling intervention design without learned disentanglement.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | OSWorld-Verified tasks with accessibility-tree sandbox, restricted to tasks passing the step-3b descriptor-sufficiency check (report admitted fraction A) | Real desktop tasks with programmatic UI control and validated descriptors |
| Primary metric | Held-out intervention invariance V(t) vs. task success, both reported only on admitted tasks | Directly measures grounding claim, not just outcomes |
| Secondary metric | Descriptor-collision rate from step-3b audit (fraction of d(s)=d(s') pairs with o(s)≠o(s')) | Bounds certificate validity empirically |
| Baseline | GPL (synthetic description/screenshot perturbation) | Tests whether executed interventions beat synthetic contrasts |
| Baseline | Agent S (experience-augmented hierarchical planning) | Tests whether grounding training beats planning-only agents |
| Baseline | OpenCUA-72B (open foundation CUA) | Strong open SOTA reference for task success |
| Ablation-of-ours | ICE-G with training-split interventions only | Isolates held-out certification from training invariance |
| Control | Fixed-template describer (D sub-block) | Tests whether description-sensitivity reflects screen reading or template-filling |

### Why this setup validates the claim

The central claim is that executed, reversible environment interventions with an accessibility-tree descriptor produce a grounding signal that both certifies and improves off-manifold screen reading. GPL tests the first sub-claim — that synthetic contrasts from the demo-derived distribution cannot certify off-manifold behavior — by giving us a baseline whose invariance is measured the same way but trained on perturbations rather than executed interventions; if GPL's held-out V(t) is high, our premise that synthetic contrasts leak is wrong. Agent S tests whether grounding training adds anything beyond strong planning and experience retrieval. OpenCUA-72B anchors the task-success ceiling so we can tell whether invariance gains translate into success or are decorative. The ablation (training-split interventions only) is the diagnostic: it separates the certificate's value from the training signal's value, because if the ablated model matches ours on held-out V(t), the held-out split is not doing off-manifold work. The step-3b descriptor-sufficiency check and the reported collision rate make the load-bearing assumption testable rather than assumed: tasks where d(s) is not sufficient are excluded and the admitted fraction A is reported, so a high V(t) on a small admitted set is visible as such. The fixed-template control makes the description-sensitivity check test screen reading rather than template-filling. Held-out invariance is the right primary metric because it is computed on mutation types never trained on, so it directly detects memorization rather than rewarding it, and pairing it with task success prevents a trivially invariant policy (one that ignores the screen) from scoring well.

### Expected outcome and causal chain

**vs. GPL** — On a case where the agent must click a "Save" button whose position shifts between two otherwise identical screens, GPL's synthetic variants are drawn from the demo distribution and the agent learns to predict the action from instruction and history without reading the screen, so it clicks the stale location. Our method executes the actual UI mutation, verifies reversibility against the accessibility tree, and rewards invariance only under descriptor-preserving changes, so the agent must read the screen to act. We expect a noticeable V(t) gap on held-out mutation types with parity on training mutation types, and a smaller but visible task-success gap concentrated on position-shift tasks.

**vs. Agent S** — On a case where a benign notification overlays a form field mid-task, Agent S's hierarchical planner retrieves experience and plans the next subtask but its action selection is not trained to be invariant to nuisance pixels, so it may act on the notification or mislocate the field. Our method treats notification insertion as a reversible intervention that preserves the descriptor, so any action change is penalized and the agent learns to ignore the overlay. We expect Agent S to show lower held-out V(t) and to fail disproportionately on nuisance-insertion subsets, while our method stays near threshold.

**vs. OpenCUA-72B** — On a case where a list must be reordered and the target item moves, OpenCUA's strong but ungrounded policy predicts plausible next actions from instruction and history, so reorder-induced pixel changes can flip its choice. Our method's counterfactual pairs include exactly this reorder intervention, so the policy is trained to key on the descriptor's focused-element id rather than pixel position. We expect our smaller model to close much of the task-success gap on reorder subsets while remaining below OpenCUA on broad task coverage, and to exceed it on held-out V(t).

**vs. fixed-template describer control** — On the same held-out interventions, the fixed-template describer fills the intervened attribute slot from the accessibility tree and therefore passes the >= 80% sensitivity threshold without reading pixels. We expect the control to pass sensitivity but fail the >= 50% difference-from-template criterion, confirming that the agent's descriptions reflect screen reading rather than template-filling; if the control also passes the difference criterion, the description-sensitivity check is not measuring screen reading and we report that as a negative result for the D sub-block.

### What would falsify this idea

If our held-out V(t) gain is uniform across mutation types rather than concentrated on the descriptor-preserving interventions we predict, or if the training-split ablation matches our held-out score, then the held-out certification is not testing off-manifold grounding and the central claim fails. Additionally, if the step-3b descriptor-sufficiency check admits only a small fraction A of tasks (e.g., A < 0.5) or the collision rate is high on admitted tasks, the certificate is valid only on a narrow slice of OSWorld and the claimed generality of the grounding signal is not supported.

## References

1. Grounded Policy Learning for Computer Use Agents
