# Contact-Identifiability Regularization for Cross-Embodiment Data Transfer

## Motivation

Cross-embodiment transfer pipelines such as ReEmbody render source demonstrations into target-camera observations and target actions, then fine-tune a target policy on the result, but they never check whether the rendered observation map is injective on the contact states that actually determine task success — so a transferred controller that succeeds during replay can produce observations that are ambiguous between a grasp that holds and one that slips, and the policy has no way to disambiguate them. This is a meta-level failure that recurs across the field: ReEmbody renders observations without an identifiability check, and Cross-Embodiment Dexterous Grasping's eigengrasp observation deliberately reduces proprioception to fingertip and palm positions, which is a lossy projection that cannot distinguish contact configurations sharing those positions. The root cause is structural: both pipelines treat the observation map as a fixed design choice rather than an object to be audited against the contact states the policy must resolve.

## Key Insight

The task-relevant contact state is identifiable from the target observation model exactly when the observation map is injective on the contact-state partition induced by source replay's contact and timing evidence, and this injectivity is a property of the observation design that can be checked and repaired by adding the minimal proprioceptive or tactile channels that separate colliding contact states — a repair that retrieval-style data transfer cannot perform because it never represents the contact-state partition at all.

## Method

**What it is.** CIR (Contact-Identifiability Regularizer) takes as input a set of ReEmbody-style transferred episodes — each a rendered target-camera observation sequence paired with target actions and the source replay's contact/timing evidence — and outputs (i) an identifiability audit of the target observation map over the contact-state partition, and (ii) a minimal augmented observation specification (which extra proprioceptive/tactile channels to add) plus a regularized fine-tuning objective that forces the target policy to be sensitive to the repaired contact distinctions.

**Load-bearing assumption (stated explicitly).** CIR assumes that the contact-state partition derived from ReEmbody's source-replay contact/timing evidence is a valid, embodiment-independent labeling of the target robot's contact states, such that a collision between two differently-labeled timesteps in the rendered target observation space genuinely indicates a task-relevant ambiguity the target policy cannot resolve. This assumption is load-bearing: if source-side contact semantics do not transfer to the target (e.g., a source 'grasp_slip' bin the target controller never enters because its gripper geometry precludes that failure mode), then the audit's collision count reflects source-side contact semantics rather than target-side identifiability. CIR therefore verifies this assumption per collision pair with a target-side closed-loop test (Phase 2b) before any pair enters the audit or the margin loss; pairs whose target outcomes do not diverge are discarded from the partition.

**How it works.**

```pseudocode
# Phase 1: build the contact-state partition from source replay evidence
for each transferred episode e:
    tau_e = contact_timing_evidence(e)          # from source replay (ReEmbody)
    C_e   = discretize(tau_e, n_bins=8)          # contact-state labels per timestep
    # C_e in {pre_contact, approach, grasp_hold, grasp_slip, lift, ...}

# Phase 2a: observational collision candidates from rendered observation map phi
for each episode e:
    for each pair (t, t') with C_e[t] != C_e[t']:
        Z[t]  = phi(o_e[t])                      # rendered target-camera obs embedding (ResNet-18 penultimate, 512-d)
        Z[t'] = phi(o_e[t'])
        if ||Z[t] - Z[t']||_2 < eps_collide (=0.1):
            record candidate collision (C_e[t], C_e[t'], t, t')

# Phase 2b: target-side closed-loop verification of each candidate collision
# (makes the partition embodiment-grounded; only behaviorally divergent pairs enter the audit)
for each candidate collision (c1, c2, t, t'):
    # reset target sim/real to the target state corresponding to t and t' (via retargeted actions)
    # execute the target controller pi from both states for H=50 steps with fixed action noise seed
    outcome_t  = task_outcome(rollout(pi, state_t,  H=50))   # binary success + final object pose
    outcome_t' = task_outcome(rollout(pi, state_t', H=50))
    if outcome_t == outcome_t' and ||pose_t - pose_t'||_2 < 0.01:
        discard pair (source-only contact distinction, not target-relevant)
    else:
        keep pair in verified collision set V

# Phase 3: repair — add minimal channels until phi is injective on verified collisions V
A = {}                                            # candidate extra channels
for collision (c1, c2, t, t') in V:
    for channel a in {fingertip_force, palm_pose6d, joint_torque_norm, tactile_patch_max}:
        if ||a[t] - a[t']||_2 > eps_sep (=0.2):
            A = A + {a}; break                     # greedy minimal cover
phi_aug = concat(phi, A)
recheck injectivity on V; if collisions remain, add next channel (loop)

# Phase 4: identifiability-regularized fine-tuning
L = L_policy(phi_aug, actions)
  + lambda_id (=0.5) * sum over verified collision pairs in V still near boundary of
        max(0, eps_sep - ||phi_aug[t] - phi_aug[t']||_2)   # push apart
  + lambda_act (=0.1) * || d pi / d phi_aug  along contact-relevant dims ||  # sensitivity

# (D) Action-history confound check (explicit test, not a new module)
# The collision count measures policy ambiguity only if the policy conditions on phi alone.
# We bound this gap by re-running Phase 2a with the policy's observation augmented by the
# last K=5 actions and comparing collision counts; if collisions shrink by >30%, the
# observational collision count reflects observation-map ambiguity, not policy ambiguity.
```

**Why this design.** We chose to derive the contact-state partition from ReEmbody's existing source-replay contact and timing evidence rather than from a learned clustering head, because the replay evidence is the only signal that is causally tied to the source task's success and is already produced by the transfer pipeline, accepting the cost that the partition inherits any noise in the replay's contact detection. We chose a greedy minimal-cover over a full sensor suite because adding all tactile and proprioceptive channels would trivially make the map injective but would defeat the point of cross-embodiment transfer (target robots differ precisely in which sensors they have), accepting the cost that the greedy cover is not guaranteed globally minimal. We chose a margin-push regularizer over a contrastive InfoNCE loss because the partition labels are noisy and ordinal (grasp_hold vs grasp_slip is a boundary, not a class), and a margin loss degrades gracefully under label noise where InfoNCE would over-separate, accepting the cost that the margin eps_sep must be tuned per embodiment. A domain expert would not describe this as a variant of ReEmbody or of eigengrasp observation design: ReEmbody renders observations and fine-tunes, and Cross-Embodiment Dexterous Grasping fixes a lossy observation space by hand — CIR treats the observation map as an object to be audited for injectivity against a contact partition, which neither prior method represents. The Phase-2b closed-loop verification is included because the load-bearing assumption (source partition = target partition) is not guaranteed by construction; verifying each candidate pair on the target makes the audit's input embodiment-grounded without changing the audit's logic.

**Why it measures what we claim.** The collision count from Phase 2a measures contact-state identifiability because the assumption that rendered-observation proximity below eps_collide implies the target policy cannot distinguish the two contact states is equivalent to the policy's observation being a function of phi alone; this assumption fails when the policy has access to action history that carries contact information not in phi, in which case the collision count reflects observation-map ambiguity rather than true policy ambiguity — the (D) sub-block bounds this gap by re-running Phase 2a with K=5 action history and flagging a >30% collision shrink as evidence the proxy is observation-map, not policy, ambiguity. The Phase-2b closed-loop test measures target-side relevance because the assumption that source contact labels transfer to the target is equivalent to target outcomes diverging for source-distinct states; this assumption fails when the target controller never enters a source failure mode, in which case the pair is discarded and the audit operates only on behaviorally divergent pairs. The greedy channel cover measures minimal sufficiency because the assumption that a channel separating a colliding pair at the recorded timesteps separates it across the episode's contact manifold is equivalent to contact states being locally stationary; this assumption fails at fast slip transitions, in which case the cover under-selects channels and the audit should be re-run on a finer time grid. The margin-push term measures enforced identifiability because the assumption that pushing phi_aug apart on labeled collision pairs transfers to unlabeled contact states is equivalent to the contact partition being smooth in observation space; this assumption fails for contact states that are visually identical but dynamically distinct, in which case the regularizer improves only the audited pairs and the residual ambiguity must be caught by the next audit round.

## Contribution

["A contact-identifiability audit and repair framework (CIR) that takes transferred cross-embodiment episodes and produces a minimal augmented observation specification plus an identifiability-regularized fine-tuning objective, making the target observation map's injectivity on the contact-state partition an explicit, checkable property.", 'The design principle that cross-embodiment observation spaces should be audited for injectivity against source-replay contact evidence rather than fixed by hand, with a greedy minimal-cover procedure that identifies which proprioceptive or tactile channels are necessary to separate colliding contact states.', 'A margin-push regularizer that enforces contact-state separation in the augmented observation embedding during target-policy fine-tuning, with a sensitivity term that ties policy output to the repaired contact dimensions.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | ReEmbody transferred episodes on two real robot configs | Native testbed of the transfer pipeline CIR augments |
| Primary metric | Success-rate gap between contact-critical and contact-trivial task subsets | Isolates gain where identifiability is predicted to matter |
| Baseline | ReEmbody fine-tuning (no CIR) | Tests whether identifiability repair adds anything |
| Baseline | ReEmbody + full sensor suite | Tests whether greedy minimal cover beats trivial injectivity |
| Baseline | Cross-Embodiment Dexterous Grasping fixed observation | Tests against hand-designed lossy observation space |
| Ablation-of-ours | CIR with Phase-2 audit disabled (margin loss only) | Isolates the audit-and-cover from the regularizer |
| Ablation-of-ours | CIR with Phase-2b closed-loop verification disabled (source partition only) | Tests whether target-side verification is necessary |
| Ablation-of-ours | CIR with action history (K=5) fed to the policy | Bounds the observation-map vs policy-ambiguity gap (D) |

### Why this setup validates the claim

The central claim is that rendered target-camera observations collapse distinct contact states, that this collapse is diagnosable from source-replay contact evidence, and that repairing it with a minimal channel set plus a margin objective yields gains concentrated precisely on contact-critical behaviors. The ReEmbody transferred episodes are the right substrate because they already carry the contact/timing evidence the audit consumes, so no confound from a different data source enters. The plain ReEmbody baseline tests the first sub-claim: if contact-state collisions are real and harmful, removing CIR should cost success specifically on grasp-hold and slip-sensitive tasks. The full-sensor-suite baseline tests the minimality sub-claim: it should also fix collisions, so if it matches CIR on contact-critical tasks but CIR preserves better transfer elsewhere, minimality earns its keep. The fixed-observation baseline tests whether the audit beats hand design. The audit-disabled ablation isolates whether the gain comes from discovering the right channels versus merely pushing embeddings apart. The Phase-2b-disabled ablation tests whether target-side closed-loop verification is necessary to ground the source partition. The action-history ablation tests the (D) sub-block: if feeding K=5 actions to the baseline shrinks collisions by >30%, the observational collision count is measuring observation-map ambiguity rather than policy ambiguity, and the audit's causal story is weakened. The subset-gap metric is chosen because a uniform gain would not distinguish our causal story from generic regularization.

### Expected outcome and causal chain

**vs. ReEmbody fine-tuning (no CIR)** — On a grasp-and-lift episode where the rendered view of grasp_hold and grasp_slip is nearly identical, the baseline policy produces slip-recovery actions indistinguishable from hold actions because its observation map phi collapses the two contact states. CIR's Phase-2a audit flags that collision pair, Phase-2b verifies that the target controller's outcomes diverge from the two states, adds fingertip_force to phi_aug, and the margin term pushes the embeddings apart, so the policy can condition recovery on force. We expect a clear success-rate gap on contact-critical tasks and near-parity on contact-trivial ones.

**vs. ReEmbody + full sensor suite** — On a target robot with a sparse sensor set, the full-suite baseline achieves injectivity but its policy overfits to channels absent at deployment on the other configuration, producing brittle behavior when a channel drops out. CIR instead selects the minimal greedy cover that separates audited pairs, so phi_aug stays close to the deployable channel set and transfers. We expect the full-suite baseline to match CIR on the robot where it was tuned and to degrade noticeably on the differently configured robot.

**vs. Cross-Embodiment Dexterous Grasping fixed observation** — On a bimanual task where the hand-designed fingertip-plus-palm observation cannot distinguish palm_pose6d states that differ only in torque, the baseline issues the same grasp command across dynamically distinct contacts, yielding intermittent drops. CIR's audit surfaces the collision and adds joint_torque_norm, and the sensitivity term forces the policy gradient to depend on it. We expect CIR to show fewer drop events concentrated on the torque-distinct subset.

**vs. CIR with Phase-2b closed-loop verification disabled** — Without target-side verification, the audit includes source-only contact distinctions (e.g., a source grasp_slip bin the target gripper never enters), so the greedy cover selects channels that separate physically identical target states, adding sensor channels without reducing target ambiguity. We expect this ablation to match full CIR on the robot whose contact modes align with the source and to underperform on the differently configured robot, where source-only pairs inflate the channel set and dilute the margin loss.

**vs. CIR with action history (K=5) fed to the policy** — If the policy's action history carries contact information not in phi, then the observational collision count overstates policy ambiguity. We expect the action-history variant to reduce collisions by 20–40% on contact-critical tasks; if the reduction exceeds 30%, the (D) sub-block flags the proxy as observation-map ambiguity and the audit's causal claim is bounded accordingly.

### What would falsify this idea

If CIR's success-rate gain over plain ReEmbody is uniform across contact-critical and contact-trivial task subsets rather than concentrated on the contact-critical subset, then the audit is not detecting a real identifiability failure and the central causal claim is wrong. Equally, if the audit-disabled ablation matches full CIR, the collision diagnosis adds nothing over the margin regularizer; and if the action-history ablation shrinks collisions by >30%, the collision count measures observation-map ambiguity rather than policy ambiguity.

## References

1. ReEmbody: Cross-Embodiment Robot Learning via Zero-Shot Data Transfer
