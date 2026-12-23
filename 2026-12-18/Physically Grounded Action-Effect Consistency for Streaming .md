# Physically Grounded Action-Effect Consistency for Streaming Video World Models

## Motivation

Streaming action-conditioned world models such as RoboForcing optimize their rollouts against a higher-fidelity bidirectional teacher distribution, while physical plausibility is assessed only through benchmark-style commonsense checks like VideoPhy; neither signal directly enforces that generated future observations obey the physical consequences of the commanded action. Structurally, distributional fidelity to real video or a bidirectional teacher is not a sufficient proxy for physical correctness because a teacher can assign high likelihood to visually plausible but physically inconsistent futures, and rollout optimization against that teacher inherits the same blind spot. This gap recurs across the mainline of video world models, where memory and persistence mechanisms (e.g., Learning 3D Persistent Embodied World Models, Video World Models with Long-term Spatial Memory) improve scene consistency but do not constrain action-effect physical dynamics during streaming generation.

## Key Insight

A physics-consistency critic that scores whether inferred contact, support, motion, and material-interaction dynamics are entailed by the commanded action provides a rollout-level constraint that is invariant to teacher distributional idiosyncrasies, because it evaluates the causal consequence of the action rather than similarity to any particular teacher sample.

## Method

## Physically Grounded Action-Effect Consistency (PGAEC)

### (A) What it is
PGAEC is a training-time consistency constraint for streaming action-conditioned video world models. It takes as input the streaming MoE diffusion transformer (retained from RoboForcing), a commanded action trajectory (2D projected hand/gripper keypoints), and the generated future observation rollout; it outputs a scalar physics-consistency penalty that is added to the consistency-distillation and rollout-optimization objectives, producing a generator whose rollouts obey action-entailed physical dynamics rather than merely matching a bidirectional teacher distribution.

**Load-bearing assumption (stated explicitly):** PGAEC assumes that a dynamics predictor C_psi, trained on the same human+robot interaction corpus, can supply a reliable expected-dynamics target d_exp for arbitrary commanded 2D keypoint action trajectories across human and robot embodiments, such that contradiction against d_exp is a valid physics constraint rather than a taxonomy-coverage artifact. Because the 2D projected keypoint action representation discards depth, force, and contact state, the entailment 'action a entails dynamics d' is underdetermined for contact/support cases; PGAEC therefore calibrates C_psi's confidence by held-out contradiction-detection accuracy rather than by taxonomy match, and reports entailment coverage explicitly.

### (B) How it works

```pseudocode
# Inputs:
#   G_theta : streaming MoE diffusion transformer (30B total / 2.9B active, block-causal)
#   T_phi   : higher-fidelity bidirectional teacher (frozen)
#   a_{t:t+H} : commanded action trajectory (2D projected keypoints)
#   C_psi   : physics-consistency critic (contact/support/motion/material-interaction scorer)
#   B       : learned action-conditioned dynamics predictor (replaces static VideoPhy table)
#             trained on the same human+robot interaction corpus; predicts contact/support/
#             motion/material labels from observed context o_{<=t} and commanded action a_{t:t+H}

for each training step:
    # 1. Sample context and command
    (o_{<=t}, a_{t:t+H}) ~ D_train   # human + robot interaction videos

    # 2. Streaming rollout from current generator (block-causal, consistency-distilled)
    o_hat_{t+1:t+H} = G_theta.rollout(o_{<=t}, a_{t:t+H}, block_size=K, steps=N_distill)

    # 3. Teacher target (retained RoboForcing objective)
    o_teacher_{t+1:t+H} = T_phi(o_{<=t}, a_{t:t+H})
    L_teacher = consistency_loss(o_hat, o_teacher)   # distributional fidelity term

    # 4. Infer physical dynamics from generated rollout
    #    d_hat = {contact events, support relations, motion vectors, material-interaction labels}
    d_hat = C_psi.infer(o_hat_{t+1:t+H}, o_{<=t})

    # 5. Expected dynamics entailed by commanded action
    #    d_exp = physics entailment of a_{t:t+H} given observed context
    d_exp = B.entail(o_{<=t}, a_{t:t+H})

    # 6. Action-effect physical consistency penalty
    #    penalize contradictions between inferred and action-entailed dynamics
    L_phys = C_psi.contradiction_loss(d_hat, d_exp)
            # contact/support/motion/material mismatch, weighted by entailment confidence

    # 7. Combined streaming objective
    L_total = L_teacher + lambda_phys * L_phys
    update G_theta via L_total

    # 8. Rollout optimization (self-rollout refinement, retained from RoboForcing)
    #    optimize on own rollouts with teacher target + physics constraint
    o_hat_roll = G_theta.rollout(o_{<=t}, a_{t:t+H}, steps=N_roll)
    L_roll = consistency_loss(o_hat_roll, T_phi(o_{<=t}, a_{t:t+H}))
           + lambda_phys * C_psi.contradiction_loss(C_psi.infer(o_hat_roll), d_exp)
    update G_theta via L_roll
```

Hyperparameters: block_size K = 4 frames; N_distill = 4 consistency steps; N_roll = 8 rollout steps; lambda_phys = 0.5 (annealed from 0.1 over first 20% of training); entailment confidence threshold = 0.7 for including a dynamics term in L_phys.

**C_psi specification:** C_psi is a 2-layer MLP (hidden=256, GeLU) over per-frame visual features from a frozen video encoder (e.g., a ViT-B/16), outputting four label heads: contact (binary), support (binary), motion (8-way direction + magnitude bin), and material-interaction (solid-solid, solid-fluid, fluid-fluid, other). It is trained with cross-entropy on human-annotated dynamics labels from a held-out 512-clip calibration set; per-label precision/recall are reported, and the 0.7 confidence threshold is set by held-out contradiction-detection accuracy (not taxonomy match).

**B specification:** B is a learned action-conditioned dynamics predictor (same 2-layer MLP architecture as C_psi, hidden=256) trained on the same human+robot interaction corpus to predict contact/support/motion/material labels from observed context o_{<=t} and commanded action a_{t:t+H}. Its confidence is calibrated by held-out contradiction-detection accuracy; entailment coverage (fraction of commanded actions with confidence ≥ 0.7) is reported explicitly.

### (C) Why this design
We chose a physics-consistency critic over a learned reward model trained on human preference because preference labels conflate visual quality with physical correctness, accepting the cost that the critic must be calibrated on benchmark-derived dynamics rather than free-form judgments. We chose to add the penalty to both consistency distillation and rollout optimization rather than only at inference because the streaming generator's compounding errors arise during autoregressive rollout, accepting the cost of doubled critic inference during training. We chose a learned action-conditioned dynamics predictor B as the expected-dynamics source rather than a differentiable physics simulator because the action space spans human and robot embodiments with heterogeneous camera configurations, accepting the cost that entailment coverage is bounded by the predictor's training distribution. This design is not a variant of RoboForcing's teacher-distribution rollout optimization: RoboForcing's objective is distributional fidelity to a bidirectional teacher, whereas PGAEC adds an action-effect causal constraint that is evaluated independently of any teacher sample, so an expert would describe it as a physics-grounded rollout constraint rather than a teacher-matching variant.

### (D) Why it measures what we claim
The contradiction loss L_phys measures action-effect physical consistency because the assumption that the critic's inferred dynamics d_hat are a sufficient statistic of the rollout's physical behavior given the observed context makes contradiction with action-entailed dynamics equivalent to physical inconsistency; this assumption fails when the critic mis-infers occluded contact or support relations, in which case L_phys reflects critic inference error rather than true physical violation. The entailment confidence weighting measures the reliability of the expected-dynamics target because the assumption that the learned dynamics predictor B covers the commanded action's physical consequences makes high-confidence entailments valid constraints; this assumption fails when the action involves material interactions outside B's training distribution, in which case the penalty reflects predictor coverage rather than physical entailment. The teacher consistency term L_teacher measures distributional fidelity because the assumption that the bidirectional teacher's distribution is a valid target for streaming rollouts makes consistency loss equivalent to fidelity; this assumption fails when the teacher assigns high likelihood to physically inconsistent futures, in which case L_teacher reflects teacher idiosyncrasy rather than physical correctness.

## Contribution

(1) A physics-consistency critic and contradiction-loss formulation (PGAEC) that constrains streaming action-conditioned video world model rollouts by action-entailed physical dynamics rather than teacher distributional fidelity alone. (2) A design principle showing that action-effect physical consistency can be operationalized as a rollout-level penalty integrated into consistency distillation and self-rollout optimization without altering the streaming MoE generator architecture. (3) A benchmark-derived entailment table linking commanded 2D action trajectories to expected contact, support, motion, and material-interaction dynamics for evaluating streamed rollouts.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | RoboForcing human+robot interaction videos | Matches target embodiment and action space |
| Primary metric | VideoPhy physical-commonsense pass rate | Directly measures action-entailed physical consistency |
| Baseline | RoboForcing streaming model | Tests whether teacher-distillation alone suffices |
| Baseline | RoboForcing + preference reward model | Tests physics critic vs preference supervision |
| Baseline | VideoPhy auto-evaluator post-hoc filtering | Tests training-time constraint vs inference selection |
| Ablation-of-ours | PGAEC without entailment confidence weighting | Isolates contribution of calibrated expected-dynamics target |
| Ablation-of-ours | PGAEC with static VideoPhy entailment table (no learned B) | Tests learned dynamics predictor vs taxonomy lookup |
| Ablation-of-ours | PGAEC with C_psi per-label precision/recall reported | Grounds contradiction loss in measurable critic |

### Why this setup validates the claim

The design forms a falsifiable test because each baseline removes exactly one component of the central claim. RoboForcing tests whether distributional fidelity to a bidirectional teacher already yields physically consistent rollouts; if it does, the added physics constraint is unnecessary. The preference-reward baseline tests whether a physics-grounded critic is better than preference supervision, which conflates visual quality with physical correctness. The post-hoc filtering baseline tests whether physics consistency must be enforced during training rather than selected at inference. The ablation without entailment confidence weighting isolates whether calibrated expected-dynamics targets convert learned dynamics into reliable constraints. The ablation with the static VideoPhy table tests whether the learned action-conditioned dynamics predictor B is necessary versus a taxonomy lookup. VideoPhy physical-commonsense pass rate is the right primary metric because it scores whether generated dynamics obey the material-interaction physics entailed by the prompt and action, which is precisely the property PGAEC claims to improve. Gains concentrated on high-confidence entailment subsets, with parity elsewhere, would confirm the mechanism; uniform gains would not. Per-label precision/recall of C_psi is reported to ground the contradiction loss in a measurable critic.

### Expected outcome and causal chain

**vs. RoboForcing streaming model** — On a case where a robot gripper pushes a solid object across a slanted surface, the baseline produces a rollout where the object slides upward or floats because its objective only matches the bidirectional teacher distribution, which can assign likelihood to physically inconsistent futures. Our method instead penalizes the contradiction between inferred support/motion dynamics and the action-entailed dynamics from the learned dynamics predictor B, so the generator is pushed away from those futures. We expect a noticeable gap in physical-commonsense pass rate on contact-and-support-heavy subsets, with near-parity on simple free-motion clips.

**vs. RoboForcing + preference reward model** — On a case involving solid-fluid interaction where visual quality is high but fluid motion violates gravity, the preference baseline produces a visually polished but physically wrong rollout because preference labels reward appearance and conflate quality with correctness. Our method instead scores contact, support, and material-interaction contradictions independently of visual quality, so the penalty targets the physical violation directly. We expect our method to outperform on material-interaction subsets while the preference baseline may match or exceed on pure visual-quality measures.

**vs. VideoPhy auto-evaluator post-hoc filtering** — On a case where the streaming model's early rollout error compounds into a later physical violation, the post-hoc baseline produces a rejected sample or a filtered output but cannot correct the generator, because filtering only selects among existing rollouts and leaves the compounding error mechanism intact. Our method instead applies the physics penalty during consistency distillation and self-rollout refinement, so the generator itself is corrected at the point where compounding errors arise. We expect a larger gain on long-horizon rollouts than on short ones, where filtering has less room to help.

**vs. PGAEC with static VideoPhy entailment table (no learned B)** — On a case where the commanded action involves a material interaction outside the VideoPhy taxonomy, the static-table baseline produces a penalty gated on taxonomy coverage rather than physical entailment, because its confidence threshold reflects benchmark match. Our method instead uses the learned action-conditioned dynamics predictor B calibrated by held-out contradiction-detection accuracy, so the penalty reflects physical entailment. We expect our method to outperform on out-of-taxonomy subsets while matching on in-taxonomy subsets.

### What would falsify this idea

If PGAEC's gain over RoboForcing is uniform across all physical-interaction subsets rather than concentrated where the predicted failure mode (contact, support, material interaction) occurs, or if the ablation without entailment confidence weighting matches PGAEC, then the central claim that action-effect entailment drives the improvement is wrong. Similarly, if the preference-reward baseline matches PGAEC on physical-commonsense pass rate, the physics-critic-versus-preference distinction is not supported; if the static-table ablation matches PGAEC, the learned dynamics predictor is not necessary.

## References

1. RoboForcing: Streaming Action-Conditioned World Models across Embodiments
