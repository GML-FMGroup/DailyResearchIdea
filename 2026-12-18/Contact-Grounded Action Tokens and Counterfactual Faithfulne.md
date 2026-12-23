# Contact-Grounded Action Tokens and Counterfactual Faithfulness Verification for Cross-Embodiment Video World Models

## Motivation

Action-conditioned video world models currently inherit an image-plane conditioning assumption: RoboForcing projects human hand and robot gripper keypoints into per-frame 2D trajectories using camera poses, so the same projected trajectory can encode different physical interactions under different camera configurations or embodiments, and the generated future is never checked for whether it actually executed the commanded interaction. This is a meta-level failure of action semantics rather than of model capacity or data scale: scaling cross-embodiment video data and adding consistency distillation does not change the fact that the conditioning signal is a camera-dependent projection, so embodiment transfer and long-horizon action faithfulness remain structurally unestablished across this family of models (e.g., RoboForcing's 7,227-hour cross-embodiment training and the interactive world-model framing of Learning World Models for Interactive Video Generation).

## Key Insight

A camera-frame-invariant physical interaction token set (contact type, object-centric affordance, force/direction, relative motion) is a sufficient statistic for the commanded interaction, so conditioning the MoE diffusion transformer on it rather than on projected 2D keypoints makes the generated future's action-faithfulness verifiable by re-inferring the same token from the output video, and the verifier's counterfactual discrimination gap between the commanded token and a token-swapped command cannot be closed by merely scaling data or distillation.

## Method

## **CIVET** — Contact-Invariant Verification of Embodied Transitions

**(A) What it is.** CIVET is a training and streaming-inference framework for action-conditioned video world models in which every human hand or robot gripper action is first mapped to a canonical, camera-frame-invariant *interaction token* `z = (c, a, f, m)` — contact type `c`, object-centric affordance `a`, force/direction `f`, relative motion `m` — which conditions a RoboForcing-style MoE diffusion transformer; a separate action-faithfulness verifier `V` re-infers `z_hat` from generated future frames and supplies a counterfactual contrastive penalty during block-causal streaming rollouts. The load-bearing assumption is stated explicitly: `z` is treated as a camera-frame-invariant sufficient statistic for the commanded physical interaction, so that a verifier re-inferring `z` from generated frames measures executed action faithfulness rather than visual plausibility. This assumption is not asserted silently: the tokenizer emits per-field confidence, the verifier is calibrated and validated against human-annotated executed interactions, and the faithfulness metric is reported only on clips where tokenizer confidence exceeds a threshold.

**(B) How it works.**

```pseudocode
# Phase 1 — canonical interaction tokenization (offline, per clip)
for each clip (video V, hand/gripper keypoints K, camera poses P, object tracks O):
    # camera-frame-invariant geometry: express keypoints in the object-centric frame
    # anchored on the tracked manipulated object, not in the image plane
    K_obj  = transform_to_object_frame(K, P, O)          # removes camera pose dependence
    c      = contact_classifier(K_obj, O)                 # {grasp, push, pull, lift, place, ...}
    a      = affordance_head(K_obj, O)                    # object-centric affordance label
    f      = force_direction(K_obj, O)                    # unit direction + magnitude bucket
    m      = relative_motion(K_obj, O)                    # object-relative displacement
    z      = (c, a, f, m)                                 # canonical interaction token
    # per-field confidence from tracker/pose/contact ambiguity (load-bearing assumption made explicit)
    conf   = (conf_c, conf_a, conf_f, conf_m)             # each in [0,1]; conf = min(conf_c, conf_a, conf_f, conf_m)
    store (z, conf, V) in cross-embodiment corpus

# Phase 2 — MoE diffusion transformer conditioned on z
# (retains RoboForcing backbone: 30B total / 2.9B active per token, 7,227 h)
sample z, V_prefix, future_frames
    eps_hat = MoE_DiT(V_prefix, z, t)      # z replaces 2D projected keypoint trajectory
    L_diff  = diffusion_loss(eps_hat, eps)
    L_ver   = faithfulness_penalty(V_hat_future, z, conf)   # see Phase 3; gated on conf
    L       = L_diff + lambda_ver * L_ver              # lambda_ver = 0.1

# Phase 3 — action-faithfulness verifier V (re-infers z from generated future)
V: video_future -> z_hat = (c_hat, a_hat, f_hat, m_hat), conf_hat
    # trained supervised on (V_future, z) pairs from the corpus
    # streaming: applied every K=8 generated frames inside block-causal rollout
    # per-field counterfactual swaps: swap each field independently (c, a, f, m)
    L_ver = -log p_V(z | V_hat_future)                  # commanded-token likelihood
          + beta * (1/4) * sum_{field in {c,a,f,m}} relu(margin - [log p_V(z | V_hat_future)
                                - log p_V(z_swap_field | V_hat_future)])  # beta=1.0, margin=1.0
    # z_swap_field replaces only that field with a randomly resampled token from the same
    # object class; requiring per-field discrimination prevents the gap from being closed
    # by gross motion direction alone
    # gate: L_ver is applied only when conf > 0.7; occluded/ambiguous clips are excluded
    # from the faithfulness metric rather than silently scored

# Phase 4 — streaming rollout with block-causal training + consistency distillation
# (inherited from RoboForcing)
for block b in streaming rollout:
    generate K frames with block-causal mask
    z_hat_b, conf_hat_b = V(generated_block_b)
    if conf_hat_b > 0.7 and faithfulness_gap(z, z_hat_b) > tau:   # tau = 1.5 nats
        re-condition next block on z (re-anchor), not on drifted context
    distill with consistency loss toward bidirectional target model
```

**(C) Why this design.** We chose an object-centric canonical token `z` over RoboForcing's per-frame 2D image-plane keypoint projection because the projection is a function of camera pose and embodiment geometry, so it cannot be a sufficient statistic for the physical interaction; accepting the cost that tokenization requires object tracks and a contact/affordance labeling stage that RoboForcing does not need. We chose a *counterfactual* swapped-token contrastive penalty over a plain reconstruction or likelihood term because a likelihood-only verifier can be satisfied by any plausible motion, whereas the swap forces the verifier to identify the specific commanded interaction; accepting the cost of a second forward pass through `V` per streamed block. We chose to re-anchor the streaming context on `z` when the faithfulness gap exceeds `tau` rather than to discard the rollout, because re-anchoring preserves the block-causal streaming contract and consistency distillation inherited from RoboForcing; accepting the cost that a persistently unfaithful generator will repeatedly re-anchor and lose long-horizon drift correction. A domain expert would not describe CIVET as a variant of RoboForcing: RoboForcing's contribution is cross-embodiment data unification plus streaming distillation over a 2D action projection, whereas CIVET changes the conditioning surface itself to a camera-invariant interaction token and adds a verifier whose counterfactual signal has no counterpart in RoboForcing or in retrieval-augmented video generation (VRAG).

**(D) Why it measures what we claim.** The verifier's commanded-token likelihood `log p_V(z | V_hat_future)` measures *action faithfulness* because the assumption that the tokenizer is a sufficient statistic for the interaction makes the re-inferred token equivalent to the executed interaction; this assumption fails when the manipulated object is occluded or the contact is ambiguous, in which case the likelihood reflects visual plausibility rather than executed action. The counterfactual gap `log p_V(z | V_hat) - log p_V(z_swap | V_hat)` measures *interaction specificity* because the assumption that `z_swap` differs from `z` only in the commanded relative motion makes the gap equivalent to discrimination of the commanded interaction from a plausible alternative; this assumption fails when the swapped token is itself physically implausible in context, in which case the gap reflects implausibility detection rather than faithfulness. The faithfulness-gap threshold `tau` on the streaming re-anchor measures *drift* because the assumption that verifier error is stationary across blocks makes a gap above `tau` equivalent to accumulated action divergence; this assumption fails when the verifier is systematically biased toward one contact class, in which case the threshold reflects verifier bias rather than generator drift. The cross-embodiment token agreement rate measures *embodiment invariance* because the assumption that the object-centric frame removes camera and embodiment geometry makes agreement equivalent to shared interaction semantics; this assumption fails when object tracking is noisy, in which case agreement reflects tracking quality rather than invariance. The per-field confidence `conf` gates both `L_ver` and the re-anchor trigger because the assumption that tokenizer confidence tracks sufficiency makes a high-confidence token equivalent to a reliable interaction label; this assumption fails when the tracker is confidently wrong, in which case the gate admits a mislabeled clip rather than excluding it.

## Contribution

['CIVET, a camera-frame-invariant physical interaction tokenization (contact type, object-centric affordance, force/direction, relative motion) that replaces per-frame 2D image-plane keypoint projection as the conditioning signal for a cross-embodiment MoE diffusion video world model.', 'An action-faithfulness verifier trained with a counterfactual token-swap contrastive penalty that re-infers the commanded interaction from generated future frames and re-anchors block-causal streaming rollouts when faithfulness diverges, providing an operational signal for action faithfulness that likelihood-only or distillation-only training does not supply.', 'A cross-embodiment interaction-token corpus and evaluation protocol measuring token agreement across human-hand and robot-gripper demonstrations under matched physical interactions but differing camera configurations.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | Human-robot interaction clips with revisits and occlusion; held-out human-annotated executed-interaction labels for verifier validation; held-out embodiment (different robot morphology) for token agreement | Tests drift and memory failure modes; validates the sufficiency assumption against ground truth; tests embodiment invariance |
| Primary metric | Action-faithfulness gap, re-inferred vs commanded token, reported only on clips with tokenizer confidence `conf > 0.7` | Directly measures commanded interaction adherence; excludes occluded/ambiguous clips rather than silently scoring them |
| Secondary metric | Per-field counterfactual discrimination gap (c, a, f, m independently); verifier accuracy and calibration (ECE) against human-annotated executed interactions; cross-embodiment token agreement rate | Establishes that the verifier tracks ground-truth action adherence and that the gap is not closed by motion direction alone |
| Baseline | RoboForcing (2D projected keypoints) | Closest streaming action-conditioned world model |
| Baseline | VRAG-style retrieval conditioning | Tests whether retrieval alone fixes drift |
| Baseline | Plain autoregressive video world model | Isolates benefit of verifier and tokenization |
| Ablation-of-ours | CIVET without counterfactual swap penalty | Isolates specificity signal from likelihood alone |
| Ablation-of-ours | CIVET with per-field swap disabled (motion-only swap) | Tests whether the gap is closed by gross motion direction alone |
| Ablation-of-ours | CIVET without confidence gating | Tests whether occluded/ambiguous clips inflate the faithfulness gap |
| Sufficiency probe | Probe classifier predicting ground-truth interaction label from `z` vs from 2D projected keypoint trajectory | Converts the sufficiency assumption from an assertion into a measured quantity |
| Reduced-scale protocol | 1-2B total-parameter MoE DiT on a 100-500 hour subset of the corpus, with tokenization and verifier claims validated first; report compute budget and scaling argument for transfer to 30B | Makes the plan feasible for a grad student |

### Why this setup validates the claim

The central claim is that a camera-invariant interaction token plus a counterfactual verifier reduces action drift during long streaming rollouts. RoboForcing tests the sub-claim that 2D image-plane keypoint projection is an insufficient conditioning statistic: if its action-faithfulness gap grows faster than ours on revisits and camera-motion clips, the tokenization change is doing work. VRAG tests whether retrieval-style memory conditioning alone can close the gap; if it cannot, the verifier's per-block re-anchoring is the missing mechanism. The plain autoregressive baseline tests whether the gain is merely from action conditioning at all. The ablation without the counterfactual swap isolates whether the verifier's discrimination signal, not just its likelihood term, drives the improvement. The per-field swap ablation tests whether the gap can be closed by motion direction alone, which would undermine the claim that the token's contact, affordance, and force fields are the camera-invariant core. The confidence-gating ablation tests whether occluded or ambiguous clips inflate the faithfulness gap, which would mean the metric reflects visual plausibility rather than executed action. The sufficiency probe directly measures whether `z` predicts the executed interaction better than the 2D projected keypoint trajectory, and the verifier calibration check against human-annotated executed interactions establishes that `log p_V(z | V_hat)` tracks ground-truth action adherence rather than corpus-derived labels. The action-faithfulness gap is the right primary metric because it is computed from generated frames and the commanded token, so it detects divergence directly rather than through proxy video quality.

### Expected outcome and causal chain

**vs. RoboForcing** — On a case where the camera orbits the manipulated object while the hand executes a grasp-then-lift, RoboForcing's 2D projected keypoint trajectory changes with camera pose, so the model conditions on a geometrically confounded action and drifts into a plausible but wrong motion. Our method maps the action into the object-centric frame, so the same interaction token is produced across camera poses, and the verifier re-anchors when the inferred token diverges. We expect a noticeably larger faithfulness gap for RoboForcing on camera-motion and revisit subsets, with near-parity on static-camera clips. The sufficiency probe should show `z` predicting the ground-truth interaction label better than the 2D projected keypoint trajectory, and the object-frame transform failure rate under occlusion should be reported as a precondition for interpreting the gap.

**vs. VRAG-style retrieval conditioning** — On a case where the agent revisits a previously seen room after a long gap, retrieval conditioning supplies a visually similar frame but not the commanded interaction, so the model reproduces the retrieved appearance while executing the wrong relative motion. Our method conditions on the canonical token and checks the generated block against the commanded token, so appearance retrieval cannot substitute for action adherence. We expect VRAG to reduce scene inconsistency but leave the faithfulness gap elevated on action-critical revisits, while CIVET reduces both.

**vs. Plain autoregressive video world model** — On a case where a push action must persist across several blocks, the plain autoregressive model has no explicit action conditioning and compounds small errors into a motion that no longer matches the command. Our method conditions every block on the canonical token and re-anchors on verifier disagreement, so the commanded interaction stays recoverable across the rollout. We expect the plain model's faithfulness gap to grow steadily with rollout length while CIVET's stays comparatively flat, with the largest separation on long-horizon action-critical clips.

### What would falsify this idea

If CIVET's faithfulness-gap gain over RoboForcing is uniform across static-camera and camera-motion subsets rather than concentrated where camera-pose confounds the 2D projection, the tokenization claim is not supported. If removing the counterfactual swap penalty produces no degradation in interaction specificity, or if the per-field swap ablation shows the gap is closed by motion direction alone, the verifier's central mechanism is not doing the work claimed. If the verifier's calibration against human-annotated executed interactions shows high likelihood on visually plausible but physically wrong motion, the faithfulness metric reflects plausibility rather than executed action.

## References

1. RoboForcing: Streaming Action-Conditioned World Models across Embodiments
