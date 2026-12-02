# Anchor-Grounded Imagination: Grounding-Mask Consistency on Sparsely Routed Future Tokens for World Action Models

## Motivation

Efficient world action models such as LeanWAM reduce training cost by updating future visual tokens only at boundary-anchored depths, but they supervise those imagined futures with a generic reconstruction objective that carries no object-level grounding signal — so the imagined future can drift in target-object identity and placement while still lowering pixel-level prediction loss. RoboGround established that grounding masks are effective spatial guidance for manipulation policies, yet no existing work ties the imagined futures of a sparse-depth world action model to grounded object-level representations; the efficiency mechanism and the grounding mechanism live in separate paper trees and their interaction is unestablished. The structural cause is that future-token supervision and grounding supervision are computed on disjoint surfaces (pixel space vs. mask space) with no shared constraint, so sparsity in depth routing is free to discard exactly the object-identity information that grounding would have preserved.

## Key Insight

Because future tokens are updated only at boundary anchors, each anchor is a discrete bottleneck where all imagined object-level content is forced through a small number of representation updates — constraining the mask decoded at those anchors to match a frozen grounding model's mask makes the bottleneck preserve object identity by construction, an invariant that full-depth pixel supervision cannot provide because it never asks the imagined future to be object-addressable.

## Method

**What it is.** AG-WAM (Anchor-Grounded World Action Model) is a training-time objective layered on LeanWAM's boundary-anchored sparse-depth routing. Inputs: the shared video backbone's observation-stream features, the sparsely updated future tokens at each boundary anchor, and a frozen vision-language grounding model's mask for the target object and placement region. Outputs: the usual action prediction and future-frame prediction, plus an anchor-wise grounding-mask consistency loss that shapes the future-token representations.

**How it works.**

```pseudocode
# LeanWAM backbone B, boundary anchors A = {a_1..a_K} (K chosen by the routing schedule)
# Frozen grounding model G (e.g., a pretrained referring-expression segmenter), weights frozen
# Grounding head H: 2-layer conv decoder, hidden 256, outputs 1-channel logit map
# Observation-only probe P: identical architecture to H (2-layer conv, hidden 256), trained separately to decode mask from h_obs alone
# lambda_ground = 0.5, lambda_pix = 1.0 (LeanWAM's original future-prediction weight)
# stop_grad_h_obs = True (detach observation features before H at anchors)

for batch (o_t, a_t, instruction, target_obj, place_region):
    m_star = G(o_t, instruction, target_obj, place_region)   # frozen, no grad, binary mask
    h_obs = B.encode_observation(o_t)                        # progressively refined
    f = B.init_future_tokens()
    for depth d in 1..D:
        if d in A:
            f = B.update_future_tokens(f, h_obs, depth=d)    # sparse routing: only here
            f_detached = f.detach() if stop_grad_h_obs else f
            logits_d = H(f_detached)                          # decode mask at THIS anchor from future tokens only
            L_ground += BCE(logits_d, m_star) * (1/K)
        else:
            pass                                             # future tokens untouched
    future_frame = B.decode_future(f)
    L_pix = pixel_loss(future_frame, o_{t+1})
    L = lambda_pix * L_pix + lambda_ground * L_ground
    update B, H by gradient descent; G is never updated

# Leakage probe (evaluated, not used in training loss):
# For each anchor depth d, decode mask from h_obs alone using P: logits_obs_d = P(h_obs)
# Report residual = BCE(logits_d, m_star) - BCE(logits_obs_d, m_star) averaged over anchors
```

At inference, H, P, and G are discarded; only the backbone and action head are used, so no grounding model is needed at deployment and LeanWAM's efficiency advantage is intact.

**Why this design.** We apply the consistency loss at every boundary anchor rather than only at the final future frame because the anchors are precisely the depths where future-token representations are allowed to change, so supervising only the end would leave intermediate anchors free to destroy object identity and let the final decode recover it from the observation stream — accepting the cost of K extra lightweight decoder passes per training step. We decode the mask from the future tokens with a small convolutional head rather than reusing the frozen grounding model as a discriminator because the frozen model's output is the *target* of the constraint, and using it as a critic would make the loss depend on a model we cannot differentiate through, accepting the cost that H is an extra trainable module that must be discarded at test time. We keep the grounding model frozen rather than fine-tuning it jointly because a jointly trained grounder would co-adapt to the imagined futures and the consistency signal would collapse toward zero without the futures becoming object-faithful, accepting the cost that the target masks inherit the frozen model's errors on out-of-distribution objects. We weight the grounding term at 0.5 relative to the pixel term rather than replacing pixel supervision, because LeanWAM's original objective is what makes the backbone a usable video generator and removing it would break the pretrained-backbone assumption, accepting the cost that two objectives must be balanced and the balance is a hyperparameter. We detach the observation-stream features before the grounding head (stop_grad_h_obs=True) so that the anchor mask can only be decoded from the future-token content, not from the observation features that the future tokens attend to; this prevents the loss from being satisfied by copying the mask from h_obs via attention, which would leave the future tokens unconstrained. A domain expert would not describe this as 'RoboGround + LeanWAM' because RoboGround uses grounding masks as *input* spatial guidance to a policy network, whereas here the mask is a *supervisory target on imagined future representations* at sparse depths — the grounding signal constrains the world model's imagination, not the policy's conditioning, and the anchor-wise placement is what makes the constraint bite at the routing bottlenecks rather than at the output.

**Why it measures what we claim.** The anchor-wise mask BCE measures *object-identity preservation under sparse routing* because it assumes that a future-token representation which decodes to the correct grounding mask at every anchor has retained the object-addressable content that sparse depth routing could otherwise drop; this assumption fails when the frozen grounder's mask is itself wrong or when the mask is recoverable from the observation stream alone via attention, in which case the loss reflects mask-decodability-from-observation rather than preservation in the future tokens. To make this assumption testable, we detach h_obs before H and add an observation-only probe P that decodes the mask from h_obs alone; the residual BCE (anchor BCE minus probe BCE) quantifies how much of the mask error is reduced by future-token content beyond what the observation stream provides. The restriction of the loss to boundary anchors measures *whether the routing bottlenecks are the locus of identity loss* because it assumes that if identity survives at every depth where future tokens change, it survives throughout; this assumption fails when a non-anchor depth would have been the only place identity could be corrupted, in which case the metric reflects only anchor-level fidelity. The freezing of the grounding model measures *a stable, non-co-adapted target* because it assumes the frozen model's masks are an adequate proxy for task-relevant object identity; this assumption fails on objects outside the grounder's training distribution, in which case the loss reflects agreement with a biased teacher rather than true identity preservation. The pixel loss retained alongside measures *generic future-dynamics fidelity* because it assumes pixel reconstruction is a valid proxy for scene evolution; this assumption fails in regions the task does not care about, in which case it reflects background prediction quality — which is why the two terms are reported separately in ablation.

## Contribution

['A training objective, AG-WAM, that places a frozen-grounder mask-consistency constraint on the sparsely routed future tokens of a world action model at every boundary anchor, turning generic future prediction into grounding-constrained imagination without adding any inference-time cost.', 'A design principle: object-level grounding supervision is most effective when applied at the discrete depths where an efficient world model is permitted to update its imagined future, because those anchors are the bottlenecks through which all imagined object content must pass.', 'An anchor-wise ablation protocol that isolates whether identity preservation is attributable to the sparse-routing bottlenecks or to the observation-stream shortcut.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | Simulated manipulation with diverse objects and instructions (e.g., RoboGround's simulated data pipeline, 10k episodes, 50 object categories, 200 instruction templates) | Tests generalization over object/instruction variety |
| Primary metric | Object-identity preservation rate at anchors: fraction of anchors where decoded mask (from future tokens, h_obs detached) has IoU ≥ 0.5 with frozen grounder's mask | Directly probes the claimed mechanism |
| Secondary metric | Leakage residual: anchor BCE minus observation-only probe BCE (probe P trained on h_obs alone, same architecture as H) | Quantifies how much mask error is reduced by future-token content beyond observation stream |
| Baseline | LeanWAM (full-depth future tokens) | Isolates sparse-routing identity loss |
| Baseline | RoboGround (grounding masks as policy input) | Isolates supervision-target vs input use |
| Baseline | LeanWAM + final-frame-only grounding loss | Isolates anchor-wise placement |
| Ablation-of-ours | AG-WAM without grounding loss (lambda_ground=0) | Confirms gain comes from the loss |
| Ablation-of-ours | AG-WAM with h_obs not detached (stop_grad_h_obs=False) | Tests whether leakage from observation stream inflates the metric |
| Ablation-of-ours | AG-WAM with grounding loss applied to observation-stream features instead of future tokens | Tests whether the gain is specific to future-token supervision |
| Ablation-of-ours | AG-WAM with randomly permuted m_star (from another sample in batch) | Tests whether any mask-shaped regularizer suffices |
| Downstream metric | Task success rate on two held-out manipulation suites (e.g., RoboGround's held-out object set and a distractor-rich suite) | Ties representation fidelity to policy performance |

### Why this setup validates the claim

The central claim is that a grounding-mask consistency loss applied at every boundary anchor preserves object-identity content in future-token representations under LeanWAM's sparse depth routing, and that this preservation is not merely mask-decodability from the observation stream. The design must therefore separate three questions: does the loss help at all, does its anchor-wise placement matter, and is the effect due to future-token content rather than observation leakage? LeanWAM with full-depth future tokens tests whether sparse routing is genuinely the locus of identity loss — if our method only matches full-depth LeanWAM, the bottleneck story is unsupported. RoboGround tests the distinction we assert: if grounding masks as policy input already yield the same identity preservation, our claim that the supervisory placement on imagined futures is what matters collapses. The final-frame-only variant is the sharpest test of anchor placement: it holds the grounding target and the backbone fixed and moves only where the loss bites, so any gap between it and AG-WAM is attributable to the anchors. The lambda_ground=0 ablation confirms the effect is not an artifact of the extra decoder head. The h_obs-not-detached ablation and the observation-only probe directly test the load-bearing assumption: if the leakage residual is near zero (i.e., future tokens add no information beyond h_obs), then the loss is satisfied by observation leakage and the claim fails. The observation-stream-supervised variant and the permuted-mask variant test whether the gain is specific to grounded supervision on future tokens rather than any auxiliary mask-shaped regularizer. Object-identity preservation rate — the fraction of anchors whose decoded mask matches the frozen grounder's target — is the right primary metric because it is exactly the quantity the loss optimizes and exactly the quantity the causal story predicts should degrade under sparse routing; downstream task success is reported separately so we do not conflate representation fidelity with policy quality.

### Expected outcome and causal chain

**vs. LeanWAM (full-depth future tokens)** — On a case where the target object is small and partially occluded at the observation, full-depth LeanWAM spends compute refining future tokens at every depth, so it retains object-addressable content through redundant updates. Sparse LeanWAM drops those intermediate updates, and without a signal at the anchors the future tokens drift toward background-dominated representations. AG-WAM constrains each anchor's decode to the frozen grounder's mask, so the anchor representations are pulled back toward object-addressable content. We expect AG-WAM to close most of the identity-preservation gap to full-depth LeanWAM while keeping sparse routing's training-cost advantage, with the largest gains on small-object and occlusion-heavy subsets. The leakage residual should be positive and substantial (e.g., anchor BCE reduced by at least 20% beyond the observation-only probe), confirming that the gain is not solely from observation leakage.

**vs. RoboGround (grounding masks as policy input)** — On a case where the instruction refers to an object by a property (e.g., "the red cup") and the scene contains distractors, RoboGround conditions the policy on a mask but leaves the world model's imagination unconstrained, so imagined futures can drift toward the wrong distractor while the policy still receives a correct mask. AG-WAM instead supervises the future tokens themselves, so imagined futures stay anchored to the correct object. We expect AG-WAM to show a clear advantage on distractor-rich subsets and near-parity on clean scenes, since with no distractors there is nothing for the unconstrained imagination to drift toward.

**vs. LeanWAM + final-frame-only grounding loss** — On a case where identity is corrupted at an intermediate anchor but recoverable at the final decode from the observation stream via attention, the final-frame-only variant produces a correct final mask while intermediate anchors are unconstrained, so its anchor-level identity preservation is low even though its endpoint loss looks fine. AG-WAM supervises every anchor, so corruption cannot hide at intermediate depths. We expect a pronounced gap in per-anchor preservation concentrated at the earliest anchors, with convergence at the final anchor — this pattern is the signature that anchor placement, not the grounding target itself, is doing the work.

**vs. AG-WAM with h_obs not detached** — If the loss is satisfiable by observation leakage, the not-detached variant will show higher anchor identity preservation but a near-zero leakage residual, while the detached variant will show lower raw preservation but a positive residual. We expect the detached variant to maintain a positive residual and to outperform the not-detached variant on downstream task success, because the not-detached variant's future tokens are not forced to encode object identity.

**vs. AG-WAM with grounding loss on observation-stream features** — If the gain is specific to future-token supervision, this variant will show no improvement in anchor identity preservation over lambda_ground=0, because the observation features are already constrained by the pixel loss and do not affect future-token content.

**vs. AG-WAM with randomly permuted m_star** — If any mask-shaped regularizer suffices, this variant will match AG-WAM. We expect it to perform at chance level, confirming that the grounding signal's content matters.

### What would falsify this idea

If AG-WAM's identity-preservation gain over the final-frame-only variant is uniform across anchor depths rather than concentrated at intermediate anchors, or if the lambda_ground=0 ablation matches AG-WAM, then the anchor-wise placement and the grounding signal respectively are not the causal drivers, and the central claim is wrong. Equally fatal: if the leakage residual is near zero (i.e., the observation-only probe achieves the same mask error as the anchor decode), then the loss is satisfied by observation leakage rather than future-token content, and the load-bearing assumption fails. Also fatal: if RoboGround matches AG-WAM on distractor-rich subsets, the asserted distinction between mask-as-input and mask-as-supervisory-target does not hold.

## References

1. LeanWAM: Lean Imagination for Efficient World Action Model Training
