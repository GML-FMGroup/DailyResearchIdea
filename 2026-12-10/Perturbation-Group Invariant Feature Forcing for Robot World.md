# Perturbation-Group Invariant Feature Forcing for Robot World-Action Representations

## Motivation

Across the current frontier, every branch that learns a visual state for robot control assumes that a training signal collected under nominal or multi-view conditions will transfer to perturbed deployment conditions without an explicit invariance or identifiability guarantee. VR4WAM's Feature Forcing recipe aligns a representation latent to a second space using nominal robot data, but it never constrains the latent to be identifiable up to the perturbation group, so viewpoint shifts and external disturbances move the latent off the manifold the policy was trained on. GEVRM compensates with a closed-loop internal model, ReViWo with view-invariant representations from multi-view simulators, and MCR with proprioceptive contrastive alignment — each addresses one perturbation type, and none establishes a general invariant that closes across perturbation types. The root cause is structural: alignment is a nominal-data objective, and no existing recipe injects paired perturbed observations with a contrastive invariance constraint that forces the aligned latent to be a sufficient statistic of task-relevant state rather than of the perturbation.

## Key Insight

If the aligned representation latent is trained with a group-invariant contrastive regularizer over paired nominal and perturbed observations plus a perturbation-type classifier that must be invariant to the perturbation label, then the latent becomes a sufficient statistic for the perturbation group action — identifiable up to that group — so policies trained on it cannot condition on nuisance perturbation information.

## Method

**What it is.** PGIFF (Perturbation-Group Invariant Feature Forcing) takes as input a representation latent `z = E(o)` from a pretrained visual encoder, a second space `s` (a reconstruction latent from a video generator), and paired observations `(o, o')` where `o' = g·o` for a known perturbation `g` drawn from a finite group `G` (viewpoint shifts, camera shake, brightness/occlusion). It outputs an aligned latent `z*` and a perturbation-type logit vector `c`, and the trained encoder is then frozen and used as the state space for a world-action model.

**Load-bearing assumption (stated explicitly).** The method assumes that the perturbation-type classifier `C` trained on the latent difference `d = z(g·o) − z(o)` can recover the group label `g` while the closure penalty simultaneously forces `z(o)` itself to be uninformative about `g` — i.e., that the group-action direction is linearly separable in the difference space but the group label is not decodable from the base latent. This disentanglement of 'orbit direction' from 'orbit identity' is the assumption the design rests on; the method is not claimed to work if it fails. To make this assumption testable rather than hidden inside a minimax game, the closure diagnostic is computed by a held-out linear probe on `z` (trained to convergence on a held-out batch, capacity-controlled) rather than by the jointly-trained `C`; the negative-weight closure term remains in the training objective exactly as originally specified, and the probe is the measurement instrument that reports whether the assumption holds.

**How it works.**

```pseudocode
# Phase 1: pair construction
for each nominal observation o in D_robot:
    sample perturbation g ~ G (uniform over |G| types)
    o' = g(o)                      # known group action, applied in simulator or by calibrated image transform
    store pair (o, o', g)

# Phase 2: joint training of encoder E and heads
for each minibatch of pairs {(o_i, o'_i, g_i)}:
    z_i  = E(o_i);  z'_i = E(o'_i)
    # (a) Feature Forcing alignment to second space s (inherited from VR4WAM)
    L_align = || P(z_i) - sg(s_i) ||^2        # P: linear projector, sg: stop-gradient
    # (b) group-invariant contrastive regularizer
    #     positives: (z_i, z'_i) same underlying task state; negatives: other samples in batch
    L_inv = InfoNCE( z_i, z'_i ; tau=0.1 )     # pulls g·o and o together
    # (c) perturbation-type classifier on the DIFFERENCE, with invariance penalty
    d_i = z'_i - z_i
    c_i = C(d_i)                                # C: 2-layer MLP, hidden=256, GeLU, |G| logits
    L_type = CE(c_i, g_i)                       # must recover WHICH perturbation
    # (d) closure: the latent itself must be uninformative about g
    L_closure = CE( C_stop(z_i), g_i )          # C_stop: same C, gradients blocked into E
    # combined objective
    L = L_align + lambda_inv * L_inv + lambda_type * L_type - lambda_closure * L_closure
    update E, P, C with AdamW (lr=3e-4, lambda_inv=1.0, lambda_type=0.5, lambda_closure=0.5)

# Phase 2b: held-out closure diagnostic (run every 5 epochs, not used for gradients)
#   freeze E; train a fresh linear probe C_probe (single linear layer, |G| logits, weight decay 1e-4)
#   on z = E(o) from a held-out batch of 512 pairs, to convergence (200 steps, Adam lr=1e-3)
#   report probe accuracy on a disjoint 512-pair held-out batch as the closure diagnostic
#   (chance = 1/|G|; the load-bearing assumption predicts probe accuracy ≈ chance)

# Phase 3: freeze E, train world-action model on z* = E(o) (VR4WAM recipe unchanged)
```

**Why this design.** We chose a *finite, enumerated perturbation group with known action labels* over an unsupervised augmentation pipeline because group-invariance contrastive learning requires the positive pair to be a genuine group orbit, and unlabeled augmentations confound nuisance with task-relevant change; the cost is that our invariance only covers perturbations we can enumerate and simulate, so novel perturbation types outside `G` are not covered. We chose to place the perturbation-type classifier on the *difference* `z' - z` rather than on either latent alone because the difference isolates the group action direction, letting the classifier succeed while the closure penalty on `z` alone pushes the latent to be uninformative about `g` — this is the coupling that distinguishes PGIFF from simply adding a contrastive loss to VR4WAM's Feature Forcing, which a reviewer would otherwise describe as 'Feature Forcing + InfoNCE'. We chose a *negative* weight on the closure loss rather than a gradient-reversal layer because the negative-weight formulation makes the closure term a measurable quantity (the classifier's accuracy on `z`) that we can report as a diagnostic and ablate, whereas a gradient-reversal layer hides the same quantity inside the backward pass; the cost is one extra forward pass per batch. We chose to freeze the encoder after Phase 2 and train the world-action model unchanged, rather than end-to-end, because end-to-end training would let the policy re-introduce perturbation information that the invariance loss removed, breaking the identifiability claim; the cost is that the encoder cannot adapt to the downstream task. A domain expert would not describe PGIFF as a variant of VR4WAM because VR4WAM's Feature Forcing has no perturbation pairs, no invariance term, and no closure constraint — its alignment is purely nominal-data distillation.

**Why it measures what we claim.** The InfoNCE term `L_inv` measures *perturbation invariance of the latent* because it is minimized exactly when `z(o)` and `z(g·o)` are the same point on the unit sphere for every `g` in the batch; this assumption fails when the group action `g` also changes task-relevant state (e.g., a viewpoint shift that hides the object), in which case `L_inv` reflects task-state collapse rather than invariance. The perturbation-type classifier accuracy `L_type` on the difference `z' - z` measures *whether the group action is recoverable from the latent displacement* because the difference is a linear readout of the group orbit direction; this assumption fails when the encoder's nonlinearity folds two distinct group elements onto the same difference, in which case `L_type` reflects classifier capacity rather than orbit separability. The closure term `L_closure` measures *whether the latent itself is a sufficient statistic for task state rather than for perturbation* because a classifier trained on `z` with gradients blocked from `E` can only succeed if `z` retains perturbation information; this assumption fails when the classifier overfits to batch statistics, in which case `L_closure` reflects classifier overfitting rather than latent leakage. The held-out linear probe (Phase 2b) is the capacity-controlled version of this measurement: it is trained to convergence on 512 held-out pairs with a single linear layer and evaluated on a disjoint 512-pair batch, so its accuracy reflects `z`'s information content rather than the jointly-trained `C`'s capacity; this assumption fails when the held-out batch is too small or `z` retains `g` only in higher moments that a linear probe cannot read, in which case the probe under-reports leakage. Together, these three quantities operationalize the motivation-level concept of *identifiability up to the perturbation group*: the latent is identifiable up to `G` exactly when `L_inv` is small (same orbit collapses), `L_type` is small on the difference (orbit direction is recoverable), and the held-out probe accuracy is at chance (latent carries no orbit label).

## Contribution

["PGIFF, a training recipe that augments VR4WAM's Feature Forcing alignment with a group-invariant contrastive regularizer over paired nominal/perturbed observations and a perturbation-type classifier on the latent difference coupled to a closure penalty on the latent itself.", 'A design principle: the perturbation-type classifier must be placed on the latent *difference* while the closure penalty acts on the latent *itself*, because placing both on the same quantity makes the two objectives cancel and destroys the invariance signal.', 'A paired-observation protocol over an enumerated perturbation group (viewpoint, camera shake, photometric) that turns any nominal robot dataset into a group-orbit dataset usable by the recipe.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Meta-world (primary, programmatic group actions) + DROID (secondary, pretraining-only) | Single simulator with labeled orbits for main results; DROID for scale |
| Primary metric | Out-of-domain success rate under held-out perturbations | Tests invariance where nuisance shift actually occurs |
| Diagnostic metric | Held-out linear-probe accuracy for `g` on `z` (chance = 1/|G|) | Capacity-controlled measure of latent leakage |
| Baseline | VR4WAM Feature Forcing (nominal only) | Isolates gain from perturbation pairs and closure |
| Baseline | Feature Forcing + InfoNCE (no type/closure) | Tests whether difference-classifier coupling matters |
| Baseline | View-invariant world model (ReViWo-style VIR) | Tests against dedicated view-invariance representation |
| Ablation-of-ours | PGIFF without closure term | Isolates the latent-leakage constraint's contribution |
| Ablation-of-ours | PGIFF with gradient-reversal closure (instead of negative weight) | Tests whether closure formulation matters |

### Why this setup validates the claim

The central claim is that identifiability up to a perturbation group requires three coupled quantities — orbit collapse (`L_inv`), orbit-direction recoverability on the difference (`L_type`), and latent un-informativeness about `g` (measured by the held-out linear probe, with `L_closure` as the training signal) — and that the closure coupling is what separates PGIFF from "Feature Forcing + InfoNCE." Each baseline tests one sub-claim. VR4WAM's nominal Feature Forcing tests whether perturbation pairs matter at all: if PGIFF does not beat it out-of-domain, the pairs add nothing. Feature-Forcing-plus-InfoNCE tests whether the difference classifier and closure are load-bearing rather than decorative: if that baseline matches PGIFF, the coupling story is false. ReViWo tests whether our finite-group construction competes with a purpose-built view-invariance autoencoder. The no-closure ablation isolates the closure term, the one component whose necessity is most contestable. The gradient-reversal ablation tests whether the negative-weight formulation is doing work beyond a generic adversarial objective. The held-out linear probe is the diagnostic that makes the load-bearing assumption falsifiable: the assumption predicts probe accuracy at chance on `z` while `L_type` remains above chance on `z' - z`; if the probe reads `g` above chance, the disentanglement the method assumes does not hold. Out-of-domain success rate is the right primary metric because the predicted effect is specifically a robustness effect concentrated on perturbations inside `G` but absent from nominal training — an in-domain metric would be blind to the mechanism we claim.

### Expected outcome and causal chain

**vs. VR4WAM Feature Forcing (nominal only)** — On a case where the camera shifts to a novel position mid-episode, the baseline produces drifted actions and near-random grasp attempts because its alignment distills nominal latents with no orbit constraint, so `z(g·o)` lands far from `z(o)` and the world-action model reads a shifted state. Our method instead pulls `z(o)` and `z(g·o)` together via `L_inv` while forcing the displacement to carry the group label, so the state space stays on-orbit. We expect a clear out-of-domain success gap on viewpoint-disturbed episodes with near-parity on nominal episodes, and we expect the held-out probe on our `z` to read `g` at near-chance while the baseline's `z` reads `g` well above chance.

**vs. Feature Forcing + InfoNCE (no type/closure)** — On a case where two perturbations (brightness vs. small viewpoint shift) produce similar latent displacements, the baseline produces a collapsed, over-invariant latent because InfoNCE alone rewards collapsing all orbit variation without preserving orbit direction, so distinct perturbations become indistinguishable and task-relevant changes are erased. Our method instead keeps the difference classifier discriminative (`L_type`) while the closure penalty blocks `g` from `z`, so orbit direction is recoverable from `z' - z` but not from `z`. We expect a modest gain on same-group perturbations and a larger gain on the mixed-perturbation subset, with `L_type` accuracy on `z' - z` above chance for both baselines but held-out probe accuracy on `z` at chance only for ours.

**vs. View-invariant world model (ReViWo-style VIR)** — On a case where camera shake occurs at test time outside the training view distribution, the baseline produces degraded control because its view-invariant representation is trained on view labels but without an explicit closure constraint, leaving residual viewpoint information in the latent. Our method instead enforces `L_closure` so the latent is pushed to be uninformative about `g`, and the frozen encoder prevents the policy from re-introducing it. We expect a concentrated advantage on the frequent-shake and novel-camera subsets, with parity on standard views, and we expect the held-out probe to show lower `g`-decodability on our `z` than on ReViWo's view-invariant latent.

### What would falsify this idea

If the held-out linear probe on `z` reads `g` well above chance (i.e., the load-bearing disentanglement fails) while `L_type` on `z' - z` remains above chance, the identifiability claim is false regardless of success-rate gains. Equally, if PGIFF's out-of-domain gain over Feature-Forcing-plus-InfoNCE is uniform across perturbation subsets rather than concentrated on the subsets where the held-out probe accuracy actually drops, or if the no-closure ablation matches full PGIFF on every subset, the claim that closure coupling drives robustness is wrong.

## References

1. Exploring Visual Representations for World-Action Models
