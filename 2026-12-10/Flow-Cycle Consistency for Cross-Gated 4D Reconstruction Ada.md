# Flow-Cycle Consistency for Cross-Gated 4D Reconstruction Adapters

## Motivation

Across the current 3D/4D-from-video literature, temporal consistency is treated as an emergent byproduct of the representation rather than an enforced invariant during refinement: CAT4D relies on a deformable Gaussian optimization to smooth inconsistencies, TemPoFast3D assumes temporal coherency of human appearance, and CROSSBOW injects per-frame frozen 2D foundation features into intermediate encoder blocks with no cross-frame constraint, so high-resolution sharpening can introduce frame-wise geometric jitter that the frozen decoder faithfully renders. The structural root cause is that refinement operates on each frame's injected 2D features independently, so any per-frame feature noise is uncorrelated across frames and is not penalized by the reconstruction objective that is computed against sparse or absent high-resolution supervision.

## Key Insight

Temporal consistency can be made an explicit, checkable invariant of the refinement adapter by requiring that injected 2D features transported along optical-flow correspondences between adjacent frames reproduce each other under a cycle constraint, which fails precisely when per-frame refinement injects uncorrelated noise and thus is a measurable quantity rather than an assumed property.

## Method

**What it is.** We introduce FlowCycle-Adapter (FCA), a lightweight adapter that refines a frozen pretrained reconstruction model (D4RT) by injecting frozen 2D foundation features into intermediate encoder blocks, but whose injected features are constrained to be temporally cycle-consistent across adjacent video frames. Inputs: a monocular video with camera poses, the frozen D4RT encoder/decoder, and a frozen 2D foundation model. Outputs: sharp per-frame depth and point maps whose cross-frame geometry is consistent.

**How it works.**

```pseudocode
# Phase 1: per-frame feature extraction (frozen models)
for each frame t:
    F2d[t]  = Frozen2DFoundation(I[t])            # per-frame 2D features
    H[t]    = FrozenD4RTEncoder(I[t])             # frozen multi-frame tokens
    H'[t]   = CrossGate(H[t], F2d[t])             # adapter: gate + inject 2D feats

# Phase 2: flow-based correspondence (frozen optical flow)
for adjacent (t, t+1):
    W[t->t+1] = FrozenFlow(I[t], I[t+1])          # dense forward flow
    W[t+1->t] = FrozenFlow(I[t+1], I[t])          # dense backward flow
    # forward-backward consistency check (no learned confidence)
    fb_err[t] = || W[t->t+1] + warp(W[t+1->t], W[t->t+1]) ||_2
    M_occ[t]  = (fb_err[t] < 1.0)                 # binary mask: 1 = flow-consistent

# Phase 3: temporal cycle-consistency loss on injected features
def flow_cycle_loss(H', W_fwd, W_bwd, M_occ, tau=0.1):
    Hf = warp(H'[t],   W[t->t+1])                 # forward-warped features
    Hb = warp(Hf,      W[t+1->t])                 # back-warped features
    # cycle residual penalizes non-invertible feature injection
    L_cyc = || Hb - H'[t] ||_2^2
    # cross-frame gating: per-pixel reliability weight from flow confidence
    g = sigmoid( (flow_conf - tau) / tau )        # soft gate on flow confidence
    # combine with occlusion mask: only flow-consistent pixels contribute
    w = g * M_occ[t]
    return mean( w * L_cyc )

# Phase 4: training (adapter only; base + 2D model frozen)
L = L_recon(D4RTDecoder(H'), GT_or_pseudo)        # existing reconstruction loss
  + lambda_cyc * flow_cycle_loss(H', W_fwd, W_bwd, M_occ) # lambda_cyc = 0.5
  + lambda_reg * ||theta_adapter||_2^2              # lambda_reg = 1e-4
  + lambda_mag * ||H'[t] - H[t]||_2^2               # anti-degeneracy: lambda_mag = 0.01
```

**Why this design.** We chose a flow-cycle constraint over a simple forward-warp consistency loss because cycle-consistency (forward then backward warp) is invariant to flow-estimation bias that forward-only warping absorbs into the loss, accepting the cost that cycle residuals are larger and noisier near occlusions and require the confidence gate. We chose to regularize the *injected 2D features* rather than the final depth/point maps because the adapter's only degree of freedom is the injection gate, so constraining features directly targets the source of frame-wise noise, accepting the cost that feature-space residuals are less interpretable than depth residuals. We chose a soft sigmoid confidence gate over a hard occlusion mask because hard masks discard valid low-confidence regions and produce training instability, accepting the cost that the gate hyperparameter tau (0.1) must be tuned per dataset. We chose to keep the base D4RT and 2D foundation model frozen to inherit CROSSBOW's efficiency and avoid high-resolution 4D supervision, accepting the cost that FCA cannot correct errors the frozen models already make. A domain expert would not describe FCA as 'CROSSBOW + a smoothness loss': CROSSBOW's cross-gate is a per-frame injection with no cross-frame variable, whereas FCA introduces a cross-frame *cycle* variable whose gradient flows through the gate and acts as a consistency invariant on the adapter's only free parameters — a structural change to what the adapter optimizes, not an added regularizer on outputs.

**Why it measures what we claim.** The cycle residual `||Hb - H'[t]||^2` measures *temporal consistency of the refined representation* because it equals zero exactly when the adapter's feature injection is invariant under the flow-induced correspondence map (i.e., when injected features are functions of scene content rather than frame index); this assumption fails when optical flow is wrong at occlusions or textureless regions, in which case the residual reflects flow error rather than adapter inconsistency. The confidence gate `g` measures *correspondence reliability* because it is monotone in flow confidence under the assumption that flow confidence is calibrated to geometric correctness; this assumption fails at specular or transparent surfaces, in which case the gate reflects appearance ambiguity rather than geometric reliability. The reconstruction loss `L_recon` measures *geometric fidelity* because it is computed against the frozen decoder's target under the assumption that the target is a valid geometry proxy; this assumption fails under sparse supervision, in which case it reflects decoder prior rather than ground-truth accuracy. The anti-degeneracy term `||H'[t] - H[t]||^2` measures *feature injection magnitude* because it penalizes shrinking the gate toward the frozen D4RT features under the assumption that the adapter should not collapse to the identity; this assumption fails when the frozen features are already optimal for a region, in which case the term reflects a harmless identity preference rather than a loss of sharpening.

## Contribution

['A flow-cycle-consistent cross-gated adapter (FCA) that makes temporal consistency an explicit invariant of representation refinement by regularizing injected 2D foundation features under forward-backward optical-flow cycle constraints, with a confidence-gated residual that targets only reliable correspondences.', "A design principle establishing that temporal consistency in frozen-backbone 4D refinement is best enforced in the adapter's injection space rather than on output geometry, because the adapter's only degree of freedom is the injection gate and output-space regularizers cannot reach it.", 'An analysis of when flow-cycle residuals are valid consistency signals versus flow-error artifacts, via the confidence-gate ablation.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | D4RT video benchmark (dynamic scenes) | Matches frozen base and CROSSBOW evaluation protocol |
| Primary metric | Video depth + point map accuracy | Directly measures refined geometry fidelity |
| Secondary metric | Temporal jitter: variance of depth under static-scene camera motion | Directly measures frame-wise inconsistency |
| Baseline | Frozen D4RT (no adapter) | Tests whether adapter adds value at all |
| Baseline | CROSSBOW on D4RT | Tests whether cross-frame cycle beats per-frame injection |
| Baseline | Flow forward-warp consistency (no cycle) | Tests whether cycle form matters vs naive consistency |
| Baseline | Cycle loss on decoded depth/point maps (not features) | Tests whether feature-space cycle yields distinct gain |
| Ablation-of-ours | FCA without confidence gate | Tests whether soft gating is load-bearing |
| Ablation-of-ours | FCA without anti-degeneracy term | Tests whether gate collapse is prevented |

### Why this setup validates the claim

The design isolates the central claim — that a cross-frame cycle variable on injected features improves temporal geometric consistency beyond per-frame injection — by holding the frozen D4RT and 2D foundation fixed and varying only the adapter's constraint. Frozen D4RT establishes the floor: any gain must come from the adapter. CROSSBOW tests the sub-claim that per-frame cross-gating alone is insufficient, since CROSSBOW has no cross-frame variable and should therefore show frame-wise noise that FCA removes. The forward-warp-only baseline tests the sub-claim that cycle-consistency is structurally different from naive consistency, since it shares FCA's features and loss weight but drops the backward warp; if FCA and this baseline tie, the cycle argument collapses. The cycle-on-maps baseline tests whether the feature-space cycle yields a distinct gain or merely equals a smoothness prior on outputs; if FCA and this baseline tie, the novelty claim collapses to 'CROSSBOW + smoothness'. The no-gate ablation tests whether the confidence gate is the mechanism carrying the gain or merely cosmetic. The no-anti-degeneracy ablation tests whether the gate collapses to identity under unreliable flow. Video depth and point map accuracy is the right primary metric because the predicted effect is sharper, temporally stable geometry — exactly what these metrics aggregate — and because it is the metric CROSSBOW itself reports, making the comparison honest. The temporal jitter metric directly measures the premise that CROSSBOW-style per-frame injection produces frame-wise noise. Together these form a falsifiable test: the gain must appear where flow is reliable and the cycle is active, not uniformly.

### Expected outcome and causal chain

**vs. Frozen D4RT (no adapter)** — On a case with thin structures and sharp object boundaries against the sky, the baseline produces blurred, frame-inconsistent depth because its frozen encoder never captured high-frequency detail and its decoder cannot invent it. Our method instead injects frozen 2D foundation features through the cross-gate, restoring high-frequency content the encoder missed, so we expect a clear accuracy gain concentrated on thin-structure and boundary subsets, with near-parity on large smooth surfaces where the baseline already saturates.

**vs. CROSSBOW on D4RT** — On a case with camera motion over a static scene, CROSSBOW produces per-frame injections that each look sharp but flicker across frames because its cross-gate has no cross-frame variable, so frame-wise noise passes straight to the decoder. Our method instead constrains the injection to be invariant under the flow-induced correspondence map, suppressing frame-index-dependent variation, so we expect a visible temporal-stability improvement on dynamic-camera sequences alongside comparable per-frame sharpness, i.e. a gap in consistency metrics but rough parity in single-frame sharpness.

**vs. Flow forward-warp consistency (no cycle)** — On a case where optical flow carries a systematic bias (e.g. slow camera drift), the baseline's forward-only warp absorbs that bias into the loss, letting the adapter satisfy it without true correspondence invariance, so frame-to-frame geometry drifts. Our method instead penalizes the forward-then-backward residual, which is invariant to that bias, so the adapter cannot cheat and must align features to scene content; we expect the baseline to match FCA on easy frames but diverge on biased-flow sequences, giving a gap that grows with flow bias magnitude.

**vs. Cycle loss on decoded depth/point maps (not features)** — On a case with thin structures, the map-space cycle baseline applies the same forward-then-backward residual but on the decoder's output, which is already smoothed by the frozen decoder and thus less sensitive to per-frame feature noise. Our method instead constrains the injected features directly, targeting the source of frame-wise noise before decoder smoothing, so we expect FCA to show a larger gain on thin-structure and boundary subsets and a distinct (not merely equal) improvement in temporal jitter, confirming that the feature-space cycle is not just a smoothness prior on outputs.

**vs. FCA without confidence gate** — On a case with occlusions and textureless regions, the ungated variant produces large cycle residuals at occluded pixels that dominate the loss and destabilize adapter training, yielding noisier geometry near occluders. Our method instead down-weights those pixels via the sigmoid confidence gate combined with the forward-backward occlusion mask, so we expect the ungated variant to show degraded accuracy specifically in occlusion-heavy subsets and training instability, while FCA stays close to the gated baseline elsewhere — confirming the gate is load-bearing rather than cosmetic.

**vs. FCA without anti-degeneracy term** — On a case with unreliable flow (e.g. textureless regions), the variant without the magnitude term can minimize the cycle loss by shrinking the injection gate toward the frozen D4RT features, effectively disabling sharpening where it is most needed. Our method instead adds a small penalty on the feature injection magnitude, preventing gate collapse, so we expect the no-anti-degeneracy variant to show reduced sharpness gains on textureless subsets while FCA maintains sharpening, confirming the anti-degeneracy term is necessary.

### What would falsify this idea

If FCA's gain over CROSSBOW is uniform across all subsets rather than concentrated where flow is reliable and the cycle is active — or if FCA ties the forward-warp-only baseline on biased-flow sequences, or ties the cycle-on-maps baseline on thin-structure subsets — then the cross-frame cycle is not doing the work we claim, and the central mechanism is wrong.

## References

1. CROSSBOW: Efficient Cross-gated 4D Representation Refinement Built On Frozen Weights for High-Resolution Reconstruction
