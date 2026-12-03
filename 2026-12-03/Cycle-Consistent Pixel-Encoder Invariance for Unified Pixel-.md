# Cycle-Consistent Pixel-Encoder Invariance for Unified Pixel-Space Vision-Language Models

## Motivation

Unified multimodal models that share one backbone across understanding and generation (Janus, Show-o/Show-o2, Beers) all assume that a shared transformer or shared token space is sufficient to keep the understanding encoder's continuous representation consistent with what the generation head produces, but none of them formalizes that consistency as a constraint — Janus explicitly decouples the two visual pathways to avoid conflict (E9), and Beers instead relies on a Dimension Bottleneck plus a gated detail-residual pathway as an architectural mitigation rather than a structural guarantee (E6). The root cause is that pixel-space generation is trained only against reconstruction/flow objectives in RGB space, so nothing forces the native encoder feature to remain recoverable from the generated pixels; the shared computation can drift into a representation that generates well but no longer matches the encoder that understanding depends on.

## Key Insight

If the pixel-prediction head is required to be a round-trip inverse of the frozen native visual encoder on the same image — encoder features recoverable from generated pixels and generated pixels re-encodable to the same features — then the shared computation cannot drift away from the encoder representation, making the Dimension Bottleneck a constrained bijection-like mapping rather than a lossy mitigation.

## Method

**What it is.** We introduce CIRCA (Cycle-Invariant Representation Consistency Alignment), a training framework for pixel-space UMMs built on Beers. CIRCA takes a pretrained VLM (frozen native visual encoder E, language backbone L) plus a pixel-prediction head H (Dimension Bottleneck + gated detail-residual + 3 Transformer blocks) and adds a learned lightweight feature decoder D that maps generated pixels back to encoder-feature space. Inputs: image x, its encoder features z = E(x), and text/instruction conditioning c. Outputs: a generation head H trained under a cycle-consistency constraint such that H(z, c) and D recover z, and D(H(E(x), c)) ≈ E(x) for identity-conditioning.

**Load-bearing assumption (stated explicitly).** CIRCA's cycle term is only a constraint on H if D is an approximate left-inverse of the frozen encoder E on the manifold of H's generated pixels — i.e., D(H(E(x),c)) ≈ E(x) holds because H preserves E's information, not because D memorized the mapping from H's training outputs back to z. This assumption fails when (i) D overfits to H's in-distribution training outputs and cannot invert H on held-out or edited outputs, or (ii) H produces out-of-distribution pixels that E maps to an arbitrary feature region, so L_inv reflects E's OOD sensitivity rather than H's alignment. We make this assumption testable via a D warm-up gate and a held-out-output memorization test (below), and we report both as diagnostics.

**How it works.**

```pseudocode
# Phase 0: freeze E, initialize H (Beers head), initialize D (4-layer conv, 512-d)
# Phase 0b: D warm-up gate (calibration of the left-inverse assumption)
#   Train D alone for 5k steps on (H(z,c), z) pairs with H frozen, using L_cyc only.
#   Then FREEZE D for the first 20k steps of Phase 1; report D's held-out inversion
#   error (mean 1 - cos(D(H(z,c)), z) on 512 held-out images) as a gate.
#   If held-out error > 0.30, D is not a trusted inverse; L_cyc is down-weighted to 0
#   and only L_inv + L_con are used (logged as 'cycle-gate: off').
#   After 20k steps, unfreeze D and continue co-training; re-report held-out error every 5k steps.

# Phase 1: Masked Image Reconstruction pretraining (as in Beers)
for batch (x, c) in DeKon-style image-text data:
    z   = E(x)                       # native encoder features, frozen
    xhat = H(z, c)                   # pixel prediction
    L_mir = ||xhat - x||_1           # Beers reconstruction objective
    # cycle branch (identity conditioning c = empty)
    z_rec = D(xhat)                  # feature decoder
    L_cyc = 1 - cos(z_rec, z)        # cycle-consistency: features recoverable from pixels
    # inverse branch: re-encode generated pixels through frozen E
    z_hat = E(xhat.detach())         # stop-grad through E
    L_inv = 1 - cos(z_hat, z)        # generated pixels re-encodable to same features
    # contrastive anchor against other images in batch (InfoNCE, tau=0.07)
    L_con = InfoNCE(z_rec, {z_i}, tau=0.07)
    L = L_mir + 0.5*L_cyc + 0.5*L_inv + 0.1*L_con

# Phase 2: instruction-based editing co-training (as in Beers)
# same losses, with c = edit instruction; cycle branch uses c-conditional target features
# D is updated only on identity-conditioning batches to avoid instruction-leakage
```

**Why this design.** We chose a *learned* feature decoder D over reusing the frozen encoder E as the inverse because E is trained for understanding and its gradients would either be blocked (no signal) or destabilize the frozen backbone, accepting the cost that D must be co-trained and can be imperfect; we report D's reconstruction error as a diagnostic. We chose a *cosine cycle loss plus InfoNCE* over pure L2 because L2 on high-dimensional features is dominated by magnitude and does not enforce the relational structure (which image is which) that understanding depends on, accepting the cost of an extra temperature hyperparameter. We chose to *detach* E in the inverse branch (z_hat = E(xhat).detach()) rather than backpropagate through E, because backpropagating through a frozen encoder would let H exploit E's gradients rather than match its representation — the constraint would be vacuous. We chose to apply the cycle branch only on identity-conditioning batches rather than on all editing batches, because edit instructions legitimately change the target representation, so applying cycle-consistency there would penalize correct editing. A domain expert would not describe CIRCA as a variant of Janus (which decouples encoders to avoid conflict) or Show-o (which unifies autoregressive and diffusion objectives) — those change architecture or objective; CIRCA adds a *relational constraint between the encoder and the generation head's output*, which neither prior method expresses. It is also not a variant of standard cycle-consistency in image translation (CycleGAN), because the cycle is between a frozen semantic encoder and a pixel head inside one shared backbone, not between two image domains.

**Why it measures what we claim.** The cycle-consistency loss `L_cyc = 1 - cos(D(H(z,c)), z)` measures *encoder-representation invariance under generation* because the named assumption is that D is an approximate left-inverse of E on the generated-pixel manifold — i.e., that D(H(E(x),c)) ≈ E(x) iff H's output preserves the encoder's information; this assumption fails when D overfits to reconstruct z from H's *training* outputs but cannot invert H on held-out or edited outputs, in which case L_cyc reflects D's memorization rather than H's fidelity. The inverse loss `L_inv = 1 - cos(E(H(z,c).detach()), z)` measures *re-encodability of generated pixels* because the assumption is that the frozen E is a stable feature extractor on the generated-pixel distribution (not just on natural images); this assumption fails when H produces out-of-distribution pixels that E maps to an arbitrary region, in which case L_inv reflects E's OOD sensitivity rather than H's alignment. The InfoNCE term `L_con` measures *relational (inter-image) consistency* because the assumption is that batch negatives are representative of the feature manifold; this fails under small batches or highly correlated batches, in which case L_con reflects batch composition. We validate each assumption with the ablations below.

## Contribution

(1) CIRCA, a cycle-consistency training framework that turns Beers' Dimension Bottleneck + gated detail-residual pixel head into a structurally constrained mapping by requiring encoder features to be recoverable from generated pixels and generated pixels to be re-encodable to the same features. (2) A design principle — detach-the-encoder inverse consistency plus conditional cycle-consistency restricted to identity-conditioning batches — that lets pixel-space UMMs share computation without representation drift during editing co-training. (3) A diagnostic protocol (D-reconstruction error, E-OOD feature drift, batch-negative sensitivity) that isolates which component of the cycle constraint is doing the work.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Beers image-text + instruction-editing data | Matches pretraining distribution and edit co-training regime |
| Primary metric | Cross-modal retrieval recall on generated pixels | Directly probes encoder-representation preservation |
| Baseline | Beers (pixel-space UMM) | Tests whether cycle constraint adds fidelity beyond reconstruction |
| Baseline | Janus-style decoupled-encoder UMM | Tests whether shared-backbone relational constraint beats decoupling |
| Baseline | Show-o-style unified AR+diffusion UMM | Tests whether objective unification alone suffices |
| Ablation-of-ours | CIRCA without L_cyc/L_inv | Isolates contribution of the cycle-consistency constraint |
| Diagnostic | Representational drift: mean 1 - cos(E(x), E(H(E(x),c))) over training, Beers vs. CIRCA | Directly measures drift rather than inferring it from retrieval |
| Diagnostic | D held-out inversion error on 512 unseen images (memorization test) | Tests whether D is a trusted left-inverse or a memorizer |

### Why this setup validates the claim

The central claim is that adding a relational cycle constraint between the frozen encoder and the pixel head makes generated pixels remain semantically faithful to the encoder's representation, beyond what pure pixel reconstruction (Beers) achieves. Beers is the right primary baseline because it isolates the added constraint: same architecture, same data, only the loss differs, so any gain is attributable to CIRCA. The Janus-style baseline tests a competing sub-claim — that decoupling encoders is the way to resolve understanding/generation conflict — by showing whether a shared-backbone relational constraint can match or beat architectural separation without duplicating encoders. The Show-o-style baseline tests whether unifying autoregressive and diffusion objectives alone already captures the relational structure CIRCA targets, which would undercut the novelty claim. The ablation (dropping L_cyc and L_inv) is the falsifiability lever: if CIRCA's gain survives without the cycle terms, the mechanism story is wrong. Cross-modal retrieval recall on generated pixels is the correct primary metric because it directly measures whether generated pixels are re-encodable into the same semantic region as the source image — exactly the property the cycle loss names — rather than pixel-level similarity, which Beers already optimizes and which cannot distinguish faithful from merely plausible generations. The two diagnostics make the load-bearing left-inverse assumption testable: the drift curve establishes that drift exists in Beers and is reduced by CIRCA, and the D held-out inversion error gates whether L_cyc is trusted (if held-out error > 0.30, L_cyc is down-weighted to 0 and the cycle-gate is logged as off).

### Expected outcome and causal chain

**vs. Beers** — On a case where the instruction-conditioned head generates a plausible but semantically drifted image (e.g., an edit that changes object identity rather than attribute), Beers produces pixels that minimize L1 yet fall in a different encoder-feature region, because its only objective is pixel reconstruction with no constraint tying output back to z. Our method instead penalizes D(H(z,c)) and E(H(z,c)) diverging from z, forcing the head toward the encoder's semantic region, so we expect a noticeable retrieval-recall gap on identity-preserving edits and near-parity on free-form generation where drift is not penalized. The drift diagnostic should show Beers' mean 1 - cos(E(x), E(H(E(x),c))) rising over training while CIRCA's stays flat or decreases; the D held-out inversion error should remain below 0.30 for CIRCA (otherwise the cycle-gate turns L_cyc off and the gain is attributable to L_inv + L_con only).

**vs. Janus-style decoupled-encoder UMM** — On a case requiring both fine-grained understanding and high-fidelity generation from one input, the decoupled baseline produces strong generation but its understanding pathway uses a separate encoder, so generated pixels are not constrained to be re-encodable by the understanding encoder, causing a mismatch on cross-modal retrieval of generated content. Our method keeps one frozen encoder and constrains the head to its feature space, so we expect CIRCA to close most of the retrieval gap while trailing slightly on raw generation FID, since decoupling buys generation flexibility at the cost of representational coupling.

**vs. Show-o-style unified AR+diffusion UMM** — On a mixed-modality case where the model must generate an image and then answer a question about it, the Show-o-style baseline produces good per-task outputs but its discrete-diffusion head and language head are unified only at the objective level, with no explicit relational constraint between generated pixels and the language-side representation, so downstream VQA on self-generated images degrades. Our method's cycle and inverse losses explicitly tie generated pixels to the encoder features the language backbone consumes, so we expect a measurable gain on self-generated-image VQA and retrieval, with parity on pure text-to-image benchmarks where no downstream understanding is required.

### What would falsify this idea

If CIRCA's gain over Beers is uniform across identity-preserving and free-form edit subsets rather than concentrated on the identity-preserving subset where the cycle constraint should bite, the relational-constraint mechanism is not what produces the improvement. Likewise, if removing L_cyc and L_inv leaves retrieval recall unchanged, or if the D held-out inversion error exceeds 0.30 (indicating D memorizes rather than inverts), the central claim that the cycle constraint enforces encoder-representation invariance is false.

## References

1. Beers: Unlocking Pixel-Space Generation in Pretrained Vision-Language Model
