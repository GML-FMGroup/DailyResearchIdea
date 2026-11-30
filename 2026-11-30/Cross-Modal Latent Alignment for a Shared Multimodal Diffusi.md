# Cross-Modal Latent Alignment for a Shared Multimodal Diffusion Manifold

## Motivation

Multimodal latent diffusion has split into two disconnected branches: high-fidelity per-modality tokenizers such as KVAE-3.0, which train audio, image, and video VAEs independently and therefore never establish a common latent geometry, and joint multimodal diffusion models such as Diffuse Everything and Dual Diffusion, which either rely on external tokenizers/VAEs whose latents are not mutually comparable or operate on arbitrary state spaces while sidestepping the latent-interface question entirely. The root cause is structural: each branch optimizes its own objective (reconstruction fidelity for tokenizers, joint likelihood for diffusion), and no existing work imposes a constraint that the per-modality latent spaces be aligned well enough to be denoised jointly by a single transformer, so tokenizer quality and joint generation remain compositionally incompatible rather than jointly optimized.

## Key Insight

If paired cross-modal data are mapped through a single shared encoder whose per-modality latents are constrained to occupy one geometry by a distribution-matching plus contrastive objective anchored to shared semantic content, then the residual gap between any two modalities' latents becomes a denoisable direction in a single diffusion transformer rather than an unbridgeable interface.

## Method

**What it is.** We introduce CALM (Cross-Aligned Latent Manifold), a framework that trains a single shared VAE encoder-decoder across audio, image, and video so that every modality's latent lives in one common geometry, then trains one multimodal diffusion transformer (MM-DiT) to denoise in that unified space. Inputs are paired or weakly paired multimodal samples; outputs are a shared latent code per modality and a diffusion model operating directly on those codes.

**Load-bearing assumption (stated explicitly).** CALM assumes that a single shared encoder trunk can produce per-modality latents whose residual cross-modal gap is small and smooth enough that a single MM-DiT can denoise it as an ordinary direction — i.e., that semantic correspondence between audio, image, and video is representable as a shared latent geometry rather than requiring modality-specific structure that the shared trunk must destroy to align. This assumption is unverified in the published record (KVAE-3.0 trains independent per-domain VAEs; Diffuse Everything motivates avoiding shared tokenization; Dual Diffusion routes around shared VAE geometry), so CALM is structured to test it directly: Phase 1 measures whether one trunk can serve three signal statistics before Phase 2 alignment is attempted, and the no-alignment ablation isolates whether the alignment losses — not the shared trunk alone — are what make the residual gap denoisable.

**How it works.**

```pseudocode
# Phase 1: Shared encoder/decoder with per-modality reconstruction heads
# Shared trunk: ViT-style encoder, patch size 16 (image/video) or frame size 16 (audio),
#   width 768, depth 12, 12 heads, ~86M params; per-modality decoder heads:
#   image/video: 12-layer ViT decoder, width 768; audio: 12-layer 1D conv decoder, width 512.
# Latent rate budget per modality (reported, not tuned): image 16x16x8 = 2048 dims/frame;
#   video 16x16x8 per frame x 4 temporal compression = 2048 dims/4 frames;
#   audio 50 Hz latent rate x 64 dims = 3200 dims/s.
for each modality m in {audio, image, video}:
    z_m = E_shared(x_m)                     # shared encoder, modality-agnostic trunk
    x_hat_m = D_m(z_m)                      # modality-specific decoder head
    L_rec_m = L1(x_hat_m, x_m) + LPIPS(x_hat_m, x_m)   # per-modality reconstruction
    # audio uses L1 + multi-scale STFT loss instead of LPIPS; weights: image/video 1.0, audio 1.0

# Phase 2: Cross-modal latent alignment on paired data (x_a, x_i, x_v)
for each paired tuple (x_a, x_i, x_v):
    z_a, z_i, z_v = E_shared(x_a), E_shared(x_i), E_shared(x_v)
    # 2a. distribution matching: align aggregate latent statistics
    L_dist = MMD(z_a, z_i) + MMD(z_i, z_v) + MMD(z_a, z_v)   # kernel MMD, bandwidth sigma=1.0
    # 2b. contrastive: paired latents close, unpaired far
    L_ctr  = InfoNCE(sim(z_a, z_i), sim(z_a, z_i^-))         # temperature tau=0.07
    # 2c. cycle consistency: decode-reencode round trip preserves alignment
    L_cyc  = || E_shared(D_i(z_i)) - z_a ||_2^2              # cross-decode cycle
    L_align = lambda_d*L_dist + lambda_c*L_ctr + lambda_y*L_cyc  # 0.5, 1.0, 0.5

# Phase 3: Single MM-DiT denoiser on unified latent space
# MM-DiT: 24 blocks, width 1024, 16 heads, ~600M params; modality embedding = learned 64-dim
#   vector added to timestep embedding; optional condition = cross-attention to paired latent.
for each training step:
    sample t ~ U(0,1), noise eps ~ N(0,I)
    z_t = sqrt(alpha_t)*z_m + sqrt(1-alpha_t)*eps
    eps_hat = MM_DiT(z_t, t, modality_embedding(m), optional_condition)
    L_diff = || eps_hat - eps ||_2^2
    L_total = L_rec + L_align + L_diff     # joint, single loss backprop through both branches
```

**Why this design.** We chose a single shared encoder trunk with modality-specific decoder heads over KVAE-3.0's independent per-domain VAEs because a shared trunk is the only architectural locus where a cross-modal alignment loss can act on a common parameterization; the cost is that the shared trunk must absorb reconstruction demands from three very different signal statistics (48 kHz stereo audio, 2D images, 3D video), which we mitigate by modality-specific decoder heads and per-modality reconstruction weighting. We chose kernel MMD for distribution matching over an adversarial discriminator because MMD gives a stable, non-minimax training signal that does not require a separate critic network, accepting the cost that MMD is less sharp than an adversarial objective and may leave residual second-order distribution mismatch. We chose InfoNCE contrastive alignment on paired latents over a pure reconstruction-only objective because contrastive alignment is what makes paired latents mutually comparable, accepting the cost that it requires paired or weakly paired multimodal data, which limits applicability to datasets lacking cross-modal correspondence. We chose cycle consistency through cross-decoding over a direct latent-space regression because cycle consistency constrains the decoder to preserve alignment-relevant structure, accepting the cost of an extra decode-encode pass per step. A domain expert would not describe CALM as KVAE-3.0 plus a diffusion model, because KVAE-3.0 has no cross-modal latent constraint at all and a joint diffusion model over its independent latents would still face an unaligned interface; CALM's load-bearing mechanism is the alignment loss that KVAE-3.0 structurally lacks.

**Why it measures what we claim.** The MMD term measures cross-modal latent distributional alignment because it assumes that paired modalities share a common semantic content distribution whose latent pushforward should coincide; this assumption fails when paired data are only weakly correlated (e.g., ambient audio paired with unrelated video frames), in which case MMD reflects spurious marginal similarity rather than semantic alignment. The InfoNCE term measures paired-latent semantic comparability because it assumes that paired samples are positive pairs and unpaired samples are negatives under the shared semantic content; this assumption fails when negatives are drawn from the same semantic class, in which case the contrastive signal reflects class co-occurrence rather than cross-modal correspondence. The cycle-consistency term measures decoder-preserved alignment because it assumes that decoding and re-encoding a latent is alignment-preserving; this assumption fails when the decoder head introduces modality-specific structure not present in the shared trunk, in which case the cycle loss reflects decoder-head capacity rather than alignment. The diffusion loss measures joint denoisability in the unified space because it assumes that a single MM-DiT conditioned on a modality embedding can model the joint latent distribution; this assumption fails when the aligned latent geometry is multimodal in a way a single transformer cannot capture, in which case the loss reflects denoiser capacity rather than manifold quality. Crucially, retrieval comparability (nearest-neighbor structure in the shared latent) is not the same as joint denoisability (the MM-DiT's ability to model the joint distribution): the equivalence holds only if the aligned latent geometry is unimodal enough for one transformer to capture; it fails when latents are comparable for retrieval but the joint distribution is multimodal in a way one transformer cannot capture, in which case retrieval accuracy overstates denoisability and must be paired with a direct denoisability probe.

## Contribution

(1) A shared-encoder multimodal VAE framework (CALM) that combines per-modality reconstruction objectives with an explicit cross-modal latent alignment loss (MMD + InfoNCE + cycle consistency) to produce a single latent geometry across audio, image, and video. (2) A single multimodal diffusion transformer trained directly on the aligned shared latent space, demonstrating that cross-modal latent alignment is a sufficient interface for joint denoising without per-modality tokenizer independence. (3) An empirical design principle: the alignment loss weights (lambda_d, lambda_c, lambda_y) trade off reconstruction fidelity against cross-modal comparability, and this trade-off determines whether joint diffusion is trainable in the shared space.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Paired audio-image-video triples with weak correspondence (VGGSound-derived pairs for audio+image; a 10k-clip video subset for video) | Only setting where cross-modal alignment is testable |
| Primary metric | Cross-modal retrieval accuracy on held-out pairs (R@1, R@5) | Directly probes whether shared latent is semantically comparable |
| Co-primary metric | Cross-modal conditional generation FID (image) and CLAP score (audio) from the MM-DiT | Directly probes joint denoisability, not just retrieval |
| Baseline | KVAE-3.0 independent per-domain VAEs + joint MM-DiT | Tests whether alignment loss matters beyond shared denoiser |
| Baseline | Dual Diffusion unified diffusion | Tests against end-to-end multimodal diffusion without shared VAE |
| Baseline | Diffuse Everything arbitrary-state-space diffusion | Tests against native multimodal diffusion avoiding tokenizers |
| Baseline | CLIP-style contrastive alignment applied to per-modality VAEs + MM-DiT | Tests whether a strong alignment-only baseline matches CALM |
| Ablation-of-ours | CALM without alignment losses (reconstruction + diffusion only) | Isolates the load-bearing alignment mechanism |
| Ablation-of-ours | Phase-1-only: shared trunk vs. KVAE-3.0 independent VAEs, per-modality reconstruction (PSNR/SSIM/LPIPS, audio SI-SDR) and latent rate budget | Grounds the shared-trunk claim before Phase 2 |

### Why this setup validates the claim

The central claim is that a shared latent geometry, enforced by alignment losses, is what lets a single MM-DiT denoise across modalities — not merely that a joint diffusion model can be trained. The dataset must therefore contain paired or weakly paired triples, since alignment is only measurable when cross-modal correspondence exists; a purely unimodal benchmark would let every baseline score equally and reveal nothing. Cross-modal retrieval accuracy is the right primary metric because it directly reads out whether latents from different modalities are mutually comparable: if audio and image latents of the same semantic content are not nearest neighbors, the shared geometry claim is false regardless of generation quality. But retrieval comparability does not imply joint denoisability, so we add a co-primary denoisability probe (cross-modal conditional generation FID and CLAP score) to test the equivalence directly. KVAE-3.0-plus-MM-DiT tests the sub-claim that a shared denoiser alone suffices without alignment; Dual Diffusion tests whether end-to-end diffusion without a shared encoder already achieves comparability; Diffuse Everything tests whether avoiding tokenizers entirely sidesteps the alignment problem; the CLIP-style alignment baseline tests whether a strong alignment-only method matches CALM. The no-alignment ablation is the decisive control: if CALM's gain survives removing the alignment losses, the load-bearing mechanism is misidentified. The Phase-1-only ablation grounds the shared-trunk assumption empirically before Phase 2 is attempted. Together these form a falsifiable test because each baseline removes exactly one ingredient the argument claims is necessary.

### Expected outcome and causal chain

**vs. KVAE-3.0 independent VAEs + joint MM-DiT** — On a case where an audio clip and its paired video frame share semantic content, the baseline produces latents in per-domain spaces with no cross-modal constraint, so the MM-DiT sees an unaligned interface and retrieval collapses to chance because the shared denoiser cannot repair a geometry it never constrained. Our method instead pulls paired latents together via InfoNCE and matches marginals via MMD because the shared encoder trunk is where alignment acts, so we expect a large retrieval gap on paired subsets but near-parity on unimodal reconstruction.

**vs. Dual Diffusion unified diffusion** — On a case where captioning and retrieval require the image latent to be comparable to a text-side representation, the baseline produces competitive generation but weaker cross-modal comparability because its cross-modal likelihood training optimizes joint density, not a shared latent geometry. Our method instead enforces explicit latent-space alignment through MMD and cycle consistency because those losses act directly on the shared code, so we expect a moderate but consistent retrieval advantage concentrated on weakly paired samples where density training has least signal.

**vs. Diffuse Everything arbitrary-state-space diffusion** — On a case where audio and image statistics differ sharply, the baseline produces native coupled generation but must harmonize representations through decoupled noise schedules rather than a common latent, so its cross-modal comparability depends on schedule coupling rather than geometry. Our method instead places both modalities in one encoder-defined space because the shared trunk forces a common parameterization, so we expect a clear gap on retrieval and a smaller gap on unconditional generation quality.

**vs. CLIP-style contrastive alignment on per-modality VAEs + MM-DiT** — On a case where paired latents must be both comparable and denoisable, the baseline aligns latents via contrastive loss but lacks the MMD marginal matching and cycle consistency that constrain the shared geometry, so its retrieval may approach CALM but its joint denoisability (conditional FID/CLAP) should lag because contrastive alignment alone does not shape the joint distribution. Our method instead combines MMD, InfoNCE, and cycle consistency on a shared trunk, so we expect CALM to match or exceed the baseline on retrieval and to show a clear advantage on the denoisability probe.

### What would falsify this idea

If CALM's retrieval gain over the no-alignment ablation is uniform across strongly and weakly paired subsets rather than concentrated where cross-modal correspondence is strong, the alignment losses are not doing the claimed work. Equally, if KVAE-3.0-plus-MM-DiT or the CLIP-style alignment baseline matches CALM on both retrieval and the denoisability probe, the shared-geometry claim is wrong and the denoiser or alignment-only suffices.

## References

1. KVAE-3.0: Extending Tokenizers Capabilities with Latent Alignment
