# Chunk-Causal State Carry for Streaming Generative Rendering

## Motivation

Streaming generative renderers such as PixRenderer fuse decoder features only through local 2D convolutions and short temporal windows, so a change in reference geometry or adherence strength cannot be guaranteed to propagate across chunk boundaries; the same structural gap recurs in non-causal full-sequence systems such as UMAMI and Diffusion Renderer, which rely on whole-sequence conditioning or iterative refinement rather than an explicit carried state. The root cause is that temporal consistency is enforced by local smoothness rather than by a causal state invariant that every chunk update must satisfy, leaving conditioning-change propagation and boundary flicker unconstrained.

## Key Insight

A conditioning-change event is causally necessary for a future chunk only if it passes through the carried decoder state, so enforcing overlap consistency between two chunks that share the same causal prefix makes conditioning-change propagation an invariant of the state update rather than a byproduct of local smoothing.

## Method

**What it is.** Chunk-Causal State Carry (CCSC) wraps PixRenderer's Feature-Coupled Streaming Decoder with a recurrent state `S_t` that is the sole channel through which any conditioning change reaches future chunks. Inputs are per-chunk backbone features `F_t`, reference structure encodings `R_t`, adherence strength `a_t`, and conditioning-change events `e_t`; outputs are rendered chunk `I_t` and updated state `S_{t+1}`.

**Load-bearing assumption (stated explicitly).** The claim that `S_t` is the sole causal channel is made true by construction, not by assertion: `F_t` is computed from a reference-ablated backbone pass in which the reference structure is colour-randomized and the adherence strength is held at a fixed neutral value, so `F_t` contains no reference-derived content. `R_t` and `a_t` therefore enter the network only through the event encoder and the state update. If `F_t` were extracted from the unablated reference, conditioning information would have a direct, non-state path into every chunk and the causal-channel claim would be false; the reference-ablated pass removes that path.

**How it works.**

```pseudocode
# State: S_t in R^{C x H x W}, C=256, H=W=64 (chunk feature grid), initialized S_0 = 0
# Conditioning-change event e_t = (kind, delta) when R or a changes, else None
# F_t = backbone features from a reference-ablated pass (colour-randomized reference,
#       neutral adherence a=0.5), so F_t carries no reference-derived content

for chunk t:
    # 1. Event encoding (only channel for conditioning change)
    if e_t is not None:
        E_t = EventEncoder(e_t)            # 2-layer MLP, hidden=256, GeLU -> C x H x W, broadcast
    else:
        E_t = 0

    # 2. Causal state update: gated recurrent cell, NO direct skip from R_t to decoder
    G_t = sigmoid(Conv3x3([F_t, E_t]))     # update gate, 3x3 conv, C=256
    U_t = tanh(Conv3x3([F_t, E_t]))        # candidate, 3x3 conv, C=256
    S_{t+1} = (1 - G_t) * S_t + G_t * U_t  # carried state

    # 3. Decoder reads ONLY carried state + current (reference-ablated) features
    D_t = Conv2d_stack([S_{t+1}, F_t])     # 2D conv decoder, 4 layers, C=256
    I_t = PixelHead(D_t)

    # 4. Causal consistency loss on overlap with previous chunk prediction,
    #    masked to zero when a_t differs from a_{t-1} (legitimate adherence change)
    #    Chunk t-1 predicted frames [L-M, L) which chunk t re-renders as [0, M)
    m_t = 1 if a_t == a_{t-1} else 0
    L_cons = m_t * || I_t[:M] - stopgrad(I_{t-1}[L-M:]) ||_1

    # 5. Conditioning-change propagation loss: downstream, rendered-output-based.
    #    Re-render chunk t+K with S_{t+1} held fixed vs. S_{t+1} perturbed by the event;
    #    require the rendered output difference to persist for K=4 chunks.
    #    Hinge loss penalizes decay below threshold tau=0.05; gate saturation penalty.
    d_k = || I_{t+K}(S_{t+1} + dS) - I_{t+K}(S_{t+1}) ||_1
    L_prop = mean_{k=1..K} max(0, tau - d_k) + 0.01 * || G_t * (1 - G_t) ||_1

    L = L_photo + lambda_cons * L_cons + lambda_prop * L_prop   # lambda_cons=1.0, lambda_prop=0.1
```

**Why this design.** We chose a gated recurrent state carry over PixRenderer's local 2D-convolution temporal fusion because local fusion has a finite receptive field and structurally cannot carry a conditioning change past the window boundary, accepting the cost of an extra recurrent cell and a longer effective training sequence. We chose to route all conditioning changes exclusively through the event encoder and state update rather than allowing `R_t` to enter the decoder directly, because a direct skip would let the decoder satisfy the current chunk while bypassing the state, defeating causal propagation; the trade-off is that the model must learn to compress reference geometry into the state, which can lose fine detail. We chose an overlap consistency loss comparing chunk `t`'s re-rendering of the previous chunk's tail against the previous chunk's prediction, rather than a global sequence loss, because streaming inference never has the full sequence; the cost is that the loss only constrains the overlap region and cannot supervise long-range drift beyond it. This differs from UMAMI's non-causal bidirectional full-sequence conditioning and from Diffusion Renderer's iterative whole-video refinement, which a domain expert would not describe as variants of a causal state invariant.

**Why it measures what we claim.** The overlap consistency quantity `L_cons` measures boundary causal consistency because the two predictions share an identical causal prefix `S_t`; this assumption fails when the previous chunk's prediction was produced under a different adherence strength, in which case `L_cons` reflects legitimate conditioning divergence rather than inconsistency — the mask `m_t` zeroes the loss in exactly that case. The state-difference quantity `L_prop` measures conditioning-change propagation because the only path from `e_t` to `S_{t+1}` is the event encoder and gate; this assumption fails when the gate saturates and blocks the event, in which case `L_prop` reflects gate saturation rather than absence of propagation — the gate-saturation penalty and the downstream rendered-output hinge make that failure detectable. The carried state `S_{t+1}` measures causal necessity of past conditioning because future chunks read only `S_{t+1}` and `F_t`; this assumption fails when `F_t` itself encodes reference information, in which case the state is not the sole causal channel — the reference-ablated backbone pass removes that failure mode by construction.

## Contribution

(1) A chunk-causal recurrent state-carry mechanism for streaming generative rendering that makes conditioning-change propagation an explicit state invariant rather than a local-smoothing byproduct. (2) A causal consistency training signal comparing overlapping chunk predictions under shared causal prefixes, paired with a conditioning-change propagation loss that supervises state persistence across boundaries. (3) A diagnostic protocol that perturbs adherence strength and reference geometry at chunk boundaries and measures propagation lag and flicker, exposing the failure mode of local temporal fusion.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Streaming game-engine reference clips with mid-sequence adherence changes | Matches the conditioning-change trigger being tested |
| Primary metric | Adherence-error persistence across chunks after change | Directly detects causal propagation of conditioning |
| Baseline | PixRenderer 3D-VAE model | Tests whether recurrent carry beats local fusion |
| Baseline | PixRenderer local 2D-conv fusion | Tests whether local fusion cannot carry changes |
| Baseline | UMAMI bidirectional conditioning | Tests non-causal full-sequence alternative |
| Baseline | Minimal recurrent baseline (GRU over decoder features, no event gating) | Tests whether event gating is necessary beyond recurrence |
| Ablation-of-ours | CCSC without event-gated state | Tests necessity of the sole causal channel |
| Ablation-of-ours | CCSC with unablated `F_t` (reference-derived features) | Tests whether the causal-channel claim requires reference ablation |

### Why this setup validates the claim

The design isolates the central claim that a conditioning change must persist through a carried state rather than through local temporal fusion. Clips with mid-sequence changes in reference structure or adherence strength are the only instances where that claim can be distinguished from ordinary rendering quality, so they are the right dataset. The PixRenderer 3D-VAE and local 2D-conv fusion baselines test whether the recurrent state beats PixRenderer's existing temporal mechanism; UMAMI's bidirectional conditioning tests whether the gain is specific to causal streaming rather than to stronger whole-sequence conditioning. The minimal recurrent baseline (a GRU over decoder features without event gating) tests whether the event-gated state invariant is doing work beyond plain recurrence, and the unablated-`F_t` ablation tests whether the reference-ablated backbone pass is what makes `S_t` the sole causal channel. The primary metric measures adherence-error persistence after the change, which is precisely the observable that should shift if the causal chain is real.

### Expected outcome and causal chain

**vs. PixRenderer 3D-VAE model** — On a clip where adherence strength changes at a chunk boundary, the 3D-VAE baseline produces output that drifts back toward the pre-change appearance within a few chunks because its latent compression and decoder do not carry the change forward. Our method instead writes the event into the recurrent state through the event encoder and gate, so the change persists. We expect a clearly larger post-change adherence-error gap for the baseline, with parity before the change.

**vs. PixRenderer local 2D-conv fusion** — On the same boundary case, the local 2D-conv baseline produces a visible discontinuity that decays once the change leaves its finite receptive field, because local fusion has no channel to carry conditioning past the window. Our method instead accumulates the change in `S_t` and exposes it to every later chunk, so we expect a persistent separation between the two curves rather than a one-chunk spike.

**vs. UMAMI bidirectional conditioning** — On a streaming clip with a late change, UMAMI can satisfy the change by attending to the full sequence, so it may match or beat us on final quality while being non-causal. Our claim is narrower: we expect UMAMI to show no causal-prefix consistency advantage, and our method to retain most of its quality while producing chunk-local outputs, so the expected signal is parity on quality but a clear advantage for us on causal consistency.

**vs. Minimal recurrent baseline (GRU over decoder features, no event gating)** — On a clip with a mid-sequence adherence change, the plain GRU can carry temporal information but has no dedicated event channel, so the change enters only through the same features as ordinary content and is expected to decay faster than in CCSC. We expect CCSC to show higher adherence-error persistence than the plain GRU, with the gap concentrated on clips containing conditioning changes.

**vs. CCSC without event-gated state** — Removing the event-gated state should leave the decoder able to satisfy the current chunk from `R_t` but unable to propagate the change, so we expect the ablation to show a post-change decay pattern similar to the local-fusion baseline and a large drop in the persistence metric.

**vs. CCSC with unablated `F_t`** — With reference-derived features entering the decoder directly, the decoder can satisfy the current chunk without using `S_t`, so the persistence metric should be uninformative and the causal-channel claim should fail. We expect this ablation to match or exceed the full model on immediate post-change adherence error but to show no advantage on the persistence metric, confirming that the reference-ablated backbone pass is what makes `S_t` the sole causal channel.

### What would falsify this idea

If the gain over the local-fusion and 3D-VAE baselines is uniform across all clips rather than concentrated on clips containing mid-sequence conditioning changes, the causal-propagation explanation is wrong. Likewise, if the event-gated ablation matches the full model on the persistence metric, the state is not the operative channel.

## References

1. PixRenderer: VAE-Free Streaming Generative Reference Rendering
