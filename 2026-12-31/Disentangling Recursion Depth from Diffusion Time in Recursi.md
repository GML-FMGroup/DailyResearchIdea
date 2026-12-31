# Disentangling Recursion Depth from Diffusion Time in Recursive Diffusion Transformers

## Motivation

Recursive Diffusion Transformers (R-DiT) condition the denoiser jointly on diffusion time and recursion time through a single modulation pathway, and report compute-scaling gains from recursion depth without establishing whether those gains are attributable to depth or to the auxiliary recursion-time signal; TinyFusion similarly introduces a co-optimized fine-tuning proxy whose effect is entangled with the pruning objective. This is a structural identifiability gap: whenever an auxiliary conditioning variable is injected through the same modulation channel as diffusion time, any measured change in score or sampling distribution under depth modification is confounded with the auxiliary signal, so reported scaling benefits cannot be assigned to recursion depth. The same confounding pattern recurs across depth-conditioned diffusion transformer designs, making a reusable identifiability protocol necessary before depth-allocation claims can be trusted.

## Key Insight

Because diffusion time and recursion time enter the denoiser through a shared modulation pathway, their effects are only separable when the two conditioning signals are parameterized on orthogonal subspaces and tested by intervening on recursion depth while holding the projected diffusion-time component fixed, which turns depth-attributable score changes into an invariant rather than a confounded correlation.

## Method

**What it is.** We introduce ID-RDiT (Identifiability-aware Decomposed Recursive Diffusion Transformer), a modification of R-DiT's recursion modulation plus an accompanying protocol, the Depth-Modification Invariance Test (DMIT). ID-RDiT takes as input a diffusion-time embedding and a recursion-depth index and outputs a denoiser modulation vector; DMIT takes a trained ID-RDiT and a set of recursion-depth interventions and outputs a decomposition of score changes into a depth-attributable component and an auxiliary-modulation component.

**Load-bearing assumption (stated explicitly).** The method assumes that projecting the diffusion-time and recursion-depth embeddings onto fixed orthogonal subspaces and applying them through separate affine modulations makes the denoiser's score dependence on recursion depth separable from its dependence on diffusion time, so that D(r) = s_r(x,t) - s_1(x,t) at fixed z_t is a pure depth-attributable effect and A(r) under alpha=0 is a clean counterfactual for the auxiliary pathway. This assumption is not guaranteed by the architecture: the shared Transformer block's LayerNorm, attention, and MLP nonlinearities couple all channels, so after the first block z_t and z_r can alias nonlinearly regardless of the input basis. The method therefore treats this assumption as a hypothesis to be tested by DMIT rather than as a property of the parameterization, and reports the measured leakage when the assumption fails.

**How it works.**

```pseudocode
# Phase 1: Orthogonal modulation parameterization (replaces R-DiT joint modulation)
Input: t (diffusion time), r (recursion depth index), d_model
1. e_t = sinusoidal_embed(t, d_model)          # diffusion-time embedding
2. e_r = sinusoidal_embed(r, d_model)          # recursion-time embedding
3. Project onto orthogonal subspaces via a fixed orthonormal basis Q = [Q_t | Q_r]:
     z_t = Q_t^T e_t        # lives in subspace S_t, dim d/2
     z_r = Q_r^T e_r        # lives in subspace S_r, dim d/2, Q_t^T Q_r = 0
4. Separate affine modulations:
     gamma_t, beta_t = MLP_t(z_t)               # diffusion-time-only modulation
     gamma_r, beta_r = MLP_r(z_r)               # recursion-depth-only modulation
     # MLP_t and MLP_r are each 2-layer MLPs, hidden=256, GeLU activation
5. Apply to shared block hidden state h:
     h = h * (1 + gamma_t + alpha * gamma_r) + (beta_t + alpha * beta_r)
     where alpha is a scalar recursion-modulation gate initialized to 1.0
6. Output h to the shared Transformer block; repeat for r = 1..R_max

# Phase 2: Depth-Modification Invariance Test (DMIT)
Input: trained ID-RDiT, image batch x, depth schedule R(t)
1. For each depth intervention r in {1, 2, ..., R_max}:
     a. Fix t and the projected diffusion-time component z_t (no re-encoding)
     b. Run the denoiser with recursion depth r, recording score s_r(x, t)
     c. Compute depth-attributable score delta: D(r) = s_r(x,t) - s_1(x,t)
2. Compute auxiliary-modulation delta by zeroing the recursion gate (alpha=0):
     A(r) = s_r(x,t; alpha=0) - s_1(x,t; alpha=0)
3. Invariance check: D(r) must be monotone in r and A(r) must be ~0
4. Confound ratio, normalized per-t so the threshold is calibrated:
     C_t(r) = ||A(r)||_t / (||D(r)||_t + eps)
     where ||.||_t is the local score norm at diffusion time t (mean over the batch of ||s_1(x,t)||),
     and eps = 1e-6; flag if C_t(r) > tau (tau=0.1, pre-registered)
5. Sampling-distribution check: run full sampling with R(t) vs fixed R=1,
   compare FID and per-t score residuals; attribute gains to depth only if
   the residual is concentrated in D(r) and not in A(r)
```

**Why this design.** We chose a fixed orthonormal subspace projection (Q_t, Q_r) over a learned disentanglement head because a learned head can only assert statistical independence that the shared modulation pathway does not actually provide, whereas an orthonormal basis guarantees the two signals cannot linearly alias each other, accepting the cost that each signal gets half the embedding dimension. We chose separate MLP_t and MLP_r over a single joint MLP because separate parameterizations make the auxiliary-modulation component directly zeroable at inference (alpha=0), which is what enables the interventional ablation, accepting the cost of additional parameters and a slightly larger modulation module. We chose a scalar recursion gate alpha over per-channel gates because a scalar makes the intervention (alpha=0) a clean counterfactual with no partial-credit ambiguity, accepting the cost that the model cannot express channel-specific recursion sensitivity. Unlike R-DiT's joint recursion modulation, which entangles diffusion time and recursion time in one pathway and therefore cannot support an interventional test, ID-RDiT makes the two signals structurally separable at the input, so a domain expert would not describe it as a variant of R-DiT but as an identifiability-preserving reparameterization with an accompanying falsification protocol; the protocol, not the parameterization alone, is what tests whether that separation survives the shared block's nonlinearities.

**Why it measures what we claim.** The depth-attributable score delta D(r) measures the causal effect of recursion depth because holding the projected diffusion-time component z_t fixed while varying r isolates the recursion-time subspace under the assumption that Q_t and Q_r are orthogonal and the denoiser's dependence on z_t is separable from z_r; this assumption fails when the shared Transformer block's nonlinearities mix the two subspaces, in which case D(r) reflects a depth-plus-mixing interaction rather than pure depth. The auxiliary-modulation delta A(r) measures the contribution of the recursion-time auxiliary signal because zeroing alpha removes the z_r pathway under the assumption that alpha gates exactly the recursion-time modulation and nothing else; this assumption fails when gamma_r/beta_r correlate with gamma_t/beta_t through training, in which case A(r) reflects residual diffusion-time modulation rather than auxiliary-signal leakage. The per-t-normalized confound ratio C_t measures the degree to which depth-attributable gains are contaminated by auxiliary modulation because it compares the norm of the auxiliary pathway's effect to the depth pathway's effect on the same local score scale at each t; this assumption fails when score magnitudes vary strongly across t, in which case C_t reflects scale heterogeneity rather than confounding — which is why the normalization by the local score norm is applied before thresholding.

## Contribution

(1) ID-RDiT, an orthogonal-subspace modulation parameterization for recursive diffusion transformers that structurally separates diffusion-time conditioning from recursion-depth conditioning and exposes a zeroable recursion gate for interventional ablation. (2) The Depth-Modification Invariance Test (DMIT), a reusable protocol that decomposes score and sampling-distribution changes under depth interventions into depth-attributable and auxiliary-modulation components, with a confound-ratio criterion for flagging non-identifiable depth gains. (3) An empirical identifiability audit of R-DiT's reported recursion-depth scaling, establishing whether depth-attributable gains survive once the auxiliary modulation is isolated.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | ImageNet 256×256 | Matches R-DiT's reported recursion scaling setting |
| Primary metric | Depth-attributable score share (D/(D+A)) | Directly tests identifiability, not just FID |
| Secondary metric | Per-t-normalized confound ratio C_t | Calibrated leakage diagnostic across diffusion times |
| Baseline | R-DiT | Tests whether orthogonal separation improves attribution |
| Baseline | Joint-modulation DiT | Tests whether entanglement causes attribution failure |
| Baseline | Fixed-depth R-DiT (R=1) | Tests whether recursion gains are depth-attributable |
| Ablation-of-ours | ID-RDiT with alpha=0 | Isolates recursion pathway contribution |
| Ablation-of-ours | ID-RDiT with learned linear projection + orthogonality penalty | Tests fixed basis against learned disentanglement |
| Ablation-of-ours | ID-RDiT with linear probe on hidden states | Detects nonlinear subspace mixing |

DMIT sweeps use DiT-S/B for the primary depth-intervention grid (r ∈ {1,2,3,4}, t ∈ 8 evenly spaced diffusion times) and a single confirmatory DiT-XL run; the depth schedules and tau=0.1 are pre-registered before training.

### Why this setup validates the claim

This design tests the central claim that ID-RDiT's orthogonal modulation makes recursion-depth effects identifiable rather than entangled with diffusion-time modulation. R-DiT is the direct ancestor and tests whether structural separation improves attribution over joint modulation; the joint-modulation DiT tests whether entanglement is the actual cause of attribution failure; fixed-depth R-DiT tests whether recursion gains are genuinely depth-attributable rather than artifacts of the modulation pathway. The ablation with alpha=0 isolates the recursion pathway, so any residual score change under depth intervention that survives alpha=0 indicates leakage. The learned-projection ablation tests whether the fixed orthonormal basis is doing the work or whether a constrained learned head suffices, and the linear probe on hidden states provides a direct diagnostic for the nonlinear-mixing failure mode: if z_r is linearly decodable from hidden states under depth intervention at fixed z_t, the separability assumption is violated. The depth-attributable score share is the right primary metric because FID alone cannot distinguish whether gains come from depth or from auxiliary modulation; the share directly measures the quantity the method claims to separate. DMIT's invariance check and per-t-normalized confound ratio provide the falsifiable diagnostic pattern: monotone D(r), near-zero A(r), and low C_t.

### Expected outcome and causal chain

**vs. R-DiT** — On a case where recursion depth varies across the denoising trajectory, R-DiT's joint modulation entangles diffusion time and recursion time in one pathway, so depth interventions also perturb the effective diffusion-time modulation and D(r) reflects a mixture rather than pure depth. Our method instead projects e_t and e_r onto orthogonal subspaces with separate MLPs and a scalar gate, so varying r changes only the recursion pathway at the input. We expect ID-RDiT to show a larger depth-attributable share and a lower C_t than R-DiT, with the gap concentrated at intermediate t where entanglement is strongest.

**vs. Joint-modulation DiT** — On a case where the denoiser's nonlinearities mix time and depth signals, the joint-modulation baseline produces depth-attributable deltas that are contaminated by auxiliary modulation because there is no structural separation and no zeroable recursion gate. Our method instead makes the auxiliary component directly zeroable at inference (alpha=0), so A(r) can be measured and subtracted. We expect the joint-modulation baseline to show high C_t and non-monotone D(r), while ID-RDiT shows near-zero A(r) and monotone D(r), with the largest divergence on high-frequency image regions.

**vs. Fixed-depth R-DiT (R=1)** — On a case where recursion is claimed to improve generation, the fixed-depth baseline cannot exhibit any depth-attributable effect, so any score difference under depth intervention must come from the modulation pathway. Our method instead isolates the recursion pathway via alpha and orthogonal projection, so depth interventions produce a clean D(r) signal. We expect ID-RDiT to show a monotone D(r) with magnitude growing with r, while the fixed-depth baseline shows near-zero D(r) and any residual attributed to A(r), confirming that recursion gains are depth-attributable.

**vs. ID-RDiT with alpha=0** — On a case where the recursion pathway is active, zeroing alpha removes the z_r summand; if the shared block's nonlinearities have redistributed z_r effects into shared weights, A(r) can be near zero for reasons unrelated to disentanglement. We expect the alpha=0 ablation to show near-zero A(r) and near-zero D(r), and the linear probe to reveal whether z_r remains decodable from hidden states, which distinguishes genuine separation from learned ignoring of gamma_r.

**vs. ID-RDiT with learned linear projection + orthogonality penalty** — On a case where the fixed basis is suboptimal, a learned projection with an orthogonality penalty may fit better but provide weaker linear non-aliasing. We expect the learned-projection ablation to show comparable or slightly higher FID but higher C_t and more probe-decodable z_r, indicating that the fixed basis is doing identifiable work.

### What would falsify this idea

If A(r) is not near zero under alpha=0, or if D(r) is non-monotone and the per-t-normalized confound ratio C_t exceeds tau across most t, then the orthogonal parameterization fails to isolate depth effects and the central identifiability claim is wrong. If the linear probe decodes z_r from hidden states under depth intervention at fixed z_t, the separability assumption is violated and the contribution reduces to a diagnostic protocol that reports measured leakage rather than asserting separation.

## References

1. R-DiT: Recursive Diffusion Transformers
