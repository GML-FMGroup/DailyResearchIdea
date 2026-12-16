# Equivariant Latent Transport for Panoramic Self-Supervised Learning

## Motivation

Existing panoramic self-supervised methods, notably 360°-JEPA, enforce feature invariance across rotated views by predicting momentum-teacher representations along aligned physical rays, but they never constrain the latent representation itself to transform equivariantly under the known SO(3) camera-rotation group; the momentum teacher supplies only self-consistency, so an encoder can satisfy ray-aligned prediction while learning representations whose group action is arbitrary or collapsed. This limitation recurs across the invariance-based SSL mainline represented by Self-Organizing Visual Prototypes, Contrastive Learning As Manifold Packing, and Collapse-Proof Non-Contrastive SSL, all of which optimize view invariance or cluster separation without an explicit group-action constraint. The root cause is structural: invariance losses are invariant to any representation reparameterization that preserves pairwise similarity, so they cannot identify how latents should transport under known rotations.

## Key Insight

Because the SO(3) action on panoramic rays is known exactly and is a group homomorphism, constraining the encoder to commute with that action turns ray alignment from a similarity-matching objective into an identifiable transport constraint that fixes the representation's group structure up to an orthogonal change of basis.

## Method

## Equivariant Latent Transport (ELT)

**(A) What it is.** ELT is a self-supervised adaptation objective for pretrained panoramic visual encoders. It takes a panorama $x$, a known 3D camera rotation $R \in SO(3)$ with its induced equirectangular resampling operator $\mathcal{W}_R$, and outputs an adapted encoder $f_\theta$ whose latent maps satisfy $f_\theta(\mathcal{W}_R x) \approx \rho(R)\, f_\theta(x)$ for a learned group representation $\rho$, while retaining the 360°-JEPA ray-aligned prediction objective against a momentum teacher $f_{\bar\theta}$.

**Load-bearing assumption (stated explicitly).** ELT assumes that the per-pixel latent map $f_\theta(x) \in \mathbb{R}^{H \times W \times d}$ is a well-defined equivariant feature field whose channel coordinates are identifiable up to an orthogonal change of basis, and that penalizing cosine deviation from a fixed block-diagonal Wigner-D matrix $\rho(R)$ applied per spatial location forces the channel space to carry a genuine, non-degenerate SO(3) action rather than an arbitrary nonlinear reparameterization. This assumption is not automatic: a fixed-basis cosine penalty can be satisfied by an encoder that routes all variance into the trivial ($L=0$) invariant subspace, where $\rho(R)$ acts as identity and $L_{eq}$ is trivially zero. ELT therefore makes the assumption testable by (i) measuring the empirical group action on latents directly (see step 9) and (ii) reporting the spectrum of the fitted action against the trivial representation, rather than inferring identifiability from polar semantic retention alone.

**(B) How it works.**

```pseudocode
Input: panorama x, rotation R ~ Uniform(SO(3)), momentum coefficient m=0.996,
       EMA temperature tau=0.07, loss weights lambda_ray=1.0, lambda_eq=1.0,
       lambda_anchor=0.1, group-representation rank d=256, warmup 2k steps,
       Wigner-D degree set L in {0,1,2,3,4} (dims 1,3,5,7,9; sum=25),
       padding scheme: 25 Wigner-D channels + 231 identity-block channels = 256

1.  x_rot = W_R(x)                       # exact equirectangular resampling of x by R
    # W_R implemented as differentiable torch.nn.functional.grid_sample with
    # spherical coordinates: for each output pixel (theta, phi), compute the
    # rotated ray R^{-1} u, convert to (theta', phi'), and bilinear-sample x.
2.  z_s   = f_theta(x)                   # student latent map, shape [H, W, d]
    z_s_r = f_theta(x_rot)               # student latent map on rotated view
3.  with no_grad:
        z_t   = f_momentum_teacher(x)    # teacher latent map, shape [H, W, d]
        z_t_r = f_momentum_teacher(x_rot)
4.  # Ray-aligned prediction loss (inherited from 360°-JEPA)
    L_ray = mean over aligned physical rays (u, R·u) of
            -log softmax( cosine(z_s[u], z_t_r[R·u]) / tau )
5.  # Equivariant transport loss (new)
    # rho(R) is a d x d orthogonal matrix produced by a fixed representation
    # of SO(3) on the latent channel space: block-diagonal Wigner-D matrices
    # up to degree L=4, padded to d with an identity block.
    rho_R = wigner_D(R, L=4) padded to d x d
    # Transport student latent of original view through the group action
    z_s_transport = rho_R @ z_s          # applied per spatial location
    # Compare against student latent of the rotated view (stop-grad on neither)
    L_eq = mean over spatial locations u of
           1 - cosine(z_s_transport[u], z_s_r[u])
6.  # Self-consistency anchor: teacher agrees with itself under transport
    L_anchor = mean over u of 1 - cosine(rho_R @ z_t[u], z_t_r[u])
7.  L = lambda_ray * L_ray + lambda_eq * L_eq + lambda_anchor * L_anchor
8.  Update theta by AdamW(lr=1e-4, weight_decay=0.05) on L.
    Update momentum teacher: theta_bar <- m * theta_bar + (1-m) * theta.
9.  # Identifiability check (evaluation only, no gradient): fit an empirical
    # orthogonal action Q_R from paired latents (z_s, z_s_r) by Procrustes
    # (SVD of the cross-covariance), and report ||Q_R - rho_R||_F and the
    # fraction of latent variance in the L=0 invariant block.
```

**(C) Why this design.** We chose to implement $\rho(R)$ as a fixed block-diagonal Wigner-D representation of SO(3) rather than a learned linear map $A_R$ because a learned map can collapse to the identity (trivially satisfying the loss while learning no group structure), whereas an irreducible orthogonal representation forces the latent channels to carry genuine group content; the cost is that the channel dimension must be padded to a multiple compatible with degrees $L \le 4$, slightly restricting encoder width. We chose to apply the equivariance loss to the student's own latents on both views rather than comparing student to teacher under transport, because comparing to a momentum teacher reintroduces the self-consistency loophole that 360°-JEPA already has—the teacher can drift to match a non-equivariant student; the cost is that the equivariance signal is noisier early in training, which we absorb with a 2k-step warmup during which $\lambda_{eq}$ ramps from 0. We retained the ray-aligned prediction loss rather than replacing it because ray alignment supplies the spatial correspondence that tells the network which latent location should map to which, which a purely global group loss cannot provide; the cost is an extra forward pass per rotation, mitigated by sharing the teacher forward. A domain expert would not describe ELT as a variant of 360°-JEPA because 360°-JEPA's objective is invariant to any reparameterization of the latent space (it only matches similarities along rays), whereas ELT's Wigner-D transport constraint is not invariant to reparameterization and actively identifies the group action on the representation—a structural property that 360°-JEPA, SOP, and CLAMP do not produce. Because the fixed-basis penalty alone does not rule out routing variance into the trivial $L=0$ block, we treat the load-bearing assumption as an empirical hypothesis and check it directly in step 9 by fitting the empirical action and reporting the invariant-block variance fraction.

**(D) Why it measures what we claim.** The quantity $L_{eq} = 1 - \cos(\rho(R) z_s(x), z_s(\mathcal{W}_R x))$ measures group-equivariance of the learned representation because the assumption that the equirectangular resampling $\mathcal{W}_R$ exactly implements the SO(3) action on rays makes $\rho(R) f(x)$ the unique correct transport of $f(x)$ under $R$; this assumption fails when the panorama has stitching seams, non-rigid scene motion, or when the encoder's receptive field crosses the equirectangular pole distortion, in which case $L_{eq}$ reflects resampling artifacts rather than a violation of equivariance. The quantity $L_{ray}$ measures spatial correspondence between student and teacher latents because the assumption that rotation $R$ maps physical ray $u$ to ray $R\cdot u$ without occlusion makes aligned-ray prediction the correct self-supervised target; this assumption fails for scenes with moving objects or parallax, in which case $L_{ray}$ reflects temporal inconsistency rather than geometric misalignment. The quantity $L_{anchor}$ measures teacher self-consistency under transport because the assumption that the momentum teacher changes slowly enough that its own equivariance error is negligible makes it a stable reference; this assumption fails during early training when the teacher is far from equivariant, in which case $L_{anchor}$ reflects teacher drift rather than a meaningful consistency signal. The fixed Wigner-D matrix $\rho(R)$ operationalizes the motivation-level concept of a known group action because the assumption that the latent channel space admits a finite-dimensional orthogonal representation of SO(3) (guaranteed by the Peter-Weyl theorem for degrees $\le L$) makes $\rho(R)$ the exact group element; this assumption fails when the encoder's latent dimension is too small to host the chosen degree set, in which case $\rho(R)$ reflects a truncated projection rather than the full group action. The Procrustes-fitted action $Q_R$ in step 9 measures whether the encoder actually uses the group structure rather than the trivial subspace because the assumption that paired latents $(z_s, z_s_r)$ are related by an orthogonal map makes the fitted $Q_R$ the empirical group action; this assumption fails when the encoder collapses variance into the $L=0$ block, in which case $Q_R$ approaches the identity and the invariant-block variance fraction approaches 1, which is exactly the failure mode we report.

## Contribution

(1) A new self-supervised adaptation objective, Equivariant Latent Transport (ELT), that augments ray-aligned latent prediction with an explicit SO(3) group-equivariance transport loss implemented via fixed Wigner-D representation matrices on the latent channel space. (2) A design principle showing that fixing the group representation rather than learning it prevents the equivariance loss from collapsing to the identity, and that applying the constraint to student latents on both views rather than to teacher targets closes the self-consistency loophole present in momentum-teacher objectives. (3) An analysis of the conditions under which equirectangular resampling exactly realizes the SO(3) action, identifying pole distortion and stitching seams as the binding failure modes for the transport constraint.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Unlabeled 360° panoramas (85k, 360°-JEPA protocol) | Matches target domain and known rotation geometry |
| Primary metric | Polar semantic retention after rotation | Directly probes equivariance under SO(3) transport |
| Secondary metric | Procrustes-fitted action distance $\|Q_R - \rho_R\|_F$ and invariant-block variance fraction | Directly tests the load-bearing identifiability assumption |
| Baseline | 360°-JEPA latent prediction | Tests whether ray prediction alone suffices |
| Baseline | Frozen pretrained encoder | Tests whether adaptation is needed at all |
| Baseline | Learned linear transport $A_R$ | Tests fixed Wigner-D group structure advantage |
| Baseline | Learned orthogonal transport via Cayley map with composition penalty | Tests whether fixed irreducibility is the source of novelty |
| Ablation-of-ours | ELT without $L_{eq}$ (ray + anchor only) | Isolates contribution of equivariant transport term |
| Ablation-of-ours | ELT with random orthogonal $Q$ applied to latents before $L_{eq}$ | Tests reparameterization sensitivity of the transport term |

### Why this setup validates the claim

The central claim is that explicitly constraining the latent space to carry a known SO(3) action via fixed Wigner-D transport produces representations that are more rotation-equivariant than those obtained from ray-aligned latent prediction alone. The 360°-JEPA baseline is the right comparator because it shares the same data, encoder, and ray-alignment objective, so any gain must come from the equivariance term rather than from the training signal. The frozen-encoder baseline establishes that the effect is not already present in the pretrained features. The learned-$A_R$ baseline tests the specific design choice that a fixed irreducible representation avoids the identity-collapse loophole; the Cayley-map baseline tests whether the fixed irreducible structure, rather than merely an orthogonal parameterization, is the source of any gain. The ablation isolates $L_{eq}$ from the anchor and ray terms. Polar semantic retention is the right primary metric because it is measured after rotating the panorama and asking whether semantics survive the rotation; this is precisely the observable that should improve if the latent transport is correct, and it should degrade if the transport is merely a reparameterization artifact. The Procrustes-fitted action distance and invariant-block variance fraction directly test the load-bearing assumption: if the encoder routes variance into the $L=0$ block, $Q_R$ approaches the identity and the variance fraction approaches 1, which would falsify the claim that the fixed Wigner-D penalty identifies genuine group structure. Together these form a falsifiable test: the claim predicts a specific ordering of outcomes across these conditions, not merely that our method is better than nothing.

### Expected outcome and causal chain

**vs. 360°-JEPA latent prediction** — On a case where a polar object (e.g., a building near the zenith) is rotated across the equirectangular seam, the baseline produces features whose similarity along aligned rays is preserved but whose semantic identity drifts because its objective is invariant to any latent reparameterization and never identifies the group action. Our method instead applies the fixed Wigner-D transport $\rho(R)$ to the student latent and penalizes deviation from the rotated-view latent, forcing the channel space to carry genuine SO(3) content. We expect a noticeable gap in polar semantic retention, concentrated in high-latitude regions, with near-parity in equatorial regions where distortion is mild; quantitatively, we predict at least a 5-point polar retention gain for rotations $>45^\circ$ and a Procrustes action distance $\|Q_R - \rho_R\|_F$ at least 20% lower than the 360°-JEPA baseline.

**vs. Frozen pretrained encoder** — On a case where the pretrained encoder has never seen panoramic geometry, the frozen baseline produces latents that are semantically strong but geometrically inconsistent under rotation, because its receptive fields and features were learned on perspective images and carry no SO(3) structure. Our method adapts the encoder on unlabeled panoramas with both ray-aligned prediction and equivariant transport, so the features are reshaped to respect the known rotation action. We expect the frozen baseline to trail on rotated segmentation and depth, with our method closing most of that gap while retaining the pretrained semantic quality.

**vs. Learned linear transport $A_R$** — On a case where the rotation is large and the latent space is high-dimensional, the learned-$A_R$ baseline produces a transport that collapses toward the identity, trivially satisfying the equivariance loss while learning no group structure, because a free linear map has the identity as a degenerate solution. We expect to observe this directly in the singular-value spectrum of the learned $A_R$: near-unit singular values and a high invariant-block variance fraction. Our method instead uses a fixed block-diagonal Wigner-D representation, which is irreducible and cannot collapse, so the latent channels are forced to carry genuine group content. We expect the learned-$A_R$ baseline to show weak gains over 360°-JEPA and poor performance on large rotations, while our method shows gains that grow with rotation magnitude.

**vs. Learned orthogonal transport via Cayley map with composition penalty** — On a case where the rotation group is sampled densely, the Cayley-map baseline learns an orthogonal action but must satisfy the homomorphism constraint $\rho(R_1 R_2) \approx \rho(R_1)\rho(R_2)$ only approximately, so its fitted action may drift from the true group structure. Our method uses the exact Wigner-D homomorphism, so the comparison isolates whether fixed irreducibility or merely orthogonality is the source of the gain. We expect the Cayley baseline to fall between learned-$A_R$ and our method, with our method showing lower Procrustes action distance and higher polar retention at large rotations.

**vs. ELT without $L_{eq}$ (ray + anchor only)** — On a case where the encoder is adapted with ray prediction and teacher anchoring but no equivariant transport, the latent space is free to reparameterize arbitrarily while preserving ray similarities. We expect this ablation to match 360°-JEPA on polar retention and to show a Procrustes action distance close to that of the baseline, confirming that the gain is attributable to $L_{eq}$ rather than to the anchor term.

**vs. ELT with random orthogonal $Q$ applied to latents before $L_{eq}$** — On a case where a random orthogonal transform is applied to the latent channels before computing $L_{eq}$, the ray-aligned prediction loss is unchanged (it depends only on cosine similarities), while the Wigner-D transport loss changes because $\rho(R)$ is fixed in a canonical basis. We expect $L_{ray}$ to be invariant to $Q$ and $L_{eq}$ to increase, empirically verifying that the transport term is not invariant to orthogonal reparameterizations while the ray term is.

### What would falsify this idea

If our gain in polar semantic retention is uniform across all rotation magnitudes and latitudes rather than concentrated where the predicted equivariance failure occurs, or if the learned-$A_R$ baseline matches our method, or if the Procrustes-fitted action $Q_R$ approaches the identity with invariant-block variance fraction near 1, then the central claim that fixed Wigner-D transport identifies genuine group structure is wrong.

## References

1. 360°-JEPA: Latent Prediction Is All You Need
