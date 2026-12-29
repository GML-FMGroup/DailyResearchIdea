# Contact-Closed Pretraining for Monocular 3D Human-Object Reconstruction

## Motivation

Crumble scales 3D human-object reconstruction by training on 1.45M in-the-wild interactions whose human and object reconstructions are aligned only through monocular depth estimates, so the supervision absorbs depth ambiguity as label noise instead of enforcing a physically valid contact state. The same structural gap appears in InteractVLM, whose Render-Localize-Lift pipeline lifts 2D contact predictions to 3D without a metric contact-manifold closure constraint. Because neither branch requires independently reconstructed human and object surfaces to close onto a common contact manifold, both can produce plausible-looking but floating, penetrating, or metrically inconsistent interactions, and the error is baked into the training target rather than filtered.

## Key Insight

A single signed contact-residual field whose zero set is the human-object contact manifold makes monocular-depth alignment error observable as a geometric closure violation, so noisy labels can be reweighted by manifold consistency instead of treated as independent per-sample noise.

## Method

**(A) What it is.** Contact-Closed Pretraining (CCP) augments Crumble-style large-scale pretraining with a metric-consistent contact-manifold closure objective. Inputs are an in-the-wild image, independently reconstructed human and object surfaces, monocular depth estimates, and camera intrinsics; outputs are jointly predicted human pose, object pose, an interaction distance field, and a per-sample alignment confidence used to reweight the pretraining loss. The load-bearing assumption is stated explicitly: the cycle term `||r(S_H) - r(S_O)||^2` is only evidence of true metric contact closure if the human and object reconstructions do not share the same monocular-depth scale/shift bias. Because both are produced by off-the-shelf monocular foundation models anchored by the same depth estimator, they can inherit a common bias; CCP therefore estimates that shared bias per sample and removes its component from the cycle residual before using it as closure evidence, and anchors the manifold to a metric reference not derived from the same depth estimator.

**(B) How it works.**

```pseudocode
# Per training sample: image I, human surface S_H, object surface S_O,
# monocular depth D, camera K, independently reconstructed poses (T_H, T_O)

1. ALIGN
   T_H, T_O <- Crumble_align(S_H, S_O, D, K)          # monocular-depth alignment

2. CONTACT FIELD
   # M_theta: 8-layer MLP SDF, hidden=256, GeLU, positional encoding of x
   # (L=6 octaves, 64 dims); zero set of r is the contact manifold
   for each surface point x in S_H union S_O:
       r(x) = signed_distance(x, M_theta)             # signed contact residual
       n(x) = normal_of(M_theta) at projection(x)
   # contact_band: points with |r(x)| < 0.05 m (5 cm)

3. SHARED-BIAS ESTIMATION (per sample)
   # fit a 2-parameter depth scale-shift (a_i, b_i) to the residual
   # difference along the estimated shared-bias direction u_i:
   #   u_i = normalized mean depth-gradient direction of S_H and S_O
   #   (a_i, b_i) = argmin || (r(S_H) - r(S_O)) - (a_i * d_i + b_i) ||^2
   # where d_i is the monocular depth field on the contact band.
   # bias-orthogonal cycle residual:
   r_perp(S_H, S_O) = (r(S_H) - r(S_O)) - (a_i * d_i + b_i)

4. CLOSURE LOSSES (differentiable)
   L_surf  = mean_{x in contact_band} |r(x)|^2          # surface-to-surface distance
   L_norm  = mean_{x in contact_band} 1 - <n_H(x), n_O(x)>  # contact-normal agreement
   L_reproj= mean_{views v} || pi_v(T_H, T_O) - pi_v(M_theta) ||^2  # metric reprojection
   L_cycle = || r_perp(S_H, S_O) ||^2                    # bias-orthogonal cycle
                                                        # consistency between
                                                        # independent surfaces and M_theta
   # metric anchor: category-prior object scale s_obj (from object category
   # mean dimensions) or multi-view/epipolar scale when >=2 views exist;
   # L_anchor = || s_obj - scale(M_theta) ||^2, weight 0.1

5. AMBIGUITY-AWARE CONFIDENCE
   c_i = exp(-lambda * (L_surf_i + L_cycle_i))          # lambda annealed 0.5 -> 2.0
                                                        # over first 20% of training
   # down-weight alignments that violate the contact manifold

6. JOINT OPTIMIZATION
   L = mean_i c_i * (L_pose_i + L_field_i + L_surf_i + L_norm_i
                     + L_reproj_i + L_cycle_i + 0.1 * L_anchor_i)
   update theta, T_H, T_O, (a_i, b_i) by gradient descent
   # Adam, lr=1e-4, batch=32, 100K steps; manifold MLP ~1.2M params
```

**(C) Why this design.** We chose a signed contact residual field over a binary contact classifier because a signed field exposes the magnitude and direction of closure violation, which a classifier discards; the cost is that the field must be differentiable and anchored to a metric scale. We chose cycle consistency between independently reconstructed surfaces and the predicted manifold over a single surface-to-surface distance because independent reconstructions can both be wrong in the same direction, and only a cycle term detects that shared drift; the cost is an extra forward pass through the manifold per sample. We chose an exponential confidence weighting over hard outlier rejection because early in training the manifold itself is inaccurate, and hard rejection would starve the model of supervision; the cost is that confidence must be annealed (lambda from 0.5 to 2.0 over the first 20% of training) to avoid self-confirming early errors. We chose metric reprojection across views over a learned 2D consistency head because reprojection ties the 3D manifold to camera geometry rather than to a learned proxy; the cost is sensitivity to camera intrinsics noise. We chose to estimate and subtract a per-sample shared depth scale-shift from the cycle residual because the two reconstructions are anchored by the same monocular depth estimator and can drift together; the cost is two extra fitted scalars per sample. We chose a category-prior or multi-view metric anchor because the zero set of r must be tied to physical scale rather than to the shared depth field; the cost is reliance on object-category scale priors. Unlike Crumble, which treats monocular-depth alignment as fixed supervision, and unlike InteractVLM, which lifts 2D contacts without a manifold closure term, CCP makes the manifold a jointly optimized constraint rather than a post-hoc filter.

**(D) Why it measures what we claim.** The signed contact residual `r(x)` measures contact-manifold closure because the assumption that the zero set of a signed distance field coincides with the physical contact surface holds when the manifold is parameterized as a level set of a metric distance function; this assumption fails when the predicted manifold is non-metric or self-intersecting, in which case `r(x)` reflects field parameterization error rather than physical penetration or floating. We diagnose this by checking the eikonal condition `||grad r|| ≈ 1` on the contact band and counting self-intersections of the zero set every 5K steps, and we report the fraction of samples where the diagnostic fails. The bias-orthogonal cycle term `||r_perp(S_H, S_O)||^2` measures shared alignment drift because the assumption that the component of `r(S_H) - r(S_O)` along the estimated shared depth-bias direction is removed holds when the scale-shift fit captures the common monocular-depth bias; this assumption fails when the bias is non-affine in depth or when the two reconstructions inherit different biases, in which case `r_perp` reflects residual correlated bias rather than true closure. The confidence weight `c_i` measures alignment reliability because the assumption that manifold violation is monotone in label error holds when the manifold is accurate; this assumption fails early in training, in which case `c_i` reflects manifold maturity rather than label quality. The metric reprojection term measures 3D consistency with camera geometry because the assumption that intrinsics are accurate holds for calibrated in-the-wild images; this assumption fails for uncalibrated images, in which case reprojection reflects calibration error rather than contact inconsistency. The metric anchor `L_anchor` measures physical scale because the assumption that category-prior object dimensions or multi-view epipolar scale are accurate holds for the object categories and multi-view subsets used; this assumption fails for unusual object shapes or single-view uncalibrated samples, in which case the anchor reflects prior error rather than contact scale.

## Contribution

(1) A contact-manifold closure objective for large-scale noisy HOI pretraining that couples a signed contact residual field, cycle consistency between independent human/object surfaces, and metric reprojection into a single differentiable training signal. (2) An ambiguity-aware confidence weighting derived from manifold closure violation that filters noisy monocular-depth alignments during pretraining rather than absorbing them as label noise. (3) A joint optimization procedure that treats the contact manifold as a learned constraint shared across human and object branches, producing metric-consistent interaction predictions without test-time optimization.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Open3DHOI in-the-wild | Matches pretraining regime and noisy annotations |
| Dataset | BEHAVE in-lab transfer | Tests whether closure transfers to clean captures |
| Dataset | Synthetic depth-bias validation set (5K samples, known contact manifolds, injected scale-shift) | Grounds residual-to-violation equivalence before real data |
| Primary metric | Contact-closure error (penetration + floating) | Directly measures the manifold claim |
| Secondary metric | Manifold metricity diagnostic (eikonal violation rate, self-intersection count) | Checks r(x) is a valid metric level set |
| Secondary metric | Correlation of r(x) and c_i with true contact error on synthetic set | Validates residual magnitude as physical violation |
| Baseline | Crumble | Tests gain over fixed depth-alignment pretraining |
| Baseline | InteractVLM | Tests gain over 2D-contact lifting without closure |
| Baseline | Per-image optimization | Tests gain over costly test-time fitting |
| Ablation-of-ours | CCP without cycle term | Isolates the shared-drift detection claim |
| Ablation-of-ours | CCP with cycle term but no shared-bias subtraction | Tests whether bias-orthogonalization is necessary |
| Ablation-of-ours | CCP with fixed nearest-surface distance instead of learned M_theta | Isolates manifold parameterization vs. added contact loss |
| Ablation-of-ours | CCP without metric anchor | Tests whether metric anchoring is load-bearing |

### Why this setup validates the claim

The central claim is that making the contact manifold a jointly optimized constraint during large-scale pretraining reduces physical contact violations without test-time optimization. Open3DHOI is the right primary test because it contains in-the-wild interactions with the same noisy independent reconstructions that CCP is designed to exploit, so any gain cannot be attributed to cleaner labels. Crumble isolates the sub-claim that fixed monocular-depth alignment is insufficient: if CCP beats it, the closure objective is doing work beyond the pretraining recipe it inherits. InteractVLM isolates the sub-claim that lifting 2D contacts without a manifold term leaves metric inconsistencies; per-image optimization isolates the sub-claim that this consistency can be obtained without test-time fitting. The cycle-free ablation is the sharpest test: if removing cycle consistency erases the gain specifically on samples where human and object reconstructions share depth bias, the mechanism is confirmed rather than a generic regularization effect. The synthetic validation set with injected known scale-shift is necessary because the load-bearing assumption—that the cycle term detects shared drift—cannot be tested on real data where the true bias is unknown; on synthetic data we can measure whether `r_perp` is near zero on unbiased samples and large on biased samples, and whether `c_i` correlates negatively with true contact error. The metricity diagnostic checks that `r(x)` is a valid signed distance field before interpreting it as physical violation. Contact-closure error is the right primary metric because it directly operationalizes penetration and floating, the failures the signed residual is built to detect, and it is computable on both benchmarks without a learned proxy.

### Expected outcome and causal chain

**vs. Crumble** — On a case where the independently reconstructed human and object are both pulled toward the camera by the same monocular-depth bias, Crumble produces a jointly offset pair that looks aligned in 2D but floats or penetrates in 3D, because its depth alignment is fixed supervision with no term that can detect shared drift. Our method instead estimates the shared scale-shift per sample, removes its component from the cycle residual, and penalizes the bias-orthogonal disagreement against a jointly optimized manifold, so we expect a noticeable reduction in contact-closure error concentrated on samples with large depth ambiguity, with parity on clean, well-separated interactions. We expect the no-bias-subtraction ablation to recover most of Crumble's error on the biased subset, confirming that the subtraction is what makes the cycle term informative.

**vs. InteractVLM** — On a case where the visible contact region is small and the object is heavily occluded, InteractVLM produces 2D contact points that lift to a 3D surface offset from the object, because its pipeline infers contacts in 2D and lifts them without any metric closure constraint tying the two surfaces together. Our method instead optimizes a signed distance field whose zero set is pulled toward both surfaces under metric reprojection and anchored to category-prior or multi-view scale, so we expect lower penetration and floating on occluded-contact subsets while both methods remain comparable on frontal, unoccluded contacts where 2D lifting is already reliable.

**vs. Per-image optimization** — On a case where the object is thin or articulated and the initial independent poses are poor, per-image optimization produces a fit that is sensitive to initialization and slow per instance, because it must resolve contact geometry at test time from a single image with no learned prior over closure. Our method instead amortizes closure into pretraining, so the joint prediction already satisfies the manifold without test-time fitting; we expect comparable or better contact-closure error at a fraction of the inference cost, with the largest advantage on instances where optimization-based fitting stalls in a local minimum.

### What would falsify this idea

If the gain over Crumble is uniform across all subsets rather than concentrated on depth-ambiguous and occluded-contact cases, or if removing the cycle term leaves performance unchanged on samples with correlated reconstruction bias, or if on the synthetic set `r_perp` is not near zero on unbiased samples and large on biased samples, then the closure objective is acting as generic regularization rather than enforcing metric contact consistency, and the central claim is wrong. Additionally, if the metricity diagnostic shows the eikonal violation rate or self-intersection count is high on the contact band, then `r(x)` reflects parameterization error rather than physical penetration or floating.

## References

1. Crumble: Large-Scale Pretraining for Human-Object Interaction Reconstruction
