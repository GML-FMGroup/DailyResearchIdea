# Confidence-Bounded Sparse Attention for Feed-Forward 3D Reconstruction

## Motivation

Feed-forward reconstruction models in the MVBoost–Fin3R–WorldMirror 3 lineage all rely on deterministic intermediate geometry: WorldMirror 3 uses intermediate camera and depth predictions to define the 3D neighborhoods of its sparse attention without exposing their reliability, Fin3R fine-tunes encoders without propagating monocular teacher uncertainty, and MVBoost refines pseudo-GT without per-region confidence. This structural omission means attention support and final outputs cannot distinguish well-supported geometry from ambiguous patches, so errors from unreliable intermediate depth or pose silently enter both the sparse attention graph and the reconstructed pointmap.

## Key Insight

A patch's calibrated geometric uncertainty is a sufficient statistic for how far its lifted 3D position may deviate from the true surface, so inflating its sparse-attention neighborhood radius by exactly that uncertainty both preserves recall of true neighbors and makes the attention graph itself an error-bounded certificate of intermediate-to-final consistency.

## Method

**What it is.** Confidence-Bounded Sparse Attention (CBSA) augments WorldMirror 3's geometry-aware sparse attention with a per-patch heteroscedastic uncertainty head and a consistency-certified refinement of the final pointmap. It takes multi-view images and outputs a final pointmap together with a per-region confidence map, while using calibrated per-patch uncertainty to shape the 3D-neighborhood support and to bound intermediate-to-final geometric drift.

**How it works.**
```pseudocode
# Inputs: views {I_v}, intermediate camera poses {T_v}, intermediate depth {D_v}
# Outputs: final pointmap P, per-patch variance sigma^2, per-region confidence C

1. Encode views with WorldMirror 3 backbone:
   - early layers: register attention
   - intermediate layers: global attention -> {T_v}, {D_v}
   - deep layers: geometry-aware sparse attention, modified below

2. Uncertainty head (2-layer MLP, hidden=256, GeLU, on deep patch tokens):
   for each view v, patch p: predict log-variance s_vp = MLP(h_vp)
   sigma_vp = exp(0.5 * s_vp)
   # sigma_vp is trained with the heteroscedastic Gaussian likelihood
   # L_unc = sum_vp [ ||x_vp - x_vp^gt||^2 / (2 sigma_vp^2) + 0.5*log(sigma_vp^2) ]
   # where x_vp^gt is the ground-truth lifted point for patch (v,p).

3. Lift patches to shared 3D space using intermediate {T_v},{D_v}:
   x_vp = T_v^{-1} * D_v(p) * K^{-1} [u_p, v_p, 1]^T

4. Confidence-inflated sparse attention support:
   for query patch (v,p), candidate neighbors (u,q):
     d3 = ||x_vp - x_uq||
     r_vp = r0 + alpha * sigma_vp + alpha * sigma_uq   # alpha=1.5, r0=0.05 (scene-normalized units)
     include (u,q) if d3 <= r_vp
   attend over included neighbors with standard scaled dot-product

5. Final pointmap head produces P from deep tokens.

6. Consistency-certified refinement (one gradient step at inference):
   L_cons = sum_vp [ ||P_vp - x_vp||^2 / (2 sigma_vp^2) + 0.5*log(sigma_vp^2) ]
   update P <- P - eta * dL_cons/dP, eta=0.1
   # sigma is frozen during this step; it acts as a per-patch tolerance

7. Per-region confidence:
   for region R (16x16 patch block):
     C_R = exp( - mean_{vp in R} ||P_vp - x_vp||^2 / (2 sigma_vp^2) )
   # C_R in (0,1]; high when final geometry agrees with intermediate within predicted uncertainty
```

**Load-bearing assumption (stated explicitly).** The method assumes that the predicted per-patch variance sigma_vp is a calibrated, spatially local bound on the true 3D surface deviation of that patch: that the residual between the intermediate lifted point x_vp and the true surface is drawn from N(0, sigma_vp^2), so that a ball of radius r_vp = r0 + alpha*(sigma_vp + sigma_uq) contains the true geometric neighbors with high probability, and the normalized residual ||P_vp - x_vp||^2/(2 sigma_vp^2) is a valid per-patch tolerance. This assumption is tested, not merely asserted: (a) a bias-detection diagnostic compares the empirical mean of (x_vp - x_vp^gt) against zero per region and reports the fraction of regions with significant bias; (b) a coverage curve reports the fraction of true 3D neighbors captured inside the alpha*sigma ball as a function of alpha on a held-out split; (c) a reliability diagram plots empirical geometric error against predicted sigma. The failure mode is systematic depth bias on reflective or textureless surfaces and heavy-tailed, spatially correlated errors, under which sigma reflects aleatoric image noise rather than geometric error; the coverage and bias diagnostics are reported specifically on those subsets so the failure is measured rather than hidden.

**Why this design.** We chose a heteroscedastic Gaussian head over a separate conformal wrapper because the uncertainty must enter the attention radius differentiably during training, and a conformal post-hoc step cannot shape the sparse-attention graph; the cost is that calibration depends on the Gaussian likelihood assumption, which we mitigate by temperature scaling on a held-out split and by reporting coverage curves and a bias diagnostic that expose where the assumption fails. We chose to inflate the neighborhood radius by the sum of query and key uncertainties rather than by a fixed margin because a fixed margin either drops true neighbors under high uncertainty or admits spurious neighbors under low uncertainty, accepting a modest increase in average attention degree. We chose a single gradient step on the final pointmap with frozen sigma rather than jointly optimizing sigma at inference because jointly optimizing would let the model shrink sigma to reduce the consistency loss, destroying the certificate; freezing sigma keeps the bound meaningful at the cost of not adapting sigma to test-time noise. This is not a variant of Fin3R's encoder-only distillation or MVBoost's pseudo-GT refinement: those methods never couple uncertainty to the attention support or to a consistency certificate, and a domain expert would not describe CBSA as fine-tuning or data augmentation because the core operation is a geometry-dependent attention-radius rule plus a certified refinement step.

**Why it measures what we claim.** The per-patch variance sigma_vp measures local geometric reliability because the heteroscedastic Gaussian likelihood assumes that the residual between the intermediate lifted point and the true surface is drawn from N(0, sigma_vp^2); this assumption fails when the intermediate depth is systematically biased (e.g., on reflective or textureless surfaces), in which case sigma reflects aleatoric image noise rather than geometric error. The inflated radius r_vp measures the error-bounded neighborhood support because assuming the true surface lies within alpha*sigma_vp of x_vp makes the ball of radius r_vp contain all true neighbors with high probability; this assumption fails when the Gaussian tail is heavier than predicted, in which case the attention graph omits true neighbors. The consistency residual ||P_vp - x_vp||^2 / (2 sigma_vp^2) measures intermediate-to-final geometric consistency because assuming sigma_vp is a valid per-patch tolerance makes a unit-normalized residual indicate agreement within the predicted uncertainty; this assumption fails when sigma is miscalibrated, in which case C_R reflects calibration error rather than true consistency. The per-region confidence C_R measures calibrated reconstruction confidence because assuming residuals are independent across patches in R makes the exponential of the mean normalized residual a monotone surrogate for region-level correctness; this assumption fails under spatially correlated errors, in which case C_R overstates confidence for regions with clustered failures.

## Contribution

['A confidence-inflated geometry-aware sparse attention mechanism that uses calibrated per-patch uncertainty to set the 3D-neighborhood radius, making the attention support itself an error-bounded certificate of intermediate geometry.', 'A consistency-certified refinement step that updates the final pointmap under a frozen heteroscedastic tolerance and yields a per-region confidence map derived from normalized intermediate-to-final residuals.', 'A design principle for feed-forward reconstruction: intermediate geometry should be treated as a distribution with per-patch tolerance rather than a deterministic estimate, and that tolerance should propagate into both attention support and output confidence.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | RealEstate10K and DL3DV | Multi-view scenes with large view counts |
| Primary metric | Depth/pointmap accuracy on high-uncertainty regions | Directly tests uncertainty-guided support claim |
| Baseline | VGGT | Global-attention feed-forward reference model |
| Baseline | WorldMirror 3 | Geometry-aware sparse attention without uncertainty |
| Baseline | WorldMirror 3 + fixed-radius sparse attention | Isolates adaptive radius contribution |
| Ablation-of-ours | CBSA without consistency-certified refinement | Isolates refinement and confidence certificate |
| Ablation-of-ours | CBSA with sigma replaced by local depth-gradient magnitude proxy | Tests whether learned calibrated uncertainty is necessary vs. a generic radius heuristic |
| Calibration diagnostic | Reliability diagram (empirical geometric error vs. predicted sigma), coverage curve (fraction of true 3D neighbors captured inside alpha*sigma ball as a function of alpha), and per-region bias diagnostic (mean of x_vp - x_vp^gt vs. zero) on a held-out split | Grounds the radius-inflation claim in measured coverage rather than assumption |

### Why this setup validates the claim

The central claim is that calibrated per-patch uncertainty should shape the sparse-attention support and bound intermediate-to-final geometric drift, improving reconstruction where fixed geometry-aware sparse attention fails. VGGT tests whether the proposed attention modification genuinely improves over the global-attention reference on large-view scenes, while WorldMirror 3 tests whether uncertainty inflation adds value beyond geometry-aware sparse attention alone. The fixed-radius variant is the key ablation: if CBSA works because of uncertainty-adaptive support rather than merely because of sparser attention, it should outperform the fixed-radius model specifically on high-uncertainty regions while matching it on low-uncertainty regions. The consistency-certified refinement ablation tests whether the final pointmap correction and confidence certificate contribute beyond the attention change. The depth-gradient proxy ablation tests whether the learned, calibrated sigma is necessary for the claimed gains or whether a cheap radius heuristic suffices. The calibration diagnostics (reliability diagram, coverage curve, bias diagnostic) directly test the load-bearing assumption that sigma_vp is a calibrated local bound on true geometric deviation, and report where that assumption fails. Pointmap accuracy on high-uncertainty regions is the right primary metric because the mechanism predicts a localized gain there, not a uniform improvement everywhere.

### Expected outcome and causal chain

**vs. VGGT** — On a large-view scene with thousands of frames, VGGT's global attention becomes memory- and compute-limited, forcing reduced resolution or fewer views and producing blurred geometry in cluttered regions. Our method uses geometry-aware sparse attention with confidence-inflated neighborhoods, so it can retain higher-resolution inputs and more views under the same budget. We expect a clear accuracy advantage on large-view scenes, with parity or only small differences on small scenes where global attention is affordable.

**vs. WorldMirror 3** — On a scene with textureless or reflective surfaces, WorldMirror 3's fixed geometry-guided neighborhood can omit true neighbors when intermediate depth is uncertain, producing holes or distorted local geometry. CBSA inflates the radius by the predicted uncertainty of query and key patches, admitting those true neighbors when the intermediate lift is unreliable. We expect a noticeable gain concentrated on high-uncertainty regions, while low-uncertainty regions remain close to WorldMirror 3.

**vs. WorldMirror 3 + fixed-radius sparse attention** — On a scene mixing reliable and unreliable regions, a fixed radius either drops true neighbors in uncertain areas or admits spurious ones in confident areas, so errors appear in both regimes. CBSA adapts the support per patch using sigma, keeping the neighborhood tight where geometry is confident and wider where it is not. We expect CBSA to beat the fixed-radius variant mainly on high-uncertainty subsets, with comparable performance on low-uncertainty subsets, confirming that adaptivity rather than sparsity alone drives the gain.

**vs. CBSA without consistency-certified refinement** — On a case where the final pointmap head drifts from the intermediate lifted geometry, the ablated model has no inference-time correction and no calibrated confidence map, so local drift persists and confidence cannot flag it. CBSA applies one frozen-sigma gradient step that pulls the final pointmap toward intermediate geometry within the predicted tolerance and exposes a per-region certificate. We expect sharper boundaries and better region-level confidence ranking, especially where intermediate-to-final disagreement is largest.

**vs. CBSA with depth-gradient proxy sigma** — If the learned, calibrated sigma is necessary, replacing it with local depth-gradient magnitude should degrade high-uncertainty-region accuracy and coverage, because the proxy does not track the actual geometric deviation. We expect the learned sigma to outperform the proxy specifically on high-uncertainty subsets, with the gap shrinking on low-uncertainty subsets.

### What would falsify this idea

If CBSA's gain over WorldMirror 3 and the fixed-radius variant is uniform across low- and high-uncertainty regions rather than concentrated where predicted uncertainty is high, then the uncertainty-adaptive support is not the causal mechanism. If the consistency-certified refinement ablation shows no difference in boundary sharpness or confidence ranking, then the certificate and refinement step are not doing the work claimed. If the coverage curve shows the alpha*sigma ball captures true neighbors at a rate no better than a fixed-radius ball, or the bias diagnostic shows systematic bias in the regions where CBSA claims gains, then the load-bearing Gaussian-residual assumption is false and the radius rule is not an error-bounded certificate.

## References

1. WorldMirror 3: Scalable Feed-Forward 3D Reconstruction with Geometry-Aware Sparse Attention
