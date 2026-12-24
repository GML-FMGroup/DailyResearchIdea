# Scale-Consistent Oracle Kernel Supervision for Universal Feature Upsampling

## Motivation

Universal feature upsamplers such as RwR supervise a predicted aggregation kernel only against an oracle HR–LR affinity computed at a single training ratio and resolution, so whether the learned kernel's semantic aggregation remains stable when the upsampling ratio or target resolution changes is unestablished; JAFAR similarly relies on empirical low-to-high scale generalization rather than an explicit structural constraint. This leaves a resolution-dependent shortcut open: a kernel can match one oracle scale while changing which LR regions it aggregates at other scales, so the transfer claim rests on an untested invariance rather than on the kernel itself.

## Key Insight

Because an oracle HR–LR affinity kernel is defined independently at every target resolution, requiring the ratio-normalized predicted kernel to agree with oracle kernels across a distribution of HR–LR scale pairs makes scale stability an explicit structural constraint on the kernel rather than an empirical byproduct of low-ratio training.

## Method

**What it is.** SCORK (Scale-Consistent Oracle-kernel Regularization) trains a universal kernel predictor that maps a low-resolution VFM feature map and a target resolution to an aggregation kernel, using multi-scale oracle-kernel supervision plus cross-scale kernel consistency; its inputs are an LR feature map, a set of target resolutions, and HR reference features, and its outputs are the predicted kernel and the upsampled HR feature.

**How it works.**
```pseudocode
# Inputs: LR feature map F_lr (H_lr x W_lr x C), VFM encoder phi,
#         target resolutions {H_r, W_r}, HR reference feature maps {F_hr^r}
# Hyperparameters: batch of K scale pairs (K = 4), lambda_cons = 0.5, tau = 0.1,
#                  alpha = 2.0, mass_threshold m = 0.05, JSD mixture weight beta = 0.5

1. Sample K = 4 HR-LR scale pairs (r_k = H_r/H_lr) per training step from
   r_k in {2, 4, 6, 8} (one pair per ratio per step, cycling).
2. For each pair k:
     F_lr^k = downsample(F_hr^k, r_k)              # LR feature at scale k
     O^k    = oracle_kernel(F_hr^k, F_lr^k)         # HR-LR affinity kernel, row-normalized
     P^k    = predictor(F_lr^k, target=(H_r^k, W_r^k))  # predicted kernel
3. Oracle alignment loss (per scale):
     L_oracle = mean_k KL(O^k || P^k)
4. Ratio-normalized kernel consistency (oracle-calibrated, mass-weighted):
     # Resample each predicted kernel's aggregation map to a common reference grid
     # (normalized coordinates u,v in [0,1]^2) via bilinear resampling.
     P_ref^k = resample_to_unit_grid(P^k)
     O_ref^k = resample_to_unit_grid(O^k)
     # Restrict to rows whose oracle mass exceeds m = 0.05 (drop near-zero rows
     # that are dominated by resampling artifacts at tau = 0.1).
     M^k = 1[sum(O_ref^k, axis=-1) > m]
     # Oracle-calibrated consistency: the predicted kernels should agree with each
     # other to the same extent the oracle kernels do, not be forced to be identical.
     # Compute the oracle's own cross-scale discrepancy as the target.
     D_oracle^{k,j} = JSD(O_ref^k || O_ref^j)   # Jensen-Shannon divergence, symmetric
     D_pred^{k,j}   = JSD(P_ref^k || P_ref^j)
     L_cons = mean_{k != j} M^k * M^j * (D_pred^{k,j} - D_oracle^{k,j})^2 * alpha
     # (JSD is bounded in [0,1] and less sensitive to near-zero mass than KL at tau=0.1.)
5. Ratio-equivariance loss on the upsampled features:
     F_hr_hat^k = aggregate(F_lr^k, P^k)
     F_hr_hat^k_down = downsample(F_hr_hat^k, r_k / r_ref)
     L_equiv = || F_hr_hat^k_down - aggregate(F_lr^ref, P^ref) ||_2^2
6. Total loss: L = L_oracle + lambda_cons * L_cons + 0.1 * L_equiv
7. Update predictor parameters theta by gradient descent on L.
```

**Why this design.** We chose to supervise the kernel directly with oracle kernels at every sampled scale rather than adding an output-level reconstruction term, because RwR showed output reconstruction admits RGB-appearance and spatial-proximity shortcuts that corrupt the kernel; accepting the cost that oracle kernels must be computed from HR reference features during training. We chose ratio-normalized resampling to a shared unit grid for the consistency term rather than comparing raw kernel tensors, because kernels at different target resolutions have different shapes and a raw comparison would penalize legitimate resolution change rather than semantic instability; accepting the cost of a bilinear resampling approximation. We chose an oracle-calibrated Jensen-Shannon consistency term (with mass threshold m = 0.05) rather than a raw KL at tau = 0.1, because the oracle kernel is not itself scale-invariant — its row-normalized affinity depends on the LR feature support, which changes with ratio — so the constraint should encode 'match the oracle's scale behavior' rather than 'be scale-invariant', and JSD is bounded and less sensitive to the near-zero-probability mass that shifts when LR support changes. We chose a light ratio-equivariance loss on aggregated features rather than a full multi-scale reconstruction objective, because equivariance is a structural property of the aggregation map while reconstruction reintroduces the shortcut RwR was designed to remove; accepting the cost that equivariance is enforced only approximately through a downsample-aggregate consistency check. Unlike RwR, which fixes the oracle to one training ratio and treats cross-scale transfer as an empirical observation, SCORK makes the cross-scale agreement itself a training constraint on the kernel.

**Why it measures what we claim.** The oracle-alignment term L_oracle measures kernel fidelity to semantic HR–LR affinity because the oracle kernel is constructed directly from HR–LR feature affinity, which RwR establishes captures semantic coherence; this assumption fails when the HR reference features themselves are semantically noisy or when the affinity is dominated by spatial proximity, in which case L_oracle reflects proximity matching rather than semantic aggregation. The ratio-normalized consistency term L_cons measures scale stability of the semantic aggregation map because resampling to a shared unit grid aligns the same spatial support across target resolutions and the oracle-calibrated target D_oracle encodes the oracle's own cross-scale discrepancy; this assumption fails when the LR feature support differs genuinely across ratios (e.g., different receptive fields), in which case L_cons reflects resampling artifacts rather than instability — which is why we restrict to rows with oracle mass above m = 0.05 and use JSD rather than KL at tau = 0.1. The ratio-equivariance term L_equiv measures that the aggregation map commutes with resolution change because downsample-then-aggregate should match aggregate-at-reference; this assumption fails when the predictor's target-resolution conditioning is miscalibrated, in which case L_equiv reflects conditioning error rather than equivariance.

## Contribution

['A multi-scale oracle-kernel consistency objective (SCORK) that supervises a universal feature-upsampling kernel predictor across a distribution of HR–LR scale pairs with ratio-normalized kernel distillation and a ratio-equivariance term, converting cross-scale transfer from an empirical claim into an explicit kernel-level constraint.', 'A design principle that scale stability of a learned aggregation kernel can be enforced through unit-grid-normalized kernel agreement rather than through output-level multi-scale reconstruction, avoiding the RGB-appearance and spatial-proximity shortcuts identified for reconstruction-supervised upsamplers.', "A scale-consistency diagnostic that quantifies how the predicted kernel's semantic aggregation map changes as the upsampling ratio and target resolution vary."]

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | ADE20K dense features, multi-scale (ratios r ∈ {2, 4, 6, 8}) | Dense scenes stress semantic aggregation across ratios |
| Primary metric | Oracle-kernel agreement (KL) | Directly measures predicted kernel fidelity, not output shortcuts |
| Secondary metric | Cross-scale kernel consistency (JSD between predicted kernels at r=2 vs r=8) | Directly measures the claimed scale stability |
| Baseline | RwR | Tests oracle-kernel supervision without cross-scale constraints |
| Baseline | JAFAR | Tests attention upsampling without explicit oracle supervision |
| Baseline | Untrained oracle kernel | Tests whether learned prediction approaches affinity ceiling |
| Baseline | Multi-scale oracle supervision without L_cons | Isolates whether consistency adds beyond data augmentation |
| Ablation-of-ours | SCORK without L_cons | Isolates cross-scale consistency contribution |
| Ablation-of-ours | SCORK with raw KL at tau=0.1 (no mass threshold, no oracle calibration) | Tests whether the oracle-calibrated JSD repair matters |
| Ablation-of-ours | SCORK without L_equiv | Isolates ratio-equivariance contribution |

### Why this setup validates the claim

The central claim is that supervising the kernel with multi-scale oracle kernels and enforcing cross-scale consistency yields a predictor whose aggregation map transfers across ratios rather than fitting one scale. ADE20K dense features provide the semantic heterogeneity and multi-scale structure where kernel quality matters, and oracle-kernel agreement is the right primary metric because it reads out the kernel directly, avoiding the RGB-appearance and spatial-proximity shortcuts that output reconstruction admits. RwR tests whether the oracle-supervision idea alone suffices; JAFAR tests whether attention-based upsampling without explicit affinity supervision can match it; the untrained oracle establishes the ceiling that any learned predictor should approach. The multi-scale oracle-supervision baseline without L_cons tests whether the consistency term adds a genuinely new mechanism beyond simply training on more scales (data augmentation). The ablation removes L_cons, so any gap between full SCORK and the ablation is attributable to cross-scale consistency rather than to oracle alignment alone. The raw-KL ablation tests whether the oracle-calibrated JSD repair (mass threshold m = 0.05, oracle-discrepancy target) is necessary to avoid penalizing legitimate ratio-dependent aggregation. The L_equiv ablation isolates the equivariance term. Together these make the design a falsifiable test of the specific mechanism claimed.

### Expected outcome and causal chain

**vs. RwR** — On a case where the target resolution is far from the training ratio, RwR produces a kernel whose mass drifts toward locally plausible but semantically incoherent LR positions, because its oracle supervision is fixed to one training ratio and cross-scale transfer is only an empirical hope. Our method instead supervises oracle kernels at every sampled scale and adds a ratio-normalized, oracle-calibrated consistency term, so the predicted aggregation map is pulled toward the same semantic support across ratios. We expect SCORK to show a noticeable oracle-agreement gap over RwR concentrated at large upsampling ratios (r=6, 8), with near-parity at the training ratio (r=2).

**vs. JAFAR** — On a case where low-resolution features contain fine semantic boundaries, JAFAR produces an attention-based upsampling that recovers pixel detail but aggregates LR support by learned attention rather than by HR–LR affinity, because it has no explicit oracle-kernel target. Our method instead aligns the predicted kernel directly to the affinity oracle and enforces cross-scale agreement, so boundary-adjacent kernel rows concentrate mass on the semantically matching LR region. We expect SCORK to show a clear oracle-agreement advantage on boundary-heavy regions, with the gap shrinking on smooth, homogeneous regions.

**vs. Untrained oracle kernel** — On a case where the predicted kernel must generalize across VFMs without retraining, the untrained oracle kernel produces near-perfect affinity aggregation because it is built directly from HR–LR features, but it is unavailable at inference since HR features are absent. Our method instead learns a predictor that approximates this oracle from LR features and target resolution alone, so the relevant question is how closely the learned kernel approaches the oracle ceiling. We expect SCORK to close most of the gap to the untrained oracle on semantic regions while remaining measurably below it, confirming that learning is doing real work rather than memorizing proximity.

**vs. Multi-scale oracle supervision without L_cons** — On a case where the predictor is trained on the same K = 4 scale pairs but with L_cons removed, the kernel is supervised at every scale but has no explicit constraint tying its aggregation map across scales. Our method adds the oracle-calibrated consistency term, so the predicted kernels at r=2 and r=8 are pulled toward the oracle's own cross-scale discrepancy rather than being free to drift. We expect SCORK to show a measurable oracle-agreement and cross-scale-consistency advantage over this baseline, confirming that the consistency term adds a mechanism beyond multi-scale data augmentation.

**vs. SCORK with raw KL at tau=0.1 (no mass threshold, no oracle calibration)** — On a case where the LR feature support differs genuinely across ratios, the raw-KL variant penalizes legitimate ratio-dependent aggregation and forces the predictor toward a blurrier, ratio-independent kernel that fights L_oracle. Our method instead calibrates the consistency target to the oracle's own cross-scale discrepancy and restricts to rows with oracle mass above m = 0.05, so the constraint encodes 'match the oracle's scale behavior' rather than 'be scale-invariant'. We expect SCORK to show higher oracle agreement and lower cross-scale JSD than the raw-KL variant, especially at large ratios.

### What would falsify this idea

If SCORK's gain over RwR is uniform across all upsampling ratios rather than concentrated at large ratios where cross-scale inconsistency should bite, or if removing L_cons leaves oracle agreement unchanged, then the cross-scale consistency mechanism is not the cause of any improvement and the central claim is wrong. Additionally, if the oracle-calibrated JSD variant does not outperform the raw-KL variant, the load-bearing assumption that oracle kernels are not scale-invariant is not being addressed by the repair.

## References

1. RwR: Reconstructing High-Resolution Features without Reconstruction Loss
