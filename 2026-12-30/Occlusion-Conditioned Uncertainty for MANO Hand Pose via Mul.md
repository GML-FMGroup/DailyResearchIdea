# Occlusion-Conditioned Uncertainty for MANO Hand Pose via Multi-View Disagreement

## Motivation

Recent monocular 3D hand reconstruction methods such as HandCrafter (arxiv:2612.45443) and UniHOPE (22cfd0593a5a265f70d09a473de9b0fd1d7f6b4d) synthesize complementary views or fuse grasp-aware features to compensate for object occlusion, but they output a single MANO parameter vector with no measure of which parameters remain unidentifiable when the occluder hides the evidence. The root cause is structural: diffusion-based view completion and grasp-aware fusion produce plausible completions, not identified parameters, so severe occlusion can yield confident but wrong geometry with no signal distinguishing ambiguity from error. This leaves downstream consumers unable to tell whether a joint estimate is constrained by visible evidence or merely filled in by a prior.

## Key Insight

The disagreement among independently completed novel views, after conditioning on the observed occlusion mask, is an observable proxy for the residual posterior ambiguity of MANO parameters that a single-view or fused estimate cannot expose, because each completed view is a different sample from the same conditional distribution whose spread shrinks exactly where visible evidence constrains the hand.

## Method

**What it is.** We introduce **UMANO** (Uncertainty-aware MANO head), which augments a crop-free multi-view hand motion estimator with a per-parameter heteroscedastic Gaussian head over MANO pose (48-D) and shape (10-D) parameters, conditioned on an object-occlusion mask and calibrated against the empirical disagreement of K=5 independently completed novel views. **Load-bearing assumption (stated explicitly):** we assume that the K independent stochastic completions D_k of the same warped monocular view are samples from the true conditional posterior p(MANO | visible evidence, occlusion mask), so their cross-seed spread sigma_epi is a faithful, parameter-specific proxy for residual posterior ambiguity rather than an artifact of the diffusion sampler's seed noise or mode collapse. This assumption is unverified and is the central risk of the method; the diagnostics in the experiment section (inter-seed correlation, held-out-evidence consistency) are designed to test it, and the method's calibration loss is written so that sigma_epi is anchored to identifiable evidence rather than to sampler stochasticity alone.

**How it works.**

```pseudocode
Input: monocular RGB video V, sparse 2D joint anchors A, object occlusion mask M (from segmentation + depth ordering)

1. View synthesis (inherited from HandCrafter):
   for k in 1..K=5:
       W_k = geometry_foundation_model.warp(V, novel_view_k)   # incomplete, spatially aligned
       D_k = video_diffusion_model.complete(W_k, seed=k)        # independent stochastic completion

2. Cross-view MANO decoding (inherited, modified):
   for k in 1..K:
       mu_k, log_sigma_k = MANOHead(D_k, A, M)   # mu_k: 58-D MANO params; log_sigma_k: 58-D
       # MANOHead: 2-layer MLP, hidden=256, GeLU, input = flattened D_k features (1024-D) concat A (21x2) concat M (1-D mask per joint, 21-D), output 116-D

3. Uncertainty aggregation:
   mu_bar = mean_k(mu_k)
   sigma_epi = std_k(mu_k)                       # epistemic disagreement across completions
   sigma_ale = mean_k(exp(log_sigma_k))          # predicted aleatoric term
   sigma_total = sqrt(sigma_epi^2 + sigma_ale^2)

   # Evidence-anchored spread (smallest repair, inside existing structure):
   # (a) each completion k is additionally conditioned on a different random 50% subset
   #     of the visible 2D anchors A_k (bootstrap over visible anchors), so disagreement
   #     reflects sensitivity to missing evidence rather than sampler seed alone;
   # (b) held-out-evidence consistency: for each k, predict the held-out 50% of visible
   #     anchors from mu_k via MANO forward kinematics; residual r_k = ||FK(mu_k) - A_heldout||
   #     is used as an additional epistemic term: sigma_epi_anchored = sqrt(sigma_epi^2 + mean_k(r_k)^2)
   #     (kept separate from sigma_epi in logs; sigma_total uses sigma_epi_anchored)

4. Occlusion-conditioned calibration (training only):
   L_nll = sum_p [ (mu_bar_p - y_p)^2 / (2 sigma_total_p^2) + 0.5 log sigma_total_p^2 ]
   L_cal = | mean_p( (mu_bar_p - y_p)^2 / sigma_total_p^2 ) - 1 |   # variance calibration
   L_occl = sum_p M_p * (sigma_total_p - sigma_epi_anchored_p)^2    # occluded params must be explained by disagreement, not by a learned constant
   L = L_nll + lambda_cal * L_cal + lambda_occl * L_occl, lambda_cal=0.1, lambda_occl=0.05
   # training: AdamW, lr=1e-4, batch=8, 100 epochs, frozen HandCrafter backbone, K=5

5. Inference:
   output mu_bar and sigma_total (per MANO parameter); joint-level sigma via MANO forward kinematics Jacobian J: Sigma_joint = J diag(sigma_total^2) J^T
```

**Why this design.** We chose an ensemble of K=5 independent diffusion completions over a single-pass learned variance head because a single head can only learn the marginal residual distribution and cannot see which parameters are under-constrained by the current occlusion; the ensemble exposes this through sample spread, accepting a 5x inference cost that is amortized by only running the diffusion model, not the full estimator, per sample. We chose an occlusion mask M to gate the calibration loss over a generic uncertainty penalty because the ambiguity we care about is object-induced, and gating prevents the head from inflating uncertainty on visible joints where evidence is present; the cost is dependence on a segmentation/depth-ordering mask that may itself be noisy. We chose to combine epistemic disagreement and a predicted aleatoric term in quadrature over a purely ensemble-based variance because the diffusion model's stochasticity captures view-completion ambiguity but not sensor/annotation noise, and the aleatoric term absorbs the latter; the cost is that the two terms are only separable under the assumption that completion noise and observation noise are independent. We chose to anchor sigma_epi to a bootstrap over visible anchors and a held-out-evidence residual rather than to raw cross-seed std because the load-bearing assumption (that independent completions are posterior samples) may fail under mode collapse; anchoring makes the epistemic term reflect sensitivity to missing evidence, at the cost of a 50% anchor dropout that slightly reduces per-completion accuracy. This is not a variant of HandCrafter (arxiv:2612.45443): HandCrafter decodes a single MANO vector from completed views and treats occlusion as something to be filled in, whereas UMANO treats the spread across those same completions as the target signal and calibrates it against ground-truth residuals under occlusion.

**Why it measures what we claim.** The per-parameter `sigma_epi` (standard deviation across K independent completions) measures residual posterior ambiguity of a MANO parameter because independent stochastic completions of the same warped evidence are samples from the conditional distribution p(MANO | visible evidence, occlusion mask); this assumption fails when the diffusion model's completions are correlated across seeds (e.g., mode collapse to one plausible hand), in which case `sigma_epi` reflects only sampling noise rather than true ambiguity. The anchored term `sigma_epi_anchored` (bootstrap over visible anchors plus held-out-evidence residual) measures sensitivity of the MANO estimate to removal of visible evidence because each completion sees a different 50% anchor subset and the held-out residual measures how well that completion predicts the removed anchors; this assumption fails when the anchor subsets are too small to constrain the pose, in which case the residual reflects anchor sparsity rather than true ambiguity. The occlusion-gated calibration term `L_occl` measures whether uncertainty is attributed to object-induced ambiguity rather than to a learned constant because it penalizes `sigma_total` deviating from `sigma_epi_anchored` specifically on masked parameters; this assumption fails when the occlusion mask M is misaligned with the true occluder, in which case the gate rewards uncertainty on the wrong joints. The calibration residual `L_cal` measures whether `sigma_total` is a calibrated predictive standard deviation because it enforces the Gaussian identity E[(mu-y)^2/sigma^2]=1; this assumption fails when residuals are heavy-tailed (e.g., gross pose failures), in which case `L_cal` is dominated by outliers and the reported sigma under-covers the tail.

## Contribution

(1) UMANO, an occlusion-conditioned heteroscedastic MANO parameter head that outputs per-parameter epistemic and aleatoric uncertainty by aggregating disagreement across independently completed novel views and gating calibration with an object-occlusion mask. (2) A calibration objective that ties predicted uncertainty to empirical cross-view disagreement specifically on occluded parameters, yielding uncertainty that tracks occlusion-induced ambiguity rather than generic residual variance. (3) A joint-level uncertainty propagation through the MANO forward-kinematics Jacobian, enabling per-joint ambiguity maps for downstream use.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Hand-Object Interaction (HOI) monocular video benchmark (e.g., HInt-Ego4D / HOI subset with object-occlusion masks) | Matches the occlusion regime this method targets |
| Primary metric | Negative log-likelihood (NLL) of MANO parameters, reported separately on occluded (M=1) and visible (M=0) parameter subsets | Directly scores predictive uncertainty calibration, not just accuracy |
| Secondary metric | Reliability diagram / expected calibration error (ECE) of sigma_total; PA-MPJPE for accuracy sanity check | Tests whether sigma is meaningful, not just accurate |
| Baseline | HandCrafter | Crop-free multi-view diffusion baseline without uncertainty head |
| Baseline | Single-pass variance head | Tests whether ensemble disagreement adds signal |
| Baseline | MC-dropout MANO estimator | Tests whether diffusion-completion spread is the right ambiguity source |
| Baseline | Deterministic multi-view ensemble (different warping seeds, no stochastic completion) | Isolates whether stochastic completion itself is the ambiguity source |
| Ablation-of-ours | UMANO without L_occl | Isolates the occlusion-gated calibration term |
| Ablation-of-ours | UMANO with raw sigma_epi (no anchor bootstrap / held-out residual) | Tests whether evidence-anchored spread is needed |
| Diagnostic | Inter-seed correlation of D_k (pairwise parameter variance vs. seed) and NLL conditioned on correlation | Tests the load-bearing independence assumption |
| Diagnostic | Mask perturbation (dilate/erode M by 5 px) and NLL degradation | Quantifies sensitivity to mask noise |
| Downstream utility | Uncertainty-gated frame rejection in a hand-tracking loop (reject frames with sigma_total above 90th percentile) and resulting PA-MPJPE reduction | Shows uncertainty is actionable beyond NLL |

### Why this setup validates the claim

This design forms a falsifiable test of the central claim that uncertainty over MANO parameters should come from the spread of independent diffusion completions of a warped monocular view, gated by an object-occlusion mask, and that this spread is a faithful proxy for residual posterior ambiguity. HandCrafter is the right baseline because it shares the crop-free multi-view pipeline but outputs a single MANO vector, so any NLL advantage of UMANO must come from the uncertainty mechanism rather than the backbone. The single-pass variance head isolates the ensemble contribution: if it matches UMANO, the K=5 completions are not adding information. MC-dropout tests the alternative hypothesis that any stochastic estimator would suffice, separating diffusion-completion ambiguity from generic dropout noise. The deterministic multi-view ensemble (different warping seeds, no stochastic completion) isolates whether the stochastic completion process itself is the essential source of ambiguity rather than any ensemble. The no-L_occl ablation isolates the occlusion gate, and the raw-sigma_epi ablation tests whether the evidence-anchored spread is necessary. NLL is the correct primary metric because the claim is about calibrated predictive standard deviations; accuracy metrics such as PA-MPJPE would not detect whether sigma is meaningful. The dataset must contain object-induced occlusions, since that is the only regime where the mask and the disagreement signal are expected to matter. The inter-seed correlation diagnostic directly tests the load-bearing assumption: if completions are highly correlated across seeds, sigma_epi is sampler noise, not posterior ambiguity, and the anchored spread is the fallback. The mask-perturbation diagnostic quantifies the cost of noisy masks. The downstream rejection experiment tests whether the uncertainty is actionable.

### Expected outcome and causal chain

**vs. HandCrafter** — On a case where a hand is partially occluded by a held object, HandCrafter produces a single point estimate that is confidently wrong on the occluded fingers because it treats occlusion as something to be filled in rather than a source of ambiguity. Our method instead reads the spread across K independent completions as the residual ambiguity for each MANO parameter, so the occluded parameters receive larger sigma_total while visible parameters stay tight. We expect a noticeable NLL gap concentrated on occluded-parameter subsets and near-parity on fully visible hands.

**vs. Single-pass variance head** — On a case where the occluder hides several joints and the visible evidence under-determines the pose, a single-pass variance head produces a marginal residual scale that is roughly constant across parameters because it never observes which parameters are under-constrained. Our method instead exposes this through sigma_epi, the standard deviation across independent completions, which differs parameter-by-parameter. We expect UMANO to show better calibration specifically on strongly occluded frames, with the gap shrinking as occlusion decreases.

**vs. MC-dropout MANO estimator** — On a case where the diffusion model must hallucinate a plausible completion behind an object, MC-dropout produces dropout noise that is uncorrelated with the actual completion ambiguity, so its sigma does not track the true residual. Our method instead uses the disagreement between independent stochastic completions, which is a sample from the conditional distribution p(MANO | visible evidence, mask). We expect MC-dropout to be miscalibrated on occluded parameters while UMANO's sigma_total tracks the empirical residual, producing lower NLL on the occluded subset.

**vs. Deterministic multi-view ensemble** — On a case where the warping geometry is fixed and only the diffusion sampler is stochastic, a deterministic multi-view ensemble produces spread from warping seeds alone, which is not the completion ambiguity we target. Our method instead uses stochastic completion spread, so we expect UMANO to show lower NLL on occluded parameters than the deterministic ensemble, isolating the stochastic completion process as the essential source of ambiguity.

**vs. UMANO without L_occl** — On a case where the occlusion mask is active, removing L_occl allows sigma_total to drift toward a learned constant on masked parameters. We expect the no-L_occl ablation to show worse calibration on occluded subsets, confirming the gate's role.

**vs. UMANO with raw sigma_epi** — On a case where completions collapse to one mode (high inter-seed correlation), raw sigma_epi under-reports ambiguity. We expect the evidence-anchored spread to show lower NLL on occluded parameters when inter-seed correlation is high, confirming the need for the anchor bootstrap and held-out residual.

### What would falsify this idea

If UMANO's NLL gain over HandCrafter is uniform across occluded and fully visible subsets rather than concentrated where the occlusion mask is active, then the uncertainty signal is not coming from object-induced ambiguity and the central claim is wrong. Likewise, if the single-pass variance head matches UMANO on occluded parameters, the K=5 completion spread is not adding information beyond a learned marginal variance; and if inter-seed correlation is high and the evidence-anchored spread does not recover calibration, the load-bearing independence assumption is false.

## References

1. HandCrafter: Monocular 3D Hand Motion Reconstruction with Multi-View Video Diffusion Priors
