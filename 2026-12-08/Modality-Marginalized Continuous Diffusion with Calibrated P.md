# Modality-Marginalized Continuous Diffusion with Calibrated Per-Modality Likelihood Heads

## Motivation

Unified multimodal diffusion models such as Unified Continuous Diffusion (E5) and Dual Diffusion (E2) assume fully paired supervision under a single shared loss, so their joint denoising objective never explicitly marginalizes over missing modalities and yields no per-modality conditional likelihoods when one modality is absent or imbalanced. This is a structural consequence of training on complete pairs with one shared objective: the model learns a joint score but has no mechanism to represent p(x_text | x_image) or p(x_image | x_text) as separately calibrated quantities, and no calibration regularizer to keep those conditionals consistent with the joint. The result is that under partial observation the model's per-modality predictions are neither explicitly marginalized nor calibrated, which is the shared residual gap across the unified-diffusion branch represented by E5 and E2.

## Key Insight

Because the continuous-diffusion joint score decomposes exactly into per-modality score components, randomly dropping modalities during training turns the shared denoising loss into a Monte-Carlo estimator of the modality-marginalized score, and the per-modality likelihood heads trained under this estimator become the exact conditional scores that a calibration regularizer can align with the joint score via a score-decomposition identity.

## Method

**What it is.** We introduce MCD-Cal (Modality-Conditional Diffusion with Calibration), a training scheme for unified continuous diffusion that (i) randomly drops modalities per training step, (ii) attaches one conditional likelihood head per modality, and (iii) adds a calibration regularizer enforcing the chain-rule score identity between conditional heads and marginal heads. Inputs: paired or partially observed multimodal batches (text latents and image latents). Outputs: a single continuous-diffusion backbone plus per-modality heads whose conditional scores are calibrated against the joint score via the exact chain-rule factorization.

**Load-bearing assumption (stated explicitly).** The calibration identity we enforce is the exact chain rule for scores: for two modalities, grad log p(x_text, x_image) = grad log p(x_text | x_image) + grad log p(x_image), and symmetrically grad log p(x_text, x_image) = grad log p(x_image | x_text) + grad log p(x_text). This identity holds for any joint distribution without any conditional-independence assumption. The additive sum-of-conditionals identity sum_m eps_cond^m = eps_joint is NOT assumed; it would require conditional independence given a shared latent, which is exactly the coupling multimodal generation must model, so we do not rely on it. The calibration regularizer ties each conditional head to the corresponding marginal head through the chain rule, not by summing conditionals to the joint.

**How it works.**

```pseudocode
# Given: continuous-diffusion backbone eps_theta(x_t, t, mask), per-modality heads
#   h_text_cond, h_image_cond (conditional scores) and h_text_marg, h_image_marg (marginal scores)
# Hyperparameters: dropout prob p_drop in {0.1,0.2,0.3}; calibration weight lambda_cal = 0.1;
#   noise schedule shared; heads are 2-layer MLPs, hidden=256, GeLU, on shared backbone features
for each minibatch of paired (z_text, z_image):
    for modality m in {text, image}:
        m_present ~ Bernoulli(1 - p_drop)          # independent per modality
    build mask M = (m_present_text, m_present_image)
    if M == (0,0): resample until at least one modality present
    sample t ~ Uniform(0,1); sample eps ~ N(0,I) per modality
    x_t^m = sqrt(alpha_t) z^m + sqrt(1-alpha_t) eps^m  for present m only
    # joint score prediction with masked modalities
    eps_joint = eps_theta(x_t, t, M)
    # per-modality conditional score predictions (head sees only its own noised latent and mask)
    eps_cond^m = h_m_cond(x_t^m, t, M)  for each present m
    # per-modality marginal score predictions (head sees only its own noised latent and mask)
    eps_marg^m = h_m_marg(x_t^m, t, M)  for each present m
    # (1) marginalized joint denoising loss
    L_joint = sum_m M_m * || eps_joint^m - eps^m ||^2 / sum_m M_m
    # (2) per-modality conditional likelihood loss
    L_cond  = sum_m M_m * || eps_cond^m - eps^m ||^2 / sum_m M_m
    # (3) per-modality marginal likelihood loss
    L_marg  = sum_m M_m * || eps_marg^m - eps^m ||^2 / sum_m M_m
    # (4) calibration: chain-rule identity eps_joint = eps_cond^m + eps_marg^{-m} for each m
    #     (for two modalities, enforce both directions)
    L_cal   = sum_m M_m * || eps_joint - (eps_cond^m + eps_marg^{-m}) ||^2 / sum_m M_m
    L = L_joint + L_cond + L_marg + lambda_cal * L_cal
    update eps_theta, h_text_cond, h_image_cond, h_text_marg, h_image_marg on L
```

At inference, for any observed subset the per-modality conditional and marginal heads return conditional and marginal scores, and the joint score is recovered by the calibrated chain-rule sum; unconditional generation is obtained by dropping all modalities and using the joint head alone.

**Why this design.** We chose independent per-modality Bernoulli dropout over a fixed full-pair curriculum because the calibration regularizer only has signal when the model sees partial-observation configurations during training; the cost is noisier gradients per step, which we accept because the marginalized loss already averages over masks. We chose separate per-modality conditional and marginal heads over a single shared head because the chain-rule identity eps_joint = eps_cond^m + eps_marg^{-m} is only meaningful if each head is identifiable as a distinct conditional or marginal score; the cost is extra parameters, accepted because the heads are shallow 2-layer MLP adapters (hidden=256, GeLU) on the shared backbone. We chose a squared-error calibration regularizer over a KL-based one because continuous-diffusion scores are Gaussian-perturbed latents where squared error is the natural Bregman divergence, accepting that calibration is enforced in score space rather than likelihood space. A domain expert would not describe MCD-Cal as a variant of Dual Diffusion (E2) or Unified Continuous Diffusion (E5) because neither trains under modality dropout with per-modality conditional and marginal heads, and neither enforces the chain-rule calibration identity; the closest named prior is standard classifier-free guidance dropout, which drops a conditioning signal but does not introduce per-modality likelihood heads or a calibration regularizer.

**Why it measures what we claim.** The marginalized joint denoising loss L_joint measures the modality-marginalized joint score because the independent Bernoulli mask makes the expectation over masks equal to the marginal score under the assumption that missingness is independent of the latent content; this assumption fails when missingness correlates with modality content (e.g., text always absent for certain image classes), in which case L_joint reflects a biased marginal rather than the true marginal. The per-modality conditional loss L_cond measures the conditional score p(x^m | x^{-m}) because each head sees only its own noised latent and the mask, under the assumption that the mask is a sufficient statistic for which modalities are observed and that the shared backbone passes no cross-modality information to head h_m (enforced by a stop-gradient on the backbone features fed to each head); this fails when the head could exploit cross-modality leakage through the shared backbone, in which case L_cond reflects a partially joint score rather than a pure conditional. The calibration term L_cal measures consistency between conditional, marginal, and joint scores because the chain-rule identity eps_joint = eps_cond^m + eps_marg^{-m} holds exactly for the true data distribution without any conditional-independence assumption; this assumption fails only when the heads are not exact scores (e.g., under coupled high-frequency structure that the shallow heads cannot represent), in which case L_cal measures residual representational error rather than calibration error.

## Contribution

['A modality-dropout training scheme with per-modality conditional likelihood heads and a score-decomposition calibration regularizer (MCD-Cal) for unified continuous diffusion, which converts the shared denoising objective into an explicit Monte-Carlo estimator of the modality-marginalized score.', 'A design principle: per-modality conditional scores trained under modality dropout and aligned to the joint score via a squared-error calibration term yield calibrated per-modality conditional likelihoods under partial observation, without requiring fully paired supervision at every step.', 'An evaluation protocol comparing calibrated per-modality conditional likelihoods under missing-modality conditions against full-pair-trained unified diffusion baselines.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Text-image pairs with partial-observation splits (held-out missing-modality split) | Tests masked-modality training directly |
| Primary metric | Joint-vs-conditional score agreement (chain-rule residual) + DPG-Bench | Detects calibration and generation gains |
| Secondary metric | Image-only retrieval-to-caption and text-only class-conditional generation on held-out missing-modality split | Anchors significance to real partial-observation use case |
| Baseline | Unified Continuous Diffusion (E5) | No modality dropout or calibration |
| Baseline | Dual Diffusion (E2) | Unified but no conditional heads |
| Baseline | Classifier-free guidance dropout | Drops conditioning, no calibration identity |
| Ablation-of-ours | MCD-Cal without L_cal | Isolates calibration term contribution |
| Ablation-of-ours | MCD-Cal without stop-gradient isolation on heads | Quantifies cross-modality leakage into conditional heads |
| Synthetic probe | Two coupled Gaussians with tunable correlation ρ ∈ {0, 0.25, 0.5, 0.75, 0.95} | Bounds where chain-rule calibration holds empirically |

### Why this setup validates the claim

The central claim is that modality dropout plus per-modality conditional and marginal heads plus a chain-rule calibration regularizer yields a backbone whose conditional and marginal scores satisfy eps_joint = eps_cond^m + eps_marg^{-m}, and that this improves both partial-observation generation and joint generation. Unified Continuous Diffusion (E5) tests the sub-claim that calibration matters beyond unified continuous modeling: it shares our backbone and objective family but lacks dropout, heads, and the identity, so any gap isolates those components. Dual Diffusion (E2) tests whether per-modality conditional identifiability matters beyond a unified diffusion transformer; to keep the comparison runnable within the timeline we use a frozen-checkpoint conditional-score probe rather than full retraining. Classifier-free guidance dropout tests whether mere conditioning dropout suffices, since it is the closest named prior but has no per-modality heads or calibration term. The no-L_cal ablation is the decisive control: if the chain-rule identity is doing work, removing it should degrade score agreement and the downstream partial-observation metric specifically. The no-stop-gradient ablation tests the leakage assumption in block D: if conditional heads exploit cross-modality information through the backbone, L_cond reflects a partially joint score, and removing isolation should shrink the gap between L_cond and L_joint. The synthetic coupled-Gaussian probe measures calibration error as a function of coupling strength ρ, empirically bounding where the chain-rule identity holds for shallow heads. We use joint-vs-conditional score agreement because it directly measures the identity the method enforces, and DPG-Bench because it is the established visual-generation comparator from E5, letting us check that calibration does not trade away generation quality. The held-out missing-modality split provides a headline metric on a real partial-observation use case, so significance is anchored beyond a synthetic score-agreement number.

### Expected outcome and causal chain

**vs. Unified Continuous Diffusion (E5)** — On a case where text is absent and only image latents are observed, the baseline produces a joint score trained without any partial-observation configuration, because its training never drops modalities, so it has no signal for the masked regime. Our method instead routes the observed subset through its per-modality conditional and marginal heads and recovers the joint score by the calibrated chain-rule sum, because dropout exposed it to exactly these configurations. We expect a noticeable gap on partial-observation generation and on score-agreement error, but near parity on fully observed generation, since both models see full pairs.

**vs. Dual Diffusion (E2)** — On a case where the two modalities carry coupled high-frequency structure, the baseline produces a single cross-modal score that conflates conditional and joint estimates, because it has no per-modality heads to make the conditional score identifiable. Our method instead trains distinct shallow heads whose chain-rule sum is regularized toward the joint score, because the calibration identity forces each head to represent a genuine conditional or marginal. We expect lower score-agreement error and better conditional-to-joint consistency, with the gain concentrated on coupled-structure subsets rather than uniform; the frozen-checkpoint probe on E2 should show a larger chain-rule residual than our calibrated heads.

**vs. Classifier-free guidance dropout** — On a case where a modality is dropped at inference, the baseline produces a joint score that is uncalibrated against any conditional estimate, because dropout only removes a conditioning signal without introducing per-modality likelihood heads. Our method instead has heads that return conditional and marginal scores and a regularizer tying their chain-rule sum to the joint score, because the calibration term supplies the missing consistency signal. We expect a modest but consistent improvement in conditional-score accuracy and downstream partial-observation quality, with the largest gap where calibration error would otherwise accumulate.

**vs. MCD-Cal without L_cal** — On a case where the chain-rule identity is the only consistency signal, the ablation produces conditional and marginal heads that are trained independently of the joint score, because no regularizer ties them together. Our method instead enforces eps_joint = eps_cond^m + eps_marg^{-m} during training, because L_cal supplies the cross-head consistency gradient. We expect the ablation to show higher chain-rule residual and worse partial-observation generation, with the gap largest on the held-out missing-modality split.

**vs. MCD-Cal without stop-gradient isolation** — On a case where coupled high-frequency structure leaks through the shared backbone, the ablation produces conditional heads that partially see the other modality, because no isolation prevents cross-modality information flow. Our method instead feeds each head only its own noised latent and the mask with a stop-gradient on backbone features, because the isolation assumption in block D requires it. We expect the ablation to show a smaller L_cond–L_joint gap (indicating leakage) and degraded calibration, with the effect growing with coupling strength in the synthetic probe.

### What would falsify this idea

If removing L_cal leaves score-agreement error and partial-observation generation essentially unchanged, or if our gain over Unified Continuous Diffusion is uniform across fully observed and partially observed subsets rather than concentrated where the predicted failure mode occurs, then the chain-rule calibration identity is not doing the work we claim and the central argument fails. Additionally, if the synthetic coupled-Gaussian probe shows calibration error does not increase with coupling strength ρ, the empirical bound on where the identity holds is not established.

## References

1. Unified Continuous Diffusion for Multimodal Modeling
