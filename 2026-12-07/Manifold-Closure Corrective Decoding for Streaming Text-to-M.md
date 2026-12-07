# Manifold-Closure Corrective Decoding for Streaming Text-to-Motion

## Motivation

Streaming text-to-motion systems increasingly bolt post-hoc corrective modules onto frozen generators: GC-Motion adjusts horizontal root displacement after the generator and latents are fixed, and DartControl perturbs latents via noise optimization or reinforcement learning, yet neither establishes that the corrected output still lies on the generator's learned motion distribution. Structurally this fails because the corrective objective (reducing foot sliding, hitting a goal location) is optimized in pose/root space without any term that certifies distributional membership, so the correction can drive the sample off the manifold the generator was trained to occupy. The field's trajectory toward ever more aggressive post-hoc control makes this closure gap, not generation quality, the emerging bottleneck.

## Key Insight

A correction is admissible only if the generator's own learned energy assigns the corrected motion no higher energy than an unconstrained sample from the same text condition, which converts post-hoc correction into a support-membership test rather than an unverified realism assumption.

## Method

**What it is.** MC-CD (Manifold-Closure Corrective Decoding) wraps a frozen streaming text-to-motion generator with a corrective step and a *closure certificate*: given the generator's emitted block, a proposed correction (GC-Motion-style root-displacement adjustment, or a DART-style latent perturbation), and a learned energy model E_theta of the generator's motion manifold, MC-CD accepts the corrected block only if its energy is not worse than a reference sample drawn from the same text condition, otherwise it re-projects the correction onto the estimated support before emitting.

**Load-bearing assumption (stated explicitly).** The certificate is valid only if E_theta, trained solely on the frozen generator's own conditional samples, assigns strictly lower energy to generator-occupied motions than to physically valid but off-distribution corrections, so that the relative test `e_c <= e_ref + tau` is a calibrated support-membership certificate rather than an arbitrary score comparison. This is the classic out-of-distribution scoring assumption for energy/likelihood models fit on in-distribution data (Nalisnick et al., ICLR 2019; Ren et al., NeurIPS 2019); it can fail because E_theta has no supervision distinguishing 'off-manifold' from 'on-manifold but rare,' and because a single reference sample m_ref makes e_ref a noisy baseline. We therefore (i) replace the single reference with k=8 draws and set tau from an empirical quantile of their energies, and (ii) validate the certificate itself as a classifier (AUROC of E_theta separating held-out real HumanML3D motions from synthetic off-manifold perturbations of the same condition) before using it as an admissibility gate. If that AUROC is near chance, the contribution is reframed as a variance-reduction/ensembling corrector rather than a manifold-closure certificate.

**How it works.**

```pseudocode
INPUT: frozen generator G, text stream {c_t}, energy model E_theta,
       corrector C (root-displacement adjust | latent perturbation),
       energy slack tau (set per condition from k=8 reference draws),
       max reprojections K=3, step size alpha=0.01

for each emitted block t:
    # --- calibrated reference baseline (k=8 draws) ---
    for i in 1..8:
        m_ref_i ~ G(c_t, history)          # unconstrained reference samples
        e_ref_i = E_theta(m_ref_i, c_t)
    e_ref = quantile_{0.95}({e_ref_i})      # per-condition baseline
    tau   = 0.05 * std({e_ref_i})           # slack scaled to reference spread

    m_0   = G(c_t, history)                 # block to be corrected
    m_c   = C(m_0, c_t)                     # proposed correction
    e_c   = E_theta(m_c, c_t)
    if e_c <= e_ref + tau:                  # closure certificate passes
        emit m_c
    else:
        for k in 1..K:                      # re-project onto support
            m_c = m_c - alpha * grad_m E_theta(m_c, c_t)
            if E_theta(m_c, c_t) <= e_ref + tau:
                break
        emit m_c if E_theta(m_c,c_t) <= e_ref + tau else m_0
    history <- history + emitted block
```

E_theta is a 2-layer MLP (hidden=256, GeLU activation) scoring (motion block, text embedding) pairs, trained as a denoising energy on the generator's own samples: for each sample, Gaussian noise with standard deviation sigma in {0.01, 0.05, 0.1} is added to the motion block, and E_theta is trained with a denoising score-matching loss to assign lower energy to clean samples than to noised ones. Training uses 50k generator samples, batch size 256, Adam optimizer with learning rate 1e-4, for 100 epochs on a single A100 GPU (approximately 12 GPU-hours). The certificate compares against a *reference sample from the same condition*, not an absolute threshold, which makes it a relative support test.

**Why this design.** We chose a relative certificate against a same-condition reference sample over an absolute energy threshold because the generator's energy scale varies across text conditions and motion lengths, so an absolute cutoff would reject valid corrections for rare prompts; the cost is k=8 extra generator forward passes per block (amortized by caching reference samples for repeated conditions). We chose gradient-based re-projection over rejection-and-resample because resampling discards the correction's contact/goal benefit entirely, accepting that re-projection can converge to a nearby but different correction (bounded by K=3 steps). We chose a denoising energy model over a discriminator because the energy is differentiable in motion space, which is required for re-projection, accepting that the energy is an approximation of the true support. A domain expert would not describe this as "GC-Motion + an energy model": the load-bearing contribution is the *closure certificate* — a same-condition relative support test that turns post-hoc correction into a constrained projection with an explicit admissibility criterion, which neither GC-Motion (no membership test) nor DartControl (latent optimization without distributional check) provides.

**Why it measures what we claim.** The quantity `e_c <= e_ref + tau` measures *manifold closure of the corrected output* because the denoising energy E_theta is assumed to rank generator-occupied motions below off-manifold ones for a fixed text condition; this assumption fails when the corrector produces a motion that is physically valid but outside the generator's training distribution (e.g., a contact pattern the generator never emitted), in which case the certificate reflects distributional membership rather than physical realism. The quantity `e_ref` measures *the per-condition energy baseline* because the reference samples are drawn from the same text condition, assuming the generator's conditional samples are representative; this assumption fails for under-sampled conditions, in which case the baseline is noisy (mitigated by k=8 draws and quantile-based tau). The re-projection gradient `grad_m E_theta` measures *the direction back onto the support* because the energy's gradient points toward lower-density regions, assuming the energy is locally smooth; this assumption fails near sharp manifold boundaries, in which case re-projection may overshoot. The certificate's validity as a support test is itself measured by AUROC of E_theta separating held-out real HumanML3D motions from synthetic off-manifold perturbations of the same condition; this assumption fails if AUROC is near chance, in which case the certificate is vacuous and the method reduces to a variance-reduction corrector.

## Contribution

["A manifold-closure corrective decoding framework (MC-CD) that couples any post-hoc corrector to a learned denoising energy of the generator's motion manifold via a same-condition relative support certificate and gradient re-projection.", "An empirical characterization of when post-hoc corrections (root-displacement adjustment and latent perturbation) leave the generator's learned manifold, quantified by the certificate rejection rate per corrector and text condition.", 'A design principle: relative same-condition energy certificates, rather than absolute thresholds, are the appropriate admissibility test for post-hoc correction in conditional generative motion.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | HumanML3D + mixed-annotation streaming clips | Covers granularity-mixed captions and long streams |
| Primary metric | Stance-ankle speed (cm/s) + heading drift + off-manifold rate | Directly exposes contact, closure, and certificate failures |
| Baseline | GC-Motion (contact-guided decoding) | Tests correction without membership certificate |
| Baseline | DartControl (latent optimization) | Tests latent correction without distributional check |
| Baseline | Frozen generator, no correction | Tests whether correction itself helps at all |
| Baseline | Discriminator-based rejection sampler | Tests whether a standard OOD detector replaces the energy certificate |
| Baseline | Mahalanobis/latent-density test on generator latents | Tests whether a latent-space support test is interchangeable |
| Ablation-of-ours | MC-CD with absolute energy threshold | Isolates the relative same-condition certificate |
| Ablation-of-ours | MC-CD with single reference sample (k=1) | Isolates the effect of calibrated multi-sample baseline |

### Why this setup validates the claim

The central claim is that the closure certificate — a same-condition relative support test — is what makes post-hoc correction safe, so the design must separate "correction helps" from "certificate makes correction admissible." GC-Motion tests the first sub-claim: it has contact-guided root adjustment but no membership test, so if our method beats it specifically on corrections that would otherwise push motion off the generator's occupied region, the certificate is doing work. DartControl tests the second: it optimizes in latent space but never checks distributional membership, so its failures should cluster where latent optimization drifts off-support. The uncorrected generator isolates the contribution of correction from the contribution of the certificate. The absolute-threshold ablation is the sharpest test: it keeps the corrector and energy model but swaps the relative certificate for an absolute cutoff, so any gap between it and full MC-CD is attributable to the same-condition baseline, not to correction or energy modeling. The single-reference ablation (k=1) tests whether the calibrated multi-sample baseline reduces certificate noise. The discriminator-based rejection sampler and Mahalanobis/latent-density test are strong existing support tests; if MC-CD's denoising-energy certificate is interchangeable with them, the novelty of the certificate is undermined, so we report where each fails. Stance-ankle speed and heading drift are the right metrics because they are exactly the observable consequences of off-manifold root displacement — the failure mode the certificate is designed to catch — and they are measured with the generator and latents fixed, matching the GC-Motion protocol so comparisons are mechanism-level rather than retraining-level. The off-manifold rate (fraction of emitted blocks whose energy exceeds the 95th percentile of held-out real HumanML3D motions for the same condition) directly quantifies how often each corrector produces off-support outputs, grounding the claimed "emerging bottleneck" empirically. The calibration experiment (AUROC of E_theta separating held-out real motions from synthetic off-manifold perturbations per condition) directly tests the load-bearing ranking assumption; if AUROC is near chance, the certificate is vacuous and the method must be reframed as a variance-reduction corrector.

### Expected outcome and causal chain

**vs. GC-Motion (contact-guided decoding)** — On a case where the contact-guided decoder adjusts root displacement to eliminate foot sliding but the adjusted pose drifts toward a contact pattern the generator rarely emitted, GC-Motion emits the corrected block unconditionally because it has no membership test, so stance-ankle speed drops but heading drift and pose plausibility degrade on those blocks. Our method instead computes the same correction, then checks its energy against a same-condition reference sample and re-projects if the correction left the occupied region, so we expect comparable stance-ankle speed reduction but a visible gap on heading drift concentrated in the mixed-annotation subset where corrections are largest. We also expect GC-Motion to have a higher off-manifold rate than MC-CD on that subset.

**vs. DartControl (latent optimization)** — On a case where a text stream specifies a goal location that requires a latent perturbation, DartControl optimizes the latent toward the goal but never checks whether the resulting motion remains in the distribution the generator supports, so it can produce goal-reaching motion with off-manifold limb dynamics on long streams. Our method applies the same latent perturbation as a corrector, then admits it only if its energy is no worse than a same-condition reference, re-projecting otherwise, so we expect parity on goal-reaching success but a gap on motion realism that grows with stream length and with prompt rarity. We expect DartControl's off-manifold rate to increase with stream length, while MC-CD's remains near the calibration threshold.

**vs. Frozen generator, no correction** — On a case where the generator emits a block with foot sliding from separately decoded root displacement and local pose, the frozen generator produces the sliding block unchanged because it has no correction stage at all. Our method applies the root-displacement correction and then certifies it, so we expect the largest stance-ankle speed reduction here, and crucially we expect our method to retain most of that reduction rather than reverting to the uncorrected block — a large fraction of certificates should pass, showing the correction is usually admissible. The frozen generator's off-manifold rate serves as the baseline for comparison.

**vs. Discriminator-based rejection sampler** — On a case where the corrector proposes an off-manifold block, the discriminator-based rejection sampler resamples until the discriminator accepts, which may discard the correction's contact/goal benefit and can be fooled by low-level statistics. Our method re-projects the correction onto the support, preserving the correction's benefit, so we expect MC-CD to achieve lower stance-ankle speed and heading drift than the rejection sampler, with a lower off-manifold rate. We report where the discriminator fails (e.g., on rare prompts) and where MC-CD fails.

**vs. Mahalanobis/latent-density test on generator latents** — On a case where the correction is a root-displacement adjustment that leaves the latent unchanged, the latent-density test cannot detect the off-manifold correction because it only scores the latent, not the decoded motion. Our method scores the motion directly, so we expect MC-CD to detect and correct off-manifold root adjustments that the latent test misses, leading to lower heading drift and off-manifold rate on the mixed-annotation subset. We report the conditions under which the latent test is sufficient (e.g., latent perturbations).

**vs. MC-CD with absolute energy threshold** — On a case where the text condition is rare and the generator's energy scale is shifted, the absolute threshold either rejects valid corrections (if too low) or accepts off-manifold ones (if too high), so we expect the absolute-threshold ablation to have a higher false rejection rate on rare prompts and a higher off-manifold rate on common prompts. Our relative certificate adapts to the condition, so we expect MC-CD to outperform the ablation on both stance-ankle speed (fewer false rejections) and heading drift (fewer false acceptances), with the gap concentrated on rare-prompt subsets.

**vs. MC-CD with single reference sample (k=1)** — On a case where the single reference sample is an outlier, e_ref is noisy, so the certificate may falsely reject a valid correction or falsely accept an off-manifold one. Our calibrated multi-sample baseline (k=8, quantile-based tau) reduces this noise, so we expect MC-CD to have lower variance in certificate decisions and a lower off-manifold rate than the k=1 ablation, with the gap largest for under-sampled conditions.

### What would falsify this idea

If MC-CD's gain over GC-Motion and DartControl is uniform across all subsets rather than concentrated on the mixed-annotation and rare-prompt subsets where off-manifold corrections are predicted to occur, the certificate is not doing the work we claim. Equally, if the absolute-threshold ablation matches full MC-CD, the relative same-condition baseline is not load-bearing and the central claim collapses. If the calibration experiment yields AUROC near chance for E_theta separating held-out real motions from synthetic off-manifold perturbations, the certificate is vacuous and the method must be reframed as a variance-reduction corrector.

## References

1. GC-Motion: Streaming Text-to-Motion with Granularity-Aware Conditioning and Contact-Guided Decoding
