# Calibrated Out-of-Regime Gating for Memory-Conditioned Biomolecular Diffusion

## Motivation

LQ-Molecule generates long all-atom trajectories with a multiscale memory kernel and force-guidance pathway, but its transferability to unseen interaction regimes is only asserted empirically: the model is trained on explicit-solvent solute trajectories, and its abstract reports no mechanism that detects or accounts for a target system whose interaction regime lies outside that coverage. The same structural assumption recurs across the lineage—UniSim relies on cross-domain pretraining for transferability, JAMUN relies on physical priors, and LQ-Molecule relies on a single-structure memory-conditioned transition—so none of these models can certify that their force-guidance or memory-kernel updates remain calibrated when the target interaction regime is out of distribution (OOD). This is a shared structural gap: transferability is a property of the data coverage, not an invariant of the learned transition.

## Key Insight

Because the memory-conditioned transition is a deterministic function of a finite-dimensional memory state, a split-conformal predictor built over per-system transition residuals yields distribution-free coverage for the next-step update even under covariate shift, and using that certified residual quantile as a per-system diffusion-step gate makes OOD regime detection a property of the transition operator rather than of a learned confidence score.

## Method

**What it is.** CalGate-LQ takes as input a target biomolecular system (atomic coordinates, topology, and a single initial structure or a set of multi-lag conformations) and LQ-Molecule's frozen dual-track spatiotemporal diffusion model with its multiscale memory kernel and force-guidance module. It outputs a generated trajectory together with a per-system, per-diffusion-step calibration certificate: a certified residual quantile q_alpha and a gate weight g_t in [0,1] that reweights the force-guidance term in the diffusion update. The method has three phases: (1) regime-shift detection from a memory-state descriptor, (2) weighted split-conformal calibration of the transition residual on held-out interaction regimes, and (3) gated diffusion rollout with abstention when the certified quantile exceeds a physical tolerance or when the target's estimated density ratio falls below a floor.

**Load-bearing assumption (stated explicitly).** The certificate is valid only if the per-system nonconformity scores S_s computed on held-out interaction regimes in D_cal are exchangeable with the target system's true transition residual. Under a regime shift this exchangeability is not given, so the method does not rely on it: it reweights the calibration scores by an estimated likelihood ratio w(z) = p_target(z) / p_cal(z) computed from the same 32-dimensional memory-state descriptor, and it abstains by default when the estimated density ratio falls below a floor, so the certificate is never claimed in a region where no calibration mass exists. The assumption that remains, and that the method states rather than hides, is that the short-MD reference x_0^{ref}(s) used to define the residual is drawn from the same conditional transition distribution as the target regime; this assumption fails when the short reference is itself out-of-regime or insufficiently equilibrated, in which case S_s reflects reference-trajectory error rather than transition-operator error.

**How it works.**

```pseudocode
# Phase 0: frozen backbone and calibration split
Input: LQ-Molecule backbone B (frozen), explicit-solvent training trajectories D_train
Split D_train by interaction regime (ligand class, ion species, complex type) into
  D_fit (80% of regimes) and D_cal (20% of held-out regimes, never used in B's training)
  # regime labels: ligand class (10 classes), ion species (12 species), complex type (3 types)
  # D_cal contains >= 40 systems across >= 6 held-out regimes

# Phase 1: memory-state descriptor and regime classifier
For each system s in D_cal:
  h_s = B.memory_kernel.encode(s)          # multiscale memory state, dim d_h
  z_s = PCA_32(h_s)                        # 32-dim regime descriptor, fit on D_fit only
  r_s = B.transition_residual(s)           # ||x_{t+1} - B.predict(x_t, h_s)||_2 over a 1 ns window
Fit a ridge classifier C on (z_s, regime_label_s) with 5-fold CV on D_fit (ridge penalty lambda=1.0);
  threshold tau = 5th percentile of in-regime decision margin on D_fit
  # density-ratio estimator: logistic regression on the same z_s, trained to separate D_cal from D_fit,
  # giving w(z) = p_cal(z) / p_fit(z); floor w_min = 0.05

# Phase 2: weighted split-conformal calibration of the transition residual
For each calibration system s in D_cal:
  For each diffusion step t in 1..T (T=50):
    eps_hat = B.denoise(x_t, t, h_s)
    a_t = B.force_guidance(x_t, t, h_s)   # force-guidance vector
    x_hat_0 = B.jump(x_t, eps_hat, t)
    residual_t = ||x_hat_0 - x_0^{ref}(s)||_2   # per-system reference from short MD (1 ns, 10 ps stride)
  Collect the per-system nonconformity scores S_s = max_t residual_t
  # multi-step rollout residual: also compute S_s^{roll} = ||rollout_{1..10 steps}(s) - x^{ref}_{1..10}(s)||_2
  # and use S_s = max(S_s, S_s^{roll}) so the score is not a single-denoising-step proxy
Compute weighted quantile q_alpha = the smallest q such that
  sum_{s in D_cal} w_s * 1[S_s <= q] / sum_{s in D_cal} w_s >= 1 - alpha, alpha=0.05,
  with w_s = w(z_s) clipped to [w_min, 1/w_min]

# Phase 3: gated rollout on a target system
Input: target system s*, initial structure x_0, optional multi-lag conformations
h* = B.memory_kernel.encode(s*); z* = PCA_32(h*)
margin* = C.decision_margin(z*)
w* = w(z*)
if w* < w_min:
    return ABSTAIN(q_alpha, margin*, w*)        # no calibration mass in this region
if margin* < tau:
    # out-of-regime: certify and gate
    q* = q_alpha
    g_t = clip(1 - (S_hat(s*) / q*), 0, 1)   # S_hat from 1-step residual probe
else:
    q* = q_alpha_inregime; g_t = 1.0
For t = T..1:
    eps_hat = B.denoise(x_t, t, h*)
    a_t = B.force_guidance(x_t, t, h*)
    x_{t-1} = B.step(x_t, eps_hat, g_t * a_t, t)   # gated force-guidance
    if q* > tol_phys(s*):                          # e.g., 0.5 A heavy-atom RMSD
        return ABSTAIN(q*, margin*)
return trajectory {x_t}, certificate (q*, g_t, margin*, w*)
```

**Why this design.** We chose a frozen backbone with split-conformal calibration over jointly fine-tuning an uncertainty head because fine-tuning on held-out regimes would leak the very shift we aim to certify, accepting the cost that the backbone cannot adapt to the new regime and the certificate reflects the frozen model's honest error. We chose a per-system nonconformity score (max over diffusion steps of the one-step residual against a short reference, augmented by a 10-step rollout residual) over per-atom or per-step scores because exchangeability holds at the system level—systems, not individual atoms, are the exchangeable unit across interaction regimes—accepting the cost that the certificate is coarser than per-atom uncertainty. We chose a ridge classifier on a 32-dimensional PCA of the memory state over a learned OOD head because the memory state is already the sufficient statistic the transition conditions on, so a linear boundary in that space is interpretable and cheap, accepting the cost that nonlinear regime boundaries may be missed. We chose multiplicative gating of the force-guidance term over a hard fallback to unguided diffusion because it preserves the physical prior while shrinking its influence in proportion to certified residual, accepting the cost that g_t is a heuristic monotone map rather than an optimal control. We chose weighted conformal quantiles with a density-ratio floor over a single global q_alpha because the gate is triggered exactly when the target is declared non-exchangeable with D_fit/D_cal, so an unweighted quantile would be invoked in the one regime where its premise is known to be violated; the cost is that the density ratio is itself estimated from the same 32-dimensional descriptor and inherits its failure modes. A domain expert would not describe this as 'conformal prediction plus a gate' in the sense of standard selective classification (e.g., Geifman & El-Yaniv), because the gate acts on the force-guidance term inside the diffusion update and the nonconformity score is defined on the memory-conditioned transition residual, so the certificate is attached to the transition operator rather than to a classifier's output.

**Why it measures what we claim.** The per-system nonconformity score S_s = max_t ||x_hat_0 - x_0^ref||_2 (augmented by the 10-step rollout residual) measures out-of-regime transition miscalibration because the assumption that systems in D_cal and the target are exchangeable within a regime makes the weighted empirical quantile q_alpha an upper bound on the target residual with probability 1-alpha; this assumption fails when the target system's interaction regime is absent from D_cal entirely (e.g., a metal-coordination complex with no analog in explicit-solvent solute trajectories), in which case q_alpha reflects the calibration-set residual distribution rather than the target's true error, which is why the density-ratio floor w_min triggers abstention instead of a certificate. The regime classifier margin* measures whether the target lies outside the training interaction regime because the assumption that the memory state h_s is a sufficient statistic for the regime label makes a linear boundary in PCA(h_s) separate regimes; this assumption fails when two regimes share a memory-state signature (e.g., a small ion and a small ligand with similar local geometry), in which case margin* reflects geometric similarity rather than regime membership. The gate weight g_t measures the degree to which force guidance should be trusted because the assumption that residual magnitude is monotone in force-guidance error makes a linear shrinkage of a_t appropriate; this assumption fails when the force-guidance error is directional rather than magnitude-dependent, in which case g_t under-weights a correct force component alongside an incorrect one. The short-MD reference x_0^{ref}(s) measures the true next-step transition because the assumption that it is drawn from the same conditional distribution as the target regime holds; this assumption fails when the short reference is itself out-of-regime or insufficiently equilibrated, in which case S_s reflects reference-trajectory error rather than transition-operator error.

## Contribution

(1) A split-conformal calibration procedure for memory-conditioned diffusion transitions that produces a distribution-free per-system residual quantile and a per-step force-guidance gate, with an explicit abstention rule tied to a physical RMSD tolerance. (2) A regime-shift detector defined on the memory kernel's own state, so that OOD detection is a property of the transition operator rather than of a separately trained confidence head. (3) A calibration benchmark protocol that holds out entire interaction regimes (unseen ligand classes, ion species, and non-covalent complex types) from both training and calibration fitting, separating exchangeable calibration systems from genuinely unseen regimes.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | LQ-Molecule 262-system benchmark, regime-split (D_fit 80% regimes, D_cal 20% regimes, ≥40 calibration systems, ≥6 held-out regimes) | Matches source benchmarks; enables held-out interaction regimes |
| Primary metric | Certified residual coverage (weighted conformal, nominal 1-alpha=0.95) and heavy-atom RMSD | Tests calibration honesty and trajectory fidelity jointly |
| Baseline | Ungated LQ-Molecule | Isolates value of gated force guidance |
| Baseline | Post-hoc uncertainty head (2-layer MLP, hidden=256, GeLU, trained on D_fit residuals) | Tests whether frozen split-conformal certification beats learned uncertainty |
| Baseline | Structure-prediction models | Tests trajectory generation against static structure baselines |
| Ablation-of-ours | CalGate-LQ without gating (q* reported, g_t=1) | Isolates gating contribution from calibration alone |
| Ablation-of-ours | CalGate-LQ with unweighted global q_alpha (no density-ratio weighting, no w_min floor) | Tests whether covariate-shift weighting and abstention floor matter |
| Diagnostic | Kolmogorov-Smirnov test on S_s across held-out regimes; nonlinear (2-layer MLP) vs ridge classifier accuracy on regime labels; Spearman correlation between residual magnitude and force-guidance error | Empirically tests exchangeability, sufficiency, and monotone-gating assumptions |

### Why this setup validates the claim

The design tests one central claim: that a frozen LQ-Molecule backbone, calibrated at the system level via weighted split conformal prediction on held-out interaction regimes, can honestly certify its own transition residuals and use that certificate to gate force guidance rather than silently extrapolating. The regime-split dataset is the load-bearing choice: only if calibration systems come from regimes absent from training can the certificate be tested as an out-of-regime guarantee rather than an in-distribution fit. Ungated LQ-Molecule tests whether gating adds anything beyond the backbone's raw capability; the post-hoc uncertainty head tests whether our split-conformal construction is actually better than a learned confidence signal; structure-prediction baselines test whether trajectory-level dynamics add value over static geometry. The ablation without gating separates the calibration contribution from the gating contribution, and the unweighted-quantile ablation separates the covariate-shift weighting and abstention floor from the rest of the construction. The primary metric—coverage of the certified quantile plus heavy-atom RMSD—is the right detector because the claimed mechanism predicts a specific pattern: coverage should hold near the nominal level across held-out regimes while RMSD improves specifically on the out-of-regime subset where gating engages, not uniformly everywhere. The three diagnostics are the direct empirical checks of the assumptions the certificate rests on: a KS test on S_s across held-out regimes checks exchangeability, a nonlinear-vs-linear classifier comparison checks whether the memory state is sufficient for regime membership, and a rank correlation between residual magnitude and force-guidance error checks the monotone-gating premise.

### Expected outcome and causal chain

**vs. Ungated LQ-Molecule** — On a case where the target is a metal-coordination complex or ion species absent from explicit-solvent solute training, the ungated baseline produces trajectories whose one-step residuals exceed its in-distribution error because its force-guidance term is applied at full weight to a regime the frozen backbone never saw. Our method instead detects the low classifier margin, computes a weighted certified residual quantile from held-out regimes, and shrinks the force-guidance term by g_t, so we expect a noticeable RMSD gap on the out-of-regime subset but near-parity on in-regime systems where g_t stays near one.

**vs. Post-hoc uncertainty head** — On a case where a small ion and a small ligand share local geometry, a learned uncertainty head trained on the same regimes produces confident but wrong residuals because its confidence is fit to in-regime error structure rather than a finite-sample exchangeability guarantee. Our method instead uses a per-system weighted conformal quantile over held-out regimes, so the certificate reflects the frozen backbone's honest residual distribution; we expect calibration coverage closer to nominal on held-out regimes, with the gap concentrated where the uncertainty head is overconfident.

**vs. Structure-prediction models** — On a case requiring multi-hundred-nanosecond conformational transitions, a structure-prediction baseline produces a single static geometry because it has no temporal transition operator, missing the trajectory distribution entirely. Our method instead rolls out the frozen dual-track diffusion with gated force guidance, producing a trajectory whose temporal correlations and local geometry match the reference; we expect a clear advantage on time-dependent properties and parity only on equilibrium structural metrics.

**vs. CalGate-LQ without gating** — On the same out-of-regime subset, the ungated ablation reports the same certified quantile q* but applies force guidance at full weight, so any RMSD difference between the two isolates the gating term g_t rather than the calibration; we expect the gap to be concentrated where margin* < tau and to vanish where g_t stays near one.

**vs. CalGate-LQ with unweighted global q_alpha** — On a target whose residual scale exceeds every calibration system's, the unweighted quantile cannot adapt and issues a certificate without a density-ratio check; we expect the weighted construction with the w_min floor to abstain in exactly those cases and to show coverage closer to nominal on the remaining held-out regimes.

### What would falsify this idea

If the RMSD gain from gating is uniform across in-regime and out-of-regime subsets rather than concentrated where the classifier margin falls below tau, or if certified coverage on held-out regimes is no closer to nominal than the post-hoc uncertainty head's, or if the KS test rejects exchangeability of S_s across held-out regimes while the weighted quantile still fails to abstain below w_min, then the central claim—that regime-aware weighted split-conformal certification of the transition operator drives the improvement—is wrong.

## References

1. LQ-Molecule: Modeling all-atom biomolecular dynamics
