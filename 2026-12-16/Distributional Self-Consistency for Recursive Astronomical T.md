# Distributional Self-Consistency for Recursive Astronomical Transient Forecasting

## Motivation

AstroWM's recursive update-predict loop and two-timescale memory correct a deterministic latent state, so its next-hop and multi-hop self-consistency constraints regularize point trajectories rather than predictive distributions; consequently, forecast intervals and horizon agreement are uncalibrated under irregular, gappy Zwicky Transient Facility schedules. The sunspot Fourier-lag branch similarly reports point forecasts and RMSE without a calibrated uncertainty mechanism, showing that the field's shared bottleneck is not model capacity but the absence of a distributional observation model coupled to the recursive state. Because the latent correction and the consistency losses are structurally point-valued, adding an external calibration layer after forecasting cannot repair the mismatch between how the state is propagated and how uncertainty is evaluated.

## Key Insight

Treating the bounded memory as a deterministic map on a latent distribution, and making next-hop and multi-hop consistency constraints act on the propagated distribution rather than on a point state, yields predictive distributions whose calibration is an intrinsic property of the recursive loop instead of a post-hoc correction.

## Method

**What it is.** We introduce **DiSC-Astro** (Distributional Self-Consistent Astronomical forecasting), a probabilistic extension of AstroWM's recursive update-predict loop. Its inputs are an irregular observation history with elapsed-time and observing-configuration metadata plus an explicit missingness mask; its outputs are a calibrated predictive distribution over the next transient observation and over multi-hop future times, together with a bounded two-timescale memory that stores distributional summaries rather than point states.

**Load-bearing assumption (stated explicitly).** DiSC-Astro treats the recursive update-predict loop as a Markov transition on a diagonal-covariance Gaussian belief q(z_t) = N(mu_t, diag(sigma_t^2)), and treats the learned heteroscedastic Gaussian observation likelihood p(y_i | z_i, c_i, m_i) = N(y_i; H z_i, sigma_obs(c_i)^2) as the data-generating model. Under this assumption, Wasserstein-2 distance between propagated Gaussians is a valid surrogate for dynamical agreement and the predictive distribution is calibrated by construction of the loop. This assumption is not asserted as fact: it is tested directly (Section 'Assumption diagnostics' below) on ZTF data, and the method is reported as a moment-matched Gaussian approximation whose validity regime is the measured regime in which the Gaussian likelihood and Markov-belief assumptions hold.

**How it works.**

```pseudocode
# State: belief over latent state z, encoded as a diagonal-covariance Gaussian
# q(z_t) = N(mu_t, diag(sigma_t^2))  plus two-timescale memory M = (M_short, M_long)
# Latent dimension d_z = 32; observation dimension d_y = 1 (flux) or 2 (flux, flux_err)

function DiSC_Astro(history, taus, configs, masks):
    M_short, M_long = init_memory()          # bounded buffers, fixed capacity
    q = prior_belief()                        # N(mu_0, diag(sigma_0^2)), mu_0 = 0, sigma_0 = 1

    for each observation (y_i, tau_i, c_i, m_i) in history:   # tau_i = elapsed time
        # 1. Predict latent distribution forward by elapsed time
        q_pred = propagate(q, tau_i, c_i)     # linear-Gaussian transition, learned A(tau,c), Q(tau,c)
        #    A(tau,c) = MLP([tau, onehot(c)]) -> d_z x d_z (2 layers, hidden=128, GeLU)
        #    Q(tau,c) = softplus(MLP([tau, onehot(c)])) -> diag(d_z), floored at 1e-4

        # 2. Probabilistic observation model with missingness and noise
        #    p(y_i | z_i, c_i, m_i): Gaussian likelihood with learned heteroscedastic
        #    noise sigma_obs(c_i); if m_i = 0 (missing), likelihood is uniform (no update)
        #    sigma_obs(c) = softplus(MLP(onehot(c))) -> scalar, floored at 1e-3
        if m_i == 1:
            q_post = gaussian_update(q_pred, y_i, sigma_obs(c_i))
        else:
            q_post = q_pred                  # missing data inflates, never collapses, belief

        # 3. Reconfigure two-timescale bounded memory with distributional summaries
        M_short = push_recent(M_short, summarize(q_post))   # keep last K_short = 16 entries
        M_long  = consolidate(M_long, summarize(q_post))    # exponential summary, bounded dim
        #    summarize(q) = [mu (d_z), log sigma^2 (d_z)] in R^{2 d_z}
        #    M_long: EMA with decay 0.99 over the same 2 d_z summary vector

        # 4. Correct the predicted distribution using reconfigured memory
        q = correct(q_post, M_short, M_long, tau_i, c_i)
        #    correct: MLP([mu_post, log sigma^2_post, M_short_flat, M_long, tau_i, onehot(c_i)])
        #    -> (delta_mu, delta_log_sigma^2), 2 layers, hidden=256, GeLU; sigma^2 floored at 1e-4

    # 5. Multi-hop forecast: compose the same loop forward without observations
    forecasts = []
    q_f = q
    for h in 1..H:                            # H = 8 horizons
        q_f = propagate(q_f, tau_h, c_h)     # direct forecast at horizon h
        forecasts.append(q_f)

    # 6. Distributional self-consistency losses (training signal)
    #    next-hop: predicted q at t+1 matches observation-updated q at t+1
    #    multi-hop: direct q at t+h matches composed q at t+h
    L_next = wasserstein2(q_pred_next, q_post_next)
    L_multi = wasserstein2(q_direct_h, q_composed_h)
    L_nll = negative_log_likelihood(y, q, sigma_obs)
    L = L_nll + lambda_next * L_next + lambda_multi * L_multi
    return forecasts, L
```

Hyperparameters: memory capacities K_short = 16 and K_long = 1 exponential-summary vector (fixed small integers); lambda_next = 0.1 and lambda_multi = 0.1, tuned on a held-out validation split of ZTF schedules over the grid {0.01, 0.1, 1.0}; the observation-noise scale sigma_obs(c) is a learned function of observing configuration c; the transition parameters A(tau,c), Q(tau,c) are shared across horizons. Training: Adam, lr = 1e-3 with cosine decay, batch size 64 sequences, 100 epochs, gradient clipping at norm 1.0, early stopping on validation CRPS with patience 10. Parameter count: approximately 1.2M (transition MLPs ~0.4M, correction MLP ~0.6M, noise MLP ~0.01M, memory readout ~0.2M). Compute budget: approximately 40 GPU-hours on a single A100-40GB for the full training plus ablations (AstroWM reproduction ~8 GPU-hours, Gaussian belief loop ~12 GPU-hours, consistency losses ~8 GPU-hours, ablations ~12 GPU-hours).

**Assumption diagnostics (verification of the load-bearing assumption).** Three diagnostics are run on the ZTF training/validation split and reported alongside the main results, each stratified by gap length (short < 10 d, medium 10-30 d, long > 30 d) and by horizon h in {1, 2, 4, 8}. (i) Gaussian observation-noise goodness-of-fit: standardized residuals r_i = (y_i - H mu_i) / sqrt(H Sigma_i H^T + sigma_obs(c_i)^2) are tested with a Shapiro-Wilk test and a Kolmogorov-Smirnov test against N(0,1), and the fraction of |r_i| > 2 is reported; a rejection indicates Gaussian misspecification and the corresponding strata are flagged. (ii) Markov-belief check: lag-1 autocorrelation of the latent residuals (mu_{t+1} - A(tau,c) mu_t) is computed per stratum; a value significantly different from zero indicates the bounded memory is truncating long-range dependence. (iii) Memory-capacity sweep: K_short in {4, 8, 16, 32} and M_long decay in {0.9, 0.99, 0.999} are varied and CRPS plus coverage are reported, so that any consistency gain attributable to memory truncation is separated from genuine dynamical agreement. Calibration is reported as empirical coverage of 50%, 80%, and 95% central intervals, interval score at alpha = 0.1, and CRPS, all per gap-length and per-horizon stratum, so that 'intrinsic calibration' is demonstrated on held-out data rather than assumed.

**Why this design.** We chose a diagonal-covariance Gaussian belief over a full particle filter because the recursive loop must remain differentiable end-to-end for the distributional self-consistency losses, accepting the cost that multimodality in transient light curves is approximated by a single Gaussian per step; the assumption diagnostics above are the mechanism by which we detect when that approximation is invalid rather than assuming it holds. We chose Wasserstein-2 distance over KL divergence for the next-hop and multi-hop consistency terms because it is well-defined between Gaussians with different supports and penalizes mean and variance mismatches symmetrically, accepting the cost that it does not directly penalize tail shape beyond second moments, which is why coverage and interval score are reported as separate calibration checks. We chose to treat missing observations as a uniform likelihood (belief inflation) rather than imputing values because ZTF gaps are informative about observing schedules, accepting the cost that long gaps widen predictive intervals and can reduce sharpness. We chose to store distributional summaries (mean and variance) in the bounded memory rather than raw states because the memory must remain bounded as history grows, accepting the cost that higher-order temporal structure is compressed, which the memory-capacity sweep quantifies. This is not a variant of AstroWM: AstroWM propagates and corrects a deterministic latent state and enforces point-state consistency, whereas DiSC-Astro makes the belief distribution itself the object of propagation, correction, and consistency, so calibration is produced by the same loop that produces forecasts rather than by a separate post-hoc calibrator.

**Why it measures what we claim.** The predictive-distribution calibration (coverage, CRPS, interval score) measures calibrated uncertainty under irregular sampling because the Gaussian observation model with learned heteroscedastic noise and uniform missing-data likelihood is assumed to be the true data-generating likelihood; this assumption fails when transient light curves exhibit heavy-tailed or multimodal noise (e.g., blended sources), in which case coverage reflects Gaussian misspecification rather than genuine uncertainty, and the Shapiro-Wilk and KS residual tests plus the per-stratum coverage table are the diagnostics that expose this failure. The Wasserstein-2 next-hop and multi-hop consistency terms measure distributional self-consistency because the recursive update-predict loop is assumed to be a Markov transition on the belief state; this assumption fails when the bounded memory cannot retain long-range dependencies, in which case consistency reflects memory truncation rather than true dynamical agreement, and the latent-residual autocorrelation and memory-capacity sweep are the diagnostics that expose this failure. The negative log-likelihood term measures predictive sharpness-and-accuracy jointly because the observation model is assumed correctly specified; this assumption fails under distribution shift across non-stationary horizons, in which case NLL reflects shift rather than model quality, and per-horizon NLL is reported separately from CRPS so the two can be compared.

## Contribution

['DiSC-Astro, a probabilistic recursive update-predict framework that propagates a latent belief distribution through a two-timescale bounded memory and replaces point-state next-hop and multi-hop self-consistency with distributional Wasserstein-2 consistency constraints under an explicit missing-data and heteroscedastic observation-noise likelihood.', 'A design principle showing that calibrated predictive distributions in recursive astronomical forecasting can be produced intrinsically by the update-predict loop rather than by post-hoc calibration, with missingness handled as belief inflation rather than imputation.', 'A Zwicky Transient Facility evaluation protocol for calibration under irregular, gappy schedules and non-stationary horizons, reporting coverage, CRPS, and interval score across horizon lengths.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | ZTF transient benchmark | Same four tasks as AstroWM; irregular schedules. |
| Dataset | Kepler/TESS light curves | Tests distributional self-consistency beyond ZTF transients. |
| Dataset | Solar cycle sunspot series (1749-2022) | Tests the Fourier-lag branch's point-forecast bottleneck. |
| Primary metric | CRPS | Scores full predictive distribution; calibration plus sharpness. |
| Secondary metrics | 50/80/95% coverage, interval score (alpha=0.1), NLL | Calibration and sharpness reported per gap-length and horizon stratum. |
| Baseline | AstroWM | Deterministic recursive world model; tests uncertainty sub-claim. |
| Baseline | Gaussian-process regressor | Classic probabilistic irregular-series baseline; tests calibration. |
| Baseline | Random Forest | Strong point forecaster; tests distributional gain. |
| Baseline | Sunspot Fourier-lag Random Forest (start year 1915) | Point-forecast RMSE baseline on solar cycle data. |
| Ablation-of-ours | DiSC-Astro without W2 consistency | Isolates self-consistency contribution. |
| Ablation-of-ours | DiSC-Astro with K_short in {4, 8, 16, 32} | Tests the Markov-belief assumption under memory truncation. |
| Diagnostic | Gaussian residual goodness-of-fit (Shapiro-Wilk, KS) | Tests the Gaussian observation-likelihood assumption directly. |
| Diagnostic | Latent-residual lag-1 autocorrelation | Tests the Markov-belief assumption directly. |

### Why this setup validates the claim

The design ties each baseline to one sub-claim of the central argument, that making the belief distribution the object of propagation, correction, and consistency yields better-calibrated forecasts under irregular ZTF sampling. AstroWM tests the claim that distributional state and distributional consistency beat deterministic latent propagation; the Gaussian-process regressor tests whether our recursive distributional loop adds value over a standard probabilistic model for irregular series; the Random Forest tests whether the gain is genuinely distributional rather than point-accuracy in disguise. The ablation removes the Wasserstein-2 next-hop and multi-hop terms, so any advantage that survives without them is attributable to the Gaussian belief and missingness handling, while any advantage lost isolates the consistency mechanism. CRPS is the right primary metric because it is a proper score on the full predictive distribution: a method that only sharpens means without improving variance cannot score well, and a method that only widens intervals without improving location is penalized. The two additional datasets test whether the distributional self-consistency principle generalizes beyond ZTF transients, and the two assumption diagnostics plus the memory-capacity sweep test the load-bearing Gaussian and Markov assumptions directly rather than assuming them, so the claim that calibration is intrinsic to the loop is falsifiable on held-out data. Together these choices make the claim falsifiable on the exact axis it asserts.

### Expected outcome and causal chain

**vs. AstroWM** — On a case where a long ZTF gap precedes a transient rise, AstroWM's deterministic latent state is corrected only by point observations and cannot express that the gap should widen uncertainty, so it emits a confident point forecast that is often wrong after the gap. Our method instead propagates a Gaussian belief, treats the missing observation as a uniform likelihood that inflates variance, and corrects the distribution using distributional memory, so the forecast widens appropriately and recenters as new observations arrive. We expect a noticeable CRPS gap concentrated on long-gap and multi-hop horizons, with near parity on dense, regularly sampled stretches.

**vs. Gaussian-process regressor** — On a case where observing configuration changes between visits, a stationary GP kernel smooths across the configuration switch and produces overconfident, miscentered predictions because its noise and length-scale do not condition on configuration. Our method learns a heteroscedastic observation noise sigma_obs(c) and configuration-conditioned transitions A(tau,c), Q(tau,c), so the belief responds to the measurement regime rather than averaging over it. We expect our advantage to appear specifically on configuration-shift subsets and on interval coverage, while the GP remains competitive on homogeneous-configuration sequences.

**vs. Random Forest** — On a case where the history is sparse and irregular, a Random Forest trained on lagged attributes produces a point prediction with no calibrated spread, so its intervals are either fixed-width or absent and it cannot distinguish a well-observed from a poorly-observed horizon. Our method carries variance through the recursive loop and enforces multi-hop consistency, so its predictive distribution narrows with evidence and widens with elapsed time. We expect comparable point accuracy but a clear CRPS and coverage advantage for our method, largest at longer horizons where the forest's lack of uncertainty reasoning is most exposed.

**vs. Sunspot Fourier-lag Random Forest (start year 1915)** — On the solar cycle series, the Fourier-lag Random Forest reports a point forecast (cycle 25 maximum of 90 sunspots in 2025 March) with RMSE 9.59 sunspots on cycle 24 and no calibrated uncertainty, so it cannot express how the forecast interval widens with the forecast horizon. Our method applied to the same series propagates a Gaussian belief through the recursive loop and reports coverage and interval score per horizon, so its predictive distribution widens with elapsed time and narrows as new sunspot counts arrive. We expect comparable point RMSE but a clear CRPS and coverage advantage, largest at multi-year horizons where the point forecaster's lack of uncertainty reasoning is most exposed.

**Assumption diagnostics** — We expect the Shapiro-Wilk and KS tests on standardized residuals to reject Gaussianity in the long-gap and blended-source strata, and the latent-residual lag-1 autocorrelation to be significantly non-zero when K_short is small; in those strata we expect coverage to deviate from nominal and CRPS to degrade, which is the measured evidence that the Gaussian and Markov assumptions have a bounded validity regime. We expect the memory-capacity sweep to show CRPS improving with K_short up to 16 and saturating thereafter, separating memory-truncation effects from genuine dynamical agreement.

### What would falsify this idea

If our CRPS gain over AstroWM is uniform across dense and long-gap subsets rather than concentrated where missingness and multi-hop horizons occur, or if removing the Wasserstein-2 consistency terms leaves performance unchanged, then the claimed distributional and self-consistency mechanisms are not what produce the result and the central claim is wrong. Likewise, if the assumption diagnostics reject Gaussianity and Markovness in the strata where our CRPS gain is largest, then the gain reflects misspecification rather than intrinsic calibration, and the Gaussian belief must be reported as a moment-matched approximation with a stated validity regime.

## References

1. AstroWM: Recursive World Modeling for Astronomical Transient Forecasting
