# Phase-Coherent Lag Contrast for Identifiable Repetitive Action Counting

## Motivation

Repetitive action counting methods treat a periodicity descriptor as a sufficient statistic for repetition, so any descriptor that peaks at a single lag is read as evidence of a cycle. DiffRAC inherits exactly this framing: its lag-response summary (learned lag features, periodogram, period templates) forms a cycle-length posterior from affinities averaged along temporal lags, and the abstract itself concedes that a pose can recur within a single cycle and that pauses or static backgrounds produce high similarity without any repetition — yet nothing in the descriptor pipeline distinguishes these cases before the posterior is formed. CountLLM's periodicity-based structured text template exhibits the same structural assumption at the prompt level: periodicity is described, not tested for cross-cycle coherence. The shared unmet requirement is an identifiability condition that separates intra-cycle self-similarity from genuine cross-cycle repetition at the descriptor level.

## Key Insight

True repetition is the only explanation of a lag-response profile that is jointly phase-coherent across two or more consecutive lag periods, because intra-cycle pose recurrence and static-background similarity produce a response at an isolated lag whose phase does not advance coherently into the next period.

## Method

**What it is.** PAC-Lag (Phase-coherent Autocorrelation Contrast on Lag responses) is a drop-in replacement for DiffRAC's cycle-length posterior construction. Its inputs are the multi-layer query-key attention affinities already extracted by the frozen LoRA-adapted Wan diffusion transformer, averaged along temporal lags into a lag-response profile r(τ) for a video window; its output is a periodicity posterior over cycle length that is conditioned on an explicit identifiability score, which then feeds DiffRAC's existing query-based decoder for activity and frequency.

**How it works.**

```pseudocode
INPUT: window clip x; frozen Wan+LoRA encoder E
OUTPUT: identifiable cycle-length posterior P(T | x)

1. For each denoiser layer l in selected layers L (|L| = 4):
     A_l(t, t+tau) = mean over heads of query-key affinity
     r_l(tau) = mean over t of A_l(t, t+tau)          # lag response
   r(tau) = mean over l of r_l(tau)                   # profile, tau in [1, tau_max]

2. Candidate periods: local maxima of r(tau) with prominence > theta_p (theta_p = 0.1 * max r)
   For each candidate T:
     # Phase-coherence contrast across consecutive periods
     s_k = r(k*T) for k = 1, 2, 3                # responses at successive multiples
     phi_k = angle of the complex lag response r_c(k*T)   # phase from real+imag lag corr
     coherence = |sum_{k=1..3} exp(i * (phi_k - k * phi_1))| / 3
     # Contrast against intra-cycle self-similarity
     intra = max over tau in (0, T) of r(tau)      # strongest non-periodic peak inside cycle
     contrast = (s_1 - intra) / (s_1 + intra + eps)
     # Identifiability score
     I(T) = coherence * sigmoid(alpha * contrast)  # alpha = 5.0

3. Posterior over T:
     P(T | x) ∝ softmax_T( beta * I(T) * r(T) )    # beta = 3.0
     Reject window as non-periodic if max_T I(T) < tau_I (tau_I = 0.35)

4. Pass P(T | x) to DiffRAC's query-based decoder -> (activity, frequency) -> local rate
   Integrate rates across overlapping windows via coverage normalization.
```

**Explicit assumption A (load-bearing).** The phase-coherence term `coherence` assumes that the phase of the complex query-key attention lag response r_c(k*T) advances linearly with lag index k for genuine periodic motion, so that phi_k - k*phi_1 stays near zero across k = 1,2,3. This is an assumption about the frozen diffusion encoder: it assumes that cross-frame attention preserves motion phase linearly across lags. The assumption fails under quasi-periodic speed drift (variable tempo) or attention aliasing at motion boundaries, in which case `coherence` reflects tempo stability rather than presence of repetition. We therefore treat `coherence` as a tempo-stability detector and do not claim it is a physical oscillator phase. To bound the impact of this assumption, we calibrate `tau_I` on a held-out validation split (see experiment) and report the empirical distribution of phi_k - k*phi_1 on labeled genuine-period versus intra-cycle-recurrence windows; if the distributions overlap substantially, the coherence term is demoted to an ablation and only the intra-cycle contrast term is used as a necessary condition.

**Why this design.** We chose a phase-coherence term over a second learned lag-feature head because the failure mode DiffRAC describes — a pose recurring inside one cycle, or a static background — is a *structural* ambiguity in r(tau) that a learned head trained on the same r(tau) cannot resolve without additional signal, accepting the cost that we must extract complex-valued lag responses (real and imaginary correlation) rather than magnitudes alone. We chose an explicit intra-cycle contrast term (s_1 versus the strongest sub-period peak) over simply thresholding r(T) because a high peak at T can be produced by intra-cycle similarity, and the contrast makes the two hypotheses compete on the same scale, accepting the cost of one extra hyperparameter (alpha) that must be set per encoder. We chose a hard identifiability gate (tau_I) that can reject a window as non-periodic over always emitting a posterior because the downstream coverage normalization in DiffRAC assumes every window contributes a rate, and a spurious cycle length corrupts the timeline average, accepting the cost that genuinely slow or occluded repetitions may be dropped. Unlike DiffRAC's periodogram-and-lag-feature summarization, which treats the lag profile as a sufficient statistic, and unlike CountLLM's periodicity text template, which describes rather than tests periodicity, PAC-Lag makes cross-cycle coherence a necessary condition for a cycle length to enter the posterior; a domain expert would recognize this as an identifiability constraint on the descriptor, not as a variant of either prior method.

**Why it measures what we claim.** The phase-coherence quantity `coherence` measures cross-cycle repetition rather than intra-cycle recurrence because it assumes that a genuine periodic motion advances its attention-affinity phase linearly with lag index k, so that phi_k - k*phi_1 stays near zero across k = 1,2,3; this assumption fails when the motion is quasi-periodic with drifting speed, in which case coherence reflects phase jitter rather than absence of repetition. The intra-cycle contrast `contrast` measures the separation of cross-cycle from intra-cycle similarity because it assumes the strongest sub-period response is a proxy for pose recurrence or background self-similarity; this assumption fails when a true half-period harmonic exists, in which case contrast under-rewards a valid period. The identifiability gate `tau_I` measures whether the descriptor is a sufficient statistic for repetition because it assumes that windows failing the coherence-and-contrast test contain no countable cycles; this assumption fails for very fast repetitions truncated by the window, in which case the gate reflects window length rather than absence of action.

## Contribution

['A phase-coherent, identifiability-constrained periodicity descriptor (PAC-Lag) that augments multi-layer diffusion lag responses with a cross-period phase-coherence test and an intra-cycle similarity contrast, producing a cycle-length posterior that is only formed when repetition is identifiable.', 'A design principle establishing that cross-cycle phase progression, not peak lag-response magnitude, is the discriminating signal between genuine repetition and intra-cycle pose recurrence or static-background similarity in video-diffusion attention affinities.', "An explicit non-periodicity rejection gate integrated with DiffRAC's coverage-normalized timeline integration, providing a principled mechanism for excluding windows whose lag profiles are ambiguous."]

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | Repetitive action counting benchmarks (e.g. UCFRep / Countix-style) | Standard RAC sets with intra-cycle pose recurrence |
| Primary metric | Off-by-one counting accuracy (MAE) | Directly reflects cycle-length posterior quality |
| Baseline | DiffRAC (frozen encoder + periodogram/lag features) | Tests whether coherence adds over lag-magnitude summarization |
| Baseline | CountLLM (LLM periodicity prompt) | Tests whether explicit coherence test beats descriptive prompting |
| Baseline | Magnitude-only posterior (no phase/contrast) | Isolates the contribution of the identifiability terms |
| Baseline | Classical autocorrelation-peak-ratio | Tests whether PAC-Lag is reducible to standard periodicity estimators |
| Baseline | Learned lag-feature head trained on r(tau) | Tests whether a learned head on the same profile matches PAC-Lag |
| Ablation-of-ours | PAC-Lag without the tau_I gate | Tests whether the gate helps or harms coverage |
| Ablation-of-ours | PAC-Lag with coherence term only (no contrast) | Isolates the phase-coherence contribution |
| Ablation-of-ours | PAC-Lag with contrast term only (no coherence) | Isolates the intra-cycle contrast contribution |
| Diagnostic | Empirical distribution of phi_k - k*phi_1 on labeled genuine-period vs. intra-cycle-recurrence windows | Verifies the linear-phase assumption before relying on it |
| Transfer | Plug PAC-Lag identifiability score into a regression-network counter (e.g. a standard RAC regression backbone) | Tests whether the constraint is general rather than DiffRAC-specific |
| Hyperparameter sweep | alpha in {1, 2, 5, 10}, beta in {1, 3, 5}, tau_I in {0.2, 0.35, 0.5} on held-out validation split | Bounds per-encoder tuning cost and reports sensitivity curves |

### Why this setup validates the claim

The central claim is that cross-cycle phase coherence plus intra-cycle contrast is a better identifiability constraint on the lag profile than DiffRAC's magnitude-based periodogram summarization, and that this improves the cycle-length posterior that feeds counting. The dataset must contain the specific ambiguity DiffRAC describes — poses recurring within a single cycle and static/self-similar backgrounds — so that the failure mode is actually present and countable. DiffRAC is the right primary baseline because it shares our encoder and decoder, so any gap isolates the posterior construction rather than representational capacity. CountLLM tests the complementary claim that an explicit coherence test beats a descriptive periodicity template. The magnitude-only baseline and the no-gate ablation decompose our gain into the coherence/contrast terms versus the hard rejection term. The classical autocorrelation-peak-ratio and learned lag-feature head baselines test whether PAC-Lag's gain is reducible to standard periodicity estimators or a learned head on the same r(tau). The transfer experiment tests whether the identifiability score generalizes beyond DiffRAC. The diagnostic experiment measures the empirical distribution of phi_k - k*phi_1 on labeled genuine-period versus intra-cycle-recurrence windows to verify the linear-phase assumption before relying on it. Counting MAE is the right metric because a corrupted cycle length propagates directly into a wrong rate, so the predicted effect should appear as an error reduction concentrated on ambiguous windows rather than uniformly.

### Expected outcome and causal chain

**vs. DiffRAC** — On a clip where a pose recurs mid-cycle (e.g. a squat's bottom position appearing twice per rep) or a static background yields high self-similarity, DiffRAC's periodogram-and-lag-feature summarization treats the lag profile as sufficient and admits a spurious short cycle length, inflating the local rate. Our method instead requires phase to advance linearly across k=1,2,3 and penalizes the strongest sub-period peak via contrast, so the spurious period fails the identifiability score and is rejected or down-weighted. We expect a noticeable MAE gap on the ambiguous/static-background subset but near parity on clean, fast, well-separated repetitions.

**vs. CountLLM** — On an out-of-domain action whose periodicity is verbally describable but whose visual phase drifts (e.g. an unfamiliar exercise with irregular tempo), CountLLM's periodicity text template describes rather than tests repetition, so it can output a plausible count without verifying cross-cycle structure. Our method instead computes coherence directly from the encoder's complex lag responses, making cross-cycle consistency a necessary condition, so drifting-but-genuine periods still pass while descriptive false positives do not. We expect our advantage to concentrate on novel/out-of-domain actions where the template's descriptive prior is weakest.

**vs. Magnitude-only posterior** — On a window with a strong intra-cycle peak rivaling the true period, the magnitude-only posterior assigns high mass to the wrong cycle length because it never compares cross-cycle against intra-cycle responses. Our method instead makes the two hypotheses compete on the same scale via contrast, so the true period dominates. We expect the ablation gap to be largest precisely on windows with prominent sub-period peaks and small elsewhere, confirming the contrast term is doing the work.

**vs. Classical autocorrelation-peak-ratio** — On a window with a strong intra-cycle peak, the classical autocorrelation-peak-ratio baseline may also assign high mass to the wrong cycle length because it relies on peak ratios without phase coherence. Our method adds phase coherence and intra-cycle contrast, so we expect a gap on ambiguous windows, confirming that PAC-Lag is not reducible to standard periodicity estimators.

**vs. Learned lag-feature head** — A learned lag-feature head trained on the same r(tau) may overfit to the training distribution and fail on out-of-domain actions. Our method uses an explicit identifiability score, so we expect better generalization on novel actions, confirming that the structural constraint adds value beyond a learned head.

**vs. PAC-Lag without the tau_I gate** — Removing the gate may increase coverage but also admit spurious cycles, leading to higher MAE on ambiguous windows. We expect the gate to improve overall MAE, especially on windows with static backgrounds or intra-cycle recurrence.

**vs. PAC-Lag with coherence only** — Without the contrast term, the coherence term alone may still admit spurious cycles when intra-cycle similarity is high. We expect the full model to outperform this ablation on windows with prominent sub-period peaks.

**vs. PAC-Lag with contrast only** — Without the coherence term, the contrast term alone may fail to reject tempo-drifting but genuine repetitions. We expect the full model to outperform this ablation on windows with quasi-periodic speed drift.

**Diagnostic** — We expect the empirical distribution of phi_k - k*phi_1 to be concentrated near zero for genuine-period windows and more dispersed for intra-cycle-recurrence windows, supporting the linear-phase assumption. If the distributions overlap substantially, the coherence term will be demoted to an ablation.

**Transfer** — We expect the ambiguity-subset gain to persist when the identifiability score is plugged into a regression-network counter, establishing the constraint as general rather than DiffRAC-specific.

### What would falsify this idea

If the gain over DiffRAC were uniform across all subsets rather than concentrated on windows with intra-cycle recurrence or static backgrounds, the coherence-and-contrast mechanism would not be the cause. Likewise, if removing the tau_I gate improved counting accuracy, the identifiability gate would be harming rather than helping.

## References

1. DiffRAC: Repetitive Action Counting with Video Diffusion Motion Priors
