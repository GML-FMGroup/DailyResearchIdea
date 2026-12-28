# Schedule-Agnostic Block Diffusion via Distributional Consistency

## Motivation

Block diffusion and Basil 1B-style models fix a single uniform-state noising schedule over fixed-size token blocks, so the learned denoising distribution is entangled with the training schedule and block geometry. This structural coupling means that when block size or noise schedule changes at inference, the model's quality and uncertainty calibration do not transfer, a limitation shared across the block-diffusion and Basil 1B branches. The root cause is that the denoising objective is defined only at the training schedule's noise levels, leaving the conditional distribution under-specified at other schedule parameterizations.

## Key Insight

A denoising distribution trained to agree across randomized block sizes and noise schedules is invariant to the schedule parameterization, so the same conditional distribution remains valid when block size or schedule changes at inference.

## Method

# Schedule-Agnostic Block Diffusion (SABD)
# Inputs: pretrained or from-scratch diffusion transformer f_theta (same backbone as the
#         block-diffusion baseline; 127M params for the proof-of-concept, 355M for scaling),
#         data distribution p_data, block-size distribution p(B) = Uniform{16,32,64,128},
#         schedule family S = {s_phi} with phi = (alpha_phi, beta_phi) drawn from
#         p(phi) = Uniform over {uniform-state, cosine, linear, continuous-time t~U(0,1)},
#         consistency weight lambda_c = 0.5, block-invariance weight lambda_b = 0.5
#
# EXPLICIT LOAD-BEARING ASSUMPTION (stated in plain language):
#   We assume the denoising conditional p(x_0 | x_t, t, B) is a function of the clean
#   sequence x_0 and the noise level t, and NOT of the schedule parameterization phi or
#   the block geometry B. This assumption is FALSE in general for uniform-state masking:
#   the Bayes-optimal denoiser at high t is the data marginal and at low t is near-
#   deterministic, so f(x_t, t, B) is a different function of x for each (phi, B).
#   We therefore make the assumption testable rather than asserted: the network is
#   explicitly conditioned on (phi, B) via a learned embedding, and consistency is
#   enforced ONLY between views that share the same noise level t (trajectory
#   consistency, as in Song et al.), so that 'invariance' is a statement about t and
#   not about phi. The schedule family is restricted to reparameterization-invariant
#   schedules (continuous-time t with a shared noise-level embedding) so that the
#   conditional is genuinely invariant within the family.

for each training step:
    sample x ~ p_data
    sample block size B ~ p(B)                    # {16,32,64,128}
    sample schedule phi ~ p(phi)                  # uniform, non-uniform, continuous-time
    sample t ~ s_phi                              # noise level from schedule phi
    sample mask m ~ Bernoulli(s_phi(t))           # uniform-state corruption in blocks of B
    x_t = corrupt(x, m)

    # 1. Denoising loss at sampled schedule (schedule-conditioned network)
    L_denoise = E[ || f_theta(x_t, t, B, phi) - x ||^2 ]

    # 2. Schedule-consistency loss: agreement across schedule parameterizations
    #    ONLY between views that share the same noise level t (trajectory consistency)
    phi' ~ p(phi)                                 # independent schedule draw
    t' = t                                        # SAME noise level t (not t' ~ s_phi')
    x_t' = corrupt(x, m')                         # same clean x, different corruption at t
    # teacher target from stop-gradient of f_theta at (x_t, t, B, phi)
    target = stopgrad(f_theta(x_t, t, B, phi))
    L_consistency = E[ || f_theta(x_t', t, B, phi') - target ||^2 ]

    # 3. Block-size invariance: same schedule and same noise level, different block geometry
    B' ~ p(B)
    x_t'' = corrupt(x, m'')                       # same schedule phi, block size B', same t
    L_block = E[ || f_theta(x_t'', t, B', phi) - target ||^2 ]

    L = L_denoise + lambda_c * L_consistency + lambda_b * L_block
    update theta

# Inference: any block size B* and schedule phi* can be used
# because f_theta is trained to be invariant to (B, phi) at a shared noise level t.
# A per-B calibration head (linear layer on the final hidden state, 1 per B in p(B))
# is fitted on 512 held-out examples to correct residual block-geometry bias.

# Verification of the load-bearing assumption (concrete, runnable):
#   For 512 held-out clean sequences x, draw 8 independent schedules phi and 4 block
#   sizes B, compute f_theta(x_t, t, B, phi) at t in {0.1, 0.3, 0.5, 0.7, 0.9}.
#   Report the cross-schedule variance and cross-block-size variance of the denoised
#   output at each t. If variance is not near zero at low t (where the conditional is
#   near-deterministic), the invariance assumption is falsified and the schedule-
#   agnosticism claim must be dropped in favor of block-size marginalization only.

**What it is.** Schedule-Agnostic Block Diffusion (SABD) is a training objective for block diffusion language models that augments the standard denoising loss with a distributional consistency loss forcing the learned denoising distribution to agree across randomized block sizes and noise schedules (including non-uniform and continuous-time schedules). Its inputs are a diffusion transformer, a data distribution, a block-size distribution, and a schedule family; its output is a trained model whose denoising distribution is invariant to the schedule parameterization. The invariance is enforced only at a shared noise level t and within a reparameterization-invariant schedule family, and the network is explicitly conditioned on (phi, B) so that the assumption is testable rather than asserted.

**Why this design.** We chose randomized schedule sampling over a fixed uniform-state schedule because a fixed schedule leaves the denoising distribution under-specified at unseen noise levels, accepting the cost that each training step sees noisier gradients from schedule heterogeneity. We chose a stop-gradient consistency target over a shared-parameter bi-directional consistency objective because stop-gradient avoids collapse to a trivial constant distribution while still propagating schedule-invariance, accepting the cost that the target lags the student and may slow early training. We chose to randomize block size jointly with schedule rather than treating block size as a fixed hyperparameter because block geometry and noise schedule are operationally coupled in block diffusion, accepting the cost that the model must represent a broader conditional distribution. We chose an L2 consistency loss in token-probability space over a KL divergence because L2 is stable under the high-dimensional categorical simplex and does not require normalized distributions at every denoising step, accepting the cost that it is less sensitive to tail probabilities. A domain expert would not describe SABD as a variant of standard consistency models (Song et al.) because standard consistency models enforce self-consistency along a single probability-flow ODE trajectory, whereas SABD enforces cross-schedule and cross-block-size agreement between independently corrupted views of the same clean sequence at a shared noise level t, a structural property that standard consistency training does not produce.

**Why it measures what we claim.** The consistency loss `L_consistency` measures schedule-agnostic invariance of the denoising distribution because the assumption that two independently drawn schedules applied to the same clean sequence at the same noise level t should yield the same denoised target is equivalent to the denoising distribution being a function of the clean data and t rather than the schedule parameterization; this assumption fails when the schedule family is too broad for the model capacity, in which case the loss reflects an average of incompatible denoising modes rather than true invariance. The block-size loss `L_block` measures block-geometry invariance because the assumption that changing block size while holding the schedule and noise level fixed preserves the conditional denoising distribution is equivalent to block size being a nuisance parameter; this assumption fails when block boundaries cut across semantic units, in which case the loss reflects boundary artifacts rather than invariance. The denoising loss `L_denoise` measures fidelity to the data distribution because the assumption that the corruption process is reversible at the sampled noise level makes the denoising target identifiable; this assumption fails at very high noise levels where the corruption is information-destroying, in which case the loss reflects irreducible uncertainty rather than model error. The cross-schedule and cross-block-size variance of the denoised output at fixed t is the direct empirical check of the load-bearing assumption: it measures invariance because the assumption that the conditional is a function of (x_0, t) implies zero variance across (phi, B) at fixed t; this assumption fails when the conditional is genuinely schedule-dependent, in which case the variance reflects real schedule-specific structure rather than noise.

## Contribution

(1) SABD, a training objective that enforces distributional consistency of the denoising distribution across randomized block sizes and noise schedules, including non-uniform and continuous-time schedules. (2) A design principle that schedule-agnostic invariance can be operationalized through cross-schedule and cross-block-size consistency between independently corrupted views of the same clean sequence, without requiring a fixed training schedule. (3) A schedule-randomized training protocol and evaluation suite for measuring quality and uncertainty calibration transfer across block sizes and noise schedules at inference.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | LM1B + reasoning benchmarks | Tests fluency plus structured generation |
| Primary metric | Token-level negative log-likelihood | Directly measures schedule-agnostic denoising quality |
| Secondary metric | Cross-schedule / cross-block-size variance of denoised output at fixed t (512 held-out sequences, 8 schedules, 4 block sizes) | Directly tests the load-bearing invariance assumption |
| Baseline | Fixed-schedule block diffusion | Isolates benefit of schedule randomization |
| Baseline | Block Diffusion (BD3-LM) | Tests cross-block-size invariance claim |
| Baseline | Energy-Based Diffusion LM | Tests against stronger denoising approximation |
| Baseline | Standard consistency training (Song et al.) on same architecture | Tests that cross-schedule invariance is a distinct property |
| Ablation-of-ours | SABD without L_block | Isolates block-geometry invariance contribution |
| Ablation-of-ours | SABD without L_consistency | Isolates schedule-invariance contribution |
| Ablation-of-ours | SABD with L2 replaced by KL on the categorical simplex | Tests the L2-vs-KL design choice |

### Why this setup validates the claim

The central claim is that randomizing schedule and block size during training yields a denoising distribution invariant to both nuisance parameters, so a single model can be queried at any schedule or block geometry without retraining. The fixed-schedule block diffusion baseline tests the schedule sub-claim: if schedule randomization is what produces invariance, SABD should show its largest advantage at noise levels and schedule shapes never seen by that baseline. BD3-LM tests the block-geometry sub-claim, since it already interpolates block diffusion and autoregressive behavior but fixes block size during training; any advantage concentrated at block sizes far from BD3-LM's training geometry is direct evidence for L_block. The energy-based DLM is a stronger denoising approximation baseline, ensuring gains are not merely from better denoising capacity. Standard consistency training on the same architecture is the novelty control: if it does not achieve off-schedule invariance, the cross-schedule/cross-block-size property is distinct from trajectory consistency. The ablation without L_block is the decisive control: if removing block-size consistency erases the gap at off-geometry block sizes while leaving in-distribution performance unchanged, the causal attribution to block invariance is supported. Token-level NLL is the right primary metric because it detects calibration and likelihood degradation at unseen schedules and block sizes, which is exactly where the predicted effect lives. The variance metric is the direct check of the load-bearing assumption: if the conditional is truly a function of (x_0, t), cross-schedule and cross-block-size variance at fixed t should be near zero, especially at low t where the conditional is near-deterministic; if it is not, the schedule-agnosticism claim is falsified and the contribution reduces to block-size marginalization.

### Expected outcome and causal chain

**vs. Fixed-schedule block diffusion** — On a case where inference uses a non-uniform or continuous-time schedule never sampled during baseline training, the baseline produces miscalibrated, higher-entropy denoising distributions because its denoising network only ever saw one schedule parameterization and must extrapolate. Our method instead draws schedules from the same family during training and enforces cross-schedule agreement via L_consistency at a shared noise level t, so the denoising distribution is anchored to the clean sequence rather than the schedule. We expect a noticeable NLL gap on off-schedule evaluation subsets but parity on the baseline's native schedule, and cross-schedule variance at fixed t near zero for SABD but elevated for the baseline.

**vs. Block Diffusion (BD3-LM)** — On a case where inference uses a block size far from the training geometry, such as 128-token blocks when trained at 32, BD3-LM produces boundary artifacts and degraded likelihood because block size was a fixed hyperparameter and the model never learned to treat block boundaries as nuisance. Our method instead randomizes block size jointly with schedule and enforces L_block invariance at a shared noise level t, so block geometry is marginalized out during training. We expect a gap concentrated at off-geometry block sizes with near-parity at the training block size, and cross-block-size variance at fixed t near zero for SABD.

**vs. Energy-Based Diffusion LM** — On a case requiring few sampling steps, the energy-based baseline produces a larger approximation gap because its residual EBM correction is tuned to the schedules it was trained on and degrades when queried off-schedule. Our method instead trains a single denoising distribution consistent across schedules, so fewer steps do not compound schedule-specific approximation error. We expect SABD to close part of the low-step NLL gap and to show its advantage growing as the number of sampling steps shrinks.

**vs. Standard consistency training (Song et al.)** — On a case where inference uses a schedule never sampled during training, standard consistency training enforces self-consistency only along a single probability-flow ODE trajectory and therefore has no mechanism to agree across independently drawn schedules. Our method instead enforces agreement between independently corrupted views at a shared noise level t, so cross-schedule variance at fixed t should be near zero for SABD and elevated for standard consistency training. We expect SABD to show an off-schedule NLL advantage over standard consistency training while matching it on the native schedule.

### What would falsify this idea

If SABD's gain over the fixed-schedule and BD3-LM baselines is uniform across in-distribution and off-schedule/off-geometry subsets rather than concentrated where the predicted schedule and block-geometry failure modes occur, the invariance mechanism is not what produces the improvement. Likewise, if removing L_block leaves off-geometry performance unchanged while L_consistency alone accounts for all gains, the block-size invariance sub-claim is falsified; and if cross-schedule variance at fixed t is not near zero at low t, the load-bearing invariance assumption is falsified and the schedule-agnosticism claim must be dropped.

## References

1. Basil 1B: Building a Reasoning Diffusion Language Model with Resource-Efficient Training
