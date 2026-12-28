# Layerwise Angular Equilibrium Control for Orthogonalized Matrix Optimizers

## Motivation

Angle-Scheduled Muon (ASM) enforces one prescribed update-norm-to-weight-norm fraction across every weight matrix, while the Rotational Equilibrium analysis shows that weight decay balances learning only when angular updates are homogeneous across layers and neurons; neither work tests whether that homogeneity actually holds during training. The structural failure is that a global angular fraction conflates the optimizer's directional geometry with the layer-specific decay drift, so layers whose weight vectors rotate at different rates cannot be independently brought to the equilibrium that makes weight decay beneficial. This leaves the central equilibrium condition unverified and makes the interaction between explicit angular control and the weight decay it replaces causally unattributed.

## Key Insight

Per-layer angular equilibrium is a local fixed-point condition on each matrix's measured rotation-to-decay ratio, so a controller that sets each layer's angular step from its own rotational statistics can enforce the cross-layer homogeneity that a single global fraction structurally cannot.

## Method

**What it is.** Layerwise Angular Equilibrium Control (LAEC) is a drop-in wrapper around Muon's orthogonalized update direction. For every weight matrix W_l it outputs an update U_l = alpha_l * O_l, where O_l is Muon's orthogonalized direction and alpha_l is a per-layer angular step chosen so that the layer's measured angular step matches a target rotation-to-decay equilibrium ratio rho*_l. Its inputs are the current weight matrix, the orthogonalized update, and a short window of per-layer weight-vector angle statistics; its outputs are the scaled update and a per-layer equilibrium residual used for diagnostics and optional decay scheduling.

**Load-bearing assumption (stated explicitly).** The controller treats the per-layer measured rotation-to-decay ratio ratio_l = angle_l / drift_l as a layer-intrinsic equilibrium signal whose deviation from a target rho*_l identifies correctable imbalance. This requires three things to hold: (i) angle_l is a faithful, cancellation-robust summary of the layer's angular motion; (ii) drift_l is the realized decay-induced radial contraction, not a nominal hyperparameter; and (iii) the loss landscape supplies negligible radial force relative to decay, so that ratio_l = rho*_l is equivalent to rotational equilibrium. If (i) fails, the controller tunes a noisy statistic; if (ii) fails, ratio_l is algebraically just angle_l divided by a constant; if (iii) fails, ratio_l reflects the balance between optimizer and landscape rather than optimizer and decay alone. The calibration and verification steps below are designed to test each of these three conditions before the controller is trusted.

**How it works.**

```pseudocode
# Per optimizer step, for each 2D weight matrix W_l (shape d_out x d_in)
# Hyperparameters: rho*_l (per-layer-type target rotation/decay ratio;
#                    default 1.0 for attention/MLP projections, 0.5 for
#                    embeddings, calibrated on a 512-step pilot run),
#                  eta_ang (angular step size, default 0.01),
#                  kappa (EMA smoothing, default 0.9),
#                  tau (warmup steps before control engages, default 200),
#                  eps (numerical floor, default 1e-12),
#                  alpha_min, alpha_max (clipping bounds, default 0.1x and 10x alpha_init_l)

O_l = orthogonalize(G_l)              # Muon direction, unchanged
w_norm_l = ||W_l||_F

# --- measured layerwise rotational statistics (EMA over steps) ---
# cancellation-robust rotation angle: Frobenius-inner-product angle between
# the normalized weight matrix before and after the previous step's update.
# This is invariant to row-wise sign flips and to opposing row rotations that
# would cancel in a mean-of-arccos statistic.
c_prev_l = W_l / (w_norm_l + eps)
W_next_l = W_l - alpha_prev_l * O_l
c_new_l  = W_next_l / (||W_next_l||_F + eps)
angle_l  = arccos(clip(<c_prev_l, c_new_l>_F, -1, 1))   # scalar in [0, pi]

# realized weight-decay drift: measured relative norm contraction from the
# actual post-decay weight norm, not the nominal lr*wd product.
W_decay_l = W_l * (1 - lr * wd)
drift_l   = (w_norm_l - ||W_decay_l||_F) / (w_norm_l + eps)

# smoothed rotation-to-decay ratio for this layer
rot_l    = kappa * rot_l_prev + (1 - kappa) * angle_l
ratio_l  = rot_l / (drift_l + eps)

# --- equilibrium controller: set angular step so ratio_l tracks rho*_l ---
# closed-form local correction: angle_l scales approximately linearly with alpha_l
# around the current step, so alpha_l <- alpha_l * (rho*_l / ratio_l)^eta_ang
if step > tau:
    alpha_l = clip(alpha_l * (rho*_l / (ratio_l + eps)) ** eta_ang,
                   alpha_min, alpha_max)
else:
    alpha_l = alpha_init_l          # per-layer init from ||W_l|| / ||O_l|| * fraction

U_l = alpha_l * O_l
W_l <- W_decay_l + U_l               # decay retained; controller does not remove it
```

An optional decay-schedule output uses the same residual: layers with ratio_l persistently above rho*_l receive proportionally larger wd, so the controller and decay are coupled rather than one replacing the other.

**Calibration and verification of the load-bearing assumption.** Before the controller is enabled (step <= tau), a 512-step pilot run on the target model records, per layer, the realized drift_l, the Frobenius angle_l, and the ratio_l distribution. Three checks are run: (1) linearity check — perturb alpha_l by factors {0.5, 1.0, 2.0} for 50 steps each and fit angle_l vs alpha_l; the controller is only enabled if the local slope is positive and the R^2 of a linear fit exceeds 0.8, otherwise eta_ang is reduced to 0.005 and the check is repeated. (2) drift faithfulness check — compare nominal lr*wd against measured drift_l; if the ratio deviates from 1.0 by more than 10%, the measured drift_l is used (as in the pseudocode) and the nominal value is logged for diagnostics. (3) target calibration — set rho*_l per layer type from the median ratio_l observed in the pilot run, so the controller enforces a calibrated equilibrium rather than forcing a single global constant across embeddings, attention projections, and MLP blocks. The per-layer equilibrium residual (ratio_l - rho*_l) is logged every step for diagnostics.

**Why this design.** We chose a closed-form multiplicative correction of alpha_l over a learned controller because the equilibrium condition is a scalar fixed point per layer, so a learned module would add parameters without adding information and would be indistinguishable from a tuned global schedule; the cost is that the linear angle-to-alpha approximation can be inaccurate for large steps, which the clipping bounds, small eta_ang, and the pilot linearity check mitigate. We chose EMA-smoothed angle dispersion over single-step angles because per-step rotation is noisy under mini-batch gradients, accepting a lag of roughly 1/(1-kappa) steps in tracking sudden regime changes. We chose to retain weight decay and expose it as a coupled schedule rather than removing it, because the Rotational Equilibrium analysis and the intrinsic-learning-rate work both identify decay as the term that creates the equilibrium in the first place; the cost is that two mechanisms now interact and must be ablated jointly. We chose per-layer alpha_l over ASM's single global fraction because the homogeneity claim is exactly a cross-layer statement, and a global scalar cannot represent or correct layer-specific drift; the cost is one scalar of state and one norm computation per matrix. A domain expert would not describe this as a variant of ASM: ASM prescribes a schedule and assumes uniformity, whereas LAEC measures each layer's rotation-to-decay ratio and drives it to a target, so the schedule is an output of the controller rather than its input.

**Why it measures what we claim.** The computational quantity `angle_l` (the Frobenius-inner-product angle between the normalized weight matrix before and after the update) measures layerwise rotational progress because the assumption that a weight matrix's rows rotate coherently under an orthogonalized update makes the global Frobenius angle a cancellation-robust summary of its angular motion; this assumption fails when a layer's rows rotate in opposing directions or when the orthogonalization is rank-deficient, in which case the Frobenius angle reflects net rotation rather than per-row rotation and can understate local motion. The quantity `drift_l` (the measured relative norm contraction from the actual post-decay weight norm) measures the decay-induced radial contraction because the assumption that decay acts isotropically on W_l makes the relative norm change equal to the realized contraction; this assumption fails under decoupled or scheduled decay, in which case drift_l reflects the realized contraction of the decay step rather than the full radial force on the layer. The ratio `ratio_l` measures proximity to rotational equilibrium because the assumption that equilibrium is the fixed point where angular rotation balances decay drift makes ratio_l = rho*_l equivalent to equilibrium; this assumption fails when the loss landscape itself supplies a strong radial force, in which case ratio_l reflects the balance between optimizer and landscape rather than optimizer and decay alone. Finally, the dispersion of `ratio_l` across layers measures cross-layer homogeneity because the assumption that layers share a common equilibrium target makes equal ratios the operational definition of homogeneity; this assumption fails when architectures legitimately require different angular scales (e.g., embeddings versus attention projections), in which case low dispersion reflects forced uniformity rather than healthy balance — which is why rho*_l is calibrated per layer type rather than fixed globally.

## Contribution

(1) A per-layer angular-step controller (LAEC) that sets each matrix's update-norm-to-weight-norm ratio from measured layerwise rotation-to-decay statistics and an explicit target equilibrium ratio, replacing ASM's single global angular fraction. (2) An operational definition of rotational equilibrium as a target homogeneity of per-layer rotation-to-decay ratios, together with a diagnostic residual that makes cross-layer equilibrium directly measurable during training. (3) A coupled decay-schedule variant in which the same equilibrium residual modulates weight decay, enabling causal attribution of gains between angular control and the decay it interacts with.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | nanoGPT language modeling (GPT-2 small, 124M params, 1B-token subset) | Matches Muon/Polar Express evidence; per-layer matrices. |
| Primary metric | Validation loss | Directly reflects optimization quality and equilibrium. |
| Secondary metric | Layerwise ratio_l dispersion (std of ratio_l - rho*_l across layers) | Tests the claimed equilibrium mechanism directly. |
| Baseline | Muon | Tests whether per-layer control beats fixed schedule. |
| Baseline | Angle-Scheduled Muon | Tests whether feedback beats prescribed schedule. |
| Baseline | AdamW | Tests adaptive baseline against rotational control. |
| Ablation-of-ours | LAEC with global alpha (single alpha shared across layers) | Isolates per-layer equilibrium control contribution. |
| Ablation-of-ours | LAEC with nominal drift_l = lr*wd | Tests whether measured drift matters. |
| Ablation-of-ours | LAEC with mean-of-arccos angle statistic | Tests whether cancellation-robust angle matters. |
| Ablation-of-ours | Per-layer schedule tuned offline (grid over alpha_l per layer type) | Isolates feedback from a tuned per-layer schedule. |

### Why this setup validates the claim
This design tests the central claim that layerwise angular equilibrium control improves optimization by correcting layer-specific rotation-to-decay imbalance, rather than merely reproducing a tuned global schedule. Muon is the direct baseline because LAEC wraps its orthogonalized direction; any gain over Muon must therefore come from the controller, not the update geometry. Angle-Scheduled Muon tests the stronger sub-claim that measuring each layer's ratio and driving it to a target is better than prescribing an explicit schedule, which is the closest alternative mechanism. AdamW provides a non-orthogonalized reference so that gains are not confused with general adaptive optimization. The global-alpha ablation is the key falsification control: it preserves the same equilibrium target and decay coupling but removes per-layer adaptation, so if LAEC's benefit is truly cross-layer, the ablation should recover most of the baseline behavior and lose the predicted layer-specific gains. The nominal-drift and mean-of-arccos ablations directly test the two load-bearing measurement assumptions: if replacing measured drift_l with lr*wd or replacing the Frobenius angle with the mean-of-arccos statistic does not change validation loss, then the calibration story is not doing work and the method reduces to a per-layer step-size heuristic. The offline per-layer schedule ablation tests whether feedback adds anything beyond a well-tuned per-layer constant. Validation loss is the right primary metric because it integrates both convergence speed and generalization, and because the predicted effect is an optimization-quality improvement rather than a system-throughput claim; ratio_l dispersion is the right secondary metric because the claimed mechanism is a reduction in cross-layer equilibrium residual.

### Expected outcome and causal chain

**vs. Muon** — On a case where layers have heterogeneous weight norms and gradient scales, Muon produces a single implicit step-size schedule that over-rotates some layers and under-rotates others because its update magnitude is not tied to each layer's measured rotation-to-decay balance. Our method instead measures each layer's Frobenius angle and realized decay drift and scales its orthogonalized update toward the target ratio rho*_l, so we expect a modest but consistent validation-loss improvement, concentrated in layers whose ratio_l deviates most from rho*_l rather than uniformly across the model, and a measurable reduction in ratio_l dispersion.

**vs. Angle-Scheduled Muon** — On a case where the optimal rotation-to-decay balance shifts during training, Angle-Scheduled Muon produces a prescribed schedule that cannot track the per-layer shift because its schedule is an input rather than an output. Our method instead closes the loop on each layer's measured ratio and corrects alpha_l multiplicatively, so we expect LAEC to match ASM early and then pull ahead after the regime change, with the gap appearing where the schedule and measured equilibrium diverge.

**vs. AdamW** — On a case where orthogonalized updates are desirable but adaptive preconditioning is not, AdamW produces updates whose direction and magnitude are entangled with second-moment estimates, so it cannot isolate rotational progress from radial decay. Our method instead keeps Muon's orthogonalized direction and controls only the angular step, so we expect LAEC to outperform AdamW on the same architecture and to show lower layerwise ratio dispersion, indicating that the gain comes from equilibrium control rather than generic adaptivity.

**vs. LAEC with global alpha** — The global-alpha ablation preserves the equilibrium target and decay coupling but removes per-layer adaptation. If LAEC's benefit is truly cross-layer, the ablation should recover most of the Muon/ASM behavior and lose the layer-specific gains; if it matches LAEC, the per-layer mechanism is not causal.

**vs. LAEC with nominal drift_l = lr*wd** — This ablation replaces the measured post-decay contraction with the nominal hyperparameter product. If validation loss and ratio_l dispersion are unchanged, the measured-drift calibration is not doing work and ratio_l is algebraically just angle_l divided by a constant.

**vs. LAEC with mean-of-arccos angle statistic** — This ablation replaces the cancellation-robust Frobenius angle with the original mean-of-arccos statistic. If the mean-of-arccos variant underperforms or shows higher ratio_l dispersion, the cancellation failure mode is real and the Frobenius angle is load-bearing.

**vs. Per-layer schedule tuned offline** — This ablation replaces feedback with a per-layer constant alpha_l grid-searched on a 512-step pilot run. If the offline schedule matches LAEC, the feedback loop adds nothing beyond per-layer tuning; if LAEC pulls ahead after regime changes, feedback is doing work.

### What would falsify this idea
If LAEC's gain over Muon is uniform across all layers rather than concentrated in layers whose measured ratio_l deviates most from rho*_l, or if the global-alpha ablation matches LAEC, or if the nominal-drift and mean-of-arccos ablations match LAEC, then the central claim that per-layer angular equilibrium control is the causal mechanism would be wrong. Likewise, if validation loss improves while layerwise ratio_l dispersion does not decrease, the method would be acting through some other channel than the claimed equilibrium mechanism.

## References

1. Angle-Scheduled Muon: Replacing Implicit Step Decay with an Explicit Schedule
2. Rotational Equilibrium: How Weight Decay Balances Learning Across Neural Networks
3. Disentangling Adaptive Gradient Methods from Learning Rates
4. The Step Decay Schedule: A Near Optimal, Geometrically Decaying Learning Rate Procedure
5. Super-convergence: very fast training of neural networks using large learning rates
6. Reconciling Modern Deep Learning with Traditional Optimization Analyses: The Intrinsic Learning Rate
7. Characterizing signal propagation to close the performance gap in unnormalized ResNets
8. On the Overlooked Pitfalls of Weight Decay and How to Mitigate Them: A Gradient-Norm Perspective
