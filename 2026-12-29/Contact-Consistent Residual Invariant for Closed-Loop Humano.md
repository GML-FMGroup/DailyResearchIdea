# Contact-Consistent Residual Invariant for Closed-Loop Humanoid Loco-Manipulation

## Motivation

Hierarchical world-action models for humanoid loco-manipulation, exemplified by Gamma-Zero (γ_0), execute a predicted future egocentric video and interaction trajectory through a coarse-to-fine denoising cascade (System 2 → System 1 → System 0) with no runtime check that the motion actually produced matches the predicted interaction under execution-time contact disturbance. Because System 2 conditions on predicted interaction rather than measured contact forces and end-effector pose errors, any slip, unmodeled contact, or controller lag silently accumulates as drift that the open-loop denoising process cannot detect or re-anchor. This is a structural gap shared across the ALMI→γ_0 branch, where whole-body control is learned but the interface between intent prediction and executed contact remains unverified.

## Key Insight

A contact-conditioned residual invariant — the signed discrepancy between the predicted interaction trajectory and the measured contact-force/end-effector-pose execution — is a sufficient runtime statistic for detecting prediction-to-execution drift, because under the stated contact model the predicted interaction is the unique consistent reference for the executed contact state, so any nonzero residual identifies a divergence that must be re-anchored rather than denoised further.

## Method

### A. What it is
**CRI (Contact-Conditioned Residual Invariant)** is a runtime wrapper around γ_0's System 2→System 1→System 0 cascade. It takes as input the System 2 predicted future egocentric video and interaction trajectory (hand-object contact waypoints), the System 1 generated whole-body motion, and the System 0 executed motor commands, and outputs a scalar contact-conditioned residual invariant plus a binary re-anchor trigger and a bounded residual-correction signal fed back into System 1. It does not replace γ_0; it adds a closed-loop consistency check at the System 2→System 1→System 0 interface.

**Load-bearing assumption (stated explicitly).** CRI assumes that the System 2 predicted interaction trajectory `p_hat[t]`, together with the contact-force model `f_pred[t]`, is a locally accurate reference for the executed contact state, so that a nonzero residual `r_f`/`r_x` is attributable to prediction-to-execution drift rather than to contact-model error, force-sensor saturation, or state-estimation bias. This assumption is made explicit and is partially calibrated by the nuisance-bias estimator and the contact-flag agreement check below; where it fails, the residual reflects model/sensor error rather than drift, and the trigger is gated so that mispredicted contact timing is labeled separately rather than folded into the drift statistic.

### B. How it works

```pseudocode
# Inputs per control step t (System 0 rate, e.g. 50 Hz)
#   p_hat[t]   : System 2 predicted interaction trajectory (end-effector pose + contact flag)
#   v_hat[t]   : System 2 predicted future egocentric video features
#   m[t]       : System 1 generated whole-body motion (joint targets)
#   u[t]       : System 0 executed motor commands
#   f_meas[t]  : measured contact forces (wrist/sole force-torque sensors)
#   x_ee[t]    : measured end-effector pose (forward kinematics + IMU)
#   v_cmd[t]   : commanded base velocity (from System 1 / teleop)

# --- Step 0: Contact-force model and contact-manifold projection (specified) ---
# f_pred[t] = contact_force_model(p_hat[t], m[t]): a 2-layer MLP (hidden=256, GeLU)
#   mapping [p_hat[t].pose (7), p_hat[t].contact_flag (1), m[t] (n_joint), v_cmd[t] (3)]
#   -> expected 6-D wrench at the predicted contact frame; trained on held-out
#   contact-rich episodes by MSE against f_meas, 200 epochs, Adam lr=1e-3, batch=256.
# project_to_contact_manifold(p_hat, f_meas, x_ee): least-squares projection of
#   p_hat.pose onto the set {x : ||f_meas - f_pred(x, m)|| <= tau_f} with tau_f=0.1*||f_meas||,
#   solved by 5 Gauss-Newton iterations; returns the projected pose.

# --- Step 1: Contact-conditioned residual ---
c_hat[t] = contact_flag(p_hat[t])              # predicted contact on/off
f_pred[t] = contact_force_model(p_hat[t], m[t]) # force implied by predicted interaction + motion

# Residual in force space and pose space, gated by predicted contact
r_f[t] = c_hat[t] * (f_meas[t] - f_pred[t]) / (||f_pred[t]|| + eps_f)   # eps_f=1e-3 N
r_x[t] = c_hat[t] * (x_ee[t] - p_hat[t].pose) / (sigma_x + eps_x)      # sigma_x=0.02 m, eps_x=1e-6

# Contact-conditioned invariant: weighted norm of the residual
I[t] = sqrt( w_f * ||r_f[t]||^2 + w_x * ||r_x[t]||^2 )   # w_f=1.0, w_x=0.5

# --- Step 1b: Nuisance-bias calibration (specified) ---
# Maintain a slow-timescale estimate of contact-model and state-estimation error,
# updated only on segments where the robot is demonstrably in free motion
# (c_hat=0 and ||f_meas|| < 0.5 N) or in static contact (||v_cmd|| < 0.05 m/s and
# ||f_meas - f_pred|| stable over 10 steps):
#   b_f[t] = (1 - lambda_b) * b_f[t-1] + lambda_b * r_f[t]   # lambda_b=0.01
#   b_x[t] = (1 - lambda_b) * b_x[t-1] + lambda_b * r_x[t]
#   sigma_b[t] = running std of r_f/r_x over the same calibration segments
# Saturation and IMU-drift flags:
#   sat_flag[t] = (||f_meas[t]|| > 0.95 * f_sensor_max) or (||f_meas[t]|| < 0.05 N and c_hat[t]=1)
#   imu_flag[t] = (||gyro_bias_est|| > 0.02 rad/s) or (||accel_bias_est|| > 0.1 m/s^2)
# Residual after subtracting estimated nuisance bias:
#   r_f_cal[t] = r_f[t] - b_f[t]
#   r_x_cal[t] = r_x[t] - b_x[t]
#   I_cal[t] = sqrt( w_f * ||r_f_cal[t]||^2 + w_x * ||r_x_cal[t]||^2 )

# --- Step 2: Sliding-window drift estimate ---
# Exponentially weighted moving average of the calibrated invariant
I_bar[t] = alpha * I_bar[t-1] + (1 - alpha) * I_cal[t]   # alpha=0.9

# --- Step 3: Contact-aware bound (inflated by estimated uncertainty) ---
# Bound scales with predicted contact force magnitude, motion speed, and
# the estimated nuisance uncertainty sigma_b:
B[t] = beta_0 + beta_f * ||f_pred[t]|| + beta_v * ||v_cmd[t]|| + beta_s * sigma_b[t]
# beta_0=0.05, beta_f=0.02, beta_v=0.01, beta_s=1.0

# --- Step 4: Re-anchor decision (gated on contact-flag agreement) ---
# Contact-flag agreement check: predicted contact vs measured force threshold
contact_agree[t] = (c_hat[t] == (||f_meas[t]|| > 0.5 N))
if (I_bar[t] > B[t] for k consecutive steps (k=3)) and contact_agree[t] and (not sat_flag[t]) and (not imu_flag[t]):
    trigger = RE_ANCHOR
    # Re-anchor System 1 by conditioning on measured contact state, not predicted
    p_anchor[t] = project_to_contact_manifold(p_hat[t], f_meas[t], x_ee[t])
    m_new[t] = System1_denoise(p_anchor[t], v_hat[t], seed=m[t])  # warm-start from current motion
    u_new[t] = System0(m_new[t])
    # Reset drift estimate to avoid repeated triggering
    I_bar[t] = 0.5 * B[t]
elif (I_bar[t] > B[t] for k consecutive steps) and (not contact_agree[t]):
    trigger = CONTACT_MISPREDICT   # explicitly labeled separate failure mode
    m_new[t] = m[t]
    u_new[t] = u[t]
else:
    trigger = CONTINUE
    m_new[t] = m[t]
    u_new[t] = u[t]

# --- Step 5: Bounded residual correction (continuous, always active) ---
# Small correction proportional to calibrated residual, clipped to safety envelope
delta_m[t] = clip( -K_p * r_x_cal[t] - K_d * (r_x_cal[t] - r_x_cal[t-1]), -delta_max, delta_max )
# K_p=0.2, K_d=0.05, delta_max=0.05 rad
m_out[t] = m_new[t] + delta_m[t]

return I[t], I_cal[t], I_bar[t], trigger, m_out[t], u_new[t]
```

**Why this design.** We chose a contact-conditioned residual over a pure vision-prediction error because the predicted egocentric video is high-dimensional and noisy, whereas measured contact forces and end-effector pose errors are low-dimensional, physically grounded, and directly comparable to the predicted interaction trajectory; accepting the cost that the invariant is blind to purely visual drift when no contact is predicted. We chose an exponentially weighted moving average over a single-step threshold because contact disturbances are transient and a single spike would cause spurious re-anchoring; accepting the cost of a short detection latency (≈3 steps at α=0.9). We chose a contact-aware, force- and speed-scaled bound over a fixed threshold because the same residual magnitude is benign during fast free motion but critical during high-force contact; accepting the cost of two additional hyperparameters that must be tuned per robot. We chose warm-started re-anchoring (re-denoising from the current motion seed) over full re-planning from System 2 because full re-planning is expensive and discards the already-valid coarse intent; accepting the cost that a persistently wrong System 2 prediction will re-trigger repeatedly. We chose to subtract a slow-timescale nuisance-bias estimate and to gate the trigger on contact-flag agreement because the raw residual is unidentifiable between prediction drift and contact-model/sensor error; accepting the cost of a calibration warm-up period and a separate CONTACT_MISPREDICT label. This is not a variant of ALMI's adversarial upper/lower-body policy learning: ALMI trains separate policies to coordinate body halves, whereas CRI is a runtime invariant that couples predicted interaction to measured contact at the inference interface and does not alter policy training.

**Why it measures what we claim.** The normalized force residual `r_f[t]` measures prediction-to-execution contact divergence because the assumption that the contact-force model `f_pred` is locally accurate under the predicted interaction makes `f_meas - f_pred` equivalent to the contact disturbance; this assumption fails when the robot contacts an unmodeled surface or the force sensor saturates, in which case `r_f` reflects sensor/contact-model error rather than true prediction drift. The pose residual `r_x[t]` measures end-effector tracking divergence because the assumption that forward kinematics and IMU give an unbiased end-effector pose makes `x_ee - p_hat` equivalent to execution drift; this assumption fails under large IMU drift or kinematic calibration error, in which case `r_x` reflects state-estimation error rather than drift. The contact gate `c_hat[t]` measures whether the residual is contact-relevant because the assumption that predicted contact flags are reliable at the System 2 horizon makes gating equivalent to conditioning on true contact; this assumption fails when System 2 mispredicts contact timing, in which case the invariant is computed on the wrong steps and the CONTACT_MISPREDICT label is used instead. The calibrated residual `r_f_cal`/`r_x_cal` measures drift after removing nuisance bias because the assumption that the slow-timescale bias estimate captures contact-model and state-estimation error makes the calibrated residual equivalent to true prediction-to-execution drift; this assumption fails when the bias changes faster than `lambda_b=0.01`, in which case the calibrated residual still contains model error. The contact-aware bound `B[t]` measures the admissible residual scale because the assumption that residual tolerance grows linearly with predicted force, speed, and estimated uncertainty makes `B` equivalent to a per-step safety envelope; this assumption fails under unexpected high-acceleration maneuvers, in which case `B` is too permissive and drift goes undetected. The re-anchor trigger measures the motivation-level concept of closed-loop recovery because the assumption that a sustained invariant exceedance implies a recoverable drift (not an irreversible fall) makes the trigger equivalent to a recovery opportunity; this assumption fails during catastrophic contact loss, in which case re-anchoring cannot recover and the trigger merely delays fall detection.

## Contribution

(1) A contact-conditioned residual invariant (CRI) that couples γ_0's predicted interaction trajectory to measured contact forces and end-effector pose errors at the System 2→System 1→System 0 interface, providing a runtime drift detector with a contact-aware bound and a warm-started re-anchoring recovery controller. (2) A design principle for hierarchical loco-manipulation: prediction-to-execution consistency should be checked in the low-dimensional contact/pose space rather than the high-dimensional video space, because contact forces are the physically grounded sufficient statistic for interaction drift. (3) A bounded residual-correction signal that operates continuously alongside the re-anchor trigger, clipped to a safety envelope to avoid destabilizing the System 0 controller.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Gamma-Zero loco-manipulation tasks with contact-rich episodes | Matches target cascade and predicted contact failures |
| Primary metric | Contact-conditioned residual invariant exceedance rate | Directly measures the claimed runtime consistency property |
| Baseline | Gamma-Zero without CRI | Tests whether the wrapper adds any value |
| Baseline | Fixed-threshold residual monitor | Tests whether contact-aware scaling matters |
| Baseline | Vision-error-only monitor | Tests whether contact grounding matters |
| Ablation-of-ours | CRI without re-anchor trigger | Isolates the recovery mechanism from continuous correction |

### Why this setup validates the claim

The central claim is that a contact-conditioned residual invariant at the System 2→System 1→System 0 interface detects and corrects prediction-to-execution drift that γ_0's open-loop cascade cannot see. The dataset must therefore contain contact-rich loco-manipulation episodes where predicted interaction trajectories and measured contact forces can diverge; Gamma-Zero's own task suite is the right choice because it is the cascade CRI wraps and because it supplies the predicted video, interaction trajectory, motion, and motor commands the invariant consumes. The primary metric—exceedance rate of the contact-conditioned invariant—is the right detector because it is computed from the same force and pose residuals the method claims to bound, so a genuine effect must appear as fewer sustained exceedances, not merely smoother video. Gamma-Zero without CRI tests the wrapper's marginal value; the fixed-threshold monitor tests whether force- and speed-scaled bounds are doing work; the vision-error-only monitor tests whether contact grounding is doing work; and the no-re-anchor ablation isolates the recovery trigger from the always-on bounded correction. Together these form a falsifiable test: if CRI's gain is not concentrated where contact prediction and execution diverge, the mechanism story fails.

### Expected outcome and causal chain

**vs. Gamma-Zero without CRI** — On a case where System 2 predicts a hand-object contact at the wrong time or with the wrong force, the baseline produces uncompensated end-effector drift and contact-force mismatch because its cascade has no closed-loop check at the inference interface. Our method instead computes the contact-conditioned residual and applies bounded correction plus re-anchoring because it couples predicted interaction to measured force and pose. We expect a noticeable reduction in sustained invariant exceedances on contact-rich episodes, with near-parity on free-motion episodes where the contact gate is off.

**vs. Fixed-threshold residual monitor** — On a case where the robot moves fast in free space and a transient residual spike occurs, the baseline produces spurious re-anchoring because its threshold ignores force magnitude and speed. Our method instead scales the bound with predicted contact force and commanded speed because the contact-aware bound treats the same residual as benign during fast free motion. We expect fewer false re-anchor triggers on high-speed free-motion segments while preserving detection on high-force contact segments.

**vs. Vision-error-only monitor** — On a case where the predicted egocentric video is noisy but contact forces are clean, the baseline produces false alarms because it monitors high-dimensional visual prediction error rather than physically grounded contact divergence. Our method instead gates on predicted contact and compares measured forces and end-effector pose to the predicted interaction trajectory because those signals are low-dimensional and physically comparable. We expect a lower false-alarm rate on visually noisy but contact-consistent episodes, with detection concentrated on true contact divergence.

### What would falsify this idea

If CRI's reduction in sustained invariant exceedances is uniform across contact-rich and free-motion episodes rather than concentrated where predicted contact and measured contact diverge, the contact-conditioning mechanism is not doing the claimed work. Likewise, if the no-re-anchor ablation matches full CRI on the same contact-divergence episodes, the recovery trigger is not the source of the gain.

## References

1. Gamma-Zero (γ_0): A Coarse-to-Fine World-Action Model for Humanoid Loco-Manipulation
