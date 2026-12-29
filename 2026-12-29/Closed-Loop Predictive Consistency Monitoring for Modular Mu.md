# Closed-Loop Predictive Consistency Monitoring for Modular Multi-Robot Manipulation

## Motivation

Modular multi-robot manipulation architectures that separate a frozen shared predictive Brain from independently adapted per-robot Action Experts, such as the framework introduced in 'Look Ahead Together, Act Locally' (E1), are evaluated only under nominal closed-loop conditions. Because that separation removes the joint action-generation coupling that would otherwise enforce prediction-action consistency, the Brain's collaborative-future prediction can silently drift from what the experts actually execute under execution perturbations, embodiment faults, or asynchronous observation latency, and no mechanism exists to detect or correct this drift without retraining the Brain.

## Key Insight

Because the frozen Brain defines a per-robot, per-timestep predicted future multi-view 3D feature trajectory that is a deterministic function of the shared observations and language instruction, the residual between this prediction and the feature trajectory reconstructed from executed actions and updated observations is a directly observable, embodiment-local consistency signal that can be calibrated per robot and acted on without altering the Brain's coordination semantics.

## Method

## What it is

**PAC-Mon** (Predictive Action-Consistency Monitor) is a closed-loop interface inserted between a frozen shared predictive Brain and independently adapted Action Experts. Its inputs are, at each control step, the Brain's predicted future multi-view 3D feature trajectory for each robot, the executed action chunk, and the updated multi-view observations; its outputs are a per-robot calibrated divergence score and, when that score exceeds a threshold, a bounded guidance re-alignment signal or an expert-level correction request. It never updates Brain parameters.

**Load-bearing assumption (stated explicitly).** PAC-Mon assumes that the Brain's predicted future multi-view 3D feature trajectory is a deterministic, embodiment-local function of the shared observations and language instruction, and that the masked, view-normalized cosine residual between that trajectory and the feature trajectory re-encoded from the updated observations is small exactly when the executed actions realize the predicted collaborative future. This assumption is load-bearing: the residual is computed in the Brain's own alignment feature space, so it inherits that encoder's invariances (a self-supervised 3D encoder trained by alignment to future multi-view features can be insensitive to small contact/pose changes), and because the Brain's prediction is conditioned on all robots' observations and the instruction rather than on robot r's executed action, the residual conflates (a) expert action error, (b) Brain prediction error, (c) encoder insensitivity, and (d) genuine task-state change. The calibration claim (nominal residuals follow the calibration distribution, so `tau_r` is a valid 95th-percentile nominal bound) also fails under distribution shift (new objects or scenes), in which case `z_r` reflects novelty rather than fault. The experiment section therefore includes a direct diagnostic of this assumption (perturbation-type breakdown and correlation of `d_r` with ground-truth task-progress error) and a shifted-rollout calibration check.

## How it works

```pseudocode
# Offline calibration (once per robot, per task family; Brain frozen)
for each robot r:
    collect nominal rollouts { (o_t, a_t, o_{t+1}) }        # >=200 nominal rollouts per robot
    collect shifted rollouts { (o_t, a_t, o_{t+1}) }        # >=50 rollouts with unseen objects/scenes
    for each step t:
        F_pred[r,t]   = Brain.predict_future_features(o_t_all, instruction)   # multi-view 3D features, horizon H
        F_obs[r,t+1]  = encode_multiview_3d(o_{t+1}[r])                       # same feature space as Brain alignment target
        d[r,t]        = divergence(F_pred[r,t], F_obs[r,t+1])                 # see estimator below
    tau_r = quantile_95( { d[r,t] } ) * kappa        # kappa = 1.25, calibrated threshold
    sigma_r = median_absolute_deviation( { d[r,t] } ) # scale for normalization
    # shifted-rollout check: report quantile_95( { d[r,t] }_shifted ) / tau_r
    #   as the novelty-inflation factor; if > 1.5, report that z_r reflects novelty

# Online loop (every control step t)
F_pred = Brain.predict_future_features(o_t_all, instruction)   # frozen Brain, unchanged
for each robot r in parallel:
    a_r = Expert_r(o_t[r], guidance=F_pred[r])                  # standard guidance
    execute a_r; observe o_{t+1}[r]
    F_obs[r] = encode_multiview_3d(o_{t+1}[r])
    d_r = divergence(F_pred[r], F_obs[r])                       # same estimator as calibration
    z_r = (d_r - tau_r) / max(sigma_r, eps)                     # normalized exceedance
    if z_r <= 0:
        continue                                                # nominal: no intervention
    elif 0 < z_r <= z_hi:                                       # z_hi = 3.0
        # bounded guidance re-alignment: project guidance back toward predicted features
        g_r = F_pred[r] + alpha * (F_obs[r] - F_pred[r])        # alpha = 0.3, bounded step
        a_r_next = Expert_r(o_{t+1}[r], guidance=g_r)           # re-query expert, Brain untouched
    else:                                                       # z_r > z_hi: persistent divergence
        # expert-level correction: reset expert to last consistent state, request replan
        Expert_r.reset_to(last_consistent_state[r])
        request_replan(r)                                       # triggers Brain re-query on fresh obs
    log(d_r, z_r, intervention_type)
```

**Divergence estimator (committed choice).** `divergence(F_pred, F_obs)` is a masked, view-normalized cosine distance in the Brain's alignment feature space: for each of V camera views and each future horizon step h in 1..H, compute the cosine distance between predicted and observed feature vectors, mask out views with occlusion flags, and average over unmasked views and horizon steps. This is the same feature space the Brain was aligned to during training (E1), so no new encoder is introduced. The estimator is a structured trajectory residual (per-view, per-horizon cosine distances averaged), not a scalar norm over the concatenated trajectory; the scalar-norm variant is run as an ablation.

**Hyperparameters.** `H` = Brain prediction horizon; `kappa = 1.25`; `z_hi = 3.0`; `alpha = 0.3`; `eps = 1e-6`; calibration uses ≥200 nominal rollouts per robot and ≥50 shifted-object/scene rollouts per robot for the novelty-inflation check. Calibration-cost sensitivity is reported at 50, 100, and 200 nominal rollouts.

## Why this design

We chose a per-robot, feature-space residual against the Brain's own alignment target over a learned end-to-end consistency classifier because the Brain's alignment objective already defines the feature space in which its predictions are meaningful (E1), so the residual is directly comparable without training a new discriminator that could overfit to nominal data; the cost is that the residual inherits any blind spots of the 3D feature encoder, which is why the load-bearing assumption is stated explicitly and tested directly. We chose a calibrated quantile threshold per robot over a global threshold because embodiment heterogeneity changes nominal residual scale across robots, accepting the cost of per-robot calibration rollouts. We chose bounded guidance re-alignment (`alpha = 0.3`) before expert reset because small interventions preserve the modular controller's learned behavior while large persistent divergence warrants a state reset, accepting the cost that moderate faults may require several steps to resolve. We chose to keep the Brain frozen and intervene only on guidance and expert state, rather than fine-tuning the Brain online, because the Brain's shared coordination semantics must remain stable across robots and retraining would destroy the modularity that motivated the architecture. This is not a variant of standard residual-based anomaly detection or of centralized joint-action consistency checks (e.g., the centralized baselines compared in E1): those either lack a per-robot predictive target in a shared feature space or couple coordination with joint action generation, whereas PAC-Mon operates on the Brain's own predicted future features while leaving both the Brain and the expert architectures untouched.

## Why it measures what we claim

The masked, view-normalized feature-space residual `d_r` measures prediction-action consistency for robot r because the assumption that the Brain's alignment target features are a sufficient statistic for the collaborative future it predicts makes the residual small exactly when executed actions and observations realize the predicted future; this assumption fails when the 3D feature encoder is insensitive to task-relevant object state changes (e.g., small contact events), in which case `d_r` reflects feature-space similarity rather than true task progress. The normalized exceedance `z_r = (d_r - tau_r)/sigma_r` measures calibrated divergence because the assumption that nominal residuals follow the calibration distribution makes `tau_r` a valid 95th-percentile nominal bound; this assumption fails under distribution shift (new objects or scenes), in which case `z_r` reflects novelty rather than fault. The bounded re-alignment step `g_r = F_pred[r] + alpha*(F_obs[r] - F_pred[r])` measures corrective guidance because the assumption that the Brain's predicted features and observed features are linearly interpolable in the alignment space makes a convex step a safe correction; this assumption fails when the divergence is caused by a persistent embodiment fault rather than transient noise, in which case interpolation delays the expert-level reset that the `z_hi` branch is designed to trigger. The persistent-divergence branch (`z_r > z_hi`) measures sustained inconsistency because the assumption that transient perturbations produce only single-step exceedances makes multi-step exceedance diagnostic of structural drift; this assumption fails under asynchronous observation latency, in which case the branch may trigger on stale observations rather than true drift.

## Contribution

['PAC-Mon, a closed-loop predictive consistency monitor and corrective interface that inserts a per-robot calibrated divergence estimator and bounded guidance re-alignment / expert-level correction between a frozen shared predictive Brain and independently adapted Action Experts without modifying either.', "A calibration procedure that derives per-robot divergence thresholds from nominal rollouts in the Brain's own multi-view 3D alignment feature space, enabling embodiment-aware fault detection without retraining the Brain.", 'An empirical characterization of when shared predictive guidance remains a valid coordination signal under injected execution perturbations, robot embodiment faults, and asynchronous observation latency, and which intervention branch (re-alignment vs. expert reset) is triggered in each regime.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | RoboFactory and RoboTwin 2.0 bimanual tasks | Matches E1 coordination benchmarks |
| Primary metric | Task success rate under injected perturbations | Directly reflects recovered coordination |
| Secondary metric | Perturbation-type breakdown (slip, contact-scale, latency, unseen object/scene) | Tests where the sufficiency assumption holds and fails |
| Diagnostic metric | Spearman correlation of `d_r` with ground-truth object-pose deviation | Directly tests the load-bearing sufficiency assumption |
| Baseline | Decentralized policies | Tests lack of global coordination context |
| Baseline | Centralized joint-action policy | Tests coupled coordination-control failures |
| Baseline | Shared Brain without PAC-Mon | Isolates monitoring contribution |
| Baseline | Standard residual anomaly detector on the same Brain features (Mahalanobis on nominal residuals) | Tests whether structured trajectory residual matters |
| Ablation-of-ours | PAC-Mon with global threshold | Tests per-robot calibration necessity |
| Ablation-of-ours | PAC-Mon with scalar-norm residual instead of structured per-view/per-horizon trajectory residual | Tests structured-target contribution |
| Ablation-of-ours | PAC-Mon calibrated on 50 / 100 / 200 nominal rollouts | Tests calibration-cost sensitivity |
| Ablation-of-ours | PAC-Mon calibrated on shifted-object/scene rollouts | Tests novelty-vs-fault calibration |

### Why this setup validates the claim

The central claim is that a frozen-Brain consistency monitor, calibrated per robot in the Brain's own predictive feature space, recovers coordinated manipulation after transient perturbations without sacrificing the modularity of independently adapted experts. RoboFactory and RoboTwin 2.0 provide multi-robot tasks where coordination errors manifest as failed task completion, so success rate under controlled perturbations is the right detector: it is sensitive to whether a guidance correction actually restores the predicted collaborative future rather than merely smoothing features. The decentralized baseline tests whether global predictive context is needed at all; the centralized joint-action baseline tests whether our decoupling of coordination from control avoids its brittleness; the no-monitor Brain baseline isolates the monitoring contribution from the underlying architecture. The standard residual anomaly detector on the same Brain features tests whether the structured per-view/per-horizon trajectory residual is doing work beyond a generic scalar residual, and the scalar-norm ablation tests the same sub-claim from inside our method. The global-threshold ablation tests the specific per-robot calibration sub-claim. The perturbation-type breakdown and the correlation of `d_r` with ground-truth object-pose deviation directly test the load-bearing sufficiency assumption: if `d_r` is a valid consistency signal, it should correlate with task-progress error and detect coordination drift on slip and contact-scale subsets, while the shifted-rollout calibration check reports where `z_r` reflects novelty rather than fault. Together these form a falsifiable contrast: gains should appear specifically on perturbation subsets where coordination drift occurs, not uniformly everywhere.

### Expected outcome and causal chain

**vs. Decentralized policies** — On a case where one robot's contact event shifts the shared object pose and the other robot's local observation still looks nominal, a decentralized policy keeps executing its locally plausible action because it has no shared predictive context to detect the mismatch. Our method computes a per-robot residual against the Brain's predicted future features, so the robot whose observed features diverge from the predicted collaborative future exceeds its calibrated threshold and receives bounded guidance re-alignment. We expect a clear success-rate gap concentrated on perturbation and contact-rich subsets, with near-parity on unperturbed nominal trials.

**vs. Centralized joint-action policy** — On a case where a transient observation glitch or latency spike corrupts one robot's input, a centralized policy that couples coordination with joint action generation can propagate the corruption into the joint action for all robots, producing a coordinated but wrong motion. Our method keeps the Brain frozen and only re-aligns the affected robot's guidance, leaving the other experts' behavior intact. We expect the centralized baseline to fail more often on transient single-robot perturbations, while our method recovers within a few steps, yielding a visible gap on perturbation trials and parity on clean trials.

**vs. Shared Brain without PAC-Mon** — On a case where the Brain's predicted future features become stale after an unexpected slip, the unmonitored Brain continues issuing guidance that no longer matches observations, and the experts drift further from the collaborative plan. Our method detects the growing feature-space residual, applies bounded re-alignment, and escalates to expert reset when divergence persists. We expect the no-monitor variant to show degraded success specifically on slip and drift subsets, while our method retains most of the nominal success rate, with the largest gap on persistent-fault cases.

**vs. Standard residual anomaly detector on the same Brain features** — On a case where a slip produces a structured, view-specific and horizon-specific deviation from the predicted future, a scalar Mahalanobis residual on nominal residuals collapses the per-view/per-horizon structure into one number and can be dominated by high-variance views. Our method averages masked cosine distances per view and per horizon, so the deviation is localized and the calibrated per-robot threshold is applied to the structured residual. We expect the standard detector to show lower success on slip and contact-scale subsets and to be less sensitive to small contact events, with the structured-vs-scalar ablation isolating this difference.

**Perturbation-type breakdown and sufficiency diagnostic** — We report success rate and `d_r`-vs-object-pose-deviation Spearman correlation separately for slip, contact-scale, latency, and unseen-object/scene subsets. We expect the correlation to be high on slip and latency subsets and lower on contact-scale and unseen-object/scene subsets, where encoder insensitivity and novelty inflation are the predicted failure modes; the shifted-rollout calibration check reports the novelty-inflation factor `quantile_95(d_shifted)/tau_r` per robot.

### What would falsify this idea

If the success-rate gain over the no-monitor and decentralized baselines is uniform across nominal and perturbation subsets rather than concentrated where coordination drift is predicted, or if the global-threshold ablation matches per-robot calibration, or if `d_r` shows no correlation with ground-truth object-pose deviation on the slip subset, then the claimed mechanism—calibrated per-robot feature-space consistency monitoring—is not what produces the improvement and the idea is wrong.

## References

1. Look Ahead Together, Act Locally: Learning a Shared Predictive Brain for Multi-Robot Manipulation
