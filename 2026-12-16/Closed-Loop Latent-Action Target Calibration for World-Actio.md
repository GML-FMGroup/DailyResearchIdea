# Closed-Loop Latent-Action Target Calibration for World-Action Models under Visual Shift

## Motivation

World-action models such as DRAWAM supervise the policy with a latent action target supplied by a frozen pretrained Unified Latent Action Model (UniLAM), so the alignment target is fixed once at pretraining time and is never re-estimated when the deployment observation distribution shifts. This is a structural rather than incidental limitation: the abstract reports zero-shot OOD gains on LIBERO-Plus and real-world deployments, yet provides no mechanism for detecting when the frozen latent-action target stops being identifiable from the current observations, and the same offline-alignment assumption recurs in domain-discrepancy visual pretraining work such as Mitigating the Human-Robot Domain Discrepancy (E5) and view-invariant world-model learning (E4), which likewise adapt representations offline and leave deployment-time target drift unmeasured.

## Key Insight

Latent-action identifiability is a per-transition, deployment-time property that can be estimated by a signed dynamics-consistency residual between the frozen UniLAM action-query target and an online self-supervised transition prediction, and this residual is calibrated because the online head is trained only on temporally shuffled transitions whose true latent action is zero-mean noise, so any nonzero residual on a real transition is attributable to target drift rather than to model capacity.

## Method

**What it is.** CALM (Closed-loop Action-target Latent calibration for world-action Models) takes as input the frozen UniLAM latent-action target $z^{\text{uni}}_t$, the policy's action-query embedding $q_t$, and consecutive observations $(o_t, o_{t+1}, a_t)$ at deployment, and outputs a calibrated latent-action target $\tilde{z}_t$ that the DRAWAM policy conditions on in place of $z^{\text{uni}}_t$.

**Load-bearing assumption (stated explicitly).** CALM assumes that temporally shuffled pairs $(o_t, o_{t'})$ are action-free, so a head $h_\psi$ trained only on such pairs with a zero target is an unbiased estimator of the true latent action under the current deployment observation distribution; under that assumption any nonzero residual $r_t = z^{\text{uni}}_t - h_\psi(\phi(o_t), \phi(o_{t+1}))$ on a real transition is attributable to drift in the frozen UniLAM target rather than to unmodeled scene dynamics or head capacity. This assumption fails when the deployment scene contains temporally coherent non-action dynamics (camera shake, moving background, lighting change, human/robot body motion), in which case $h_\psi$ learns to suppress all temporally coherent visual change and $r_t$ conflates target drift with transition ambiguity. To control for this, the null is constructed as a matched null: shuffled pairs are drawn from temporally adjacent frames within the same episode (same scene, same camera, same lighting) with the action channel zeroed, and the residual's null distribution is estimated per episode from those matched pairs rather than assumed to be zero. The head is frozen during the gated update (no gradient step on $h_\psi$ at deployment) so that the residual remains a calibrated statistic rather than absorbing the drift it is meant to detect; the gated update is instead a one-step correction of the target itself, not of the head.

**How it works.**

```pseudocode
# Frozen / pretrained components (unchanged from DRAWAM)
UniLAM            -> z_uni_t = UniLAM(o_t, o_{t+1})        # frozen latent action target
Policy(pi)        -> q_t     = ActionQuery(pi, o_t)         # learnable action query

# Online calibration head h_psi  (tiny MLP, 2x64 hidden, GeLU, 1k params, LR 1e-3, SGD)
# trained ONLY on matched-null pairs: (o_t, o_t') with t' ~ Uniform(neighbors within
#   the same episode, |t'-t| <= 5), action channel zeroed, target z = 0
#   loss_null = || h_psi(phi(o_t), phi(o_t')) - 0 ||^2
#   loss_real = || h_psi(phi(o_t), phi(o_{t+1})) - z_uni_t ||^2
#   psi updated with loss_null only, 1 gradient step per deployment step
#   psi is FROZEN during the gated update (no deployment-time gradient on h_psi)

for each deployment step t:
    z_uni_t  = UniLAM(o_t, o_{t+1})                     # frozen target
    z_hat_t  = h_psi(phi(o_t), phi(o_{t+1}))             # online transition prediction
    r_t      = z_uni_t - z_hat_t                        # signed dynamics-consistency residual
    # calibration gate: per-dimension standardized residual, threshold tau=2.0 sigma
    #   sigma estimated from a 200-step rolling window of r_t on the current episode
    #   null distribution of r_t estimated per episode from matched-null pairs
    #   (same-scene, action-zeroed, |t'-t|<=5); gate fires when
    #   || r_t / sigma ||_inf > tau AND r_t exceeds the 95th percentile of the
    #   matched-null residual distribution for that episode
    if || r_t / sigma ||_inf > tau and r_t > null_q95:
        # re-estimate target by one step of gradient descent on the TARGET
        # (not on h_psi) toward z_uni_t using the current transition
        z_tilde_t = z_uni_t - eta * grad_{z} || z - h_psi(phi(o_t), phi(o_{t+1})) ||^2
        # with eta = 0.1, one step only; h_psi remains frozen
    else:
        z_tilde_t = z_uni_t                              # trust frozen target
    # policy conditions on calibrated target, not raw frozen one
    a_t = pi(o_t, z_tilde_t)
```

**Why this design.** We chose a signed residual $r_t$ between the frozen UniLAM target and an online transition predictor rather than a learned confidence head over $z^{\text{uni}}_t$, because a self-confidence score on a frozen embedding is not calibrated for target correctness (the same failure documented for LLM log-probs as task-correctness gates), whereas the residual is anchored to an observable transition and therefore admits a matched-null calibration. We chose a tiny MLP ($\sim 10^3$ params) with one SGD step per deployment step over a larger adapter or full fine-tuning of the policy, because the calibration must run within a 50 ms control loop and the target is a low-dimensional latent action, accepting that the head can only correct drift that lies in the span of its input features. We chose a per-dimension standardized residual with an explicitly estimated rolling $\sigma$ over a fixed global threshold, because visual shift changes the residual scale across scenes and a global threshold would either over-trigger on high-variance scenes or under-trigger on low-variance ones, accepting the cost of a 200-step warm-up before gating is active. We chose a matched null (same-scene, action-zeroed, temporally adjacent pairs) over a plain shuffle null, because plain shuffling leaves temporally coherent non-action dynamics (camera shake, moving background) in the null and would make the head suppress them, conflating target drift with transition ambiguity; the matched null controls for those dynamics at the cost of a per-episode null-distribution estimate. We froze $h_\psi$ during the gated update so the residual remains a calibrated statistic rather than absorbing the drift it is meant to detect. This is structurally distinct from DRAWAM's offline alignment (E6), from human-robot contrastive alignment (E5), and from view-invariant autoencoder pretraining (E4): none of those methods has a deployment-time, per-transition identifiability estimator, and none uses a matched-null to calibrate the decision to re-estimate the target. A domain expert would not describe CALM as a variant of DRAWAM or of offline domain adaptation, because the load-bearing object is the online residual and its null calibration, not a new pretraining loss.

**Why it measures what we claim.** The signed residual $r_t = z^{\text{uni}}_t - h_\psi(\phi(o_t), \phi(o_{t+1}))$ measures latent-action target drift because the matched-null assumption makes $h_\psi$ an unbiased estimator of the true latent action under the current observation distribution; this assumption fails when the deployment scene contains a distractor whose motion is temporally correlated with the true action, in which case $r_t$ reflects distractor-induced transition ambiguity rather than target drift. The per-dimension standardized residual $r_t / \sigma$ measures whether drift exceeds the natural residual scale of the current episode because $\sigma$ is estimated from the same episode's recent residuals; this assumption fails when the episode's first 200 steps are themselves drifted, in which case $\sigma$ is inflated and the gate under-triggers. The matched-null 95th-percentile check measures whether the residual exceeds what same-scene, action-zeroed pairs produce, because the null is drawn from the same episode's temporally adjacent frames; this assumption fails when the matched-null pairs are not truly action-free (e.g., a moving background), in which case the null is inflated and the gate under-triggers. The one-step target update measures re-identifiability of the target under the current observation because $h_\psi$ is trained only on matched-null pairs and frozen during the update, so any correction signal on a real pair is attributable to a real action; this assumption fails when the matched-null pairs are not truly action-free, in which case the update partially absorbs background motion into the calibrated target.

## Contribution

(1) CALM, a deployment-time closed-loop calibration module that re-estimates the frozen UniLAM latent-action target used by DRAWAM-style world-action policies via a signed dynamics-consistency residual and a per-dimension standardized gate. (2) A shuffle-null calibration principle for latent-action identifiability: training the online transition head only on temporally shuffled transitions makes the residual a calibrated signal of target drift rather than a measure of model capacity. (3) A deployment protocol and ablation suite that separates target-drift correction from policy adaptation, enabling attribution of OOD gains to identifiability calibration rather than to extra parameters.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | LIBERO-Plus OOD + real-world deployments | Tests zero-shot shift under visual distribution change |
| Primary metric | Task success rate | Directly detects policy degradation from target drift |
| Baseline | Frozen DRAWAM (no calibration) | Tests whether calibration adds value over raw UniLAM target |
| Baseline | DRAWAM + global-threshold gate | Tests whether per-episode σ standardization matters |
| Baseline | DRAWAM + confidence-head gate | Tests whether residual beats self-confidence gating |
| Baseline | DRAWAM + plain-shuffle null (no matched null) | Tests whether matched-null controls for coherent non-action dynamics |
| Ablation-of-ours | CALM without shuffle-null training | Tests whether null calibration is load-bearing |
| Ablation-of-ours | CALM with h_psi unfrozen during gated update | Tests whether freezing h_psi keeps the residual calibrated |
| Stress test | Distractor-motion stress test (moving background, camera shake) | Tests the load-bearing assumption under coherent non-action dynamics |
| Diagnostic | Per-episode residual distribution (in-distribution vs. shifted) | Validates that the residual tracks drift |

### Why this setup validates the claim

The design isolates the central claim that a deployment-time, matched-null-calibrated residual gate improves policy robustness by selectively re-estimating drifted latent-action targets. LIBERO-Plus and real-world deployments supply the visual distribution shift under which frozen UniLAM targets are predicted to drift, while success rate directly reflects whether the policy conditions on a corrected target. Frozen DRAWAM tests the sub-claim that any calibration helps; the global-threshold gate tests the sub-claim that per-episode residual standardization is necessary; the confidence-head gate tests the sub-claim that an observable-transition residual is better calibrated than a self-confidence score. The plain-shuffle-null baseline tests the load-bearing assumption that a matched null is needed to control for temporally coherent non-action dynamics, and the distractor-motion stress test directly probes the failure mode under which that assumption breaks. The no-shuffle ablation tests whether the null calibration, rather than the online update alone, drives the gain, and the unfrozen-head ablation tests whether freezing h_psi is what keeps the residual a calibrated statistic. Together these form a falsifiable matrix: if CALM's advantage appears only against frozen DRAWAM but not against the confidence-head, global-threshold, or plain-shuffle-null baselines, the claimed mechanism is not the cause.

### Expected outcome and causal chain

**vs. Frozen DRAWAM (no calibration)** — On a case where the deployment scene introduces a visual shift that perturbs UniLAM's latent action estimate, frozen DRAWAM conditions the policy on a drifted $z^{\text{uni}}_t$ and produces mistimed or mis-aimed actions because it has no mechanism to detect or correct target drift at deployment. Our method computes the signed residual against the online transition predictor and, when the standardized residual exceeds the gate and the matched-null 95th percentile, re-estimates the target toward the current transition, so we expect a noticeable success-rate gap concentrated on the shifted OOD subset with near-parity on in-distribution LIBERO.

**vs. DRAWAM + global-threshold gate** — On a case where the deployment episode has high residual variance (e.g., frequent camera shake), a global threshold over-triggers on benign residuals and repeatedly overwrites a correct frozen target, producing unstable actions because it cannot distinguish drift from natural episode variance. Our method standardizes the residual by a rolling per-episode $\sigma$, so benign high-variance episodes stay below the gate while genuinely drifted low-variance episodes trigger, and we expect fewer unnecessary re-estimations and a success-rate advantage specifically on high-variance scenes.

**vs. DRAWAM + confidence-head gate** — On a case where the frozen target is wrong but the confidence head assigns high confidence, the confidence-gated baseline trusts the drifted target and fails because a self-confidence score on a frozen embedding is not calibrated for target correctness. Our method anchors the gate to an observable transition residual with a matched null, so a wrong target that is inconsistent with the observed transition produces a large residual and triggers re-estimation, and we expect the gap to appear on the subset where confidence and correctness diverge.

**vs. DRAWAM + plain-shuffle null (no matched null)** — On a case where the deployment scene has temporally coherent non-action dynamics (camera shake, moving background), a plain-shuffle null leaves those dynamics in the null, so the head learns to suppress them and the residual conflates target drift with transition ambiguity, causing the gate to fire on benign coherent motion. Our matched null draws from same-scene, action-zeroed, temporally adjacent pairs, so the null distribution reflects those dynamics and the gate fires only when the residual exceeds what coherent non-action motion produces; we expect a success-rate advantage specifically on the distractor-motion stress test and on real-world episodes with background motion.

**vs. CALM without shuffle-null training** — On a case where the head is trained on real transitions only, the head absorbs the action signal and the residual shrinks toward zero, so the gate under-triggers and drifted targets are trusted. Our method trains the head only on matched-null pairs with a zero target, so any residual on a real transition is attributable to a real action; we expect the no-shuffle ablation to match frozen DRAWAM on the shifted subset, confirming that the null calibration is load-bearing.

**vs. CALM with h_psi unfrozen during gated update** — On a case where the head is updated at deployment, the head absorbs the drift it is meant to detect and the residual becomes self-referential, so the gate stops firing after a few steps. Our method freezes $h_\psi$ during the gated update and corrects the target instead, so the residual remains a calibrated statistic; we expect the unfrozen-head ablation to show a decaying trigger rate and a success-rate gap that grows with episode length.

### What would falsify this idea

If CALM's success-rate gain over frozen DRAWAM is uniform across OOD and in-distribution subsets rather than concentrated where the predicted drift occurs, or if the no-shuffle ablation matches CALM, or if the plain-shuffle-null baseline matches CALM on the distractor-motion stress test, then the claimed residual-and-matched-null calibration mechanism is not what produces the improvement and the central claim is wrong.

## References

1. From States to Transitions: Revisiting Representation Alignment in World-Action Models
