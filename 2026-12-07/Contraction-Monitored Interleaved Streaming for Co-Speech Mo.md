# Contraction-Monitored Interleaved Streaming for Co-Speech Motion with Error-Containment Re-Anchoring

## Motivation

Streaming co-speech motion generators that self-condition on their own past predictions have no structural guarantee that prediction error stays bounded over long horizons or across speaker shifts: InterMo's interleaved self-attention mixes reference and predicted motion histories and relies on a soft movement-regularization penalty on decoded dynamics, so drift containment remains heuristic rather than a property of the interleaved state itself. This is a recurring failure across the tree of self-conditioning generative gesture models — the same structural gap appears in diffusion-style pipelines such as RAG-Gesture and IMAE, where stability is enforced by inference-time guidance or training-time penalties rather than by any invariant over the recurrent conditioning state — so the field's trajectory toward longer, interactive, streaming generation makes an explicit error-containment invariant the binding bottleneck rather than a per-paper detail.

## Key Insight

Because the interleaved speech-motion state evolves through a shared self-attention update, the growth of prediction error in the motion-history slot can be tracked by a computable per-step contraction certificate comparing the realized state increment against the increment predicted from the previous state, and whenever that certificate crosses a threshold the state can be projected back onto the last observed reference motion — converting soft regularization into a hard state-space containment invariant without retraining the generator.

## Method

**What it is.** We introduce C-MIST (Contraction-Monitored Interleaved Streaming), a wrapper around InterMo's interleaved streaming update that at each step emits an upper estimate of how much motion-history prediction error has accumulated, and re-anchors the motion-history slot to the last observed reference motion when that estimate exceeds a threshold. Inputs are the two speech streams, the running motion history, and the last observed reference motion; outputs are the per-step generated upper-body motion and a scalar containment certificate.

**Load-bearing assumption (stated explicitly).** The trigger quantity must be dominated by accumulated prediction-error drift rather than by genuine gesture acceleration. The original second-difference residual d_t = ||(m_t - m_{t-1}) - (m_{t-1} - m_{t-2})|| is output-only and carries no information about whether a deviation came from the generator's own error or from the input speech; co-speech gesture kinematics are bursty at streaming step rates, so stroke onsets and beat apexes produce large second-derivative transients precisely when re-anchoring must not fire. We therefore replace d_t with an input-conditioned one-step teacher-forced consistency residual r_t (defined below), and we replace the finite-difference Jacobian proxy L_hat with a per-step measured contraction ratio of that residual. The certificate is then a threshold on an empirically estimated contraction rate, not on a Jacobian proxy. If the residual's false-positive rate on high-acceleration segments proves too high in calibration, we report the trigger as a heuristic drift detector with a measured false-positive rate rather than as an invariant.

**How it works.**

```pseudocode
# Per streaming step t. State s_t = interleaved [speech_a, speech_b, motion_history] token sequence.
# h_t = shared self-attention hidden state; m_t = decoded motion; m_ref = last observed reference motion.
# Hyperparameters: kappa (contraction rate, 0.9), tau (certificate threshold, 0.05),
#   window W (5 steps), eps (numerical floor, 1e-6), delta (finite-difference perturbation, 1e-3).

function step(s_t, m_ref, V_prev, r_prev):
    h_t      = SharedSelfAttention(s_t)             # InterMo's interleaved update
    m_t      = Decode(h_t)                          # predicted upper-body motion
    # (1) input-conditioned one-step teacher-forced consistency residual:
    #     freeze the generator, feed the reference/observed motion history in the
    #     motion slot under the same speech context, and compare the resulting
    #     one-step increment against the realized increment from the self-conditioned state.
    m_t_ref  = Decode(SharedSelfAttention(s_t with motion_slot = m_ref_history))
    r_t      = || (m_t - m_{t-1}) - (m_t_ref - m_{t-1}) ||
    # (2) per-step measured contraction ratio of the residual
    rho_t    = ||r_t|| / (||r_prev|| + eps)
    # (3) Lyapunov-style recursion over the measured contraction ratio
    V_t      = kappa * V_prev + max(0.0, rho_t - 1.0) * ||r_t||
    # (4) re-anchoring decision (deterministic threshold rule)
    if V_t > tau:
        s_t.motion_slot = m_ref                     # project state back to reference
        V_t = 0.0                                   # reset certificate
        r_prev = 0.0
    else:
        r_prev = r_t
    return m_t, V_t
```

**Why this design.** We chose a deterministic threshold rule over a learned gate because a learned gate reintroduces the calibration problem the certificate is meant to sidestep — the whole point is that the decision is a function of a computable state quantity, not of a network's confidence — accepting the cost that the threshold must be tuned per dataset and may fire too often on noisy reference motion. We chose the input-conditioned teacher-forced consistency residual r_t over the output-only second-difference residual because the latter conflates genuine gesture acceleration with error growth: by comparing the realized increment against the increment the frozen generator predicts from the reference history under the same speech context, speech-driven acceleration is explained away and only self-conditioning error remains, accepting the cost of one extra frozen forward pass per step. We chose the per-step measured contraction ratio rho_t over a finite-difference Jacobian-norm estimate L_hat because rho_t is directly measurable from the residual sequence and does not require perturbing state coordinates, accepting the cost that rho_t is a ratio of residual norms rather than an exact Lipschitz constant. We chose a discounted Lyapunov recursion with kappa<1 over a fixed constant because the residual's growth rate varies with turn-taking context, accepting the cost that the recursion is a heuristic upper estimate rather than a proven bound. We chose re-anchoring to the last observed reference motion over re-running the generator because re-running would break streaming latency, accepting the cost of a visible motion discontinuity at re-anchoring. A domain expert would not describe this as a variant of InterMo's movement regularization: regularization is a training-time penalty on decoded dynamics, whereas C-MIST is an inference-time state-space projection with a certificate that can be logged and audited; nor is it a variant of RAG-Gesture's retrieval guidance, which injects exemplar gestures into a diffusion sampler rather than bounding error growth in a recurrent conditioning state.

**Why it measures what we claim.** The input-conditioned consistency residual r_t measures motion-history prediction-error accumulation because under the assumption that the frozen generator's one-step prediction from the reference history is a valid counterfactual for what the self-conditioned state should have produced, the residual isolates the deviation attributable to self-conditioning rather than to speech-driven motion; this assumption fails when the reference history itself is out of distribution for the generator, in which case r_t reflects reference-model mismatch rather than prediction-error accumulation. The measured contraction ratio rho_t measures the residual's error-amplification sensitivity because under the assumption that the residual dynamics are locally multiplicative over one step, rho_t bounds how a residual perturbation propagates; this assumption fails at turn-taking boundaries where the update's conditioning changes discontinuously, in which case rho_t reflects a mixture of two regimes rather than a single contraction rate. The certificate V_t measures accumulated closed-loop error containment because under the assumption that the discounted recursion with kappa<1 upper-estimates the true state error when r_t and rho_t are valid, exceeding tau indicates the containment estimate has been violated; this assumption fails when the reference motion itself is out of distribution for the generator, in which case V_t reflects reference-model mismatch rather than prediction-error accumulation, and re-anchoring may inject a jump rather than restore containment. We validate r_t offline on held-out segments where ground truth is available by reporting the Pearson correlation between V_t and the ground-truth drift ||m_t - m_t_gt||, and we report the false-positive rate of the trigger on high-acceleration segments (top decile of ground-truth acceleration) so the proxy's validity is measured rather than asserted.

## Contribution

(1) A streaming inference mechanism, C-MIST, that augments interleaved speech-motion self-attention with a per-step contraction certificate and deterministic re-anchoring projection onto the last observed reference motion, turning soft movement regularization into an auditable state-space containment rule. (2) A design principle for self-conditioning generative gesture models: containment should be enforced on the recurrent conditioning state rather than on decoded output dynamics, with the certificate logged as a first-class diagnostic of drift. (3) An analysis of when the second-difference residual and running Jacobian-norm estimate are valid proxies for error accumulation, including the gesture-onset and turn-taking failure modes that bound the mechanism's applicability.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | InterMo 1,614 h five-dataset benchmark | Matches streaming monologue and conversation regimes |
| Primary metric | Overall 100-point score on long-horizon conversation segments (30s, 2min, 10min buckets) | Detects drift accumulation, not single-step fidelity |
| Secondary metric | Human-judged naturalness rating (5-point Likert, 3 raters, 200 clips per length bucket) | Confirms drift is perceptually harmful, not just metric-visible |
| Proxy-validation metric | Pearson correlation between V_t and ground-truth drift ||m_t - m_t_gt|| on held-out segments; trigger false-positive rate on top-decile-acceleration segments | Measures whether r_t tracks error rather than genuine acceleration |
| Baseline | InterMo (interleaved streaming, no re-anchoring) | Isolates the effect of the certificate and projection |
| Baseline | InterMo + movement regularization only | Tests whether training-time penalty already solves drift |
| Baseline | InterMo + fixed periodic re-anchoring at matched projection count | Tests whether adaptivity of the trigger matters |
| Ablation-of-ours | C-MIST with output-only second-difference residual d_t (original proxy) | Tests whether the input-conditioned residual is necessary |
| Ablation-of-ours | C-MIST with constant rho_t = 1 and no certificate reset | Tests the Lyapunov recursion's contribution |

### Why this setup validates the claim

The central claim is narrow: an inference-time, auditable error certificate that triggers projection of the motion-history slot back to the last observed reference reduces closed-loop drift in InterMo's interleaved streaming generator without breaking its per-step coherence. The design is falsifiable only if each baseline removes exactly one mechanism. Plain InterMo tests whether the problem exists at all: if unmodified streaming already holds its overall score and human naturalness flat as conversation length grows from 30s to 10min, there is nothing for C-MIST to fix and the idea is moot; this is reported as a length-stratified curve rather than assumed. InterMo with movement regularization tests the strongest competing explanation — that the drift is a training-time dynamics problem already addressed by InterMo's own penalty — so a gain over this baseline is what distinguishes inference-time state-space projection from regularization. Fixed periodic re-anchoring at matched projection count tests whether the certificate is doing real work or whether any projection at a similar rate suffices; if periodic re-anchoring matches C-MIST, the adaptive trigger is decorative. The output-only-residual ablation tests the load-bearing assumption directly: if the original d_t proxy matches the input-conditioned r_t, the teacher-forced forward pass is unnecessary. The constant-rho ablation isolates the recursion. The proxy-validation metric is the gate: if V_t does not correlate with ground-truth drift on held-out segments, or if the trigger fires on more than a reported fraction of top-decile-acceleration segments, the certificate is an unvalidated proxy and we report it as a heuristic drift detector instead. The overall 100-point score is the right primary metric because the predicted effect is cumulative: it should appear as a widening gap on long conversation segments and near-parity on short monologues, a pattern that per-step error metrics would average away.

### Expected outcome and causal chain

**vs. InterMo (no re-anchoring)** — On a long two-person exchange where the generator conditions on its own decoded history for many turns, small residual errors compound through the shared self-attention state until the upper-body motion drifts into postures inconsistent with the recent speech, and the baseline produces progressively stiffer or off-beat gestures because nothing bounds the state error. Our method instead detects the rising input-conditioned residual r_t and re-anchors the motion slot to the last observed reference before drift dominates, so we expect a modest gap on 30s monologues but a clearly larger gap on 10min conversation segments, with the human naturalness rating showing the same length-dependent pattern.

**vs. InterMo + movement regularization** — On a noisy reference segment where the speaker's true motion is fast and irregular, the regularized baseline suppresses excessive motion globally, producing over-smoothed gestures that lose legitimate acceleration because the penalty cannot distinguish drift from genuine dynamics. Our method instead fires the certificate only when accumulated residual exceeds threshold, leaving fast-but-valid motion untouched, so we expect parity on smooth speech and a gain concentrated on the high-acceleration subset rather than a uniform improvement; the trigger false-positive rate on top-decile-acceleration segments is reported to quantify this.

**vs. InterMo + fixed periodic re-anchoring** — On a turn-taking boundary where the update's conditioning shifts abruptly, periodic re-anchoring injects a visible motion jump at an arbitrary step, while on a quiet stretch it wastes projections and adds discontinuities where none were needed, because the schedule is blind to actual error. Our method instead re-anchors only when the certificate crosses threshold, concentrating projections at genuine drift events, so we expect fewer visible discontinuities and a higher overall score driven by cleaner turn-boundary segments at matched projection count.

**vs. C-MIST with output-only second-difference residual d_t** — On high-acceleration speech segments, the output-only proxy fires on legitimate stroke onsets and beat apexes, injecting unnecessary re-anchoring jumps, whereas the input-conditioned residual explains away speech-driven acceleration and fires only on self-conditioning error. We expect the input-conditioned variant to show a lower false-positive rate on top-decile-acceleration segments and a higher overall score on the high-acceleration subset; if the two match, the load-bearing assumption is not rescued by the teacher-forced residual and we report the trigger as a heuristic.

### What would falsify this idea

If C-MIST's gain over plain InterMo is uniform across 30s monologues and 10min conversations alike, rather than concentrated where accumulated drift is predicted, the certificate is not measuring error accumulation and the central claim fails. Likewise, if fixed periodic re-anchoring matches C-MIST at equal projection counts, the adaptive threshold contributes nothing; and if V_t does not correlate with ground-truth drift on held-out segments, the certificate is an unvalidated proxy and must be reported as a heuristic drift detector.

## References

1. InterMo: Streaming Interactive Co-Speech Motion Generation via Speech-Motion Interleaving
