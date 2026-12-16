# Boundary-Consistent Tactile Futures for Receding-Horizon Visuotactile Manipulation

## Motivation

Long-horizon visuotactile policies that predict tactile futures and execute action chunks—such as TouchCompass's slow world-action predictor with fast live-touch correction and DreamTacVLA's tactile world model—enforce no constraint that the tactile future predicted at the end of one chunk matches the live contact state observed at the start of the next, so prediction error accumulates silently across horizon boundaries and the fast correction module is only triggered after a contact has already failed. The root cause is structural: prediction and execution are optimized as separate per-chunk objectives with no shared boundary state, so the world model can drift freely while the policy remains confident, and the Interaction State modulates chunk denoising without ever being checked against what touch actually reports at the seam.

## Key Insight

A receding-horizon overlap invariant—requiring the tactile future predicted at the tail of chunk k to equal the live tactile state observed at the head of chunk k+1 up to a tolerance calibrated from held-out boundary residuals—turns horizon-boundary consistency from an emergent hope into an explicit, checkable constraint whose violation is itself the re-planning signal.

## Method

## Boundary-Consistent Tactile Futures (BCTF)

**(A) What it is.** BCTF wraps a slow visuo-tactile world-action predictor, a fast live-touch corrector, and an Interaction State (IS) denoiser into a receding-horizon loop that emits action chunks only when the previous chunk's predicted tactile tail agrees with the live tactile observation at the head of the next chunk. Inputs: current visual observation $o_t$, live tactile image $\tau_t$, proprioception $q_t$, language goal $g$, and the previous chunk's predicted tactile tail $\hat{\tau}^{\text{tail}}_{k-1}$. Outputs: an executed action chunk $a_{k:k+H}$ and an updated IS vector $s_k$.

**Load-bearing assumption (stated explicitly).** The gate is only meaningful if the boundary residual $r_{bc}$ is a calibrated detector of divergence from reality. We therefore define $r_{bc}$ as a prediction-vs-observation residual: the distance between the previous chunk's predicted tactile tail $\hat{\tau}^{\text{tail}}_{k-1}$ and the live tactile observation $\tau^{\text{obs}}_{k}[0:O]$ actually measured at the head of chunk $k$ (the same target the training loss $L_{bc}$ already uses). This assumes that the slow model's predicted tactile tail is a sufficient statistic for the next chunk's observed tactile head; the assumption fails when contact dynamics change between chunks (e.g., object slip during execution), in which case $r_{bc}$ reflects genuine environmental surprise rather than model drift. Because $r_{bc}$ is computed against observation, a confidently-but-consistently-wrong world model cannot hide behind self-consistency: its predicted tail will disagree with live touch and the gate will fire. The threshold $\delta$ is calibrated per sensor from held-out observed boundary residuals by a split-conformal quantile procedure (see step 3), so the false-alarm rate is controlled on in-distribution data by construction and is reported explicitly under distribution shift.

**(B) How it works.**

```pseudocode
# Hyperparameters: chunk length H=16, overlap O=4, gate cooldown C=2 chunks,
# loss weights lambda_bc=0.5, lambda_is=0.2
# Calibration: split-conformal quantile on N_cal=512 held-out observed boundary residuals
#   per tactile sensor; target false-alarm rate alpha=0.10 -> delta = quantile_{1-alpha}(r_cal)
#   with finite-sample correction ceil((N_cal+1)(1-alpha))/N_cal

function BCTF_STEP(o_t, tau_t, q_t, g, prev_tail, IS, cooldown):
    # 1. Slow prediction: joint future of vision, tactile, actions
    (o_hat, tau_hat, a_hat) = SlowWorldActionModel(o_t, tau_t, q_t, g, IS)
    # tau_hat: [H, D_tac]; a_hat: [H, D_act]

    # 2. Fast live-touch correction on the first O steps only
    a_head = FastTouchCorrector(a_hat[:O], tau_t, q_t)
    a_hat[:O] = a_head

    # 3. Boundary residual: PREDICTION vs OBSERVATION at the seam
    #    prev_tail = tau_hat_prev[H-O:H] predicted at the end of the previous chunk
    #    tau_obs_head = live tactile observation tau_t[0:O] at the head of this chunk
    r_bc = mean_over_O( || tau_obs_head - prev_tail ||_2 )   # scalar residual

    # 4. Divergence-triggered re-planning gate (closed-form rule, no learned router)
    if r_bc > delta and cooldown == 0:
        # Re-plan: re-condition slow model on live tau_t and reset IS
        IS = ISReset(IS)
        (o_hat, tau_hat, a_hat) = SlowWorldActionModel(o_t, tau_t, q_t, g, IS)
        a_hat[:O] = FastTouchCorrector(a_hat[:O], tau_t, q_t)
        cooldown = C
    else:
        cooldown = max(0, cooldown - 1)

    # 5. Interaction State update from live touch + correction magnitude
    IS = ISUpdate(IS, tau_t, a_head - a_hat[:O])

    # 6. Execute chunk; carry predicted tail forward
    execute(a_hat)
    return a_hat, IS, tau_hat[H-O:H]

# Training objective (per chunk k):
# L = L_action(a_hat, a*) + lambda_bc * L_bc + lambda_is * L_IS
# L_bc = mean_over_boundaries || tau_hat_k[H-O:H] - tau_obs_{k+1}[0:O] ||_2
#        (tau_obs_{k+1} is the *observed* tactile head at the next chunk, not predicted)
# L_IS = contrastive loss pulling IS_k toward live-touch embedding at boundary

# Threshold calibration (offline, per sensor):
#   collect N_cal=512 boundary residuals r_cal from held-out trajectories using
#   the same prediction-vs-observation definition as step 3;
#   delta = empirical quantile of r_cal at level 1 - alpha, alpha=0.10,
#   with conformal finite-sample correction; re-run if sensor is swapped.
```

**(C) Why this design.** We chose an explicit overlap invariant over a learned boundary-consistency head because the coupling between predicted tactile futures and executed action chunks is already operational in the data—the next chunk's observed tactile head is a ground-truth target, so no learned independence or disentanglement assertion is needed, accepting the cost that the invariant only constrains the O-step overlap and leaves mid-chunk drift unconstrained. We chose a closed-form residual threshold $\delta$ calibrated from held-out boundary residuals over a learned re-planning router because a router would reintroduce Anti-Pattern 4's controller problem, accepting the cost that $\delta$ is sensor- and task-dependent and must be re-calibrated when the tactile sensor changes. We chose to fold the boundary loss into the slow model's training objective rather than post-hoc filtering because post-hoc filtering cannot change what the world model predicts, accepting the cost of a second training pass and a $\lambda_{bc}$ trade-off against action loss. This is not a variant of DreamTacVLA's tactile world model: DreamTacVLA predicts future tactile signals as an auxiliary fine-tuning target without any cross-chunk equality constraint or re-planning gate, and it is not a variant of FoAR's future-contact predictor, which gates force/torque fusion within a single chunk rather than enforcing a seam invariant across chunks.

**(D) Why it measures what we claim.** The boundary residual $r_{bc}$ measures cross-horizon consistency because the assumption that the slow model's tactile tail prediction is a sufficient statistic for the next chunk's observed tactile head makes $r_{bc}=0$ equivalent to seamless prediction; this assumption fails when the environment changes contact dynamics between chunks (e.g., object slip during execution), in which case $r_{bc}$ reflects genuine environmental surprise rather than model drift. Because $r_{bc}$ is computed against the live observation $\tau^{\text{obs}}_k[0:O]$ rather than against another prediction, a world model that is confidently and consistently wrong still produces a large residual and triggers the gate. The gate threshold $\delta$ measures calibrated divergence because the assumption that held-out observed boundary residuals are exchangeable with deployment residuals makes the split-conformal quantile threshold a valid false-alarm control; this assumption fails under distribution shift to unseen objects, in which case $\delta$ reflects the calibration set's contact distribution rather than deployment safety. The Interaction State contrastive loss measures boundary-relevant contact state because the assumption that live-touch embeddings at chunk boundaries are the sufficient statistic for IS modulation makes the contrastive objective equivalent to IS faithfulness; this assumption fails when IS encodes task-phase information not present in touch, in which case the loss reflects tactile-only alignment rather than full state fidelity.

## Contribution

(1) A receding-horizon boundary consistency invariant—an explicit overlap equality between predicted tactile tails and observed tactile heads—implemented as a training loss and a closed-form divergence-triggered re-planning gate, which no existing visuotactile world-action model enforces. (2) A calibration procedure that derives the re-planning threshold from held-out boundary residuals, giving a sensor- and task-specific false-alarm control rather than a hand-tuned gate. (3) An Interaction State update rule that conditions chunk denoising on boundary residuals, coupling the intermediate timescale to the seam invariant.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | Contact-rich visuotactile manipulation suite (slip, insertion, re-grasp); simulation first via TacEx/soft-body visuotactile simulator, then real-world | Exercises cross-chunk contact dynamics and surprise |
| Primary metric | Chunk-level task success rate | Directly reflects whether seam-consistent chunks execute |
| Secondary metric | Gate false-alarm rate on stable contacts; gate fire rate on surprise contacts; re-planning frequency and wall-clock overhead | Tests calibration and practical cost of the gate |
| Baseline | DreamTacVLA | Predicts tactile futures without cross-chunk consistency |
| Baseline | FoAR | Gates force fusion within a chunk only |
| Baseline | Octo | Generalist policy without tactile seam invariant |
| Baseline | Generic temporal-consistency loss (no gate) | Isolates the seam invariant from the re-planning gate |
| Ablation-of-ours | BCTF without boundary loss and gate | Isolates seam invariant and re-planning contribution |
| Ablation-of-ours | BCTF with prediction-vs-prediction residual (original formulation) | Tests whether observation-anchored residual matters |

### Why this setup validates the claim

The central claim is that enforcing a cross-chunk tactile seam invariant plus a divergence-triggered re-planning gate yields more reliable execution than either tactile-future prediction alone, within-chunk force gating, or a generalist visuomotor policy. DreamTacVLA tests whether predicting tactile futures without any cross-chunk equality constraint is sufficient; FoAR tests whether within-chunk force attention substitutes for a seam invariant; Octo tests whether a strong generalist policy with no tactile seam mechanism can match the effect. The generic temporal-consistency-loss baseline tests whether the seam invariant is more than a generic smoothness regularizer, and the prediction-vs-prediction ablation tests whether anchoring the residual to live observation is what makes the gate a drift detector rather than a self-consistency check. The ablation removes the boundary loss and gate while keeping the slow/fast architecture, so any gain over it is attributable to the seam invariant and re-planning rather than to the predictor itself. Chunk-level success rate is the right metric because the claim is about executed chunk quality under contact surprise, not about prediction loss; a seam-consistent method should convert better predictions into completed tasks. The gate false-alarm rate on stable contacts and the gate fire rate on surprise contacts directly test the load-bearing assumption that $r_{bc}$ separates genuine contact surprise from ordinary prediction noise; re-planning frequency and wall-clock overhead quantify the practical cost of the gate.

### Expected outcome and causal chain

**vs. DreamTacVLA** — On a case where the object slips mid-chunk and the next chunk's observed tactile head diverges from the predicted tail, DreamTacVLA continues executing because its tactile future prediction is an auxiliary target with no cross-chunk constraint. Our method computes the observation-anchored boundary residual and, when it exceeds the calibrated threshold, re-plans from live touch and resets the Interaction State. We expect a noticeable success gap on slip and re-grasp subsets, with near parity on stable contact tasks where the seam residual stays below threshold.

**vs. FoAR** — On a case where contact force changes between chunks, FoAR's force-aware fusion gates within the current chunk but carries no predicted tactile tail forward, so it cannot detect that the next chunk's head contradicts the previous prediction. Our method enforces the seam invariant and triggers re-planning at the boundary. We expect our gain to concentrate on tasks with cross-chunk contact transitions, while FoAR remains competitive on single-chunk contact-rich tasks.

**vs. Octo** — On a case where fine contact cues determine success, Octo lacks tactile seam mechanisms and must infer contact from vision and proprioception, producing drift after unexpected contact changes. Our method uses live touch in the fast corrector and the boundary gate to recover. We expect a clear gap on slip and insertion subsets and parity on visually dominated tasks.

**vs. generic temporal-consistency loss (no gate)** — A generic temporal-consistency loss smooths predictions across time but provides no re-planning signal and no observation-anchored residual. We expect it to reduce prediction error without converting that into success gains on surprise subsets, whereas BCTF's gate fires and re-plans.

**vs. prediction-vs-prediction residual ablation** — The original formulation compares two predictions and can stay near zero under confident drift. We expect the observation-anchored residual to fire on slip events where the prediction-vs-prediction residual stays below threshold, producing a measurable success gap on surprise subsets.

### What would falsify this idea

If our gain over the ablation is uniform across stable and surprise subsets rather than concentrated where boundary residuals exceed the threshold, or if the gate fires at similar rates on stable and surprise contacts, then the seam invariant and re-planning gate are not the causal mechanism and the central claim is wrong. Additionally, if the observation-anchored residual does not correlate with downstream task failure on held-out boundaries, or if the gate's false-alarm rate under unseen objects exceeds the calibrated $\alpha=0.10$ by a large margin, the load-bearing calibration assumption is falsified.

## References

1. Touch in the Loop: Hierarchical Visuo-Tactile World Action Models for Contact-Rich Manipulation
2. Adaptive Visuo-Tactile Fusion with Predictive Force Attention for Dexterous Manipulation
3. OmniVTLA: Vision-Tactile-Language-Action Models With Semantic-Aligned Tactile Sensing
4. Learning to Feel the Future: DreamTacVLA for Contact-Rich Manipulation
5. 3D-ViTac: Learning Fine-Grained Manipulation with Visuo-Tactile Sensing
6. Self-Supervised Visuo-Tactile Pretraining to Locate and Follow Garment Features
7. FoAR: Force-Aware Reactive Policy for Contact-Rich Robotic Manipulation
8. Sparsh: Self-supervised touch representations for vision-based tactile sensing
