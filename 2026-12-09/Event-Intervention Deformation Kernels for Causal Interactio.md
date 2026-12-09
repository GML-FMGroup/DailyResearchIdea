# Event-Intervention Deformation Kernels for Causal Interaction Correctness in Video Virtual Try-On

## Motivation

Existing video virtual try-on systems model garment deformation as a function of pose or appearance conditioning (VFR, DPIDM) or, in WearAct, add event-guided reinforcement learning whose reward is computed from forked rollouts near interaction events. In all three, interaction correctness remains a benchmark score computed after generation: the generator has no explicit variable for the user's action and no constraint that a given action must produce the same deformation under counterfactual garment or body states. Structurally, the event is at best an input feature or a reward signal, never an intervention node in a causal graph, so the model can satisfy the metric by correlating events with plausible-looking motion rather than by implementing the action-to-deformation mechanism the metric intends to measure.

## Key Insight

If discrete interaction events are treated as do-operator interventions on a structural causal model whose deformation node is a learned kernel, then counterfactual consistency of the kernel under event interventions is an architectural invariant of the generator rather than a post-hoc score, because the same kernel must reproduce the observed deformation under the factual event and the intervened deformation under the do-event.

## Method

**What it is.** We introduce EIDK (Event-Intervention Deformation Kernel), a video virtual try-on generator whose garment deformation at each frame is produced by a structural causal model (SCM) with an explicit discrete event node. Inputs are a source video, a garment image, and a detected event stream; outputs are the try-on video plus, for each event, a counterfactual deformation field obtained by intervening on the event node.

**How it works.**

```pseudocode
# Phase 1: Event graph construction (per clip)
# Event vocabulary fixed to 4 labels: {jacket_open, hood_lift, sleeve_pull, none}
# EventDetector: 2-layer BiLSTM (hidden=256) over per-frame ResNet-50 features, trained on WearAct-Bench train split with cross-entropy; label noise rate audited on val split (see Phase 1b).
for each frame t:
    e_t = EventDetector(frame_t)            # discrete label in {none, jacket_open, hood_lift, sleeve_pull}
    a_t = PoseEncoder(frame_t)              # continuous body/garment pose state: 2D skeleton keypoints (17 joints) + DensePose garment mask, flattened to 512-d via 2-layer MLP (hidden=512, GeLU)
    g   = GarmentEncoder(garment_image)     # garment identity embedding: ResNet-50 global feature, 512-d

# Phase 1b: Event-detector reliability audit (pre-registered)
# On WearAct-Bench val split (N=512 clips), report per-label precision/recall and confusion matrix.
# If any non-none label has precision < 0.85, that label is excluded from the intervention vocabulary and reported.

# Phase 2: SCM with event as intervention node
# Structural equations (all neural, one shared kernel K_theta):
#   A_t = f_A(a_{t-1}, e_t)              (pose evolves under event; f_A is a 2-layer GRU, hidden=512)
#   D_t = K_theta(A_t, g, e_t)           (deformation kernel, event-conditioned)
#   I_t = Render(I_{t-1}, D_t, g)        (image recursion; Render is a 6-layer CNN decoder, 256 channels)
# K_theta architecture: 4 FiLM-conditioned residual conv blocks, each with 128 channels, 3x3 kernels.
#   A_t and g are concatenated (1024-d) and projected to 128-d via linear layer.
#   The event one-hot (4-d) is projected to per-block FiLM parameters (gamma, beta) via a 2-layer MLP (hidden=64).
#   Output D_t is a 2-channel (dx, dy) deformation field at 256x256 resolution.
D_t = K_theta(A_t, g, e_t)

# Phase 3: Counterfactual branch (do-operator)
# For each event e_t != none, sample an alternative event e'_t from the
# event vocabulary (uniform over the 3 non-none labels, fixed seed per clip):
D_t_cf = K_theta(A_t, g, e'_t)             # same kernel, intervened event
I_t_cf = Render(I_{t-1}, D_t_cf, g)

# Phase 4: Training losses
L_fact   = || I_t - I_t_gt ||_1 + LPIPS(I_t, I_t_gt)
L_cf     = || K_theta(A_t, g, e_t) - K_theta(A_t, g, e'_t) ||_2   # margin: must differ
# L_cons replaced with stochastic-vs-deterministic comparison:
# Two independent forward passes of K_theta with dropout active (p=0.1) on the same inputs (A_t, g, e_t):
D_t_1 = K_theta(A_t, g, e_t; dropout=True)
D_t_2 = K_theta(A_t, g, e_t; dropout=True)
L_cons   = || D_t_1 - D_t_2 ||_2          # penalize stochasticity; at inference dropout is off, so this enforces determinism
L_total  = L_fact + lambda_cf * max(0, m - L_cf) + lambda_cons * L_cons
# lambda_cf = 0.5, lambda_cons = 0.1, margin m = 0.05 (calibrated on val split)
# Pose-label confound control: before computing L_cf, regress out A_t from both kernel outputs via a linear probe trained to predict A_t from D_t; the residual divergence is used in L_cf. (Implementation: subtract the projection of each D_t onto the top-5 principal components of A_t computed on the batch.)
```

**Why this design.** We chose a single shared deformation kernel K_theta conditioned on the event node over a separate event-prediction head plus post-hoc correction because a separate head would leave the generator free to ignore the event, reproducing the WearAct limitation where events enter only through RL reward; the cost is that K_theta must be expressive enough to represent all event-conditioned deformations, which we accept by using a FiLM-conditioned convolutional kernel with the event as a one-hot FiLM code. We chose a counterfactual margin loss over a reconstruction-only loss because reconstruction alone cannot distinguish an event-conditioned kernel from a pose-conditioned one that happens to correlate with events; the cost is that the margin must be tuned so counterfactual branches remain plausible, which we handle by clamping the intervened event to the nearest valid label in the garment's affordance set. We chose uniform event resampling over a learned intervention policy because a learned policy would itself need causal supervision, reintroducing the circularity; the cost is lower sample efficiency on rare events, which we mitigate by oversampling clips containing rare events by a factor of 3. A domain expert would not describe this as WearAct plus a causal loss: WearAct's event-guided RL optimizes reward on forked rollouts but never defines a do-operator or requires the same kernel to respond to an intervened event, so its event is a reward context, not an intervention node.

**Why it measures what we claim.** The counterfactual kernel divergence `||K_theta(A_t, g, e_t) - K_theta(A_t, g, e'_t)||_2` measures event causal necessity because the named assumption is that the only difference between the factual and counterfactual branch is the event label, with pose A_t and garment g held fixed by construction; this assumption fails when the event detector mislabels a pose change as an event, in which case the divergence reflects pose-label confounding rather than event necessity. To control for this, we regress out A_t from the kernel outputs before computing the divergence (Phase 4), and we audit the event detector's label noise rate on WearAct-Bench val split (Phase 1b). The determinism penalty `|| D_t_1 - D_t_2 ||_2` (two independent dropout-active forward passes) measures event sufficiency because the assumption is that K_theta is a deterministic function of its inputs at inference; this fails when dropout or sampling noise is active, in which case the penalty reflects stochasticity rather than insufficiency. The factual reconstruction loss measures garment fidelity under the observed event because the assumption is that the ground-truth video is generated by the same SCM with the true event; this fails when the ground-truth event stream is noisy, in which case fidelity reflects denoising of labels rather than rendering quality.

## Contribution

['A structural causal model for video virtual try-on in which discrete interaction events are explicit intervention nodes and garment deformation is produced by a shared event-conditioned kernel, making counterfactual consistency an architectural property rather than a benchmark score.', 'A counterfactual margin training objective that forces the deformation kernel to diverge under event interventions while remaining deterministic under repeated factual events, yielding a generator whose event responsiveness is verifiable by construction.', "An event-intervention evaluation protocol that reports factual reconstruction, counterfactual kernel divergence, and determinism separately, exposing when a model's interaction correctness is confounded by pose rather than driven by the event."]

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | WearAct-Bench interaction subset (curated: 512 clips with ≥1 event, 4-label vocabulary) | Only benchmark scoring interaction correctness, not just fidelity |
| Primary metric | Interaction correctness on event frames (per-label precision/recall) | Directly probes whether events causally drive deformation |
| Baseline | WearAct | Event-guided RL without a do-operator |
| Baseline | DPIDM | Temporal pose consistency without discrete event node |
| Baseline | VFR | Long-video consistency without event conditioning |
| Ablation-of-ours | EIDK minus counterfactual margin loss (lambda_cf=0) | Isolates causal-necessity supervision |
| Ablation-of-ours | EIDK with event one-hot fed to a separate post-hoc correction head (rejected design) | Tests whether SCM structure, not conditioning, is causal |
| Ablation-of-ours | EIDK minus pose-label confound control (no A_t regression) | Tests whether divergence reflects confounding |

### Why this setup validates the claim

The central claim is that making the event a discrete interventable node in a shared deformation kernel yields deformations that are causally controlled by events rather than merely correlated with pose. WearAct-Bench's interaction-correctness metric is the right detector because it scores exactly the frames where an event occurs, so a method that ignores event semantics cannot hide behind aggregate fidelity. WearAct tests the sub-claim that reward-context events are insufficient: if it matches us on interaction frames, the do-operator adds nothing. DPIDM tests the sub-claim that pose-temporal consistency alone cannot produce event-specific deformation; VFR tests that long-horizon smoothness is orthogonal to event necessity. The ablation (no counterfactual margin) is the pivotal control: it should degrade specifically on interaction frames while preserving fidelity elsewhere, confirming the margin, not capacity, drives the effect. The separate-head ablation tests whether the SCM structure (shared kernel with event as intervention node) is the causal ingredient, not merely event conditioning; if it matches full EIDK, the do-operator claim is weakened. The no-confound-control ablation tests whether the divergence is driven by pose-label confounding; if it matches full EIDK, the confound control is unnecessary. We also report event-detector label noise rate on the val split (Phase 1b) to bound the reliability of the interaction-correctness metric itself.

### Expected outcome and causal chain

**vs. WearAct** — On a clip where a jacket is opened mid-try-on, WearAct produces a garment that stays closed or opens late because its event enters only through RL reward on forked rollouts, never constraining the kernel to respond to the event label itself. Our method instead conditions the shared kernel on the event one-hot, so the deformation field changes at the event frame by construction, and the counterfactual margin forces that change to be event-specific. We expect a visible interaction-correctness gain concentrated on event frames, with near-parity on static frames.

**vs. DPIDM** — On a case where pose is nearly static but an event fires (hood lifted while standing), DPIDM produces little deformation because its skeleton-based pose adapter has no discrete event input, so a static pose yields a static garment. Our method instead routes the event through the FiLM code, so deformation responds even when pose is unchanged. We expect our advantage to be largest on low-pose-motion, high-event subsets and to shrink where pose changes dominate, exactly the confound our design predicts.

**vs. VFR** — On a minute-scale clip with sparse events, VFR preserves global temporal consistency but renders event frames as smooth continuations of prior motion, because its prefix/anchor conditioning smooths over discrete transitions. Our method instead injects a sharp event-conditioned deformation at each event while keeping the same kernel deterministic across frames, so we expect comparable long-horizon consistency but a marked interaction-correctness gap localized to event frames.

**vs. EIDK minus counterfactual margin** — Without the margin, the kernel can ignore the event one-hot and rely on pose, so interaction correctness should drop to near WearAct levels on event frames while fidelity remains similar. This isolates the margin as the causal ingredient.

**vs. EIDK with separate post-hoc correction head** — If the event is fed to a separate head rather than the shared kernel, the generator can bypass the event in the main deformation path, so interaction correctness should be lower than full EIDK, confirming the SCM structure matters.

**vs. EIDK minus pose-label confound control** — Without regressing out A_t, the divergence may reflect pose-label confounding, so interaction correctness may be inflated on mislabeled events; we expect a drop in precision on event frames when the control is removed, especially on clips with high pose motion.

### What would falsify this idea

If the counterfactual-margin ablation matches full EIDK on interaction-correctness while differing only in fidelity, or if our gain over WearAct is uniform across event and non-event frames rather than concentrated on event frames, then the event node is not causally necessary and the central claim fails. Additionally, if the separate-head ablation matches full EIDK, the SCM structure is not the causal ingredient.

## References

1. WearAct: Streaming, High-Quality and Interactive Video Virtual Try-On
