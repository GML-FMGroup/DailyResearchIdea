# Physically Admissible Revisits: A Physics-Residual Reward Coupled to Long-Term Spatial Memory for Interactive Video World Models

## Motivation

Across the video-world-model literature, consistency and physical plausibility are optimized on disjoint surfaces: CohereWorld (arXiv:2612.02452) defines cross-action and loop-consistency rewards purely over semantic and geometric agreement at pose-matched revisits, and long-term spatial-memory world models (E8, NeurIPS:2025:a20957cfb083) store and retrieve geometry-grounded states with no dynamical-admissibility check, while VideoPhy (E3/E9, ICLR:2025:6ffa5ed8dcc4) shows the best text-to-video model satisfies caption and physical laws on only 39.6% of instances. The structural root cause is that a state can be retrieved or revisited with perfect appearance and geometric match yet be dynamically impossible (a cup resting mid-air, a fluid that never settles), because neither the consistency rewards nor the memory-retrieval objective ever evaluate a transition against contact, gravity, or material-response laws. This is a shared residual gap: the field's trajectory is toward longer-horizon, memory-augmented, RL-post-trained world models in which physical admissibility is an unconstrained degree of freedom.

## Key Insight

Physical admissibility is a transition-level property that the appearance/geometry consistency rewards are structurally blind to, so grounding the reward on the physics residual of stored-state transitions — and making memory retrieval itself conditioned on that residual — converts an unconstrained degree of freedom into a constrained one without altering the consistency objective.

## Method

**What it is.** We introduce **PARC** (Physics-Admissible Revisit Consistency), a physics-residual reward that augments CohereWorld's three-level reward framework with a fourth level and gates long-term spatial-memory retrieval on it. Inputs: a shared history observation $o_{t-k:t}$, an action branch $a$, the generated frame $\hat{x}_{t+1}$, and the retrieved memory state $m$ (a geometry-grounded 3D representation). Output: a scalar reward $r_{\text{phys}} \in \mathbb{R}_{\le 0}$ plus a retrieval mask that excludes dynamically inadmissible memory states.

**Load-bearing assumption (stated explicitly).** PARC assumes that the frozen VideoCon-Physics auto-evaluator's negative log-likelihood of the 'physically admissible' class, computed on a (memory-state, generated-frame) transition, is a valid, well-calibrated transition-level energy whose gradient toward admissibility transfers to the policy being RL-trained — i.e., the evaluator's prompt-conditional judgment is a sufficient and causally faithful proxy for dynamical admissibility that can be used as a reward signal rather than merely as a held-out metric. This assumption is verified before training (step 0 below) and monitored during training (step 7 below); when it fails, $E_{\text{phys}}$ reflects evaluator familiarity rather than physics.

**How it works.**

```pseudocode
# Step 0 — Pre-training calibration of the frozen evaluator as a reward (one-time, 512 held-out VideoPhy transitions)
#   Compute E_phys on 512 held-out (memory-state, generated-frame) transitions from a pretrained video backbone.
#   Collect human admissibility labels (binary) on the same 512 transitions (3 annotators, majority vote).
#   Report Spearman rho between E_phys and human labels; PARC is only run if rho >= 0.5.
#   Fit a 1-D isotonic regression g: E_phys -> calibrated admissibility probability; use g(E_phys) in place of raw E_phys below.
#   Report the 3x3 Pearson correlation matrix of (E_contact, E_gravity, E_material); if any |r| > 0.7, collapse the decomposition to a single scalar (see step 3).

# Per training step, given shared history H = o_{t-k:t}, action a, generated frame x_hat
# 1. Retrieve memory state m from long-term spatial memory (E8-style store)
m = memory.retrieve(pose(x_hat))                      # geometry-grounded 3D state

# 2. Physics residual on the transition (m -> x_hat), computed by a FROZEN
#    VideoCon-Physics-style auto-evaluator (E9) re-purposed as an energy model.
#    The evaluator outputs per-prompt physical-commonsense logits for
#    (caption, video) pairs; we take the negative log-likelihood of the
#    'physically admissible' class conditioned on the transition, then apply the
#    isotonic calibration g fitted in step 0.
E_phys_raw = -log p_admissible(VideoConPhysics(x_hat | m, a))   # scalar energy
E_phys     = g(E_phys_raw)                                       # calibrated energy

# 3. Contact / gravity / material residual decomposition (three heads of the
#    frozen evaluator, read out separately; no new heads are trained).
#    Only used if the step-0 correlation matrix has all |r| <= 0.7; otherwise
#    the decomposition is disabled and E_contact = E_gravity = E_material = E_phys / 3.
E_contact, E_gravity, E_material = decompose(VideoConPhysics, x_hat, m)

# 4. Physics-residual reward: negative calibrated energy, clipped, with a margin tau
r_phys = -max(0, E_phys - tau)          # tau = 0.1 (calibrated on VideoPhy val, 512 transitions)

# 5. Memory-admissibility gate: when a memory state m is retrieved, it must
#    itself be dynamically admissible w.r.t. the last history observation.
#    Reject and re-retrieve if the stored state's calibrated residual exceeds tau_mem.
if g(-log p_admissible(VideoConPhysics(m | o_{t-k}))) > tau_mem:   # tau_mem = 0.15
    m = memory.retrieve(pose(x_hat), exclude_inadmissible=True)

# 6. Four-level reward, stagewise as in CohereWorld:
#    stage 1 (warm-up):    r = r_action + r_visual
#    stage 2 (cross-action): r = r_action + r_visual + r_cross + lambda1 * r_phys
#    stage 3 (loop):       r = r_action + r_visual + r_cross + r_loop + lambda1 * r_phys
#    lambda1 = 0.5 (fixed); no reward optimization at inference.

# 7. Reward-hacking monitor (logged every 500 steps, no gradient effect):
#    track (a) Spearman rho between E_phys and human labels on a fixed 128-transition probe set,
#    (b) mean E_phys on the training batch vs. the probe set; if the gap exceeds 0.2 nats for 3 consecutive logs, stop and report.
```

**Why this design.** We chose to freeze the VideoCon-Physics evaluator and use it as an energy model rather than training a new physics head, because VideoPhy already establishes that this evaluator's physical-commonsense logits are the field's most reliable proxy for admissibility (E9), and retraining would reintroduce the very label noise the benchmark was built to avoid — accepting the cost that the reward inherits the evaluator's prompt-distribution bias. We chose to decompose the residual into contact/gravity/material heads rather than use a single scalar, because CohereWorld's loop reward already collapses all consistency into one geometric term and a single physics scalar would be indistinguishable from it in the reward sum; the cost is three additional hyperparameter weights that must be calibrated on held-out VideoPhy prompts, and the step-0 correlation check disables the decomposition when the heads are not separately identifiable. We chose to gate memory retrieval on admissibility rather than only penalize the generated frame, because E8's memory store is populated by previously generated (and therefore potentially inadmissible) states, so a frame-only penalty would be fighting a corrupted memory; the cost is a re-retrieval loop that can fail when the entire memory is inadmissible, in which case we fall back to the last admissible state. This is not 'CohereWorld + VideoPhy in a new domain': CohereWorld's rewards are computed on appearance/geometry at revisits, whereas PARC's reward is computed on a *transition energy between a stored state and a generated state*, and the memory gate makes admissibility a retrieval constraint — a structural coupling that neither CohereWorld nor VideoPhy produces, since VideoPhy is a benchmark with no training signal and CohereWorld has no dynamical term.

**Why this measures what we claim.** The calibrated frozen VideoCon-Physics negative log-likelihood $E_{\text{phys}}$ measures *physical admissibility of a transition* because the evaluator was trained on human physical-commonsense judgments over (caption, video) pairs, and we assume that a transition whose generated video is judged admissible under the same prompt distribution is dynamically admissible; this assumption fails when the prompt distribution shifts (e.g., novel materials not in VideoPhy), in which case $E_{\text{phys}}$ reflects evaluator familiarity rather than physics — the step-0 calibration (Spearman rho >= 0.5 on 512 held-out transitions) and step-7 monitor are the concrete checks on this assumption. The contact/gravity/material decomposition measures *which law is violated* because the evaluator's per-class logits are assumed to be conditionally independent given the video, an assumption that fails when laws co-vary (a gravity violation often manifests as a contact violation), in which case the decomposition attributes the residual to the wrong law — the step-0 3x3 correlation matrix (collapse to scalar if any |r| > 0.7) is the concrete check. The memory-admissibility gate measures *whether a retrieved state is a valid dynamical predecessor* because we assume the stored state's residual w.r.t. the last observation is a sufficient statistic for its admissibility at revisit; this assumption fails when the stored state was generated under a different action branch, in which case the gate rejects admissible states and forces re-retrieval — the ungated-scalar baseline in the experiment isolates this failure mode.

## Contribution

["A physics-residual reward (PARC) that augments CohereWorld's three-level reward framework with a fourth level computed as the negative log-likelihood of a frozen VideoCon-Physics evaluator on stored-state-to-generated-frame transitions, decomposed into contact, gravity, and material residual heads.", 'A memory-admissibility gate that conditions long-term spatial-memory retrieval on the physics residual of the stored state, converting physical admissibility from a post-hoc filter into a retrieval constraint coupled to the consistency objective.', "A stagewise training schedule that integrates the physics-residual reward into CohereWorld's warm-up / cross-action / loop stages without reward optimization at inference, together with a calibration protocol for the residual margin using held-out VideoPhy prompts."]

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | CohereData with VideoPhy-style physical prompts | Provides revisit loops plus physical-commonsense prompts |
| Primary metric | Physics-admissibility rate at pose-matched revisits | Directly tests dynamical, not just visual, consistency |
| Baseline | CohereWorld (three-level reward) | Tests whether a physics term adds beyond geometry |
| Baseline | CohereWorld + ungated scalar physics reward | Tests whether the memory gate matters |
| Baseline | VideoPhy-prompted autoregressive video model | Tests whether training signal is needed at all |
| Ablation-of-ours | PARC without contact/gravity/material decomposition | Tests whether decomposition adds beyond a scalar |
| Calibration check | Spearman rho of E_phys vs. human labels on 512 held-out transitions | Verifies the load-bearing assumption before training |
| Reward-hacking probe | 128 fixed transitions, human-labeled, logged every 500 steps | Detects drift of E_phys off the admissible manifold |

### Why this setup validates the claim

The central claim is that physical admissibility is a *transition-level* property that must constrain both the reward and the memory retrieval, and that neither existing geometry-only consistency rewards nor post-hoc benchmark evaluation capture it. The dataset choice forces the two failure triggers into the same evaluation: closed-loop revisits (where memory corruption compounds) and physical-interaction prompts (where admissibility is decidable). The primary metric — admissibility rate at pose-matched revisits, judged by the frozen evaluator on the *transition* rather than the frame — is the right detector because a method that improves appearance consistency without improving dynamics will move geometry metrics but leave this metric flat; that asymmetry is exactly what separates our claim from CohereWorld's. CohereWorld tests whether physics adds anything beyond its three geometric rewards; the ungated scalar variant isolates the memory gate as the causal ingredient; the VideoPhy-prompted autoregressive baseline tests whether a training signal is required at all rather than merely prompting; the no-decomposition ablation tests whether the three-head residual carries information the scalar does not. The calibration check (Spearman rho >= 0.5 on 512 held-out transitions) and the 128-transition reward-hacking probe directly test the load-bearing assumption that the frozen evaluator's admissibility logits are a valid transition-level energy; if rho < 0.5, the method is not run and the claim is reported as unsupported. Together these form a falsifiable matrix: each baseline removes exactly one structural commitment of PARC.

### Expected outcome and causal chain

**vs. CohereWorld (three-level reward)** — On a case where the camera loops back past a previously generated object that drifted under a gravity-violating transition, CohereWorld produces a visually plausible revisit that preserves appearance but replays a physically impossible object pose, because its loop reward collapses consistency into a geometric term with no dynamical constraint. Our method instead penalizes the transition energy between the stored state and the generated frame and gates retrieval on admissibility, so the drifted state is rejected before it can be replayed. We expect a noticeable gap in revisit admissibility concentrated on loop segments containing dynamic interactions, with near-parity on static-scene loops.

**vs. CohereWorld + ungated scalar physics reward** — On a case where the memory store is already populated with an inadmissible state from an earlier branch, the ungated variant produces a frame that is locally admissible but is penalized against a corrupted predecessor, because the scalar reward fights the memory rather than filtering it. Our method instead rejects the inadmissible memory state and re-retrieves, so the reward is computed against a valid dynamical predecessor. We expect the gap to appear specifically on repeated-loop segments where memory corruption accumulates, with the ungated variant degrading roughly monotonically with loop count while ours stays flatter.

**vs. VideoPhy-prompted autoregressive video model** — On a case requiring a material-dependent interaction (e.g., a fluid-solid contact), the prompted baseline produces a video that matches the caption superficially but violates contact constraints, because prompting supplies no gradient toward admissibility and the model's in-context physics is weak. Our method instead shapes the policy with a frozen evaluator's admissibility log-likelihood during training, so the generated transition is pushed toward the admissible class. We expect a clear separation on solid-fluid and fluid-fluid prompt subsets, with the largest gap where the evaluator's classes are most discriminative, and a smaller gap on solid-solid prompts.

**vs. PARC without contact/gravity/material decomposition** — On a case where a gravity violation co-occurs with a contact violation (e.g., a cup resting mid-air above a table), the no-decomposition variant collapses both into a single scalar and cannot distinguish which law is violated, because the three heads are replaced by E_phys/3. Our method instead reads out the three heads separately (when the step-0 correlation matrix has all |r| <= 0.7) and penalizes the violated law directly. We expect the gap to be concentrated on prompts where exactly one law is violated, and to shrink to near-zero on prompts where laws co-vary (consistent with the correlation-matrix collapse rule).

### What would falsify this idea

If PARC's gain over CohereWorld is uniform across static and dynamic loop subsets rather than concentrated on physics-interaction segments and repeated revisits, then the improvement is attributable to generic consistency regularization rather than to transition-level admissibility, and the central claim is wrong. Likewise, if the ungated scalar variant matches PARC on repeated-loop segments, the memory-admissibility gate is not doing the causal work we claim; and if the step-0 calibration yields Spearman rho < 0.5 on the 512 held-out transitions, the load-bearing assumption that E_phys is a valid transition-level energy is unsupported and the method should not be run.

## References

1. CohereWorld: Reinforcing Spatial and Long-Horizon Consistency in Interactive World Models
