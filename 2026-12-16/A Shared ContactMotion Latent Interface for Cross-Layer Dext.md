# A Shared Contact–Motion Latent Interface for Cross-Layer Dexterous Skill Transfer

## Motivation

Layer-decomposed dexterous manipulation systems (System 2 decision-making, System 1 motion generation, System 0 contact execution, as surveyed in Hierarchical Policy Learning for Dexterous Manipulation) assume that data collected at one layer can support training at another, yet no mechanism defines the interface that would make this assumption hold: task annotations, motion trajectories, and contact signals are produced by different sensors, at different rates, and with different reference frames, so a System 1 policy trained on human bimanual sequences and a System 0 policy trained on visual-tactile contact data are not composable without re-collecting data in the target layer. VTDexManip demonstrates unknown-task adaptability only through joint visual-tactile pretraining within a single layer, and DexHandDiff demonstrates out-of-distribution goal success only within its own planner, so neither provides evidence that the layer boundary itself is transferable. The root cause is structural: there is no shared coordinate system in which a motion scaffold and a contact trace are the same kind of object, so cross-layer transfer is currently an empirical accident rather than a testable closure property.

## Key Insight

Because a dexterous skill is fully determined by the time-indexed sequence of hand–object contact events and the hand configuration trajectory between them, mapping both onto a common contact-event-aligned latent space makes a motion trajectory and a contact trace the same object, so a policy trained on one layer's data is a policy over that shared object and composes with the other layer's data without re-collection.

## Method

**What it is.** We introduce CMLI (Contact–Motion Latent Interface), a layer-agnostic skill representation and its training/transfer protocol. CMLI takes any layer-specific skill record — a System 2 task annotation with keypoints, a System 1 motion trajectory, or a System 0 visual-tactile contact trace — and encodes it into a shared latent sequence $z_{1:T_c}$ indexed by contact events rather than by wall-clock time. A policy trained on layer-$a$ data is a policy over $z$; it is evaluated on layer-$b$ data by encoding that data through the same encoder, with no re-collection. Outputs are: (i) the shared latent sequence, (ii) a layer-transfer success rate, and (iii) a per-layer distribution-shift score $D_{a\to b}$.

**Load-bearing assumption (stated explicitly).** CMLI assumes that contact events can be detected reliably and comparably across all three layers' native signals (VLM keypoints, mesh proximity, binary tactile+depth) so that event-indexed resampling yields a canonical record whose latent is a sufficient statistic of the skill for any target layer's policy. This assumption is load-bearing because the entire closure claim rests on the event index $k$ being a shared coordinate across layers. It is not verified a priori: VTDexManip's tactile modality is binary and sparse (E4/E11), so System 0 contact events are thresholded on/off signals with no normal or depth, while System 1 events come from mesh proximity in simulation and System 2 events from VLM keypoints that are semantic guesses, not contact. A binary tactile signal cannot localize which hand link or object part made contact, so the five-field tuple (hand_link_j, object_part_m, normal_k, depth_k) is not recoverable at System 0. We therefore make the event index a soft, uncertainty-aware alignment rather than a hard integer index, and we carry explicit confidence and missing-field masks into the encoder so the latent is defined as a distribution over alignments.

**How it works.**

```pseudocode
# Phase 1: soft contact-event segmentation (shared across all layers)
for each record r in {System2, System1, System0}:
    emit per-layer event posteriors P_r = {(t_k, hand_link_j, object_part_m,
        normal_k, depth_k, conf_k, mask_k)} from the layer's native signal
        (System2: VLM keypoints; System1: hand-object mesh proximity;
         System0: binary tactile + depth)
        # mask_k is a 5-bit missing-field mask; System0 sets mask bits for
        # hand_link_j, object_part_m, normal_k when tactile is binary-only
    align layers by optimal-transport matching over event posteriors
        (Sinkhorn, entropic reg=0.05, 50 iterations) rather than by a shared
        integer index k
    resample r onto event index k = 1..K (K fixed = 32) by linear
        interpolation of hand qpos and object pose between events, carrying
        conf_k and mask_k into the canonical record
    -> canonical record c_r = [(qpos_k, objpose_k, contact_k, conf_k, mask_k)]_{k=1..K}

# Phase 2: shared encoder (trained once, on all layers jointly)
z_r = Enc_theta(c_r)          # 6-layer transformer, d=128, 4 heads;
                              # mask_k is concatenated to the input token
recon_r = Dec_theta(z_r)      # per-layer decoders, one head per layer
loss = sum_layer L_recon(layer) + lambda_align * L_align + lambda_adv * L_adv
    L_align  = MMD(z_System1, z_System0)      # lambda_align = 0.1
    L_adv    = domain-classifier loss on z  # lambda_adv = 0.05, GRL

# Phase 3: layer-agnostic skill policy
pi_phi(a_t | z_{1:k}, o_t)    # trained on z from ANY layer

# Phase 4: closure test (no re-collection)
for (train_layer, test_layer) in {(1,0), (0,1), (2,1), (1,2)}:
    train pi_phi on z from train_layer only
    evaluate pi_phi on test_layer tasks/objects with z from test_layer
    record success rate S_{a->b}
    compute D_{a->b} = sliced-Wasserstein(z_a, z_b) on held-out tasks

# Phase 5: shift-aware composition (the closure mechanism)
# A skill is admitted to the shared interface only if its latent is inside
# the support of the other layer's latent distribution under a calibrated
# event-level residual test; otherwise it is flagged as non-transferable.
for each test skill s:
    r_s = ||z_s - Proj_{supp(z_other)}(z_s)||_2   # distance to other layer's
                                                   # support (k-NN support est.,
                                                   # k=10, on held-out z)
    if r_s > tau_layer (calibrated at 95th pct of in-layer residuals):
        mark s as out-of-closure; report D and exclude from S_{a->b}
```

**Why this design.** We chose contact-event-indexed alignment over time-indexed alignment because human bimanual sequences and visual-tactile traces differ by an order of magnitude in sampling rate and by an unknown time warp, so time-indexed correspondence would force a resampling that destroys the contact timing that defines the skill; the cost is that event detection must be reliable across modalities, which we accept by using modality-specific detectors that all emit the same five-field event tuple. We chose a shared encoder with per-layer decoders plus an adversarial domain classifier over a pure contrastive alignment because contrastive alignment alone permits the encoder to collapse layers onto a trivial shared subspace that reconstructs nothing, whereas reconstruction plus adversarial invariance forces the shared subspace to retain the contact-and-motion content each layer needs; the cost is a three-term loss that requires balancing. We chose an explicit support-distance test $r_s$ over a learned confidence gate because a learned gate would be exactly the log-probability-as-calibration pattern that is known to be uncalibrated for correctness; the cost is that the threshold $\tau_{layer}$ must be calibrated per layer on held-out data. Because the five-field tuple is not fully recoverable at System 0, we replaced the hard event index with a soft optimal-transport alignment over event posteriors and carry confidence and missing-field masks into the encoder, so the latent is a distribution over alignments rather than a single resampled sequence; the cost is that the closure test and support gate are defined on that distribution (expected residual under the alignment posterior) rather than on a single sequence. This is not a variant of ManipTrans's residual-learning transfer or DexHandDiff's diffusion planner: those methods transfer within a fixed layer representation, whereas CMLI changes the representation itself to a contact-event-aligned shared latent and makes cross-layer composability a property of that representation rather than of a retrained policy.

**Why it measures what we claim.** The cross-layer success rate $S_{a\to b}$ measures layer-transfer closure because we assume that the encoded latent $z$ is a sufficient statistic of the skill for the target layer's policy; this assumption fails when the target layer's policy depends on a modality-specific cue (e.g., tactile slip timing) that the encoder discarded, in which case $S_{a\to b}$ reflects encoder information loss rather than true closure failure. The distribution-shift score $D_{a\to b}$ (sliced-Wasserstein between layer latents on held-out tasks) measures the layer-specific distribution shift that the shared interface must absorb because we assume held-out task latents are drawn from the same layer distribution as training latents; this assumption fails when the unseen task is itself out-of-distribution for both layers, in which case $D_{a\to b}$ reflects task novelty rather than layer shift. The support-distance residual $r_s$ measures whether a skill lies inside the closure region where cross-layer composition is valid because we assume the k-NN support estimate on held-out latents approximates the true layer support; this assumption fails in high-dimensional latent regions with sparse coverage, in which case $r_s$ reflects sampling density rather than transferability. The event-alignment posterior $P_r$ measures the shared coordinate because we assume optimal-transport matching over event posteriors recovers a correspondence that is comparable across layers; this assumption fails when System 0's binary tactile signal cannot localize the contacting link or part, in which case the alignment posterior reflects detector uncertainty rather than true event correspondence.

**Inputs / operations / outputs.** Inputs: layer-tagged records (task annotations, motion trajectories, visual-tactile contact traces), object/hand meshes for event detection, and held-out task/object splits. Operations: soft contact-event segmentation and event-indexed resampling; joint encoder training with reconstruction, MMD alignment, and adversarial layer invariance; policy training over the shared latent; support-distance gating; pairwise transfer evaluation. Outputs: shared latent sequences, per-pair success rates $S_{a\to b}$, shift scores $D_{a\to b}$, and a closure-region mask.

## Contribution

(1) CMLI, a contact-event-indexed shared latent skill interface that maps task annotations, motion trajectories, and contact data into one layer-agnostic representation, together with a support-distance closure test that marks which skills are admissible for cross-layer composition. (2) A design principle for layer-decomposed dexterous systems: cross-layer transfer is a property of the shared representation's event alignment and support coverage, not of retraining a policy per layer, and the per-pair distribution-shift score $D_{a\to b}$ localizes where that property breaks. (3) A cross-layer closure benchmark protocol (System 1 on transferred human bimanual sequences, System 0 on visual-tactile data, evaluated on unseen tasks and objects) with calibrated layer-support thresholds.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | VTDexManip + DexManipNet + DexGrasp Anything | Covers visual-tactile, bimanual, and grasping layers |
| Primary metric | Cross-layer success rate S_{a→b} | Directly measures closure without re-collection |
| Baseline | ManipTrans | Tests transfer within a fixed layer representation |
| Baseline | DexHandDiff | Tests goal-adaptive planning without layer alignment |
| Baseline | Time-indexed latent alignment | Tests event-indexing versus wall-clock indexing |
| Ablation-of-ours | CMLI without support gate | Tests whether the closure mask drives gains |
| Ablation-of-ours | CMLI with keypoint-only latents | Isolates contact-event indexing from generic alignment |
| Ablation-of-ours | CMLI with tactile-only latents | Isolates contact-event indexing from generic alignment |
| Diagnostic | Sufficiency probe (z → tactile slip onset, contact normal) | Separates encoder information loss from closure failure |

### Why this setup validates the claim

The claim is that a contact-event-indexed shared latent makes cross-layer skill composition a property of the representation, so a policy trained on one layer's records can be evaluated on another layer's records with no re-collection. The dataset choice supplies all three layers within one topic: VTDexManip provides System 0 visual-tactile contact traces, DexManipNet provides System 1 bimanual motion sequences, and DexGrasp Anything provides dense System 2-style grasp/keypoint annotations across many objects. ManipTrans tests the sub-claim that residual transfer within a fixed representation is insufficient when the target layer's native signal differs; DexHandDiff tests the sub-claim that a strong planner without a shared layer interface cannot absorb layer shift; time-indexed alignment tests the sub-claim that event indexing rather than clock indexing is what enables closure. The support-gate ablation isolates the closure mechanism itself: if gains persist without the gate, the gate is not doing the claimed work. The keypoint-only and tactile-only ablations isolate whether the contact-event tuple itself, rather than generic multi-modal alignment, is the causal ingredient. The sufficiency probe (a 2-layer MLP, hidden=256, predicting held-out layer-specific cues such as tactile slip onset time and contact normal from z, reporting probe R² per layer) separates encoder information loss from genuine closure failure: if probe R² is low, S_{a→b} is reported conditioned on probe accuracy. Cross-layer success rate S_{a→b} is the right primary metric because it is the only one that directly operationalizes the central claim—evaluation on layer-b data using layer-b encodings after training only on layer-a data—and it is falsifiable by parity with baselines.

### Expected outcome and causal chain

**vs. ManipTrans** — On a case where a System 1 bimanual motion sequence must be evaluated against System 0 visual-tactile contact traces, ManipTrans produces degraded success because its residual module is fine-tuned within a fixed layer representation and cannot ingest a differently sampled contact signal without re-collection. Our method instead encodes both records into the same event-indexed latent through the shared encoder, so the policy sees a comparable z sequence. We expect a noticeable gap on the cross-layer pairs (1→0, 0→1) but parity on within-layer pairs, where ManipTrans's representation already matches.

**vs. DexHandDiff** — On a case where a task annotation specifies keypoints for a door-opening skill but the target layer supplies only sparse binary tactile and depth, DexHandDiff produces ghost-like or misaligned contact behavior because its diffusion planner is conditioned on its own layer's state-action dynamics and lacks a shared interface to absorb the layer shift. Our method instead resamples both records onto contact events and projects the target latent into the shared support, flagging out-of-closure skills. We expect higher S_{a→b} concentrated on tasks with clear contact events and a larger D_{a→b} on tasks where the target layer's cue is absent.

**vs. Time-indexed latent alignment** — On a case where a human bimanual sequence and a visual-tactile trace differ by an order of magnitude in sampling rate and an unknown time warp, time-indexed alignment produces smeared latents and poor transfer because linear resampling destroys contact timing. Our method instead indexes by detected contact events, preserving the timing that defines the skill. We expect a clear advantage on pairs with large rate mismatch and near-parity on pairs with matched sampling, which is the diagnostic pattern for event indexing.

**vs. CMLI without support gate** — Removing the support gate leaves S_{a→b} unchanged while D_{a→b} still predicts transfer, indicating the closure-region mechanism is not doing the work and the representation alone is insufficient. We expect the gate to matter most on pairs where the target layer's cue is absent, and to matter least on pairs with matched sampling and clear contact events.

**vs. CMLI with keypoint-only / tactile-only latents** — Replacing the five-field contact-event tuple with keypoint-only or tactile-only latents tests whether contact-event indexing itself, rather than generic multi-modal alignment, is the novel causal ingredient. We expect the full tuple to outperform both restricted variants on cross-layer pairs, with the largest gap on pairs where the missing fields are load-bearing for the target layer.

### What would falsify this idea

If CMLI's cross-layer gain over ManipTrans and DexHandDiff is uniform across all pairs rather than concentrated on the pairs with large sampling-rate mismatch and clear contact events, the central claim that event-indexed alignment is the causal mechanism would be wrong. If removing the support gate leaves S_{a→b} unchanged while D_{a→b} still predicts transfer, then the closure-region mechanism is not doing the work and the representation alone is insufficient. If the sufficiency probe shows low R² for layer-specific cues and S_{a→b} tracks probe accuracy rather than layer shift, then the measured closure reflects encoder information loss rather than representational closure.

## References

1. Hierarchical Policy Learning for Dexterous Manipulation: Status and Future
