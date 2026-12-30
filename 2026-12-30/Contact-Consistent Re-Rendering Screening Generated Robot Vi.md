# Contact-Consistent Re-Rendering: Screening Generated Robot Videos with Contact-Dynamics Heads

## Motivation

Generative re-rendering pipelines such as ManyWorlds and AnchorDream treat recorded action labels as ground truth and screen variants only through visible robot/object tracks, so a generated video can preserve those tracks while silently altering contact timing, gripper-contact events, or force-relevant state changes. This structural blind spot persists because the pipeline's action-compatibility check is a purely kinematic proxy: it verifies that the robot and object move consistently, not that the edited scene preserves the contact dynamics that made the original action label valid. As the field scales visual diversity with video generators, the bottleneck shifts from appearance realism to contact-faithful action compatibility, and track-only screening cannot detect edits that are visually and kinematically plausible but dynamically wrong.

## Key Insight

Contact events and force-relevant state changes are partially observable from video trajectories, so a contact-dynamics consistency head trained on source demonstrations with inferred contact signatures can reject re-rendered variants whose predicted contact timing and force-relevant state changes diverge from the source action's contact signature, even when visible tracks are preserved.

## Method

**What it is.** Contact-Consistent Re-Rendering (CCR) is a screening module for video-based robot data augmentation. It takes a source demonstration (video, recorded action, and available tactile/proprioceptive signals or inferred contact-event labels) and a set of re-rendered variants with preserved action labels, and outputs a binary accept/reject decision per variant plus a contact-dynamics divergence score. The module is trained once on source demonstrations and applied at generation time to filter variants before policy training.

**Load-bearing assumption (stated explicitly).** CCR assumes that contact events and force-relevant state changes are partially recoverable from re-rendered RGB video alone, via a learned contact-dynamics head trained on source demonstrations, so that a predicted contact signature can serve as a valid proxy for the physical contact dynamics that made the source action label valid. This assumption is load-bearing and is not assumed to hold unconditionally: the head is trained as a residual/verification predictor over source–variant pairs sharing the same action, and the accept/reject decision is restricted to cases where the head's input contains contact-relevant evidence (gripper–object relative motion onset, object acceleration discontinuity, deformation/occlusion cues); otherwise CCR abstains (accepts with low confidence). The head is calibrated against a small set of variants with known ground-truth contact labels (tactile or simulator force), and its AUROC on that labeled set is reported as a precondition for the screening claim.

**How it works.**

```pseudocode
# Phase 1: Build source contact signatures (offline, once per demonstration)
for each source demo d in D_source:
    # 1a. Extract contact proxy signal
    if tactile or proprioceptive channels available in d:
        c_d = normalize(fuse(tactile_d, proprio_d))          # per-frame contact signal
    else:
        c_d = infer_contact_signal(video_d, gripper_state_d, object_track_d)
        # infer_contact_signal: gripper-closure events + object-motion onset/offset
        #   + relative gripper-object distance threshold (tau_contact = 0.02 m)
    # 1b. Derive discrete contact signature
    events_d = detect_events(c_d, threshold=delta_c)          # contact onset/offset times
    force_changes_d = first_difference(c_d)                  # force-relevant state changes
    signature_d = (events_d, force_changes_d, action_d)

# Phase 2: Train contact-dynamics consistency head (offline, once)
H = ContactDynamicsHead(video_encoder, temporal_transformer, event_head, force_head)
# video_encoder: frozen ResNet-18 (ImageNet-pretrained), 512-d features per frame
# temporal_transformer: 4 layers, d_model=256, 8 heads, max_len=64 frames
# event_head: 2-layer MLP (256->256->2), sigmoid per frame (onset/offset)
# force_head: 2-layer MLP (256->256->1), linear per frame
# action conditioning: recorded action a_d (7-d end-effector delta + 1-d gripper)
#   projected to 256-d and added to temporal transformer input tokens
#   alongside gripper-state and object-track features
for each (d, variant v) in D_source_with_known_good_variants:
    z_v = video_encoder(v)                                   # visual features
    z_d = video_encoder(d)
    pred_events_v, pred_force_v = H(z_v, a_d)                # action-conditioned prediction
    # residual/verification target: predict the DIFFERENCE in contact signature
    # between variant and source, not the absolute signature
    loss = BCE(pred_events_v, events_d)
         + MSE(pred_force_v, force_changes_d)
         + lambda_contrast * InfoNCE(z_v, z_d, tau=0.07)     # preserve action-conditioned dynamics
    update H with loss
# Training set: 20 held-out source variants per embodiment with tactile/simulator
#   ground-truth contact labels used for calibration; remaining source variants
#   used for training. Optimizer: AdamW, lr=1e-4, batch=32, 50 epochs.

# Phase 3: Screen generated variants (at generation time)
for each variant v of source demo d:
    pred_events_v, pred_force_v = H(video_encoder(v), a_d)
    divergence = DTW_distance(pred_events_v, events_d)
               + alpha * MSE(pred_force_v, force_changes_d)
    # DTW aligns event sequences temporally; alpha = 0.5
    # Evidence gate: compute contact-relevant evidence score e_v from
    #   gripper-object relative motion onset, object acceleration discontinuity,
    #   deformation/occlusion cues; if e_v < tau_evidence, abstain (accept, low confidence)
    if e_v < tau_evidence:
        accept v with divergence score logged and confidence=low
    elif divergence > tau_reject:
        reject v
    else:
        accept v with divergence score logged
    # tau_reject calibrated as 95th percentile of divergence on 20 held-out
    #   source variants per embodiment with known ground-truth contact labels
    #   (tactile or simulator force), tying the threshold to physical divergence
    #   rather than visual divergence.
```

**Why this design.** We chose to infer contact signatures from gripper state and object motion when tactile/proprioceptive channels are unavailable, rather than requiring tactile data for every demonstration, because tactile-enhanced episodes are sparse in current datasets such as RoboMIND 2.0; accepting the cost that inferred signatures are noisier and may miss subtle force changes. We chose a temporal transformer with separate event and force heads over a single regression head because contact onset/offset is a discrete event while force-relevant change is continuous, and a shared head would trade off event precision against force accuracy; accepting the cost of a larger model and two loss terms. We chose DTW alignment of predicted event sequences over frame-wise comparison because generative re-rendering can shift contact timing by a few frames without changing the action's contact signature, and frame-wise comparison would reject benign temporal jitter; accepting the cost that DTW can mask genuine timing errors within the alignment window. We chose a calibrated rejection threshold (95th percentile of divergence on 20 held-out source variants per embodiment with known ground-truth contact labels) over a fixed threshold because divergence scales differ across embodiments and tasks; accepting the cost that threshold calibration requires a small held-out set of known-good variants per embodiment. We chose to train the head as a residual/verification predictor over source–variant pairs sharing the same action and to gate the accept/reject decision on contact-relevant evidence, because the head's input may not contain information distinguishing a force edit from the source when the edited video is visually identical at the contact instant; accepting the cost that CCR abstains on variants where contact-relevant evidence is weak. Unlike ManyWorlds' track-based screening, which compares visible robot and object tracks and is therefore blind to edits that preserve tracks while altering contact dynamics, CCR explicitly predicts contact events and force-relevant state changes from the edited video and compares them against the source action's contact signature; a domain expert would not describe CCR as a variant of track screening because the screening signal is a learned contact-dynamics prediction, not a kinematic track comparison.

**Why it measures what we claim.** The predicted contact-event sequence measures contact-timing faithfulness because the head is trained to predict source contact events from video; this assumption fails when the video generator hallucinates contact-relevant visual cues (e.g., a gripper appearing closed while the object is not grasped), in which case the predicted events reflect visual appearance rather than physical contact. The predicted force-relevant state change measures force-dynamics faithfulness because force changes are assumed to be partially observable from object motion and gripper state; this assumption fails when an edit changes contact force without changing visible motion (e.g., a softer grasp that still lifts the object), in which case the force head reflects kinematic change rather than force change. The DTW divergence score measures action-compatibility because temporal alignment is assumed to preserve the action's contact signature up to benign timing jitter; this assumption fails when a variant shifts contact timing beyond the alignment window while preserving event order, in which case the score reflects sequence similarity rather than contact-timing fidelity. The InfoNCE contrastive term measures action-conditioned dynamics preservation because it assumes that source and variant visual features should remain close under the same action; this assumption fails when visual re-rendering legitimately changes appearance (e.g., lighting), in which case the term penalizes benign appearance changes rather than dynamics divergence. The evidence gate measures whether the head's input contains contact-relevant evidence because the accept/reject decision is restricted to cases where gripper–object relative motion onset, object acceleration discontinuity, or deformation/occlusion cues are present; this assumption fails when the generator hallucinates those cues, in which case the gate admits a variant whose predicted contact signature reflects visual appearance rather than physical contact. The calibration AUROC on variants with known ground-truth contact labels measures whether the predicted contact signature tracks physical divergence rather than visual divergence; this assumption fails when the labeled calibration set is too small or unrepresentative, in which case the 95th-percentile threshold is tied to visual rather than physical divergence.

## Contribution

(1) A contact-dynamics consistency head and screening module (CCR) that predicts contact events and force-relevant state changes from re-rendered robot videos and rejects variants whose predicted contact dynamics diverge from the source action's contact signature, extending track-based screening to a contact-aware criterion. (2) A contact-signature construction procedure that derives discrete contact events and force-relevant state changes from tactile/proprioceptive signals when available and from gripper state and object motion otherwise, enabling contact-aware screening on datasets without dense tactile coverage. (3) A calibrated divergence threshold and DTW-based event alignment scheme that separates benign temporal jitter from genuine contact-dynamics divergence in generated variants.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | RoboTwin re-rendered variants | Matches prior video-action screening setting |
| Primary metric | Downstream policy success rate | Measures whether screening improves usable data |
| Baseline | Random variant selection | Tests value of any screening at all |
| Baseline | Track-based screening (ManyWorlds) | Tests whether contact dynamics add signal beyond tracks |
| Baseline | Strongest 2D augmentation | Tests re-rendering plus screening vs appearance-only augmentation |
| Ablation-of-ours | CCR without contact-dynamics heads | Tests whether learned contact prediction drives gains |
| Ablation-of-ours | CCR without action conditioning | Tests whether action conditioning is necessary |
| Ablation-of-ours | CCR without evidence gate | Tests whether abstention prevents false rejections |
| Diagnostic | Synthetic variants with known contact-dynamics perturbations | Validates equivalence between predicted and physical contact divergence |
| Calibration | 20 held-out source variants per embodiment with tactile/simulator ground truth | Ties 95th-percentile threshold to physical divergence |

### Why this setup validates the claim

This setup tests the central claim that screening re-rendered variants by predicted contact dynamics yields more action-compatible training data than either random selection or purely kinematic screening. Random selection establishes the floor: if CCR does not beat it, the screening signal is useless. Track-based screening is the critical baseline because it isolates the sub-claim that contact dynamics carry information beyond visible robot and object tracks; if CCR only matches track screening, the contact-dynamics head adds nothing. The strongest 2D augmentation baseline tests whether generative re-rendering with contact screening outperforms appearance-only augmentation. The ablation, which removes the contact-dynamics heads while keeping the rest of the pipeline, tests whether any gain comes specifically from contact prediction rather than from extra filtering or model capacity. The action-conditioning ablation tests whether the recorded action and embodiment kinematics are necessary for the head to predict contact dynamics, and the evidence-gate ablation tests whether abstention on weak-evidence variants prevents false rejections. The diagnostic experiment on synthetic variants with known contact-dynamics perturbations validates the equivalence between predicted contact-event/force-change divergence and true physical action-compatibility before downstream gains are claimed. The calibration study on 20 held-out source variants per embodiment with tactile/simulator ground truth reports precision/recall and timing error of the inferred contact signal and the head's AUROC, grounding the inference assumption. Downstream policy success rate is the right primary metric because the method's purpose is to improve the data used for policy learning, not to produce accurate contact labels in isolation. A screening method that improves label accuracy but not policy success would not validate the claim.

### Expected outcome and causal chain

**vs. Random variant selection** — On a case where a re-rendered variant shows the gripper closing before the object is actually grasped, random selection includes that action-incompatible video in training because it has no screening mechanism. Our method instead predicts contact onset/offset from the edited video and compares them against the source action's contact signature, so it rejects the variant when the predicted grasp event precedes object motion. We expect a noticeable downstream success gap on contact-rich tasks, where random selection admits many incompatible variants, but near-parity on visually shifted variants that preserve contact timing.

**vs. Track-based screening (ManyWorlds)** — On a case where an edit preserves visible robot and object tracks but changes the contact dynamics, such as a softer grasp that still lifts the object, track-based screening accepts the variant because its kinematic comparison sees no divergence. Our method instead predicts force-relevant state changes and contact events, so it flags the divergence between the source contact signature and the edited video's predicted dynamics. We expect CCR to outperform track screening specifically on force-sensitive and contact-rich subsets, with smaller differences on tasks where tracks and contact dynamics co-vary. On the synthetic diagnostic set with known contact-dynamics perturbations, we expect the head's AUROC on the labeled calibration set to be reported as a precondition, and we expect CCR's gain over track screening to be concentrated on perturbations that preserve tracks while altering contact timing or force-relevant state changes.

**vs. Strongest 2D augmentation** — On a case where a 2D augmentation changes lighting or texture but cannot create new contact-relevant behavior, the 2D baseline produces limited diversity and no new action-compatible trajectories. Our method instead accepts re-rendered variants that pass contact-dynamics screening, adding genuinely new visual contexts while preserving the source action's contact signature. We expect CCR to outperform 2D augmentation on tasks requiring visual generalization across environments, with the gap concentrated where re-rendering creates new backgrounds or object appearances that 2D augmentation cannot synthesize.

**vs. CCR without action conditioning** — On a case where two variants share the same visual appearance but differ in the recorded action's contact signature, the unconditioned head cannot distinguish them because its input lacks the action and embodiment kinematics. Our method conditions the temporal transformer on the recorded action, gripper state, and object-track features, so it predicts action-specific contact dynamics. We expect the action-conditioned head to outperform the unconditioned ablation on contact-rich tasks, and we expect a generic video quality scorer to fail to match CCR, demonstrating that action conditioning cannot be replaced by a generic quality score.

**vs. CCR without evidence gate** — On a case where the edited video is visually identical to the source at the contact instant (e.g., a softer grasp that still lifts the object), the ungated head must predict a force change from input that carries no distinguishing information, so its predicted force change equals the source's by construction and the variant is accepted. Our method gates the accept/reject decision on contact-relevant evidence and abstains when evidence is weak, so it does not falsely reject or falsely accept such variants. We expect the evidence gate to reduce false rejections on benign visual edits and to improve calibration AUROC on the labeled set.

### What would falsify this idea

If CCR's gain over track-based screening is uniform across contact-rich and contact-sparse subsets rather than concentrated where track screening is blind to contact-dynamics edits, then the contact-dynamics head is not providing the claimed signal. Likewise, if the ablation without contact-dynamics heads matches CCR's performance, the central mechanism is not responsible for any improvement. If the head's AUROC on the labeled calibration set is near chance, then the predicted contact signature does not track physical divergence and the screening claim is unsupported.

## References

1. One Trajectory, Many Worlds: Scaling Robot Video-Action Data with Quality-Aware Generative Re-Rendering
2. AnchorDream: Repurposing Video Diffusion for Embodiment-Aware Robot Data Synthesis
3. MimicGen: A Data Generation System for Scalable Robot Learning using Human Demonstrations
