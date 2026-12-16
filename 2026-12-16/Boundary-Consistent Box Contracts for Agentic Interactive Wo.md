# Boundary-Consistent Box Contracts for Agentic Interactive World Models

## Motivation

Interactive world models that combine explicit agent-built state with generative rendering must keep the two synchronized across clip boundaries, but the current interface in JiT-World treats 2D projections of object-level 3D boxes as a one-way spatial-intent proxy with no verification or correction loop. Structurally, this fails because the streaming video model supplies unconstrained appearance and motion detail that can drift from the agent's box/NPC program state, and once a clip boundary passes, the divergence is baked into the next conditioning input rather than detected and repaired. The same gap recurs across image-to-video world models such as MiniTwin and autogressive world models with retrieval-augmented state conditioning, where explicit state and rendered output are never reconciled at the boundary.

## Key Insight

Treating each clip boundary as a closed-loop reconciliation invariant—where projected box/program state is re-rendered and compared against the video model's output, and any divergence forces an explicit correction to the agent state or conditioning before the next clip—makes the 2D-box interface a bidirectional contract whose consistency is enforced rather than assumed.

## Method

**What it is.** We introduce **Boundary-Consistent Box Contracts (BCBC)**, a closed-loop interface layer around JiT-World's agentic world model. Its inputs are the agent's current 3D box and NPC program state, the user camera trajectory, and the streaming video model's rendered clip; its outputs are a corrected world state and corrected conditioning for the next clip boundary, plus a per-boundary consistency report.

**Load-bearing assumption (stated explicitly).** BCBC assumes that a per-object divergence signal computed between the agent's projected state and the video model's rendered pixels is attributable to agent-state staleness rather than to legitimate view-dependent rendering novelty, occlusion/camera-motion flow error, or segmentation failure. Because the correction step edits the agent's explicit state to match the rendered output, any measurement artifact that is not filtered out would be silently absorbed into the explicit world state and carried forward by the retrieval-augmented global state, converting a rendering or measurement error into permanent state corruption. The boundary test is therefore made two-sided and attribution-aware before any state edit is licensed, and every edit is logged as a reversible hypothesis rather than an overwrite.

**How it works.**

```pseudocode
# At each clip boundary t:
# 1. Project explicit state into the conditioning surface
P_t = project_boxes_and_programs(S_t, camera_t)        # 2D boxes + NPC motion tracks
C_t = encode_conditioning(P_t, global_state_t)        # conditioning tensor for video model

# 2. Render the clip
V_t = streaming_video_model(C_t, length=L)             # rendered video clip, L=16 frames

# 3. Re-project and compare against rendered output
Q_t = re_project(S_t, camera_t, V_t)                   # object-level appearance/motion checks
#    - appearance: masked DINOv2 feature distance per box (ViT-B/14, 768-d, mask = box ∩ seg)
#    - motion: projected NPC trajectory vs. optical-flow track (RAFT, 2-frame stride)
#    - geometry: box overlap/IoU against segmentation masks (SAM, box-prompted)
D_t = {appearance_d: d_app, motion_d: d_mot, geometry_d: d_geo}

# 4. Two-sided, attribution-aware divergence test
# 4a. Online per-object null distribution: re-render the SAME state S_t with K=3
#     independent noise seeds and no state change; collect D_null[obj] = {d_app, d_mot, d_geo}
#     over those K re-renderings. This measures the model's own rendering variance.
# 4b. Per-object z-score against the null:
z[obj] = (D_t[obj] - mean(D_null[obj])) / (std(D_null[obj]) + eps), eps=1e-6
# 4c. Corroboration gate: an edit is licensed only if at least TWO independent signals
#     exceed their null-calibrated threshold tau_null[obj] (z > 2.0), AND the geometry
#     signal is one of them (geometry is the least artifact-prone).
# 4d. Threshold tau_null[obj] is the 95th percentile of D_null[obj] from the K re-renderings,
#     recomputed online per boundary; the offline calibration split (512 ground-truth-state
#     clips, stratified by object class) is used only to initialize the null and to report
#     an artifact floor per class.
if corroborated(D_t, D_null, z, tau_null):
    # 5a. Correct the agent-built state first, as a bounded reversible delta
    delta = agent_propose_minimal_edit(S_t, D_t, V_t)   # box pose/extent or NPC program params
    delta = clip_delta(delta, max_pose=0.10m, max_extent=0.05m, max_param=0.10)  # bounded
    S_t_hyp = apply_delta(S_t, delta)                    # hypothesis, not overwrite
    # 5b. Re-project and re-condition
    P_t = project_boxes_and_programs(S_t_hyp, camera_t)
    C_t = encode_conditioning(P_t, global_state_t)
    # 5c. Re-render a short repair clip and verify the edit reduces divergence
    V_t = streaming_video_model(C_t, length=L_repair)    # L_repair=8 frames
    D_repair = re_project(S_t_hyp, camera_t, V_t)
    if reduces_divergence(D_repair, D_t, margin=0.05):
        S_t = S_t_hyp                                   # accept edit
        log_edit(t, delta, D_t, D_repair, accepted=True)
    else:
        # rollback: keep original state, do not propagate the hypothesis
        S_t = S_t
        log_edit(t, delta, D_t, D_repair, accepted=False)
        # re-condition with original state; no further edit attempts this boundary
        P_t = project_boxes_and_programs(S_t, camera_t)
        C_t = encode_conditioning(P_t, global_state_t)

# 6. Update retrieval-augmented global state (only accepted state is carried forward)
G_{t+1} = update_global_state(G_t, S_t, V_t, D_t, accepted_edits)

# 7. Emit contract record
emit_boundary_record(t, D_t, D_null, z, corrected=bool(accepted), delta, S_t, C_t)
```

The correction in step 5a is a constrained edit: the coding agent receives the per-object divergence vector and the rendered clip, and is required to output a minimal edit to box pose/extent or NPC program parameters that reduces the divergence, verified by re-projection before acceptance. The edit is bounded (pose ≤0.10 m, extent ≤0.05 m, program parameter ≤0.10 in normalized units) and reversible: if the re-rendered repair clip does not reduce divergence by at least 5%, the edit is rolled back and logged as a rejected hypothesis rather than overwriting `S_t`. The correction loop has a fixed iteration budget of 1 edit attempt per boundary (no retries within a boundary), so wall-clock cost per boundary is bounded. Thresholds `tau_null[obj]` are estimated online per object from K=3 re-renderings of the unchanged state, so the test measures drift relative to the model's own rendering variance rather than an assumed stationary calibration; the offline calibration split (512 clips, stratified by object class) initializes the null and reports an artifact floor per class.

**Why this design.** We chose an explicit re-projection-and-compare invariant over a learned consistency head because the divergence we care about is defined between two surfaces that already exist—the agent's projected boxes and the video model's rendered pixels—so a learned head would introduce an unidentifiable proxy where a direct geometric and appearance comparison is available, accepting the cost that we must define per-object thresholds and masked feature extractors. We chose to correct the agent-built state first and the conditioning second, rather than only re-conditioning the video model, because the root cause of drift is the agent's explicit state becoming stale relative to what the video model rendered; correcting only conditioning would leave the explicit world state wrong and compound errors across boundaries, accepting the cost of slower agent edits. We chose retrieval-augmented global state conditioning at the boundary over extending the video model's context window because the abstract of Learning World Models for Interactive Video Generation reports that extended context windows and naive RAG are less effective for video generation, so we use retrieval only to carry the corrected global state forward, accepting the cost of a retrieval index over object states. This is not a variant of JiT-World's one-way 2D-box interface: JiT-World projects boxes into 2D and never compares the rendered output back against the explicit state, whereas BCBC makes the boundary a verified contract with a correction obligation. We chose a two-sided, corroboration-gated test with an online null distribution over a single-signal threshold because the divergence signals are not individually attributable to state staleness—appearance can reflect view-dependent novelty and motion can reflect flow error—so a single-modality exceedance must not license a state edit, accepting the cost of K=3 extra re-renderings per boundary and a stricter gate that may miss some true drift.

**Why it measures what we claim.** The per-object appearance divergence `d_app` measures appearance consistency between explicit box state and rendered output because we assume the masked DINOv2 feature of the rendered object should match the feature of the object's canonical appearance stored in the agent state; this assumption fails when the video model legitimately renders novel view-dependent appearance not present in the canonical feature, in which case `d_app` reflects view-dependent rendering novelty rather than state drift. The motion divergence `d_mot` measures motion consistency because we assume the projected NPC trajectory is the ground-truth motion the video model was conditioned on; this assumption fails when the video model's optical flow is corrupted by occlusion or fast camera motion, in which case `d_mot` reflects flow estimation error rather than program-state divergence. The geometry divergence `d_geo` measures spatial-intent fidelity because we assume segmentation masks of rendered objects correspond to the projected boxes; this assumption fails when the video model renders an object outside its box, in which case `d_geo` correctly reflects a contract violation rather than a measurement artifact. The boundary correction flag measures closed-loop synchronization because we assume that a corroborated divergence above the online null-calibrated threshold indicates a real state-render mismatch; this assumption fails when the null distribution is estimated from too few re-renderings or a new object class is not covered, in which case the flag reflects threshold miscalibration rather than true drift. The artifact floor—measured by running each divergence under ground-truth state with no state change—quantifies how much of each signal is attributable to rendering variance rather than state staleness, and the corroboration gate ensures that no single artifact-prone signal can force a state edit.

## Contribution

(1) A closed-loop boundary reconciliation invariant, BCBC, that converts JiT-World's one-way 2D-box spatial-intent interface into a bidirectional contract with explicit per-object appearance, motion, and geometry divergence checks and a constrained correction obligation at every clip boundary. (2) A calibrated per-object thresholding procedure derived from a ground-truth-state calibration split, together with a retrieval-augmented global state update that carries corrected state across boundaries. (3) A boundary-level consistency report and correction trace that makes state-render divergence auditable across long interactive rollouts.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Procedural 3D navigation suite with long-horizon object interactions (RetroAct-style, 974 envs, 512-clip calibration split) | Ground-truth boxes and programs enable exact drift measurement |
| Dataset (transfer) | Real indoor video with reconstructed boxes (DRAWER-style) and a game-engine photorealistic environment | Tests generality beyond the synthetic suite |
| Primary metric | Boundary state-render divergence, calibrated per object class via online null | Directly measures contract violation at clip boundaries |
| Secondary metric | Artifact floor per divergence signal under ground-truth state | Separates rendering variance from state staleness |
| Baseline | JiT-World (one-way 2D-box interface) | Tests whether closed-loop feedback is necessary |
| Baseline | Re-conditioning-only variant | Tests whether correcting explicit state matters |
| Baseline | Extended-context video model | Tests retrieval-augmented state against context extension |
| Baseline | Autoregressive retrieval-conditioned model (Learning World Models for Interactive Video Generation) | Tests contract on a structurally different world model |
| Ablation-of-ours | BCBC without retrieval-augmented global state | Isolates contribution of retrieval state carry-over |
| Ablation-of-ours | BCBC with single-signal threshold (no corroboration gate) | Isolates contribution of attribution-aware test |
| Ablation-of-ours | BCBC without rollback (accept all edits) | Isolates contribution of reversible hypothesis logging |

### Why this setup validates the claim

The central claim is that a verified boundary contract—re-projecting explicit agent state, comparing it against rendered pixels, and correcting the state before re-conditioning—reduces compounding drift relative to one-way conditioning. The procedural suite supplies ground-truth box poses, NPC programs, and appearance attributes, so divergence can be decomposed into true state-render mismatch versus measurement artifact, which is what makes the metric falsifiable rather than a proxy. JiT-World tests the sub-claim that one-way projection is insufficient; the re-conditioning-only variant tests the sub-claim that correcting conditioning without correcting explicit state leaves the root cause intact; the extended-context model tests the sub-claim that retrieval-augmented global state is a better carry-over mechanism than context extension. The autoregressive retrieval-conditioned baseline tests whether the contract mechanism is a JiT-World-specific patch or a general interface. The ablations isolate the retrieval state, the corroboration gate, and the rollback mechanism. The artifact-floor control measures each divergence signal under ground-truth state with no state change, quantifying how much of each signal is rendering variance rather than state staleness. Boundary divergence is the right metric because the predicted failure is localized at clip boundaries and compounds across them, so a boundary-level measure detects the effect where the mechanism operates rather than averaging it away over whole clips.

### Expected outcome and causal chain

**vs. JiT-World (one-way 2D-box interface)** — On a case where the user camera revisits an object after several clip boundaries and the agent's box has drifted from the rendered object, JiT-World keeps projecting the stale box and never compares rendered pixels back, so the error compounds across boundaries. Our method re-projects and compares at each boundary, detects the per-object divergence, and applies a minimal agent edit before re-conditioning, so we expect a noticeably lower boundary divergence on revisit-heavy trajectories, with parity on short single-clip segments where no compounding can occur.

**vs. Re-conditioning-only variant** — On a case where the video model renders an object displaced from its box and the variant only re-encodes conditioning without editing the explicit state, the rendered clip is locally repaired but the agent's box remains wrong, so the same divergence reappears at the next boundary. Our method corrects the agent-built state first and verifies the edit by re-projection, so we expect the variant's divergence to spike again at subsequent boundaries while ours stays near the calibrated threshold, with the gap growing with the number of boundaries after the trigger.

**vs. Extended-context video model** — On a case where an object leaves the view for many clips and returns with changed pose, the extended-context model must recover the state from a long token window and, as reported for long video generation, loses coherence, whereas our method retrieves the corrected global state explicitly at the boundary. We expect the extended-context baseline to show elevated divergence concentrated on long out-of-view gaps, while our method shows a smaller gap that is roughly flat across gap lengths, isolating the retrieval carry-over as the cause.

**vs. Autoregressive retrieval-conditioned model** — On a case where the autoregressive model's retrieved state is not reliably honored (limited in-context learning), its boundary divergence should rise with the number of boundaries even when retrieval is correct. Our method's corroboration gate and rollback prevent corrupted state from being carried forward, so we expect our divergence to remain near the online null threshold while the baseline's grows, demonstrating that the contract mechanism is not JiT-World-specific.

**vs. BCBC without retrieval-augmented global state** — On a case where an object leaves view and returns, the no-retrieval ablation must reconstruct state from the current clip alone, so we expect elevated divergence on long-gap returns relative to full BCBC, isolating the retrieval carry-over as the cause of the gap-length flatness.

**vs. BCBC with single-signal threshold (no corroboration gate)** — On a case where view-dependent appearance novelty inflates `d_app` without true state drift, the single-signal variant will trigger spurious edits and corrupt the explicit state, so we expect its divergence to rise on novel-view trajectories while full BCBC stays near the null threshold, isolating the attribution-aware gate as the cause.

**vs. BCBC without rollback (accept all edits)** — On a case where a measurement artifact triggers an edit that does not reduce divergence, the no-rollback variant will propagate the corrupted state, so we expect its divergence to compound across subsequent boundaries while full BCBC rolls back and stays near the null threshold, isolating the reversible hypothesis logging as the cause.

### What would falsify this idea

If the boundary divergence gain is uniform across all trajectory subsets rather than concentrated on revisit-heavy, long-gap, and multi-boundary cases where the predicted compounding failure occurs, the closed-loop contract is not the cause of the improvement. Likewise, if the state-corrected variant and the re-conditioning-only variant show indistinguishable divergence at subsequent boundaries, correcting explicit state first is not doing the work the claim assigns to it. If the artifact floor under ground-truth state is comparable in magnitude to the measured divergence on revisit-heavy trajectories, the divergence signals are not attributable to state staleness and the correction obligation is not licensed.

## References

1. Just-in-Time Worlds: An Agentic World Model That Grows Where You Go
