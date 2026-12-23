# Certificate-Gated Delta Memory for Streaming 3D Reconstruction

## Motivation

Streaming reconstruction methods such as Delta3R compress long-range geometric evidence into a fixed-size recurrent state while relying on anchored sliding-window attention for local correspondence, but neither mechanism enforces a monotone consistency invariant between the compressed global frame and the local window. The same structural gap recurs across MUSt3R's multi-layer memory and Point3R's spatial pointer memory: compression is assumed to preserve the global coordinate frame without an explicit, checkable error bound, so long-range evidence can be overwritten before any inconsistency is detected. This is a meta-level failure of bounded-memory coordinate-frame consistency, not a defect of one memory representation.

## Key Insight

A frame-wise delta update can be made self-certifying by requiring every memory write to preserve a bounded residual between the recurrent state's implied global geometry and an independently anchored local correspondence window, so overwriting long-range evidence becomes conditional on a checkable geometric invariant rather than on content-adaptive write strength alone.

## Method

**What it is.** Certificate-Gated Delta Memory (CGDM) wraps Delta3R's Frame-wise Delta Attention (FDA) with a per-frame coordinate-frame consistency certificate. Inputs are the incoming frame's tokens, the current fixed-size recurrent state, and the anchored sliding-window local correspondences; outputs are the updated recurrent state, a per-frame scalar certificate residual, and a binary write-gate decision, with a bounded rollback buffer when the certificate fails.

**Load-bearing assumption (stated explicitly).** The certificate is only meaningful under assumption A: the anchored sliding window's triangulated geometry G_local/P_local is an unbiased, scale-consistent local estimate of the true global coordinate frame, so a small residual r_t between the candidate recurrent state and the local window certifies that long-range global geometry has been preserved rather than merely that the state agrees with a noisy local estimate. A breaks under failure mode F: degenerate parallax (window triangulation covariance large), dynamic outliers in the window, or scale drift accumulated over hundreds of frames that the window cannot observe. CGDM does not eliminate F; it makes A's failure observable by (i) weighting the certificate by the window's own triangulation covariance so the gate cannot fire on triangulation noise, and (ii) adding a scale-consistency residual term against the window's metric/semi-metric anchor so scale drift is checked rather than assumed away. When A breaks, r_t reflects local triangulation noise or local agreement rather than genuine state drift, and the gate is a consistency check between two estimates that share the same encoder and frame content — a state that has drifted consistently with the local window passes the gate, and the rollback buffer then preserves a consistent-but-wrong frame.

**How it works.**

```pseudocode
# State: S_t (fixed-size recurrent state), W_t (anchored sliding window, length L=8),
#        B_t (bounded rollback buffer, capacity K=4 states)
# Certificate thresholds are per-scene calibrated from the window's triangulation covariance
# (see Calibration below), not fixed constants.
for frame t:
    tokens_t = encode(frame_t)

    # 1. Local anchor geometry from sliding window (independent of S_t)
    G_local, Cov_local = triangulate_anchored(W_t)   # global-frame pointmap + per-point 3x3 covariance
    P_local = poses_from(G_local)                     # relative poses implied by local window
    # Window reliability weight: inverse of mean triangulation covariance trace, normalized
    w_local = 1.0 / (1.0 + mean_trace(Cov_local) / sigma_ref**2)   # sigma_ref = 0.01 (scene units)

    # 2. Candidate delta update (Delta3R FDA, unchanged math)
    dS_t   = FDA_delta(S_t, tokens_t, write_strength=content_adaptive)
    S_cand = S_t + dS_t

    # 3. Implied global geometry of candidate state
    G_state = decode_pointmap(S_cand)                 # state's implied global geometry
    P_state = poses_from(G_state)

    # 4. Certificate residual: bounded coordinate-frame inconsistency
    r_pose  = geodesic_angle(P_state, P_local)        # radians
    r_geo   = chamfer(G_state, G_local) / scale       # scale-normalized
    r_scale = abs(log(scale(G_state) / scale(G_local)))   # scale-consistency term (closes F: scale drift)
    # Per-scene calibrated thresholds (see Calibration); defaults shown
    r_t     = max(r_pose / tau_pose, r_geo / tau_geo, r_scale / tau_scale) * (1.0 / w_local)
    # tau_pose=0.05 rad, tau_geo=0.02, tau_scale=0.01; w_local in (0,1] inflates r_t when window is noisy

    # 5. Gate: accept only if certificate holds
    if r_t <= 1.0:
        S_t = S_cand
        gate_t = 1
    else:
        # partial write: attenuate delta until certificate holds (bisection, 3 steps)
        alpha = bisect_alpha(S_t, dS_t, G_local, P_local, steps=3)
        S_t = S_t + alpha * dS_t
        gate_t = 0

    # 6. Rollback buffer: keep last K certified states for long-range evidence
    B_t = push(B_t, S_t) if gate_t == 1 else B_t
    if r_t > 1.0 and alpha == 0:
        # certificate unattainable: restore most recent certified state, flag frame
        S_t = B_t[-1]; flag_t = 'certificate_fail'

    # 7. Emit per-frame certificate and geometry
    emit(S_t, r_t, gate_t, G_state)
```

**Calibration (per-scene, from the window's own triangulation covariance).** Before streaming a scene, run the first 16 frames through the unchanged pipeline and record (r_t, ground-truth pose error) pairs on a held-out calibration subset of 512 frames drawn from the same scene's window statistics. Set tau_pose, tau_geo, tau_scale to the 95th percentile of the corresponding residual component on frames whose ground-truth pose error is below the scene's median error, so the gate cannot fire on triangulation noise. If fewer than 512 calibration frames are available, fall back to the defaults above. Report the fraction of frames triggering bisection; if it exceeds 20%, replace the 3-step bisection with a single learned attenuation head (2-layer MLP, hidden=128, GeLU, output in [0,1]) to keep per-frame cost bounded.

**Why this design.** We chose a geometric certificate computed from an independently anchored sliding window over a learned confidence head because the local window provides a ground-truth-adjacent reference that does not share the recurrent state's compression path, accepting the cost that the certificate is only as reliable as the window's triangulation quality. We chose a bisection-based partial write over a hard reject because a hard reject discards informative frame content and stalls adaptation, accepting the cost of up to three extra forward evaluations per failing frame. We chose a bounded rollback buffer of K=4 certified states over unbounded history because long-range evidence must survive overwrites without violating the fixed-memory constraint, accepting the cost that evidence older than K certified states is still lost. We chose to keep Delta3R's FDA math unchanged and gate only its write, rather than redesigning the memory representation as Point3R's explicit spatial pointers do, because the target is the missing consistency invariant, not the memory substrate; a domain expert would not describe this as a variant of Point3R's pointer memory or of MUSt3R's multi-layer memory, since neither computes a per-frame residual against an independent local anchor nor makes writes conditional on it. The covariance weighting and scale-consistency term are specifications of the same certificate, not new mechanisms: they make the existing residual r_t robust to the failure mode F that the original design already conceded.

**Why it measures what we claim.** The certificate residual r_t operationalizes coordinate-frame consistency because the anchored sliding window's triangulated geometry is assumed to be an unbiased, scale-consistent local estimate of the true global frame (assumption A); this assumption fails when the window contains degenerate parallax or dynamic outliers, in which case r_t reflects local triangulation noise rather than genuine state drift, and the covariance weight w_local is the concrete term that exposes this failure rather than hiding it. The gate decision gate_t measures whether compression preserved the global frame because a candidate state that agrees with the independent local anchor is assumed to have retained long-range geometry; this assumption fails when the state has already drifted in a direction the local window cannot observe (e.g., scale drift accumulated over hundreds of frames), in which case gate_t reflects local agreement rather than global correctness, and the r_scale term is the concrete check that makes this failure mode observable. The rollback buffer's retention of certified states measures preservation of long-range evidence because certified states are assumed to be mutually consistent; this assumption fails when an early certificate was itself accepted under a noisy window, in which case the buffer preserves a consistent-but-wrong frame rather than ground truth.

## Contribution

(1) A certificate-gated delta memory mechanism that couples Delta3R's frame-wise recurrent update to an independently anchored local correspondence window via a per-frame geometric residual and a bisection-based partial-write gate. (2) A bounded rollback buffer design that retains certified states so long-range evidence survives overwrites under a fixed memory budget. (3) A per-frame auditability interface emitting a scalar certificate residual and gate decision alongside reconstructed geometry.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | Extended SpatialBench Dense (119 scenes, 16 datasets) | Multi-dataset long-sequence stress test for drift |
| Primary metric | AUC@30 of camera pose trajectory | Directly measures accumulated pose drift under streaming |
| Secondary metric | Fraction of frames triggering bisection; gate false-positive/false-negative rate vs. ground-truth pose error | Grounds certificate reliability claims |
| Baseline | Delta3R Direct Mode | Ungated delta memory; isolates certificate contribution |
| Baseline | Token-wise KDA streaming | Fixed recurrent memory; tests gate against compression drift |
| Baseline | Point3R | Explicit spatial pointer memory; alternative memory substrate |
| Ablation-of-ours | CGDM with hard reject gate (no bisection, no rollback) | Isolates partial-write and rollback components |
| Ablation-of-ours | CGDM with fixed thresholds (no per-scene covariance calibration) | Isolates calibration contribution |
| Ablation-of-ours | CGDM without r_scale term | Isolates scale-consistency contribution |
| Calibration set | 512 held-out frames per scene (first 16 frames) | Per-scene threshold calibration from window covariance |

### Why this setup validates the claim

The central claim is that error accumulation in fixed-size recurrent streaming reconstruction is caused by uncompressed, unverified writes into the recurrent state, and that a per-frame coordinate-frame consistency certificate can detect and attenuate those writes before they corrupt long-range geometry. The extended SpatialBench Dense benchmark is the right testbed because it spans 119 scenes from 16 datasets with long sequences, so drift that only manifests after hundreds of frames becomes visible in AUC@30 rather than being masked by short clips. Delta3R Direct Mode is the key baseline: it shares our FDA math and memory budget but lacks the gate, so any AUC@30 gap on drift-prone scenes is attributable to the certificate itself, not to a different memory substrate. Token-wise KDA tests whether the gate's benefit survives a different recurrent update rule, and Point3R tests whether the gain is specific to gating an implicit recurrent state rather than a generic property of any memory. The hard-reject ablation is the falsifiability lever: if the gain comes from the certificate's detection signal, the ablation should retain most of the benefit; if it comes from partial writes or rollback, the ablation should lose it. The fixed-threshold and no-r_scale ablations directly test the load-bearing assumption A: if the covariance calibration and scale term contribute nothing, then the certificate is measuring local agreement rather than global coordinate-frame consistency. The calibration experiment (512 held-out frames per scene) measures the correlation between r_t and ground-truth pose error and reports gate false-positive/false-negative rates under controlled low-parallax and dynamic-outlier conditions, which is the concrete evidence that A holds or fails. AUC@30 is the right primary metric because it integrates pose accuracy over the full trajectory rather than measuring per-frame error, which is exactly where accumulated coordinate-frame inconsistency shows up.

### Expected outcome and causal chain

**vs. Delta3R Direct Mode** — On a case where a long sequence contains a stretch of low-parallax or motion-blurred frames, the baseline writes content-adaptive deltas into its fixed recurrent state unconditionally, so a mis-estimated relative pose is absorbed as if it were valid geometry and the state drifts in a direction no later frame can correct. Our method instead computes the candidate state's implied geometry against the independently triangulated sliding window and attenuates or rejects the delta when the residual exceeds the certificate threshold, so the drifted update never fully enters the state. We expect a noticeable AUC@30 gap concentrated on long, low-parallax scenes, with near-parity on short high-parallax scenes where the baseline rarely drifts. The covariance weight w_local is expected to suppress gate firings on low-parallax windows where triangulation noise would otherwise inflate r_t, and the r_scale term is expected to catch scale drift that the pose and geometry terms miss.

**vs. Token-wise KDA streaming** — On a case where the recurrent state must compress many frames into a fixed budget, the baseline's token-wise update overwrites long-range evidence without any check that the new tokens are geometrically consistent with the existing state, so error accumulates silently and the trajectory bends over hundreds of frames. Our method instead gates each frame's write on agreement with the local anchor, so inconsistent tokens are partially written and the state retains its prior long-range geometry. We expect the gap to widen with sequence length and to be largest on the longest scenes in SpatialBench Dense, while both methods remain close on short sequences.

**vs. Point3R** — On a case where an early frame is observed under a noisy window and its pointer memory is updated with a slightly wrong global position, the baseline's explicit spatial pointers retain that error as a fixed anchor, and later frames are fused into a consistently shifted scene. Our method instead keeps a bounded rollback buffer of certified states and can restore the most recent certified state when the certificate becomes unattainable, so a single bad early acceptance does not permanently anchor the scene. We expect our method to show a smaller tail of catastrophic trajectory failures and a modest AUC@30 advantage on scenes with early noisy segments, with parity elsewhere. The calibration experiment is expected to show that r_t correlates with ground-truth pose error on frames where the window is reliable (high w_local) and decorrelates where w_local is low, which is the direct test of assumption A.

### What would falsify this idea

If the AUC@30 gain over Delta3R Direct Mode is uniform across all scene subsets rather than concentrated on long, low-parallax, drift-prone scenes, or if the hard-reject ablation retains the full gain (showing the bisection and rollback components contribute nothing), or if the calibration experiment shows r_t does not correlate with ground-truth pose error even on high-w_local frames (showing assumption A fails and the certificate measures local agreement rather than global consistency), then the certificate is not detecting genuine coordinate-frame drift and the central claim is wrong.

## References

1. Delta3R: Delta Memory for Streaming 3D Reconstruction
