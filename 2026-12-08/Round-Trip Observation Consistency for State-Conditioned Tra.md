# Round-Trip Observation Consistency for State-Conditioned Traffic Video World Models

## Motivation

State-conditioned traffic world models such as Seoul Drive Model (E1) and SceneDiffuser++ (E3) generate video from a simulated state, but the conditioning is strictly one-way: nothing checks that the rendered world is what the simulated agents would actually perceive. The Consensus Cache in E1 enforces appearance agreement across independently generated views, not agreement between the state the generator was conditioned on and the state recoverable from the pixels an agent observes. This is structural — the simulation state is the sole conditioning signal and no quantity in the pipeline is a function of the rendered video fed back to the agents, so a plausible-looking but state-inconsistent render is never penalized, and what-if reasoning inherits that inconsistency.

## Key Insight

If a frozen inverse-perception probe recovers the conditioning state from rendered video and the simulation is re-rolled from that recovered state, the divergence between the two rollouts is a measurable round-trip residual whose gradient through the generator is exactly the state-video inconsistency the one-way pipeline cannot see.

## Method

**What it is.** We introduce ROC (Round-trip Observation Consistency), a training objective and evaluation protocol that makes the state→video conditioning of a traffic world model verifiable in the reverse direction. Inputs: the traffic simulator's state trajectory `s_{1:T}` (agent poses, velocities, signal phases), a conditioned video generator `G`, and an inverse-perception probe `P` that is frozen within each fine-tuning epoch and re-calibrated across epochs on a held-out snapshot of `G`'s own renders (see Phase 2b). Outputs: a consistency loss `L_roc` used to fine-tune `G`, and a per-window consistency score `rho` reported as an evaluation metric.

**Load-bearing assumption (stated explicitly).** ROC assumes that a probe `P` whose error is calibrated on `G`'s render distribution (not only on real footage) recovers the conditioning state from rendered pixels to within that calibrated error, so that any round-trip residual above the calibrated floor is attributable to the generator rather than to the probe. This assumption fails when `G` produces artifacts outside the probe's calibrated render distribution (e.g., novel vehicle types, low light); in that case `res_w` reflects probe failure rather than generator inconsistency. To make this failure visible rather than silent, Phase 2b measures probe error on rendered clips and Phase 4 reports an OOD flag per window.

**How it works.**

```pseudocode
# Phase 1 — forward render (unchanged conditioning)
for window w in [1..W]:
    frames_w = G(s_w, streetview_w)          # s_w: agent boxes/vels + signals

# Phase 2 — inverse perception on rendered pixels (probe P frozen within epoch)
# P is a detector+tracker (Faster R-CNN + ByteTrack, pretrained on real street footage)
# P is frozen within each fine-tuning epoch; across epochs it is re-calibrated (Phase 2b)
s_hat_w = P(frames_w)                        # recovered boxes, velocities, signal state

# Phase 2b — per-epoch probe calibration on G's own render distribution
# At the start of each fine-tuning epoch, freeze a snapshot G_epoch of G.
# Render a calibration set C_epoch of N_cal=256 windows from held-out s_w with G_epoch.
# Measure P's error on C_epoch against the known conditioning state s_w:
#   err_render = mean_{w in C_epoch} D_state( P(G_epoch(s_w)), s_w )
#   tau_epoch  = 95th percentile of err_render over C_epoch
# P's weights are NOT updated from this calibration; only tau_epoch is set.
# Also measure P's error on held-out REAL clips (N_real=256) for reference:
#   err_real = mean D_state( P(real_clip), real_state )

# Phase 3 — round-trip re-roll in the simulator
# re-roll the SAME client agents from s_hat_w for H=2s with identical policies
s_roll_w    = SIM.rollout(init = s_hat_w, policy = pi_client, horizon = H)
s_roll_gt_w = SIM.rollout(init = s_w,     policy = pi_client, horizon = H)

# Phase 4 — round-trip residual, gated to windows where P is trustworthy
res_w = D( s_roll_w , s_roll_gt_w )          # trajectory divergence (ADE + signal-phase mismatch)
gate_w = 1[ D_state(s_hat_w, s_w) < tau_epoch ]   # tau_epoch from Phase 2b, NOT from real clips
oos_w  = 1[ D_state(s_hat_w, s_w) >= tau_epoch ]  # OOD flag: reported, not silently dropped
L_roc  = mean_w( gate_w * res_w )

# Phase 5 — joint fine-tune of G only (P and SIM frozen)
L_total = L_diffusion(G) + lambda * L_roc      # lambda = 0.1, annealed linearly to 0.01
G <- G - eta * grad_{G} L_total

# Evaluation protocol (no training): report rho = mean_w res_w, per-agent rho_i,
# and gate coverage = mean_w gate_w (fraction of windows retained).
```

`D` is a fixed, non-learned metric (sum of per-agent average displacement error over the horizon plus an indicator for signal-phase mismatch), so the residual cannot be gamed by a learned critic. `D_state` is the same per-agent displacement + signal-mismatch metric applied to recovered vs. conditioning state. The gate `gate_w` is the only place a threshold appears; it is set from `P`'s error on `G`'s own renders (`tau_epoch`, Phase 2b), not from the model's own confidence and not from real-clip error alone. Windows with `oos_w = 1` are reported as an OOD fraction alongside `rho` so the gate's coverage is auditable.

**Why this design.** We chose a probe `P` that is frozen within each epoch and re-calibrated across epochs over a jointly trained inverse model because a co-adapted probe would drift with `G` and the residual would shrink toward zero without the render improving — the probe must be a fixed measuring stick within the window in which it is used, accepting the cost that `P`'s own errors on out-of-distribution renders become a floor on measurable consistency. We chose to re-roll the simulator from the recovered state rather than compare `s_hat_w` to `s_w` directly because only the rollout exposes whether the recovered state drives the same downstream reactions (the property what-if reasoning depends on), accepting the cost of a second simulator pass per window. We chose a non-learned divergence `D` over a learned discriminator because a discriminator would collapse onto appearance cues already captured by the Consensus Cache (E1), accepting the cost that `D` is less sensitive to subtle perceptual artifacts. We chose to fine-tune only `G` while freezing `P` and `SIM` because the simulator is the ground-truth surface the world model must match, accepting the cost that some inconsistency attributable to simulator discretization cannot be corrected and must be gated out. A domain expert would not describe this as a variant of Seoul Drive Model's Consensus Cache: the cache is a retrieval-style appearance store across views of one world, whereas ROC computes a counterfactual re-rollout divergence that retrieval cannot produce, and it is not a composition of an off-the-shelf detector with an off-the-shelf diffusion loss because the gate and the re-roll are what tie the two into a single consistency quantity.

**Why it measures what we claim.** The round-trip residual `res_w` measures state-video consistency because the assumption that a probe `P` calibrated on `G`'s render distribution (Phase 2b) recovers the conditioning state from rendered pixels to within that calibrated error implies that any residual above the calibrated floor is attributable to the render rather than to the probe; this assumption fails when `G` produces artifacts outside the probe's calibrated render distribution (e.g., novel vehicle types, low light), in which case `res_w` reflects probe failure rather than generator inconsistency and `oos_w` flags the window. The gate `gate_w` measures probe trustworthiness because the assumption that per-epoch render-calibrated probe error upper-bounds in-epoch render error holds when the render distribution is stable within an epoch; this assumption fails on stylized or low-light renders, in which case the gate excludes the window and the reported OOD fraction rises, making the exclusion auditable rather than silent. The re-roll divergence `D(s_roll_w, s_roll_gt_w)` measures behavioral consequence of inconsistency because the assumption that identical client policies amplify state differences monotonically over the horizon holds for the reactive agents in E1; this assumption fails for saturated or stopped traffic, in which case the divergence under-reports inconsistency. The frozen-within-epoch probe choice measures consistency against a fixed yardstick because the assumption that a non-co-adapted probe cannot be gamed by `G` holds only if `G` never sees `P`'s gradients within an epoch; this fails if fine-tuning leaks probe statistics through the loss, in which case `rho` becomes a self-fulfilling metric.

## Contribution

(1) A round-trip observation-consistency objective (ROC) that couples a frozen real-data inverse-perception probe, a simulator re-rollout, and a non-learned divergence into a single trainable consistency residual for state-conditioned video generators. (2) The design principle that consistency metrics for world models must use a non-co-adapted probe and non-learned divergence, with gating calibrated on real-data probe error, to avoid self-fulfilling consistency scores. (3) A per-window and per-agent consistency score `rho` that serves as a diagnostic for whether a state-conditioned traffic world model supports trustworthy what-if reasoning.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Seoul Drive Model simulated scenarios (E1) | Provides state trajectories plus street-view grounding for re-roll. |
| Primary metric | Round-trip consistency score rho (mean_w res_w) | Directly quantifies state-video divergence we claim to reduce. |
| Secondary metric | Gate coverage (mean_w gate_w) and OOD fraction (mean_w oos_w) | Audits whether gate silently excludes worst windows. |
| Baseline | Seoul Drive Model (unmodified) | Tests whether round-trip objective improves existing coupling. |
| Baseline | Consensus-Cache-augmented Seoul Drive Model | Tests whether re-roll adds value beyond appearance coupling. |
| Baseline | Jointly-trained inverse probe variant | Tests whether frozen-within-epoch probe is essential vs co-adaptation. |
| Baseline | Direct-state-comparison (no re-roll) | Tests whether simulator re-roll adds discriminative power. |
| Ablation-of-ours | ROC without per-epoch render calibration (real-clip gate only) | Tests whether render-calibrated gate prevents probe-failure contamination. |
| Ablation-of-ours | ROC without OOD reporting (silent gate) | Tests whether OOD flag makes exclusions auditable. |

### Why this setup validates the claim

The central claim is that fine-tuning a state-conditioned video generator against a probe calibrated on the generator's own render distribution plus simulator re-rollout yields measurably more consistent state-video coupling than existing coupling, and that this gain is attributable to the frozen-within-epoch probe and re-roll design rather than to generic training. The Seoul Drive Model scenarios are the right substrate because they expose both the conditioning state and the reactive client policies needed for re-rollout, so the residual is computable end-to-end. The unmodified Seoul Drive Model baseline tests the sub-claim that our objective adds value beyond existing appearance-cache coupling; the Consensus-Cache-augmented baseline tests the sub-claim that re-rollout adds discriminative power beyond appearance coupling alone; the jointly-trained-probe baseline tests the sub-claim that a non-co-adapted yardstick is necessary to avoid a self-fulfilling metric; the direct-state-comparison baseline tests the sub-claim that re-rollout exposes behavioral consequences that plain state matching misses. The gate ablations isolate the sub-claims that per-epoch render calibration prevents the metric from silently excluding the worst windows and that OOD reporting makes exclusions auditable. rho is the correct primary metric because it is the exact quantity the method optimizes and the exact quantity the contribution promises to make verifiable, so a falsifiable test is simply whether rho drops where the predicted failure modes live, with gate coverage and OOD fraction reported alongside so the drop cannot be attributed to silent exclusion.

### Expected outcome and causal chain

**vs. Seoul Drive Model (unmodified)** — On a case where a what-if request changes signal phase mid-window, the unmodified model produces frames whose rendered signal state and vehicle reactions drift from the conditioning trajectory because its Consensus Cache enforces cross-view appearance consistency but never checks that rendered pixels recover the simulated state. Our method instead re-rolls the simulator from the probe-recovered state and penalizes divergence, so we expect a visible rho reduction concentrated on signal-transition and multi-agent-interaction windows, with near-parity on static straight-road windows where appearance coupling already suffices, and with gate coverage reported per subset to confirm the reduction is not an artifact of exclusion.

**vs. Consensus-Cache-augmented Seoul Drive Model** — On a case where the cache enforces consistent vehicle appearance across views but the rendered vehicle positions drift from the conditioning state, the cache-augmented model still reports low appearance inconsistency because the cache only checks cross-view agreement. Our method instead re-rolls from the probe-recovered state, so positional drift amplifies into trajectory divergence, and we expect our rho to be elevated on these windows while the cache-augmented baseline's appearance metric stays low — the gap that shows re-rollout contributes beyond appearance coupling.

**vs. Jointly-trained inverse probe variant** — On a case where the generator develops a rendering shortcut (e.g., consistently drawing vehicles slightly larger), the jointly-trained probe adapts to that shortcut and reports low residual because its gradients co-drift with the generator. Our method instead keeps the probe frozen within each epoch and re-calibrates only the gate threshold on held-out renders, so the shortcut remains visible as residual, and we expect the joint variant to show rho collapsing toward near-zero on shortcut-prone windows while our rho stays elevated there — the diagnostic gap that proves the frozen-within-epoch probe is doing work.

**vs. Direct-state-comparison (no re-roll)** — On a case where the probe recovers boxes that are individually close but slightly misordered in velocity, direct state comparison reports small error because per-agent displacement is nearly right, yet the downstream client reactions diverge sharply. Our method instead re-rolls both recovered and ground-truth states through identical policies, so the misordering amplifies into trajectory divergence, and we expect our rho to flag these windows as inconsistent while direct comparison calls them clean — a gap concentrated on reactive multi-agent subsets.

**vs. ROC without per-epoch render calibration (real-clip gate only)** — On a case where the generator produces low-light renders outside the probe's real-data distribution, the real-clip gate cannot detect the distribution shift and admits windows where probe error is large, so rho is contaminated by probe failure. Our method instead sets tau_epoch from the probe's error on G's own renders, so those windows are flagged as OOD and reported, and we expect the real-clip-gate ablation to show inflated rho variance and a higher OOD fraction that is invisible in its reported rho.

**vs. ROC without OOD reporting (silent gate)** — On a case where the gate excludes a large fraction of windows, the silent-gate variant reports rho on the retained subset without disclosing coverage, so a low rho could reflect exclusion rather than consistency. Our method instead reports gate coverage and OOD fraction alongside rho, and we expect the silent-gate ablation to show lower rho on a smaller retained set, demonstrating that the OOD flag is necessary for auditability.

### What would falsify this idea

If the rho improvement is uniform across all window subsets — including static straight-road windows where no re-roll amplification or signal-transition effect is predicted — rather than concentrated on signal-transition, multi-agent-reactive, and shortcut-prone windows, then the gain is attributable to generic fine-tuning rather than to the round-trip mechanism, and the central claim is wrong. Additionally, if gate coverage drops sharply on the windows where rho improves, the improvement is attributable to exclusion rather than to consistency.

## References

1. Seoul Drive Model: Turning Real-World Streets into Programmable Driving Worlds
