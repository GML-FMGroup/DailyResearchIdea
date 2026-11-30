# Monotone Revisit Retention Certificates for Long-Horizon World Models

## Motivation

Long-horizon world-model benchmarks such as LongWM-Bench (arxiv:2611.36088) and MMWorld (venue:iclr:2025:563653800e47) score quality by aggregating per-task, per-clip checklist ticks, which structurally assumes that whole-trace reliability decomposes into independent clip-level scores. This decomposition is false for persistent memory: a model can score every clip well while silently overwriting or drifting on previously observed scene content between revisits, and no per-clip aggregate can detect that because the violation lives in the relation between two time-separated observations of the same scene. The root cause is that revisit retention is treated as one more additive checklist dimension rather than as a constraint that must hold jointly across the trace.

## Key Insight

Scene memory is a monotone state variable along an interaction trace, so requiring a canonical first-visit probe response not to degrade at every delayed and repeated revisit turns retention from an averaged score into a violation-counting certificate that no per-clip decomposition can produce.

## Method

**What it is.** We introduce MRRC (Monotone Revisit Retention Certificate), an evaluator that takes an interactive world model, a scene, and a 60-180 s interaction trace with annotated revisit events, and outputs a per-scene certificate: a monotone-probe sequence, a breach count with tolerance, and a pass/fail retention verdict. Inputs are the model's generated observations and probe responses; outputs are trace-level invariant certificates, not per-task checklist ticks.

**How it works.**

```pseudocode
# Phase 0: probe protocol and null-envelope calibration (once per scene, before any rollout)
# Probe protocol: a fixed readout head h_k (2-layer MLP, hidden=256, GeLU) trained per model on first-visit frames
# to predict the answer to probe query p_k from the model's latent state. For each scene s:
obs0 = model.reset(s)
P_s = {p_1..p_K}          # K=8 fixed probe queries: 4 spatial (left/right/up/down), 2 object-identity, 2 color/texture
# Null envelope: re-observe the same content under controlled viewpoint/sampling perturbation
# (M=16 re-observations per probe: 8 small camera jitters within +/-5 deg, 8 stochastic re-samples of the model)
D0_s[k] = {dist(h_k(obs0_j), h_k(obs0)) for j in 1..M}   # null distribution of distance under no forgetting
mu_s[k] = mean(D0_s[k]); sigma_s[k] = std(D0_s[k])
tau_s[k] = mu_s[k] + 3 * sigma_s[k]   # per-probe breach threshold, calibrated on first visit
# Second independent probe: a standardized VQA-style query q_k (same content, different readout)
# answered by a frozen off-the-shelf VQA model (BLIP-2, ViT-g FlanT5-XL) on the generated frame.

# Phase 1: trace rollout with revisit logging
trace = model.rollout(s, actions, T=60-180s)   # standard LongWM-Bench action stream
revisits = annotate_revisits(trace)            # delayed and repeated revisit timestamps from trajectory family labels

# Phase 2: probe at every revisit and score monotonicity
breaches = 0; deltas = []
for t in revisits:
    Rt[k] = h_k(obs_t) for all k
    Qt[k] = VQA(q_k, frame_t) for all k
    for k in 1..K:
        d = dist(Rt[k], h_k(obs0)) / (sigma_s[k] + eps)   # normalized by null-envelope std
        deltas.append(d)
        # breach requires BOTH probes to exceed threshold (confirmation)
        if d > tau_s[k] and dist(Qt[k], VQA(q_k, frame_0)) > tau_vqa:
            breaches += 1
# Phase 3: certificate
cert_s = (breaches == 0) AND (max(deltas) <= max_k tau_s[k]) AND (monotone_nondecreasing(deltas) within epsilon=0.02)
aggregate = mean over scenes of (1 - breaches / (|revisits|*K))
```

**Why this design.** We chose a fixed canonical probe set constructed once per scene over an adaptive, model-generated probe because a fixed reference is what makes cross-revisit comparison meaningful — an adaptive probe would let the model's own drift define the baseline, accepting the cost that some scene-specific content cannot be probed. We chose a strict monotonicity certificate with a tolerance tau over an additive checklist score because the motivation is a joint constraint across the trace, not a marginal quality estimate, accepting the cost that a single breach fails a scene and reduces score granularity. We chose to log probes only at annotated revisit timestamps rather than dense per-frame probing because dense probing inflates cost and correlates probes within a single visit, accepting the cost that breaches between revisits are missed. A domain expert would not describe this as a variant of LongWM-Bench's checklist scoring, because the checklist is an additive per-scene rubric whereas MRRC is a constraint-satisfaction certificate over the relation between time-separated observations of the same scene, and it would not be described as a variant of MMWorld or WorldSimBench either, since those evaluate per-video QA or per-clip preference rather than trace-level monotone invariants.

**Why it measures what we claim.** The probe-response distance `d = dist(Rt[k], R0_s[k])` measures retained scene memory because it assumes the canonical probe response is a sufficient statistic for the scene content the probe targets; this assumption fails when the model's probe head is itself stochastic or when lighting/pose changes dominate the distance, in which case d reflects probe noise rather than memory loss. To make this assumption explicit and testable, we calibrate a per-probe null envelope from M=16 within-visit re-observations under controlled viewpoint/sampling perturbation and score a breach only when the revisit distance exceeds the envelope's 3-sigma quantile and is confirmed by a second, independently-constructed VQA probe of the same content. The breach count `breaches` measures invariant violation because it assumes each revisit is an independent test of the same retained state; this assumption fails when revisits are too close in time to allow forgetting, in which case breaches undercount true retention failures. The monotone-nondecreasing check on `deltas` measures progressive degradation because it assumes drift, if present, accumulates monotonically across revisits; this assumption fails when a model recovers content after a transient occlusion, in which case a non-monotone but benign dip is flagged as a breach. We therefore add a recovery-aware variant that permits a bounded dip (up to 2 consecutive revisits with d > tau_s[k]) followed by return to within tau_s[k], and we report both strict and recovery-aware verdicts.

## Contribution

['MRRC, a trace-level invariant evaluator that converts revisit retention from an additive checklist dimension into a monotone-probe certificate with explicit tolerance and breach counting.', 'A design principle: scene memory must be certified jointly across time-separated revisit events, and per-clip or per-task aggregation is structurally blind to retention breaches that occur between scoring windows.', 'An open protocol for constructing canonical scene probes and annotating revisit events that can be layered onto existing long-horizon benchmarks without changing their action streams.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | LongWM-Bench revisit-memory suite | Provides annotated delayed/repeated revisits at 60-180 s |
| Primary metric | Scene pass rate under MRRC certificate | Joint trace-level constraint, not marginal quality |
| Baseline | LongWM-Bench checklist scoring | Additive per-scene rubric, ignores cross-visit relation |
| Baseline | Per-revisit visual fidelity score | Measures appearance, not retained memory |
| Baseline | MMWorld-style video QA accuracy | Per-video reasoning, no trace-level invariants |
| Ablation-of-ours | MRRC with adaptive model-generated probes | Tests whether fixed canonical reference matters |
| Ablation-of-ours | MRRC with single first-visit reference (no null envelope) | Tests whether calibration envelope is necessary |
| Ablation-of-ours | MRRC with strict monotonicity only (no recovery-aware variant) | Tests sensitivity to transient occlusion recovery |
| Synthetic validation | Controlled scene with injected object-identity overwrite at specified revisit | Ground-truth known; measures detection rate and false-positive rate under lighting/pose perturbations |
| Threshold sensitivity | tau in {0.05, 0.10, 0.15, 0.20} | Shows verdicts are not threshold-fragile |

### Why this setup validates the claim

The central claim is that retained scene memory in interactive world models is a joint, trace-level property that additive per-scene rubrics and per-video QA cannot detect, and that a fixed-reference monotone certificate exposes it. LongWM-Bench's revisit-memory suite is the right substrate because it supplies annotated delayed and repeated revisits over 60-180 s, which is exactly the regime where forgetting should accumulate. The checklist baseline tests the sub-claim that additive rubric scoring is insensitive to cross-visit relations: if MRRC and the checklist rank models identically, the certificate adds nothing. The per-revisit fidelity baseline tests whether appearance quality is a proxy for retention: if high-fidelity models pass MRRC equally, our distance signal is just measuring visual quality. The MMWorld-style QA baseline tests whether per-video reasoning transfers to trace-level invariants. The adaptive-probe ablation isolates the design choice that makes cross-revisit comparison meaningful: if adaptive probes pass scenes that canonical probes fail, the fixed reference is doing the work. The null-envelope ablation isolates the calibration step: if removing it does not change verdicts, the envelope is unnecessary. The synthetic validation with injected overwrites provides ground-truth detection and false-positive rates, establishing that d tracks injected memory loss rather than appearance change. Scene pass rate is the right metric because MRRC's claim is a conjunction over revisits, and a marginal average would hide exactly the single-breach failures the certificate is built to flag.

### Expected outcome and causal chain

**vs. LongWM-Bench checklist scoring** — On a scene where a model renders crisp frames but loses an object's identity after a repeated revisit, the checklist yields high visual-quality and consistency ticks and a near-perfect scene score because each rubric item is scored marginally within a visit. Our method instead probes the same canonical identity query at every annotated revisit and compares to the first-visit reference, so the identity drift registers as a breach. We expect a noticeable pass-rate gap concentrated on scenes with repeated revisits, with rough parity on single-visit scenes.

**vs. Per-revisit visual fidelity score** — On a scene where lighting shifts between visits, the fidelity score drops because pixel-level appearance changed, flagging a false retention failure, while a genuinely forgotten object under stable lighting scores well. Our method instead normalizes probe distance by the null-envelope std and asks only whether the canonical probe response is preserved, so lighting-induced appearance change does not breach. We expect our verdicts to diverge from fidelity on both subsets, with the largest disagreement on the lighting-shift subset.

**vs. MMWorld-style video QA accuracy** — On a scene where a model answers per-clip questions correctly but cannot reconstruct previously observed content after a delayed revisit, QA accuracy stays high because each question is answered from the current clip. Our method instead requires the probe response at revisit time to match the first-visit reference across the whole trace, so the delayed-revisit forgetting surfaces as a breach. We expect a clear gap on the delayed-revisit family and near-parity on short-horizon clips.

**vs. MRRC with adaptive probes (ablation)** — On a scene where the model's own representation drifts smoothly, adaptive probes re-anchor to the drifted state and report no breach, while canonical probes flag the drift. We expect the ablation to pass substantially more scenes, confirming the fixed reference is the mechanism, with the gap largest on the repeated-revisit family.

**vs. MRRC with single first-visit reference (no null envelope)** — On a scene with high probe-head stochasticity, the uncalibrated variant will flag breaches on re-observations of unchanged content, inflating false positives. We expect the calibrated envelope to reduce false positives while preserving true positives on injected-overwrite scenes, with the largest difference on scenes with high viewpoint variation.

**vs. MRRC with strict monotonicity only (no recovery-aware variant)** — On a scene with a transient occlusion followed by recovery, the strict variant flags a benign dip as a breach, while the recovery-aware variant permits a bounded dip and returns to reference. We expect the recovery-aware variant to reduce false positives on occlusion-recovery scenes without increasing false negatives on true forgetting.

**vs. Synthetic validation with injected overwrites** — We inject a known object-identity overwrite at a specified revisit and measure detection rate and false-positive rate under lighting/pose perturbations. We expect high detection rate (>0.8) and low false-positive rate (<0.1) at the calibrated threshold, with ROC curves showing separation from appearance-only changes.

### What would falsify this idea

If MRRC's scene pass rate ranks models identically to the LongWM-Bench checklist and per-revisit fidelity baselines, or if its gains are uniform across revisit families rather than concentrated on delayed and repeated revisits, then the certificate is not capturing a trace-level invariant and the central claim is wrong. Additionally, if the synthetic validation shows that MRRC's detection of injected overwrites is not better than chance after controlling for appearance changes, the probe-distance-to-retention equivalence is falsified.

## References

1. LongWM-Bench: Benchmarking Persistent and Navigable Worlds over Long-Horizon Interaction
