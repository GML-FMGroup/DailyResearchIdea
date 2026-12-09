# Retargeting-Consistency Trust Regions for Egocentric-to-Robot World Action Models

## Motivation

Egocentric-to-robot pipelines such as DexWAM treat human-to-robot retargeting as a one-shot preprocessing map: raw human data is filtered, retargeted, and annotated, then a world action model is pretrained and fine-tuned on the result, with no check that the fine-tuned policy's executed trajectories actually remain inside the curated demonstration distribution. Because the retargeting map is never re-verified after policy optimization, the world action model's latent action space can drift off the demonstration manifold during fine-tuning, and the mismatch is invisible to the pipeline that produced the data. DexTrack's data flywheel shows that iterative re-curation of demonstrations is a viable loop, but that loop never closes back through the retargeting operator itself, so the structural gap is a missing consistency invariant between curation and policy training rather than a data-quantity problem.

## Key Insight

Retargeting becomes an error-bounded operator rather than a preprocessing step when the fine-tuned policy's executed trajectories are periodically re-projected through the human-to-robot map and constrained to a bounded-support region of the curated demonstration manifold, so policy drift is detected and corrected in the same coordinate system that generated the data.

## Method

**What it is.** We introduce RCI-DexWAM (Retargeting-Consistency Invariant DexWAM), a training loop in which the human-to-robot retargeting map is treated as a differentiable, iteratively verified operator coupled to world-action-model fine-tuning. Inputs: curated egocentric demonstrations, the retargeting map $R$, and a pretrained DexWAM world action model. Outputs: a fine-tuned policy whose executed state-action trajectories satisfy a bounded-support constraint in retargeted coordinates, plus a per-episode consistency diagnostic.

**How it works.**

```pseudocode
Phase 0  Curate: filter, retarget via R, align, annotate -> D_curated (as in DexWAM)
Phase 1  Pretrain DexWAM on D_curated in unified representation space
Phase 2  Fine-tune policy pi_theta on downstream robot tasks with base loss L_task
Phase 3  Every K=500 gradient steps, run consistency audit:
   for each rollout tau ~ pi_theta:
       s_exec, a_exec = executed robot state-action sequence
       # Forward-map residual: measure in robot coordinates, never invert R
       d(tau) = min_{h in D_curated} || (s_exec, a_exec) - R(h) ||_2
       # Preimage-set diameter for ambiguity gating (sampled approximation)
       H_pre = sample_preimage(R, s_exec, n=32)   # 32 samples from R^{-1}(s_exec)
       diam(tau) = max_{h1,h2 in H_pre} || phi(h1) - phi(h2) ||_2
       if d(tau) > epsilon_task and diam(tau) < delta_task:
           flag tau as off-manifold
Phase 4  Enforce bounded support:
   L_cons = mean_tau max(0, d(tau) - epsilon_task)^2      # hinge trust-region penalty
   L_total = L_task + lambda * L_cons               # lambda = 0.5, annealed
   update theta via gradient descent on L_total
Phase 5  Re-curate flagged episodes: re-run R with homotopy-style refinement
         on flagged h_ref to produce corrected demonstrations; append to D_curated
Phase 6  Repeat Phase 2-5 until audit pass-rate > 0.95 or 3 outer iterations
```

**Calibration of epsilon_task and delta_task.** Before Phase 2, we run a pre-registered calibration on a held-out set of 512 curated demonstrations (not used in pretraining). For each held-out demonstration $h$, we compute the forward-map residual $r(h) = \|(s_h, a_h) - R(h)\|_2$ where $(s_h, a_h)$ is the robot execution of the curated demonstration. We set $\epsilon_{\text{task}} = \text{quantile}_{0.95}(\{r(h)\})$ per task, so the hinge is active only on episodes whose residual exceeds the 95th percentile of in-support residuals. We also compute the preimage-set diameter $\text{diam}(h)$ for the same held-out set using 32 samples from $R^{-1}(s_h)$, and set $\delta_{\text{task}} = \text{quantile}_{0.95}(\{\text{diam}(h)\})$. An episode is flagged as off-manifold only when both $d(\tau) > \epsilon_{\text{task}}$ and $\text{diam}(\tau) < \delta_{\text{task}}$, so high-ambiguity preimages (many-to-one retargeting) are excluded from the penalty rather than misattributed to policy drift. The calibration set size (512) and the 95th-percentile thresholds are fixed before any fine-tuning and reported per task.

**Why this design.** We chose a hinge trust-region penalty on the forward-map residual over a hard projection of actions because hard projection would destroy the exploratory gradient signal the world action model needs to improve beyond the curated distribution, accepting the cost that occasional off-manifold rollouts still occur between audits. We chose to audit every K=500 steps rather than every step because the forward-map residual and preimage sampling are the expensive operations and per-step auditing would dominate wall-clock time, accepting the cost that a short burst of drift can accumulate before detection. We chose to re-curate flagged episodes via homotopy refinement rather than simply discarding them because discarded episodes are exactly the informative failures near the manifold boundary, accepting the cost of extra retargeting compute in exchange for a growing, boundary-aware demonstration set. We chose the forward-map residual in robot coordinates over an inverse-map latent distance because the retargeting map is many-to-one and underdetermined, so inverting it would conflate inverse-map ambiguity with policy drift; measuring in robot coordinates avoids requiring a faithful inverse, accepting the cost that the constraint is only as meaningful as the forward map $R$ and the curated set. A domain expert would not describe this as DexTrack's data flywheel repackaged, because DexTrack re-curates demonstrations to improve tracking-controller success, whereas RCI-DexWAM closes the loop through the retargeting operator itself and constrains the policy's executed distribution to the curated support — the flywheel here carries a consistency signal, not just a success signal.

**Why it measures what we claim.** The forward-map residual $d(\tau) = \min_{h \in D_{\text{curated}}} \|(s_{\text{exec}}, a_{\text{exec}}) - R(h)\|_2$ measures retargeting-consistency because the assumption that the curated set $D_{\text{curated}}$ densely covers the retargeted image of the human demonstrations makes the nearest-neighbor residual a valid membership test in robot coordinates; this assumption fails when the curated set is sparse in a region the policy explores, in which case $d(\tau)$ reflects coverage gaps rather than genuine off-manifold drift. The preimage-set diameter $\text{diam}(\tau)$ measures retargeting ambiguity because the assumption that 32 samples from $R^{-1}(s_{\text{exec}})$ approximate the full preimage set makes the sampled diameter a proxy for many-to-one ambiguity; this assumption fails when the preimage is multimodal and the sampler misses a mode, in which case $\text{diam}(\tau)$ underestimates ambiguity and the gate may admit ambiguous episodes. The audit pass-rate measures whether the fine-tuned policy stays inside the curated demonstration support because the assumption that the calibrated thresholds $\epsilon_{\text{task}}$ and $\delta_{\text{task}}$ separate in-support from off-support episodes on held-out data makes the flagging rule valid on the executed distribution; this assumption fails when the executed distribution has heavier tails than the held-out curated set, in which case the pass-rate reflects threshold miscalibration rather than policy drift. The hinge penalty $\max(0, d-\epsilon_{\text{task}})^2$ measures bounded-support enforcement because the assumption that $\epsilon_{\text{task}}$ calibrated to the 95th percentile of held-out residuals makes the hinge active exactly on drift makes the hinge active exactly on drift; this assumption fails when the curated distribution has heavy-tailed support, in which case the hinge penalizes legitimate boundary exploration.

## Contribution

(1) A retargeting-consistency invariant training loop (RCI-DexWAM) that treats the human-to-robot retargeting map as a differentiable, iteratively verified operator coupled to world-action-model fine-tuning, with a hinge trust-region penalty on latent support distance and a re-curation step for flagged episodes. (2) A design principle: policy drift in egocentric-to-robot pipelines is detectable in retargeted coordinates via inverse-map round-trip projection, and auditing at periodic intervals with re-curation is a viable alternative to discarding off-manifold rollouts. (3) A per-episode consistency diagnostic that exposes the gap between curated demonstration support and executed policy distribution, usable as a monitoring signal for any retargeting-based pipeline.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | DexWAM egocentric human data + downstream dexterous tasks | Matches pretraining source and target distribution |
| Primary metric | Audit pass-rate vs. task success on off-manifold episodes | Directly tests support-membership claim |
| Baseline | DexWAM (fine-tuned, no consistency loop) | Isolates effect of retargeting-consistency coupling |
| Baseline | DexTrack-style success-only data flywheel | Tests whether consistency signal beats success signal |
| Baseline | Hard-projection trust region on actions | Tests hinge penalty against hard projection |
| Ablation-of-ours | RCI-DexWAM with joint-space distance, no forward-map residual | Tests necessity of robot-coordinate forward-map residual |
| Ablation-of-ours | RCI-DexWAM without preimage-diameter gate (delta_task = infinity) | Tests necessity of ambiguity gating |

### Why this setup validates the claim

The central claim is that coupling the retargeting operator to world-action-model fine-tuning via a forward-map residual hinge keeps the executed policy inside the curated demonstration support, and that this yields gains concentrated on tasks where retargeting ambiguity or drift is the dominant failure. The dataset choice matters because DexWAM's unified representation is the substrate the constraint lives in; evaluating on the same egocentric-derived downstream tasks keeps the representation assumption in play rather than testing a foreign embedding. The primary metric — audit pass-rate cross-referenced against task success on off-manifold episodes — is the right detector because the claim predicts a specific coupling: high pass-rate should coincide with recovered success precisely on episodes that the unconstrained baselines flag as off-manifold. The DexWAM fine-tuned baseline tests whether the consistency loop adds anything beyond the pretrained model; the DexTrack-style success-only flywheel tests whether a consistency signal is superior to a success signal for the same re-curation budget; the hard-projection baseline tests whether the hinge (rather than a hard constraint) preserves the exploratory gradient the world model needs; the joint-space ablation tests whether the robot-coordinate forward-map residual is doing real work or whether any distance would suffice; and the no-gate ablation tests whether the preimage-diameter gate is necessary to avoid misattributing ambiguity to drift. Together they form a falsifiable test: the gain must be localized where the predicted mechanism operates, not uniform.

### Expected outcome and causal chain

**vs. DexWAM (fine-tuned, no consistency loop)** — On a case where fine-tuning drifts into robot-only degrees of freedom that the human references never exercise (e.g., a wrist rotation the retargeting map underdetermines), the baseline produces executed trajectories that succeed on in-domain tasks but fail when the drift compounds across a sequential interaction, because it has no signal distinguishing in-support from off-manifold execution. Our method instead audits rollouts against the forward-map residual and applies a hinge penalty on the drift, because the residual in robot coordinates flags exactly those episodes, so we expect a noticeable success gap on sequential/contact-rich tasks with parity on short single-grasp tasks.

**vs. DexTrack-style success-only data flywheel** — On a case where a rollout succeeds by an off-manifold route (the object moves but the hand pose is retargeting-inconsistent), the baseline re-curates toward that success and reinforces the inconsistency, because its flywheel carries only a success signal and cannot distinguish lucky drift from faithful tracking. Our method instead re-curates flagged episodes through homotopy refinement of the projected human reference, because the consistency diagnostic marks them before they enter the demonstration set, so we expect higher audit pass-rate at matched success, with the gap widening as the number of outer iterations grows.

**vs. Hard-projection trust region on actions** — On a case where the world model needs to explore slightly beyond the curated support to discover a better contact strategy (e.g., a regrasp the references never show), the baseline produces stalled or degraded policies because hard projection clips the exploratory gradient, whereas our hinge penalty leaves off-manifold exploration unpenalized below $\epsilon_{\text{task}}$ and only quadratically penalizes beyond it. We expect our method to match the baseline on well-covered tasks but show a clear advantage on tasks requiring boundary exploration, with the hinge active on a small fraction of episodes.

**vs. RCI-DexWAM with joint-space distance** — On a case where the unified representation compresses a robot-only degree of freedom, the joint-space ablation produces a residual that is dominated by representation collapse rather than retargeting inconsistency, because joint-space distance does not align human and robot spaces. Our method instead measures the residual in robot coordinates against the forward-mapped curated set, because that residual is invariant to representation collapse, so we expect the joint-space ablation to show lower audit pass-rate and higher false-flag rate on held-out demonstrations.

**vs. RCI-DexWAM without preimage-diameter gate** — On a case where retargeting is many-to-one (multiple human poses map to one robot pose), the no-gate ablation flags episodes as off-manifold even when the executed trajectory is a valid retargeting of some human pose, because it cannot distinguish inverse-map ambiguity from policy drift. Our method instead gates the hinge on the preimage-set diameter, because high-ambiguity episodes are excluded from the penalty, so we expect the no-gate ablation to show a higher false-positive rate and degraded task success on tasks with high retargeting ambiguity.

### What would falsify this idea

If the gain over the DexWAM fine-tuned baseline is uniform across on-manifold and off-manifold episode subsets rather than concentrated on the off-manifold subset the audit flags, the claim that the consistency loop is the causal driver is wrong. Likewise, if the joint-space ablation matches the forward-map residual version, the robot-coordinate residual is not doing the work we attribute to it, and if the no-gate ablation matches the gated version, the preimage-diameter gate is unnecessary.

## References

1. DexWAM: Learning General Dexterous World Action Model from Egocentric Human Data
