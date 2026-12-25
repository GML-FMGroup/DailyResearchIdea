# Interface-Matched Factorial Audit of Backbone Effects in VLA and WAM Policies

## Motivation

Controlled comparisons of vision-language-action and world-action models still leave the backbone-attributable effect unidentified because matching the 638M flow-matching action expert in Q-VLA/W-WAM does not match the representation interface: the two backbones differ in tokenizer, feature dimensionality, and visual-text alignment, so reported success deltas remain confounded with backbone-interface interaction. The structural problem recurs across VLA research, where CoT-VLA, OTTER, and Knowledge Insulation all alter backbone-to-policy interfaces while attributing gains largely to the backbone or action module; without an interface-level causal protocol, architectural claims cannot be separated from interface mismatch.

## Key Insight

Backbone quality is identifiable only when the backbone-to-expert interface is treated as a measured factor and matched across backbones through a shared adapter space, because then the residual backbone-by-interface interaction term isolates task-conditioned mismatch rather than being absorbed into the main backbone effect.

## Method

## FARA: Factorial Adapter-Routed Attribution

### (A) What it is
FARA is an interface-level causal identifiability protocol for comparing backbone families (Qwen3-VL-8B and Wan2.2-TI2V-5B with frozen UMT5-XXL) while holding the 638M flow-matching action expert fixed. It takes backbone token/feature streams and task-conditioned language embeddings, routes them through a shared adapter bank, and outputs a decomposition of success into backbone main effect, interface main effect, and backbone-by-interface interaction.

**Load-bearing assumption (stated explicitly):** FARA assumes that a single shared 256-dimensional adapter bank can represent both backbones' native feature geometries with equal fidelity, so that the residual success difference across matched interface settings is attributable to backbone quality rather than to differential adapter underfitting. This assumption is not taken on faith: it is verified before any success evaluation by a per-backbone capacity calibration (Phase 2b) that equalizes held-out feature-reconstruction error across backbones, and it is re-checked after training by reporting the residual adapter error per backbone. If the calibration cannot equalize reconstruction error within the stated tolerance, Delta_backbone is reported as confounded with adapter underfitting rather than as a backbone effect.

### (B) How it works
```pseudocode
# Phase 1: Freeze and define the interface factor
freeze(action_expert_638M)
I = {tokenizer_mode, feature_dim, projection_type, alignment_layer}
# tokenizer_mode: {native, shared-BPE}; feature_dim: {d_native, 256, 512}; projection_type: {linear, MLP}; alignment_layer: {none, cross-attn}
# Full factorial = 2 x 2 x 3 x 2 x 2 = 48 cells per backbone; primary design is a
# fractional factorial (2 x 4 = 8 cells per backbone, 16 runs total) with the
# aliasing structure reported explicitly; the full 48-cell design is a secondary
# confirmatory run on LIBERO only.

# Phase 2: Build matched interface adapters
for each backbone b in {Qwen3-VL-8B, Wan2.2-TI2V-5B}:
    for each interface setting i in I:
        A[b,i] = AdapterBank(b, i)   # maps b's stream to expert input dim 256
        # projection_type and alignment_layer are shared modules across backbones
        # AdapterBank = 2-layer MLP (hidden=512, GeLU) for projection_type=MLP,
        # or a single linear layer for projection_type=linear; alignment_layer=cross-attn
        # is a 4-head, 256-d cross-attention block over task-conditioned language embeddings.

# Phase 2b: Capacity calibration (verifies the load-bearing assumption)
# Held-out probe set P = 2,048 (backbone stream, task embedding) pairs drawn from
# D_robot train split, disjoint from all evaluation tasks.
for each backbone b:
    for each interface setting i:
        err[b,i] = mean squared reconstruction error of A[b,i] on P
        # A[b,i] is fit on P by minimizing err[b,i] with AdamW (lr=1e-4, 2k steps)
    # Capacity matching: scale adapter width (hidden in {256, 512, 1024}) and
    # parameter count so that err[b,i] is within +/-5% relative of the other
    # backbone's err at the same interface setting i.
    # Report err[b,i] for all (b,i); if no width achieves the +/-5% match,
    # flag the cell as capacity-unmatched and exclude it from Delta_backbone.

# Phase 3: Factorial training
for each (b, i) in B x I:
    policy[b,i] = train(backbone=b, adapter=A[b,i], expert=frozen, data=D_robot, schedule=S)
    # same D_robot and S for all cells; only (b,i) varies
    # S: 100k gradient steps, batch size 256, AdamW lr=1e-4, cosine decay, 8x A100-80GB
    # (approx. 6 GPU-hours per cell; 16-cell fractional design = ~96 GPU-hours)

# Phase 4: Task-conditioned mismatch measurement
# Task split: T_sel (selection set, 30% of tasks) and T_eval (held-out evaluation set, 70%)
# i* is selected on T_sel only; all reported success and interaction use T_eval only.
for each task t in T_eval:
    for each (b,i):
        s[b,i,t] = success_rate(policy[b,i], t)
        m[b,i,t] = MMD(phi_backbone(b,t), phi_adapter(A[b,i],t))  # representation mismatch
        # MMD: RBF kernel, bandwidth = median heuristic on the pooled embeddings,
        # computed over 512 sampled task-conditioned embeddings per (b,i,t).
        # Comparability assumption: phi_backbone and phi_adapter task embeddings
        # are projected into a shared 256-d space by a fixed Procrustes alignment
        # fit on T_sel before MMD is computed.

# Phase 5: Decomposition
Delta_backbone = mean_i(s[W,i] - s[Q,i])          # over capacity-matched cells only
Delta_interface = mean_b(s[b,shared] - s[b,native])
Interaction = mean_t( (s[W,i*,t]-s[Q,i*,t]) - (s[W,i0,t]-s[Q,i0,t]) )
# i* = interface minimizing m on T_sel for each backbone; i0 = native interface
# Interaction is computed on T_eval only, so i* is not selected in-sample.
```

### (C) Why this design
We chose a full factorial over a single matched-interface comparison because the research question requires separating backbone quality, interface mismatch, and their interaction, accepting the cost of 2 x 12 = 24 training runs; the primary run is reduced to a 2 x 4 fractional factorial (16 runs) with its aliasing structure reported, and the full design is a secondary confirmatory run on LIBERO only. We chose a shared adapter bank with fixed 256-dimensional expert input over per-backbone native interfaces because native interfaces make the backbone effect unidentifiable from tokenizer and dimensionality differences, accepting the cost that the shared adapter may underutilize each backbone's native representation; to keep that cost from being absorbed into Delta_backbone, Phase 2b calibrates adapter width and parameter count so held-out reconstruction error is matched within +/-5% across backbones, and capacity-unmatched cells are excluded from the backbone main effect. We chose to freeze the 638M action expert and vary only the interface over retraining the expert per cell because the WAM-VLA claim concerns backbone attribution under a fixed action module, accepting the cost that results may not transfer to jointly trained experts. We chose MMD between backbone and adapter task embeddings over a learned classifier because MMD is a fixed, non-parametric discrepancy that does not itself require training, accepting the cost that it may be less sensitive to task-specific alignment than a learned probe; MMD is computed after a fixed Procrustes alignment fit on T_sel, and i* is selected on T_sel so the interaction term is not defined by in-sample interface selection. This design is not a variant of standard ablation studies because it treats the interface as a factorial factor with a matched adapter bank and an explicit interaction term, rather than as a nuisance to be held constant or ignored.

### (D) Why it measures what we claim
The mean success difference across matched interface settings, Delta_backbone, measures the backbone-attributable effect because the shared adapter bank and frozen expert hold the action module and interface capacity constant; this assumption fails when the shared adapter cannot represent one backbone's native feature geometry, in which case Delta_backbone reflects adapter underfitting rather than backbone quality. That failure mode is checked directly by Phase 2b: adapters are width- and parameter-matched until held-out reconstruction error is within +/-5% across backbones, and cells that cannot be matched are excluded from Delta_backbone, so the residual adapter error is reported alongside the backbone effect rather than hidden inside it. The interaction term measures task-conditioned interface mismatch because it compares the backbone difference under each backbone's mismatch-minimizing interface versus its native interface; this assumption fails when the mismatch-minimizing interface is selected on the same tasks used for evaluation, in which case the interaction reflects selection bias rather than genuine task-conditioned mismatch. This is addressed by splitting tasks into T_sel (30%) for choosing i* and T_eval (70%) for all reported success and interaction values. The MMD quantity measures representation mismatch between backbone and adapter task embeddings because it assumes task-conditioned embeddings are comparable across backbones after adapter projection; this assumption fails when the two backbones encode task semantics in different subspaces, in which case MMD reflects geometric incomparability rather than actionable interface mismatch. Comparability is operationalized by a fixed Procrustes alignment fit on T_sel before MMD is computed, and the failure mode is diagnosed by checking whether MMD ranks interface settings consistently with per-task success deltas on T_eval.

### (E) Protocol outputs
FARA outputs a 2 x 12 success matrix (or 2 x 4 fractional matrix in the primary run), a three-way decomposition (backbone, interface, interaction), per-task mismatch scores, and per-cell adapter reconstruction errors, enabling falsification of the WAM-beats-VLA claim under interface matching.

## Contribution

['FARA, an interface-level factorial identifiability protocol that holds a 638M flow-matching action expert fixed while varying tokenizer, feature dimensionality, projection, and alignment layers through a shared adapter bank, producing a backbone/interface/interaction decomposition of policy success.', 'A matched-interface adapter bank and task-conditioned mismatch measurement (MMD over backbone and adapter task embeddings) that operationalizes interface mismatch as a measurable factor rather than an uncontrolled confound.', 'A reusable evaluation protocol and success matrix for auditing backbone-attributable claims in VLA/WAM comparisons under task-conditioned interface variation.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | LIBERO, LIBERO-Plus, LIBERO-Pro, RoboTwin, RoboCasa, four real-world tasks | Matches the WAM-versus-VLA controlled comparison and perturbation tests |
| Primary metric | Task success rate | Directly measures the claimed backbone-attributable performance difference |
| Secondary metric | Per-cell adapter reconstruction error on held-out probe set P (2,048 pairs) | Verifies the load-bearing capacity-matching assumption |
| Secondary metric | Per-task MMD between backbone and adapter task embeddings (RBF kernel, median-heuristic bandwidth) | Tests whether mismatch tracks success deltas |
| Baseline | Controlled Q-VLA versus W-WAM replication | Tests whether the reported WAM advantage survives interface matching |
| Baseline | Native-interface Q-VLA and W-WAM | Tests whether interface mismatch alone explains the reported gap |
| Baseline | Backbone-swapped adapter bank | Tests whether adapter underfitting drives the backbone effect |
| Ablation-of-ours | No-interaction FARA | Tests whether the interaction term adds task-conditioned explanatory power |
| Ablation-of-ours | Capacity-unmatched FARA (no Phase 2b calibration) | Tests whether the +/-5% reconstruction-error match changes Delta_backbone |

### Why this setup validates the claim

The central claim is that the reported WAM-beats-VLA advantage is not a clean backbone effect until interface mismatch and backbone-by-interface interaction are separated. The controlled Q-VLA versus W-WAM replication is the reference baseline: it reproduces the original matched-expert comparison and tells us whether the gap exists at all under the same data and schedule. The native-interface baseline removes the shared adapter bank, so it tests whether the gap is largely an artifact of tokenizer, dimensionality, or projection differences. The backbone-swapped adapter-bank baseline tests the opposite failure mode, namely that a shared adapter underfits one backbone and manufactures a backbone effect; the capacity-unmatched FARA ablation makes this test quantitative by removing the Phase 2b +/-5% reconstruction-error match and showing how much Delta_backbone moves when adapter capacity is not equalized. The no-interaction ablation removes the task-conditioned mismatch term, so it tests whether the interaction carries explanatory signal beyond main effects. Success rate is the right primary metric because the claim is about task performance under matched action modules; a decomposition that does not change success on the predicted task subsets is not identifying the mechanism. The two secondary metrics make the load-bearing assumptions checkable: reconstruction error verifies that the shared adapter bank represents both backbones with equal fidelity, and MMD verifies that the mismatch diagnostic tracks per-task success deltas. Together these conditions form a falsifiable test: the backbone effect should shrink or change sign when interface is matched, and the residual gap should concentrate where the mismatch diagnostic predicts it.

### Expected outcome and causal chain

**vs. Controlled Q-VLA versus W-WAM replication** — On a task where the WAM backbone's future-frame training gives it a temporal advantage, the replication baseline produces a WAM win because backbone, interface, and training signal are conflated in a single comparison. Our method instead holds the 638M action expert and training schedule fixed while routing both backbones through the same adapter bank, so the same task is evaluated under matched interface capacity. We expect the replication gap to reproduce, but to shrink substantially once interface is matched, with the remaining WAM advantage concentrated on tasks that require temporal prediction rather than on all tasks uniformly.

**vs. Native-interface Q-VLA and W-WAM** — On a task where one backbone's native tokenizer and feature dimension differ sharply from the expert input, the native-interface baseline produces a large apparent backbone gap because the interface itself is doing uncontrolled work. Our method instead maps both streams through a shared 256-dimensional adapter bank and varies tokenizer mode, feature dimension, projection type, and alignment layer as explicit factors. We expect the native-interface gap to be larger than the matched-interface gap, and the difference between them to track the per-task mismatch score, indicating that part of the reported WAM advantage was interface mismatch rather than backbone quality.

**vs. Backbone-swapped adapter bank** — On a task where the shared adapter cannot represent one backbone's native feature geometry, the swapped-adapter baseline produces a spurious backbone effect because the underfitting adapter penalizes that backbone. Our method instead compares the shared adapter against each backbone's mismatch-minimizing interface and reports the interaction term, so adapter underfitting is diagnosed rather than absorbed into the backbone main effect. We expect the backbone effect to be stable across adapter capacity settings when the adapter is adequate, and to collapse toward the interaction term when it is not, with the collapse concentrated on the backbone whose native geometry is least compatible with the shared bank.

**vs. No-interaction FARA** — On a task where the optimal interface differs between backbones, the no-interaction ablation produces a single averaged backbone effect that hides task-conditioned mismatch because it omits the backbone-by-interface interaction. Our method instead estimates the interaction by comparing each backbone under its mismatch-minimizing interface versus its native interface on the same tasks, with i* selected on T_sel and the interaction evaluated on T_eval. We expect the no-interaction model to show a uniform backbone gap, while full FARA shows a gap that varies across task subsets in the direction predicted by the MMD mismatch scores, with the largest interaction on tasks where the two backbones' task embeddings are least comparable.

**vs. Capacity-unmatched FARA (no Phase 2b calibration)** — On a task where one backbone's native feature geometry is poorly served by the shared 256-d adapter, the uncalibrated variant produces a larger Delta_backbone because adapter underfitting is absorbed into the backbone main effect. Our method instead width- and parameter-matches adapters until held-out reconstruction error is within +/-5% across backbones and excludes capacity-unmatched cells from Delta_backbone. We expect the calibrated Delta_backbone to be smaller than the uncalibrated one, with the difference concentrated on the backbone whose reconstruction error was higher before calibration.

### What would falsify this idea

If the backbone effect is unchanged across all interface settings and the interaction term is near zero on every task subset, then interface mismatch does not explain the reported WAM advantage and the factorial protocol adds no causal identification. If instead the interaction is large but does not track the per-task mismatch scores, or if Phase 2b cannot equalize held-out reconstruction error across backbones within +/-5%, then the mismatch diagnostic or the capacity-matching assumption is not measuring the mechanism it claims to measure.

## References

1. WAM Beats VLA on Most Tasks in a Controlled Comparison
