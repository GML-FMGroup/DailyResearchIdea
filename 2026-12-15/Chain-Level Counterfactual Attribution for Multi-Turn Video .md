# Chain-Level Counterfactual Attribution for Multi-Turn Video Editing Evaluation

## Motivation

Existing multi-turn video editing evaluations score each turn independently and therefore cannot establish whether accumulated quality loss is compositional across edits or order-dependent: MTVEdit-Bench tracks editing success and audio-visual quality across 350 five- and ten-turn chains and probes repeated VAE reconstruction, diffusion-transformer drift, and lossy transcoding with separate controls, but it neither assigns observed per-turn quality changes to those causes nor checks that drift increments behave consistently when the same edits are ordered differently or extended from five to ten turns. VEU-Bench similarly evaluates video editing understanding through fine-grained recognition, reasoning, and judging tasks, yet provides no causal decomposition of quality change and no chain-level consistency constraint. The root cause is structural: per-turn scores and isolated degradation controls measure marginal quality without an intervention-based counterfactual that identifies which chain component produced each increment, so a sum of turn judgments cannot certify order-consistent accumulated drift.

## Key Insight

A chain-level evaluation is compositional only if each per-turn quality increment is identified by a counterfactual intervention that replaces exactly one component of the editing pipeline while holding the rest of the chain fixed, and monotone drift consistency then becomes a testable invariant on those identified increments rather than an assumption about summed per-turn scores.

## Method

**What it is.** We introduce **CADENCE** (Chain-level Attribution and Drift Evaluation for Compositional Editing), an evaluation framework that takes a multi-turn editing chain of length T (each turn defined by an input clip, an instruction, and an edited output clip) and returns (i) a chain-level drift trajectory with per-turn increments, (ii) a monotone consistency verdict across unchanged-instruction controls and 5- versus 10-turn orderings, and (iii) a per-turn, per-cause attribution vector over {VAE reconstruction, diffusion-transformer drift, transcoding} with Shapley-style contribution scores.

**Load-bearing assumption (stated explicitly).** CADENCE's attribution is valid only under the assumption that the identity/clean surrogate for component k at turn t is a well-defined intervention: it must leave the input distribution seen by all downstream modules unchanged (within a measured divergence threshold) and produce counterfactual clips that remain on-manifold for the quality scorer Q. If this assumption fails, the Shapley marginal for k absorbs interaction terms rather than k's standalone causal effect. We therefore make the assumption testable via the surrogate-fidelity diagnostic in Phase 2b and the residual bound in Phase 3.

**How it works.**
```pseudocode
INPUT: chain C = [(x_t, instr_t, y_t)]_{t=1..T}, quality scorer Q
       (video+audio), pipeline components K = {VAE, DiT, TRANSCODE}
       divergence threshold eps_div = 0.10 (total-variation distance on
       downstream input statistics), residual bound eps_res = 0.15 * Q_scale

PHASE 1 — Trajectory construction
  for t in 1..T:
      q_t = Q(y_t)                       # scalar audio-visual quality
      d_t = q_t - q_{t-1}                # per-turn increment, q_0 = Q(x_1)
  trajectory = (q_0, d_1, ..., d_T)

PHASE 2 — Counterfactual re-runs (causal identification)
  # On-manifold surrogate per component k:
  #   VAE:       lossless codec round-trip (FFV1) at matched resolution
  #   DiT:       same noise seed, instruction replaced by NO-OP
  #   TRANSCODE: clean re-encode at matched bitrate (CRF matched to source)
  # For each turn t and each component k in K, re-run the chain with
  # component k replaced by its surrogate at turn t only, holding all
  # other turns and components fixed.
  for t in 1..T:
      for k in K:
          y_t^{(t,k)} = rerun(C, intervene=(t, k, surrogate(k)))
          q_t^{(t,k)} = Q(y_t^{(t,k)})
          Delta_{t,k} = q_t - q_t^{(t,k)}   # isolated causal effect at turn t

PHASE 2b — Surrogate-fidelity diagnostic (validity gate)
  # On a held-out calibration set of 512 clips, compare the surrogate's
  # output distribution to the original component's output distribution
  # using total-variation distance on downstream input statistics
  # (latent mean/std for VAE, conditioning embedding for DiT, bitrate/
  # PSNR histogram for transcoding).
  for k in K:
      div_k = TV(P_surrogate(k), P_original(k)) on calibration set
      valid_k = (div_k <= eps_div)
  # Shapley enumeration is restricted to interventions with valid_k = True;
  # invalid components are reported as unattributable rather than scored.

PHASE 3 — Shapley-style per-edit contribution
  # Enumerate all 2^|K| subsets S of components intervened at turn t;
  # marginal contribution of k averaged over orderings (|K|=3 => 8 subsets).
  for t in 1..T:
      for k in K:
          phi_{t,k} = sum_{S subset K\{k}} [ |S|!(|K|-|S|-1)!/|K|! ]
                      * ( Q(rerun(C, intervene=(t,S union {k}))) 
                        - Q(rerun(C, intervene=(t,S))) )
  attribution[t] = normalize(phi_{t,*});  residual_t = d_t - sum_k phi_{t,k}
  # residual_t is reported explicitly as a validity diagnostic; chains with
  # |residual_t| > eps_res are flagged as interaction-dominated.

PHASE 4 — Monotone consistency invariant (secondary descriptive report)
  # Unchanged-instruction controls: run T turns where instr_t = NO-OP.
  # Drift increments must be non-increasing in magnitude: |d_t| >= |d_{t+1}|.
  # Order consistency: for chains sharing the same edit multiset,
  # |d_t(order A)| and |d_t(order B)| must agree in sign per turn index
  # within tolerance tau (tau = 0.05 * Q_scale).
  monotone_verdict = all(|d_t| >= |d_{t+1}| for t in 1..T-1)
  order_verdict    = sign_agreement(d(order A), d(order B)) >= 1 - tau
  # 5- vs 10-turn consistency: prefix of 10-turn chain must match 5-turn
  # chain trajectory within tau at every shared turn index.
  prefix_verdict   = max_t |d_t^{(10)} - d_t^{(5)}| <= tau
  # These verdicts are reported as descriptive diagnostics, not pass/fail
  # invariants, because they are interpretable only when Phase 2b passes.

OUTPUT: trajectory, {phi_{t,k}}, residual_t, surrogate_fidelity(div_k),
        monotone_verdict, order_verdict, prefix_verdict
```

**Why this design.** We chose full 2^|K| Shapley enumeration over a single leave-one-out ablation because the three degradation causes are not additive in the pipeline (a VAE reconstruction error can be amplified by a subsequent diffusion step), and Shapley averaging over intervention orderings removes the order-dependence of naive ablations, accepting the cost that 8 re-runs per turn is expensive until cached. We chose on-manifold surrogates (lossless codec, matched-seed no-op DiT, matched-bitrate re-encode) over arbitrary identity replacements because the surrogate must preserve the downstream input distribution for the marginal to isolate k's causal effect, accepting the cost that surrogate fidelity must be measured on a 512-clip calibration set and that invalid components are reported as unattributable. We chose a monotone non-increasing invariant on unchanged-instruction controls over a simple threshold on total drift because monotonicity is a property of the trajectory shape that a summed per-turn score cannot express, accepting the cost that it can flag benign non-monotone but harmless drift as a violation; we report it as a descriptive diagnostic rather than a pass/fail gate because it is interpretable only when the surrogate-fidelity gate passes. This is not a variant of MTVEdit's separate degradation controls: those controls probe each cause in isolation on a single clip, whereas CADENCE intervenes inside a live chain and assigns credit per turn, which is what makes the score compositional and order-dependent rather than a sum of independent judgments.

**Why it measures what we claim.** The per-turn increment `d_t` measures accumulated drift at turn t because the assumption that Q is a stable scalar quality scale across clips makes successive differences equal to incremental degradation; this assumption fails when Q saturates or shifts calibration across visually distinct clips, in which case `d_t` reflects scorer scale drift rather than editing degradation. The Shapley value `phi_{t,k}` measures the causal contribution of component k at turn t because the assumption that the on-manifold surrogate removes only component k's effect (verified by the Phase 2b divergence gate div_k <= 0.10) makes the marginal difference equal to k's isolated causal effect; this assumption fails when components interact nonlinearly enough that the surrogate changes the input distribution seen by downstream modules, in which case `phi_{t,k}` reflects an interaction term attributed to k rather than k's standalone effect, and the residual_t diagnostic flags this when |residual_t| > 0.15 * Q_scale. The monotone verdict measures compositional consistency because the assumption that unchanged-instruction controls isolate accumulation from instruction-driven change makes non-increasing increments equivalent to bounded accumulation; this assumption fails when the no-op instruction itself is not perfectly identity-preserving, in which case the verdict reflects instruction-following noise rather than drift composition. The order and prefix verdicts measure order-dependence because the assumption that chains sharing an edit multiset are exchangeable except for order makes sign agreement equivalent to order-consistency; this assumption fails when the edit multiset is not actually matched across orderings, in which case the verdict reflects dataset mismatch rather than true order sensitivity.

## Contribution

(1) CADENCE, a chain-level evaluation framework that combines counterfactual component intervention, Shapley-style per-edit causal attribution, and a monotone drift-consistency invariant over multi-turn video editing chains. (2) The design principle that compositional evaluation requires identified per-turn causal increments rather than summed per-turn quality scores, operationalized through 2^|K| Shapley enumeration over explicit pipeline components. (3) A chain-level diagnostic protocol (monotone unchanged-instruction controls, 5- vs 10-turn prefix agreement, and edit-order permutation tests) applicable to any multi-turn video editing model.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | MTVEdit-Bench 5- and 10-turn chains | Matched multi-turn chains with annotated edits and drift |
| Primary metric | Per-turn attribution accuracy on injected drift | Directly tests per-cause credit, not aggregate quality |
| Baseline | MiniMax-H3 | Single-model reference for cumulative drift behavior |
| Baseline | VEU-Bench / Oscars | Editing-understanding judge, not chain-level attribution |
| Baseline | Leave-one-out ablation | Tests whether Shapley ordering adds real signal |
| Ablation-of-ours | CADENCE without counterfactual re-runs | Isolates value of causal intervention over trajectory only |
| Validity diagnostic | Surrogate-fidelity divergence (TV distance, threshold 0.10) on 512-clip calibration set | Tests the load-bearing on-manifold assumption |
| Validity diagnostic | Residual bound (|residual_t| ≤ 0.15·Q_scale) | Flags interaction-dominated turns where attribution is unreliable |

### Why this setup validates the claim

The design pits CADENCE's chain-level attribution against baselines that each miss a different part of the claim. MiniMax-H3 tests whether drift is actually cumulative across turns and whether CADENCE's trajectory detects it where a single-model quality readout does not. VEU-Bench/Oscars tests whether a strong editing-understanding judge can substitute for causal attribution; if it cannot localize which component caused a turn's degradation, the per-cause claim stands. The leave-one-out ablation tests whether Shapley ordering over the three coupled causes changes attribution relative to naive single-component removal. The no-counterfactual ablation isolates whether the gain comes from causal re-runs or merely from computing per-turn differences. Per-turn attribution accuracy on injected drift is the right metric because it is the only one that can distinguish a method that correctly assigns credit to VAE, DiT, or transcoding at the right turn from one that merely produces a plausible-looking trajectory. The surrogate-fidelity and residual diagnostics are included because the attribution claim is load-bearing on the on-manifold assumption: if div_k exceeds 0.10 on the 512-clip calibration set or |residual_t| exceeds 0.15·Q_scale on a turn, the Shapley marginal for that component/turn is reported as unattributable rather than scored, so the primary metric is computed only over turns where the intervention is verified valid.

### Expected outcome and causal chain

**vs. MiniMax-H3** — On a 10-turn chain where repeated VAE reconstruction and transcoding accumulate brightness loss and audio distortion, MiniMax-H3 produces a single end-of-chain quality judgment that cannot say which turn or cause drove the drop, because it lacks per-turn counterfactual intervention. Our method instead re-runs each turn with on-manifold surrogates and computes Shapley marginals, so we expect a clear gap in per-turn attribution accuracy on the 10-turn subset, with near-parity on short 5-turn chains where drift is small. We additionally expect the surrogate-fidelity gate to pass (div_k ≤ 0.10) on the VAE and transcoding surrogates and to be the binding constraint on DiT, where the no-op instruction may shift conditioning statistics.

**vs. VEU-Bench / Oscars** — On a case where a diffusion transformer introduces unintended changes while the instruction is a no-op, the editing-understanding judge produces a plausible recognition or reasoning label but no causal credit, because it classifies editing components rather than intervening on the pipeline. Our method instead holds the chain fixed and replaces one component at a time, so we expect the judge to score well on element classification but poorly on attributing the no-op drift to DiT, while CADENCE's attribution vector concentrates on DiT at those turns, provided the DiT surrogate passes the Phase 2b divergence gate.

**vs. Leave-one-out ablation** — On a turn where VAE error is amplified by a subsequent diffusion step, leave-one-out removal produces an order-dependent attribution that shifts depending on which component is removed first, because it ignores interaction terms. Our method instead averages marginal contributions over all eight subsets, so we expect leave-one-out to show unstable rankings across intervention orderings while CADENCE's Shapley scores remain stable and match the injected cause; we further expect the residual_t diagnostic to be elevated on exactly these interaction-heavy turns, confirming that the Shapley averaging is doing the work.

### What would falsify this idea

If CADENCE's attribution gain over leave-one-out is uniform across all turns rather than concentrated on turns with known component interactions, or if the no-counterfactual ablation matches full CADENCE on injected-drift attribution, then the causal-intervention mechanism is not doing the work claimed and the central idea is wrong. Additionally, if the surrogate-fidelity diagnostic shows div_k > 0.10 for a component on the 512-clip calibration set, then the on-manifold assumption fails for that component and its Shapley marginals cannot be interpreted as standalone causal effects.

## References

1. MTVEdit-Bench: Benchmarking Editability and Audio-Visual Quality in Multi-Turn Video Editing
