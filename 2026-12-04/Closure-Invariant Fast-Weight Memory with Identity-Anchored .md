# Closure-Invariant Fast-Weight Memory with Identity-Anchored Dynamic Gaussians for Long-Horizon Driving Reconstruction

## Motivation

Long-horizon feed-forward reconstruction methods such as TTT-Drive aggregate per-timestep spatial evidence into a fast-weight memory that bounds attention cost, but the memory is a free-running accumulator with no invariant tying its current state to previously observed evidence; consequently, when a dynamic Gaussian's motion cue is propagated across many timesteps, any drift in the cue or the memory is absorbed silently and only surfaces as degraded dynamic-region quality. The structural root cause is that both the fast-weight state and the dynamic-instance motion cues are treated as unconstrained latent quantities whose consistency is only enforced by a soft temporal-warp loss, which cannot distinguish a small per-step error from a large accumulated one. This is the same unconstrained-latent-accumulation failure that appears across dynamic-scene reconstruction (TTT-Drive) and static large-scene reconstruction (GraphGS), where graph-guided multi-view constraints are needed precisely because unconstrained Gaussian optimization overfits sparse viewpoints.

## Key Insight

A fast-weight memory is trustworthy for long-horizon reconstruction only if its state is a closure of re-observed evidence under a per-timestep residual check, and dynamic Gaussian motion is identifiable only when each instance's motion cue is bound to a persistent identity token whose memory slot is the same object the residual is checked against—making drift detectable as a violated closure rather than an invisible accumulation.

## Method

**What it is.** We introduce CIFM (Closure-Invariant Fast-weight Memory), an augmentation of the TTT-Drive local-to-global pipeline. Inputs: synchronized multi-camera views per timestep, per-timestep spatial-evidence features, and the current fast-weight memory state. Outputs: a corrected fast-weight memory state, per-instance identity tokens with bound motion cues, and a per-timestep closure residual used both as a corrective signal and as a drift flag.

**How it works.**

```pseudocode
# Per timestep t, given synchronized views V_t and memory state M_{t-1}
1. Spatial evidence exchange:
     F_t = CrossViewAttention(V_t)                      # bounded, per-timestep
2. Identity-token binding:
     for each dynamic instance proposal p in F_t:
         z_p = IdentityEncoder(p)                       # 2-layer MLP, hidden=256, GeLU, output dim=128
         k   = argmin_{k in M_{t-1}.tokens} || z_p - M_{t-1}.tokens[k] ||
         bind p -> token k if cos(z_p, tokens[k]) > tau_id (tau_id = 0.85)
         else allocate new token
3. Motion-cue propagation (identity-anchored):
     m_p = MotionHead(F_t, p)                           # 2-layer MLP, hidden=256, GeLU, output dim=6 (translation+rotation)
     m_p := m_p + M_{t-1}.cue[k]                        # anchored to token, not raw state
4. Closure residual against re-observed evidence:
     R_t = || ReObs(M_{t-1}, V_t) - F_t ||_F^2          # ReObs = differentiable Gaussian rasterizer (3DGS) rendering the memory's Gaussians from V_t's camera poses, then projecting to feature space via a fixed 1x1 conv (feature dim=64)
     r_t = R_t / (||F_t||_F^2 + eps)                    # relative residual, eps=1e-6
5. Corrective memory update:
     # Per-token self-calibration: maintain for each token k a running mean mu_k and std sigma_k of its historical r_t values (initialized from first 10 observations, then exponential moving average with alpha=0.1)
     for each token k with bound instance p:
         z_k = (r_t - mu_k) / (sigma_k + eps)           # robust z-score, eps=1e-6
         if z_k > z_thresh (z_thresh = 2.0):
             M_t = M_{t-1} + alpha * grad_{M} ( -R_t )  # alpha = 0.1, one corrective step
             flag drift event (t, r_t, z_k, affected tokens)
         else:
             M_t = TTTUpdate(M_{t-1}, F_t)              # standard fast-weight update
6. Dynamic supervision anchored to invariant state:
     L_dyn  = sum_p || m_p - m_p^{gt} ||^2
     L_warp = sum_p || Warp(I_t, m_p) - I_{t+1} ||^2    # uses anchored m_p
     L_total = L_dyn + L_warp + lambda_c * mean(r_t)    # lambda_c = 0.5
```

**Why this design.** We chose a *relative* closure residual with a per-token self-calibrated threshold over a learned gating network because the residual is a direct measurement of the invariant we care about (re-observation agreement), and a learned gate would reintroduce the unconstrained-latent problem we are fixing; the per-token calibration (running mean and std of r_t per identity token) makes the drift signal invariant to encoder/ReObs bias and dataset scale, accepting the cost that each token requires a short warm-up (10 observations) to estimate its baseline. We chose to anchor motion cues to persistent identity tokens rather than to the raw fast-weight state because the raw state mixes all instances and cannot attribute a cue to a specific object, accepting the cost of a token-matching step with a fixed cosine threshold tau_id. We chose a single corrective gradient step over a full re-optimization because long-horizon feasibility is the stated design target of TTT-Drive, accepting that a single step may only partially close a large residual (which is precisely why drift is also flagged). A domain expert would not describe this as 'TTT-Drive + a residual head': the residual is computed against *re-observed evidence through a differentiable re-observation operator*, and the corrective update modifies the memory state itself before any downstream loss is applied, which is structurally different from adding an auxiliary consistency loss on top of an unmodified accumulator.

**Why it measures what we claim.** The relative closure residual r_t measures *memory faithfulness to re-observed evidence* because the assumption is that the re-observation operator ReObs is a sufficient statistic of what the memory should predict given V_t; this assumption fails when V_t contains a newly appearing dynamic object that the memory has never seen, in which case r_t reflects novelty rather than drift. The per-token z-score z_k measures *deviation from a token's own historical residual baseline* because the assumption is that a token's residual distribution is stationary under legitimate scene dynamics; this assumption fails when a token undergoes a genuine appearance regime change (e.g., lighting shift), in which case z_k reflects scene change rather than memory drift. The identity-token cosine match measures *persistent instance identity* because the assumption is that the identity encoder is invariant to viewpoint and motion; this assumption fails under severe occlusion or scale change, in which case the match reflects appearance similarity rather than identity. The anchored motion cue m_p measures *physically consistent motion* because the assumption is that the token's accumulated cue is a valid prior for the current instance; this assumption fails when an instance is mis-bound to the wrong token, in which case m_p reflects the wrong object's motion. The drift flag (z_k > z_thresh) measures *a genuine violation of temporal consistency* because the assumption is that z_thresh separates numerical noise from true drift after per-token calibration; this assumption fails when the scene has legitimate abrupt appearance change, in which case the flag reflects scene dynamics rather than memory error.

## Contribution

['A closure-invariant fast-weight memory mechanism that computes a per-timestep relative residual against re-observed spatial evidence and triggers a corrective memory update or drift flag, converting an unconstrained accumulator into a checked invariant state.', 'An identity-anchored motion-cue propagation scheme that binds each dynamic Gaussian instance to a persistent identity token, so dynamic-region and temporal-warp supervision are anchored to invariant memory slots rather than free-floating aggregation.', 'A drift-event diagnostic that exposes per-timestep, per-token consistency violations, enabling analysis of where long-horizon reconstruction degrades rather than only end-metric reporting.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | nuScenes long-horizon + zero-shot Waymo/Argoverse 2 | Matches TTT-Drive setting; tests drift over long horizons |
| Primary metric | Dynamic-region reconstruction quality over horizon length (PSNR, LPIPS, and depth error in dynamic regions) | Directly targets memory drift in moving traffic |
| Baseline | TTT-Drive (unmodified) | Isolates effect of closure-invariant memory |
| Baseline | Global cross-view attention method | Tests whether bounded attention alone explains gains |
| Baseline | TTT-Drive + auxiliary consistency loss (same L_warp and L_dyn, plus a consistency term on outputs) | Tests structural claim vs. residual-head variant |
| Baseline | TTT-Drive with standard TTT self-supervised reconstruction loss (the one already used in TTT-Drive) | Tests whether the closure residual is merely a re-parameterization of the existing fast-weight update |
| Ablation-of-ours | CIFM without closure residual (identity tokens only) | Isolates contribution of closure corrective step |
| Ablation-of-ours | CIFM with fixed global rho=0.05 instead of per-token z-score | Tests the effect of self-calibration |
| Ablation-of-ours | CIFM with novelty-vs-drift discriminator disabled (corrective step fires on all tokens with r_t > rho) | Tests the effect of the novelty discriminator |

### Why this setup validates the claim

The central claim is that anchoring motion cues to persistent identity tokens and correcting the fast-weight memory via a per-token self-calibrated closure residual against re-observed evidence reduces long-horizon drift in dynamic regions. The unmodified TTT-Drive baseline tests the core sub-claim: if CIFM's gains come from memory faithfulness rather than from the bounded-attention backbone, we should see a widening gap as horizon length grows specifically in dynamic regions. The global cross-view attention baseline tests whether the local-to-global hierarchy itself is responsible, ruling out the possibility that any strong aggregator would match us. The auxiliary-consistency-loss baseline is the decisive structural test: if our corrective memory update is genuinely different from adding a consistency term on top of an unmodified accumulator, that baseline should underperform on drift-sensitive subsets while matching us on clean subsets. The TTT self-supervised reconstruction loss baseline tests whether the closure residual adds measurable drift-detection power beyond the existing fast-weight update; if it matches CIFM, the residual is a re-parameterization and the contribution should be reframed around identity-token anchoring. The identity-token-only ablation isolates whether the closure residual matters at all, or whether token binding alone produces the effect. The fixed-rho ablation tests whether per-token calibration is necessary for the residual to separate drift from legitimate scene change. The novelty-discriminator ablation tests whether gating the corrective step on token-specific z-score (rather than raw residual) prevents firing on newly appearing objects. Dynamic-region quality over horizon length is the right metric because it is precisely where the predicted failure mode (memory drift under moving objects) manifests; full-image quality would dilute the effect with static regions that both methods reconstruct well.

### Expected outcome and causal chain

**vs. TTT-Drive (unmodified)** — On a long driving clip where a vehicle is occluded for many timesteps and re-emerges, the baseline's fast-weight memory mixes that instance's motion cue with accumulated state from other instances, so its re-emergence reconstruction drifts and smears because the raw state cannot attribute cues to a specific object. Our method instead binds the instance to a persistent identity token and anchors its motion cue to that token, so the re-emerged instance is reconstructed from its own accumulated cue rather than a blended state. We expect a noticeable dynamic-region quality gap that widens with horizon length, with near-parity on short clips and static regions.

**vs. Global cross-view attention baseline** — On a long clip exceeding the attention method's memory budget, the baseline either runs out of memory or degrades to sparse temporal aggregation, producing dropped or ghosted dynamic instances because global cross-view attention has quadratic cost that forces truncation. Our method instead bounds explicit attention per timestep and aggregates through fast-weight memory, so it retains long-range temporal evidence at feasible cost. We expect the baseline to fail outright or degrade sharply beyond a horizon threshold where our method stays stable, giving a clear feasibility-plus-quality separation at long horizons.

**vs. TTT-Drive + auxiliary consistency loss** — On a case where a dynamic object's appearance changes abruptly (lighting shift, partial occlusion), the auxiliary-loss variant computes a consistency penalty but leaves the accumulator unmodified, so the penalty is absorbed as a soft regularizer while the memory state still drifts, because the loss acts on outputs rather than on the state. Our method instead computes the closure residual against re-observed evidence and applies a corrective gradient step directly to the memory state, so drift is corrected before downstream losses. We expect the auxiliary-loss variant to show modest gains on clean subsets but a clear deficit on abrupt-appearance-change subsets where our corrective step concentrates its benefit.

**vs. TTT-Drive with standard TTT self-supervised reconstruction loss** — On a long clip with multiple dynamic instances, the standard TTT loss optimizes the fast-weight memory to reconstruct the next observation but does not explicitly check re-observation agreement per token, so it may absorb drift as part of the reconstruction objective. Our method adds a per-token closure residual that is checked against a token-specific baseline, so drift is detected as a deviation from that baseline rather than being silently minimized. We expect our method to show a measurable improvement in dynamic-region quality over this baseline, particularly on drift-sensitive subsets, demonstrating that the closure residual adds drift-detection power beyond the existing fast-weight update.

### What would falsify this idea

If CIFM's gain over unmodified TTT-Drive is uniform across horizon lengths and subsets rather than concentrated in long-horizon dynamic regions and abrupt-appearance-change cases, the closure-invariance mechanism is not doing the claimed work. Equally, if the auxiliary-consistency-loss baseline or the TTT self-supervised reconstruction loss baseline matches CIFM on those drift-sensitive subsets, the structural claim that corrective memory updates differ from output-level regularization or from standard fast-weight updates is wrong.

## References

1. TTT-Drive: Test-Time Scene Memory for Feed-Forward Dynamic Urban Reconstruction
