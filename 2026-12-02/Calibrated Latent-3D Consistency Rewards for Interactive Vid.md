# Calibrated Latent-3D Consistency Rewards for Interactive Video World Models

## Motivation

Interactive video world models are increasingly trained with consistency rewards that operate on rendered pixels, so two action branches can agree visually while diverging in their implicit 3D scene, and loop rewards only certify pose-matched closed revisits rather than a shared identifiable world. CohereWorld makes this concrete: its Cross-Action Branch Consistency Reward compares jointly visible rendered content across noise-matched branches and its Long-Horizon Loop Consistency Reward checks pose-matched revisits, yet neither defines consistency over a persistent 3D scene state; meanwhile persistent-3D approaches such as Learning 3D Persistent Embodied World Models and Video World Models with Long-term Spatial Memory bolt 3D memory on as conditioning or retrieval rather than making it the object over which consistency is defined. The structural bottleneck is that the field rewards agreement on a projection (pixels) rather than agreement on the latent world that generates all projections, so visual agreement cannot certify a shared scene.

## Key Insight

Tying consistency rewards to a committed persistent 3D latent, plus a metric-calibration residual against pose-matched revisits and unvisited-region probes, makes cross-branch agreement a certificate of a shared identifiable 3D scene rather than of coincidentally similar pixels, because the latent is the common cause of every rendered branch and the calibration residual pins its scale and pose to real observations.

## Method

**What it is.** We introduce CALM-3D (Calibrated Latent Metric 3D) rewards, a reinforcement-learning post-training objective for interactive video world models in which the model maintains an explicit persistent 3D latent scene state `S_t` (a posed, metric-scaled feature point cloud), and both cross-action and loop consistency rewards are computed by comparing committed latents rather than rendered pixels. Inputs: a history observation, an action, and the model's rendered frame plus predicted depth/pose; outputs: a committed latent state and a scalar reward used for policy-gradient post-training.

**Load-bearing assumption (stated explicitly).** The committed persistent 3D latent `S_t` is a sufficient statistic of the scene for rendering, so that low chamfer distance between two branches' committed latents (over jointly-visible landmarks) certifies that the branches render the same underlying 3D scene rather than merely coincidentally similar pixels. This assumption is load-bearing: if it fails, `R_cross` measures agreement of a shared bias rather than of a shared world. To make the assumption testable and to bound its failure, `S_t` is defined by an independent, frozen geometric anchor (a pretrained monocular depth/pose estimator or SLAM front-end held fixed during RL) rather than by the policy's own predicted depth `d_t` and pose `p_t`; the policy's predictions are used only for rendering and for the action/quality rewards. The anchor provides depth and pose for back-projection and for establishing landmark correspondence; the commit step merges landmarks only when their anchor-estimated 3D distance is below `tau_merge`. The calibration residual `R_cal` is applied as a soft reward term (not a hard projection) so that latent agreement cannot be achieved by jointly drifting scale and pose: the Procrustes scale/pose residual directly penalizes such drift.

**How it works.**

```pseudocode
# Per rollout step t, model M emits frame x_t; frozen anchor A emits depth d_t^A, pose p_t^A
# Latent commit (replaces pixel-only memory):
S_t = commit(S_{t-1}, x_t, d_t^A, p_t^A, tau_new=0.05, tau_merge=0.02)
    # back-project x_t via d_t^A, p_t^A; merge into S_{t-1} if anchor-estimated point distance < tau_merge
    # else append as new landmark; prune landmarks unseen for K=8 steps

# Reward 1: Latent-3D Cross-Action Branch Consistency
#   Sample two action branches a, a' sharing history H; noise-matched
S_a  = rollout_latent(M, H, a)      # commits S^a_t at each step using anchor A
S_a' = rollout_latent(M, H, a')
R_cross = -[ chamfer(S_a, S_a') + lambda_sem * sem_dist(S_a, S_a') ]   # lambda_sem=0.3
    # chamfer over jointly-visible landmarks only (visibility mask from H)
    # landmark correspondence established by anchor A, not by policy predictions

# Reward 2: Metric-Calibration Invariant
#   At each pose-matched revisit (pose within eps=0.02 rad / 0.05 m, from anchor A)
R_cal = -[ |scale_ratio(S_t, S_revisit) - 1| + |pose_residual(S_t, S_revisit)| ]
    # scale_ratio from Procrustes on anchor-matched landmarks; pose_residual = SE(3) error
#   Unvisited-region probes: sample rays into unobserved latent regions,
#   render latent depth, compare to held-out ground-truth depth where available
R_probe = -mean |depth_latent(ray) - depth_gt(ray)| over probe rays

R = w1*R_action + w2*R_quality + w3*R_cross + w4*R_cal + w5*R_probe
    # w1=1.0, w2=0.5, w3=1.0, w4=0.7, w5=0.5; stagewise warmup then joint
```

**Why this design.** We chose to define consistency over a committed persistent 3D latent rather than rendered pixels (as CohereWorld does) because pixel agreement is a projection of the latent and admits infinitely many latent configurations that render similarly, accepting the cost that latent commit introduces merge/prune hyperparameters (tau_merge, K) that must be tuned. We chose a Procrustes-based scale-and-pose calibration residual over a learned discriminator because a closed-form similarity transform gives an interpretable, differentiable residual that directly certifies metric identifiability, accepting the cost that it requires pose-matched revisits to exist. We chose to include unvisited-region probes rather than only jointly-visible landmarks because cross-branch agreement on visible regions cannot distinguish a shared scene from two scenes that coincidentally agree where observed, accepting the cost that probes need held-out depth supervision which is only available in simulated or reconstructed environments. A domain expert would not describe this as a variant of CohereWorld: CohereWorld's reward is a pixel-space comparison with no notion of a committed latent or metric calibration, whereas CALM-3D's reward is undefined without the latent state and its calibration term has no counterpart in CohereWorld. Nor is it a variant of persistent-3D conditioning work (Learning 3D Persistent Embodied World Models, Video World Models with Long-term Spatial Memory), which use 3D memory as an input to generation rather than as the object over which a consistency reward is defined.

**Why it measures what we claim.** `chamfer(S_a, S_a')` over jointly-visible landmarks measures cross-action 3D consistency because we assume the committed latent is a sufficient statistic of the scene for rendering, so two branches with low latent chamfer must render similar scenes; this assumption fails when the commit step merges distinct landmarks (tau_merge too large) or when the anchor's depth/pose is biased, in which case the metric reflects latent-space smoothing or shared anchor bias rather than scene agreement. `|scale_ratio - 1| + |pose_residual|` measures metric calibration because we assume Procrustes-matched landmarks correspond to the same physical points across revisits, so a similarity transform deviating from identity indicates scale/pose drift; this fails when landmark correspondence is wrong (repeated texture), in which case it reflects correspondence noise rather than calibration error. `R_probe` measures unvisited-region faithfulness because we assume held-out ground-truth depth is an unbiased sample of the true scene in probed directions; this fails when probes land outside the reconstructed region, in which case it reflects extrapolation error rather than latent fidelity.

## Contribution

(1) CALM-3D, a reinforcement-learning post-training framework for interactive video world models in which cross-action and loop consistency rewards are defined over a committed persistent metric 3D latent rather than rendered pixels. (2) A metric-calibration invariant combining a Procrustes scale-and-pose residual at revisits with unvisited-region depth probes, which converts cross-branch visual agreement into a certificate of a shared identifiable 3D scene. (3) A design principle: consistency rewards should be defined on the latent world state that generates all projections, and calibration against real observations is what prevents latent-space agreement from being vacuous.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | CohereBench + CohereData loop/cross-action suites | Matches the consistency phenomena we claim to fix |
| Primary metric | Cross-action latent chamfer + revisit scale/pose drift | Directly reads the committed-latent object we reward |
| Baseline | CohereWorld (pixel-space RL rewards) | Tests whether latent-space reward beats pixel-space reward |
| Baseline | Vanilla autoregressive video world model | Tests whether any consistency reward is needed at all |
| Baseline | 3D-memory conditioning (persistent map input) | Tests reward-on-latent vs memory-as-input |
| Ablation-of-ours | CALM-3D minus calibration + probe terms | Isolates the metric-identifiability sub-claim |
| Ablation-of-ours | CALM-3D with pixel-space reward on committed-latent renders (architecture-matched) | Isolates latent-vs-pixel reward object with identical depth/pose supervision |
| Diagnostic | Latent-sufficiency residual vs tau_merge and K | Empirically bounds the load-bearing sufficiency assumption |

### Why this setup validates the claim

The central claim is that defining consistency over a committed metric 3D latent, rather than over rendered pixels or as a generation input, yields strictly better long-horizon and cross-action scene preservation and, critically, certifiable metric calibration. CohereBench supplies exactly the two phenomena the reward targets — cross-action scene preservation and single/repeated-loop consistency — so a gain there is on-target rather than incidental. CohereWorld is the sharpest baseline because it shares our RL post-training framing and differs only in the reward's object; any gap therefore isolates the latent-versus-pixel distinction rather than confounding training recipe. The vanilla autoregressive model tests whether consistency reward is necessary at all, and the 3D-memory-conditioning baseline tests whether our contribution is really the reward rather than mere memory availability. The architecture-matched pixel-reward ablation is the causal novelty test: it uses the same frozen depth/pose anchor and the same committed-latent renders as our method, differing only in that the reward is computed on rendered pixels rather than on the latent; any advantage of our method over this ablation isolates the latent-vs-pixel reward object from the added depth/pose supervision. The calibration/probe ablation is the falsifiability lever: it removes the calibration and probe terms, so if our full method's advantage is genuinely about metric identifiability and unvisited-region faithfulness, the ablation should lose specifically on revisit scale/pose drift and probe-depth error while retaining cross-action parity. The diagnostic experiment directly measures the sufficiency assumption by rendering from the committed latent and comparing to the model's own rendered frame, reporting the residual as a function of `tau_merge` and `K`, so the assumption is empirically bounded rather than assumed.

### Expected outcome and causal chain

**vs. CohereWorld** — On a closed camera trajectory that returns to a previously seen pose after a long detour, CohereWorld's pixel-space reward compares renders, which are projections admitting many latent configurations that agree on-screen while drifting in depth and scale; the committed scene therefore silently rescales and the revisit renders plausibly but misplaced. Our method compares committed latents directly and adds the Procrustes scale/pose residual, so the same drift is penalized at its source. We expect a clear gap on repeated-loop scale/pose drift and near-parity on short single-loop visual quality.

**vs. Vanilla autoregressive video world model** — On a cross-action branch where two action sequences diverge after shared history, the vanilla model has no consistency pressure and compounding error drives each branch toward a different plausible scene; jointly visible content decorrelates within a few steps. Our cross-action latent chamfer over jointly-visible landmarks ties the branches to a shared committed state. We expect the vanilla model to show rapidly rising cross-action chamfer with horizon while ours stays comparatively flat, with the gap widening as branch length grows.

**vs. 3D-memory conditioning** — On an unvisited region probed by rays into latent space, a model that merely conditions generation on a persistent 3D map can render locally smooth content that the map never constrained, because the map is an input, not a reward target; probe depth then reflects plausible extrapolation rather than fidelity. Our probe term supervises exactly those rays against held-out depth. We expect our method to show lower probe-depth error concentrated in unvisited regions, with parity on heavily observed regions.

**vs. architecture-matched pixel-reward ablation** — This ablation shares our frozen depth/pose anchor and committed-latent renders but computes the consistency reward on rendered pixels. If our advantage is due to the latent-vs-pixel reward object, we expect our method to outperform this ablation on cross-action latent chamfer and revisit scale/pose drift, while both outperform CohereWorld due to the shared anchor. If the ablation matches our method, the latent reward object is not the causal factor and the claim is weakened.

**Diagnostic: sufficiency residual** — We render from the committed latent and compare to the model's own rendered frame, reporting the residual as a function of `tau_merge` (0.01, 0.02, 0.05) and `K` (4, 8, 16). We expect the residual to increase with `tau_merge` and decrease with `K`, bounding the regime where the sufficiency assumption holds.

### What would falsify this idea

If our gain over CohereWorld were uniform across visible and unvisited regions and the calibration/probe ablation matched the full method on revisit scale/pose drift, then the latent-commit and metric-calibration machinery would be doing nothing beyond a pixel-space reward, and the central claim would be wrong. Additionally, if the architecture-matched pixel-reward ablation matched our method on all metrics, the latent-vs-pixel distinction would not be the causal novelty.

## References

1. CohereWorld: Reinforcing Spatial and Long-Horizon Consistency in Interactive World Models
