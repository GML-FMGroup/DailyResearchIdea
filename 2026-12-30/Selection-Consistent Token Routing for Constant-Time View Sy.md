# Selection-Consistent Token Routing for Constant-Time View Synthesis

## Motivation

FlashLVSM makes rendering constant-time by independently choosing a source-view group and pruning source tokens for each target view, so the latent token set that reaches the decoder is a discontinuous function of the target pose; two adjacent target views can therefore be rendered from different source evidence even though the underlying scene is smooth, producing cross-view inconsistency that no amount of decoder capacity removes. Across the LVSM-to-FlashLVSM line, latent scene tokens carry no stability or closure property between neighbouring target viewpoints, and FlashLVSM's abstract reports no limitation or consistency check on its selection policy; the structural cause is that group selection and token pruning are trained only against per-target reconstruction loss, so nothing in the objective couples the discrete routing decision across poses and the renderer is free to exploit mutually inconsistent token subsets.

## Key Insight

If the routing decision is treated as a pose-indexed field whose value at a target pose is the argmin of a continuous score over source tokens, then a margin-regularized score field makes the selected token subset locally constant except on a thin set of switching poses, so view inconsistency is confined to measurable switching boundaries rather than being an unconstrained per-target decision.

## Method

**A. What it is.** Selection-Consistent FlashLVSM (SC-FlashLVSM) takes the FlashLVSM stack — grouped source-view encoding, a target-aware group score, target-aware token pruning, and a lightweight decoder — and replaces the hard per-target argmin selection with a continuous, pose-conditioned routing score whose argmin is the selected subset; a hinge margin loss on that score, a pairwise feature-consistency loss between adjacent target poses, and an explicit Lipschitz/consistency constraint on the score field itself are added to the training objective. Inputs are the encoded source groups and a target camera pose; outputs are the selected source-token subset, the rendered target image, and a routing-margin diagnostic. **Load-bearing assumption (stated explicitly):** the score field is L-Lipschitz in target pose, so that a score gap larger than L·dp at a sampled pose implies the argmin is locally constant under a pose perturbation of size dp; the margin loss alone constrains score values at sampled poses and does not constrain L, so the method additionally penalizes the pose-gradient norm of the scorers to make this assumption testable and enforceable.

**B. How it works.**

```pseudocode
# FlashLVSM backbone (inherited, unchanged in structure)
E = GroupEncoder(I_src)                    # spatially coherent source groups -> latent tokens

# NEW: continuous routing score instead of hard per-target selection
# GroupScorer / TokenScorer: 2-layer MLP, hidden=256, GeLU, scalar output; input = [p (6-D), pooled group/token feature]
def route(target_pose p, E):
    s_g = GroupScorer(p, E)                # scalar score per source group, continuous in p
    g*  = argmin_g s_g                      # selected group
    s_t = TokenScorer(p, E[g*])            # scalar score per token in selected group
    T*  = argmin over tokens of s_t, keep top-k   # k = 1/4 of group tokens (pruning ratio)
    return g*, T*, s_g, s_t

def forward(p):
    g*, T*, s_g, s_t = route(p, E)
    z = LatentAssemble(E[g*][T*])          # richer 3D-expressive latent tokens
    I_hat = LightDecoder(z)                # mixed-precision decoder
    return I_hat, (g*, T*), (s_g, s_t)

# Training objective (per training step)
L = L_recon(I_hat, I_gt)                                          # inherited reconstruction
  + lambda_m * MarginLoss(s_g, s_t, g*, T*)                        # NEW: selection stability
  + lambda_c * ConsistencyLoss(forward(p), forward(p + dp))        # NEW: adjacent-pose consistency
  + lambda_l * LipschitzLoss(s_g(p), s_g(p + dp), s_t(p), s_t(p + dp))  # NEW: score-field smoothness

# MarginLoss: penalize small score gaps at the selected boundary
# gap_g = s_g[second_best_group] - s_g[g*];  gap_t = min_{j not in T*} s_t[j] - max_{i in T*} s_t[i]
# MarginLoss = mean( relu(margin - gap_g) ) + mean( relu(margin - gap_t) ), margin = 0.1

# LipschitzLoss: penalize score change per unit pose perturbation relative to the achieved gap
# dp = 2 deg rotation, 0.05 translation (same perturbation as ConsistencyLoss)
# d_g = ||s_g(p) - s_g(p+dp)||_2 / ||dp||_2 ;  d_t = ||s_t(p) - s_t(p+dp)||_2 / ||dp||_2
# LipschitzLoss = mean( relu(d_g - gap_g / ||dp||_2) ) + mean( relu(d_t - gap_t / ||dp||_2) )
# (equivalently: penalize the pose-gradient norm of GroupScorer/TokenScorer when it exceeds gap/||dp||)

# ConsistencyLoss: adjacent target poses p and p+dp (dp = 2 deg rotation, 0.05 translation)
# recompute routing at p+dp; if (g*,T*) unchanged, penalize ||z(p) - z(p+dp)||_2
# if (g*,T*) changed, penalize only the render difference ||I_hat(p) - I_hat(p+dp)||_1
# plus a switching penalty beta * 1[g* != g*'] to discourage gratuitous switches

# Hyperparameters: lambda_m = 0.1, lambda_c = 0.1, lambda_l = 0.05, beta = 0.01, margin = 0.1
# Optional: anneal lambda_m from 0 to full value over first 30% of training
# Diagnostic: report empirical L_hat = max over sampled pairs of ||s(p) - s(p+dp)||_2 / ||dp||_2
#   and the fraction of sampled pairs satisfying gap > L_hat * ||dp||
```

**C. Why this design.** We chose a continuous margin-regularized score field over a hard discrete selection policy with a post-hoc switching penalty because the hard argmin has zero gradient with respect to the score gap, so a penalty can only be applied after the fact and cannot shape which tokens are selected; the margin loss instead makes the selected subset locally constant in pose by construction, accepting the cost that a small fraction of training poses near switching boundaries receive a nonzero margin penalty and may slightly underfit. We chose a pairwise adjacent-pose consistency loss over a global multi-view consistency loss because adjacent pairs are the smallest unit that exhibits the discontinuous routing failure and are cheap to sample, accepting that longer-range consistency is not directly constrained. We chose to apply the consistency loss to the assembled latent z when routing is unchanged and to the rendered image when routing switches, rather than always to the image, because the latent is the quantity whose stability the motivation targets and the image is the only comparable quantity across a switch; this accepts a mixed signal that is harder to interpret but avoids penalizing legitimate visibility changes. We added the LipschitzLoss because the margin loss constrains score values only at sampled poses and not the score field's gradient between them, so without it the load-bearing assumption (gap > L·dp implies local constancy) is unverified; the LipschitzLoss directly penalizes the pose-gradient norm relative to the achieved gap, making the assumption enforceable rather than assumed. This is not a variant of standard token pruning or of the LVSM encoder-decoder: those methods optimize per-target reconstruction and treat the selected token set as an unconstrained discrete decision, whereas here the selection itself is regularized as a pose-continuous field, which no prior LVSM-family method does.

**D. Why it measures what we claim.** The score gap `gap_g` and `gap_t` measure selection stability because the assumption that a larger margin implies the argmin is locally constant under small pose perturbations holds when the score field is Lipschitz with constant L and the perturbation is smaller than gap/L; this assumption fails when the score field has a sharp discontinuity near a switching pose, in which case the gap reflects local score sharpness rather than actual routing stability and the margin loss can be satisfied while the switch still occurs. The latent difference `||z(p) - z(p+dp)||_2` measures cross-view consistency because the assumption that identical routing implies the latent is a continuous function of pose holds when the encoder and decoder are smooth in their inputs; this assumption fails when the decoder amplifies small latent differences in high-frequency regions, in which case the latent difference understates the rendered inconsistency. The switching indicator `1[g* != g*']` measures routing discontinuity because the assumption that a switch in the selected group implies a change in the source evidence used holds when groups are disjoint; this assumption fails when groups overlap in source views, in which case the indicator overcounts switches that do not change the underlying evidence. The LipschitzLoss term `d_g = ||s_g(p) - s_g(p+dp)||_2 / ||dp||_2` measures the local score-field slope because the assumption that the finite-difference slope approximates the true Lipschitz constant holds when the score field is smooth over the perturbation scale; this assumption fails when the score field has a kink inside the perturbation interval, in which case the finite difference underestimates the local slope and the reported L_hat is a lower bound rather than the true Lipschitz constant.

## Contribution

(1) A selection-consistent routing mechanism for FlashLVSM that replaces hard per-target group selection and token pruning with a continuous pose-conditioned score field regularized by a margin loss, making the selected source-token subset locally constant in target pose except at switching boundaries. (2) A pairwise adjacent-pose consistency objective that applies latent-space consistency when routing is unchanged and image-space consistency when routing switches, together with a routing-margin diagnostic that reports the fraction of target poses within the margin of a switching boundary. (3) A training recipe that anneals the margin weight and couples it with the consistency loss, yielding a constant-time view-synthesis model whose routing decisions are stable under small camera motion.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | RealEstate10K sparse-view benchmark | Dense pose sweeps expose routing switches |
| Primary metric | PSNR on pose-sweep renders | Detects flicker from discontinuous selection |
| Secondary metric | Routing switch rate per pose-sweep segment | Directly measures selection discontinuity |
| Secondary metric | Empirical Lipschitz constant L_hat of GroupScorer/TokenScorer | Tests the load-bearing gap > L·dp assumption |
| Baseline | FlashLVSM | Hard argmin selection, no routing regularization |
| Baseline | LVSM decoder-only | Learned latent without selection consistency |
| Baseline | Pixel-space diffusion NVS | Generative baseline without explicit routing |
| Baseline | FlashLVSM + same margin/consistency losses on hard logits | Isolates continuous score-field contribution |
| Ablation-of-ours | SC-FlashLVSM w/o margin loss | Isolates the routing-margin contribution |
| Ablation-of-ours | SC-FlashLVSM w/o LipschitzLoss | Isolates the score-field smoothness contribution |
| Ablation-of-ours | SC-FlashLVSM w/o consistency loss | Isolates the adjacent-pose consistency contribution |

### Why this setup validates the claim

The central claim is that regularizing the source-group and token selection as a pose-continuous score field reduces discontinuous routing and its associated flicker, without sacrificing reconstruction quality. RealEstate10K supplies sparse-view scenes with dense camera trajectories, so we can sample adjacent target poses and directly observe whether routing switches occur where the score field is shallow. FlashLVSM is the right primary baseline because it shares the grouped-encoding, target-aware scoring, and lightweight-decoder stack, so any gap isolates the hard-argmin selection rather than backbone differences. LVSM decoder-only and pixel-space diffusion test whether the effect survives against stronger learned latent and generative alternatives. The FlashLVSM-plus-losses baseline is essential for isolating whether the continuous score-field formulation itself contributes beyond the margin and consistency losses, since applying the same losses to hard selection logits tests the loss design alone. The margin-loss and LipschitzLoss ablations are essential: if removing either collapses the gain, the improvement is attributable to the proposed regularizer rather than to incidental training changes. PSNR on pose-sweep renders is the right metric because flicker from a routing switch appears as a localized reconstruction error spike exactly at the switching pose, which aggregate PSNR over random targets would dilute. The empirical Lipschitz constant L_hat and the fraction of sampled pairs satisfying gap > L_hat·dp directly test the load-bearing assumption that a large score gap implies local routing constancy at the perturbation scale dp = 2 deg rotation, 0.05 translation.

### Expected outcome and causal chain

**vs. FlashLVSM** — On a case where the target pose sits near a boundary between two source groups with similar scores, FlashLVSM's hard argmin flips the selected group between adjacent target poses because nothing constrains the score gap, producing a visible pop and a PSNR dip at that pose. Our method instead widens the group and token score gaps through the hinge margin loss and constrains the score-field slope through the LipschitzLoss, so the same boundary pose keeps the same selected subset and the latent remains stable. We expect a noticeable PSNR gain concentrated on pose-sweep segments containing routing switches, with near-parity on segments where selection was already stable, and a lower measured switch rate.

**vs. LVSM decoder-only** — On a case with sparse, unposed-like input views where the decoder must implicitly infer which source evidence matters, LVSM decoder-only has no explicit selection field to regularize, so its latent representation drifts smoothly but its rendered output still shows view-dependent artifacts at grazing angles because the learned mapping is unconstrained across pose. Our method instead makes the selected source-token subset an explicit, margin-regularized function of pose, so the evidence used for each target is locally constant and the assembled latent is consistent across adjacent poses. We expect our method to show a smaller but still positive gap on grazing-angle subsets, and parity on well-covered frontal views.

**vs. Pixel-space diffusion NVS** — On a case with out-of-domain scene content and a single sparse input view, the diffusion baseline generates plausible texture but its per-pose samples are not tied to a consistent source selection, so adjacent target poses can hallucinate different geometry and produce temporal inconsistency. Our method instead routes to a fixed source-token subset within a pose neighborhood and penalizes latent or render differences across adjacent poses, so newly visible regions are completed from the same evidence. We expect better pose-sweep PSNR stability and fewer switch events, with the largest advantage on out-of-domain subsets where the diffusion prior is weakest.

**vs. FlashLVSM + same margin/consistency losses on hard logits** — On a case where the hard-logit baseline receives the same margin and consistency losses but retains a discontinuous argmin, we expect it to reduce switch rate less than SC-FlashLVSM because the losses act on logits without constraining the score field's pose-gradient; if the two are indistinguishable, the continuous score-field formulation contributes nothing beyond the losses and the contribution should be reframed around the loss design.

### What would falsify this idea

If the PSNR gain over FlashLVSM is uniform across pose-sweep segments rather than concentrated on segments containing routing switches, or if removing the margin loss leaves the gain intact, then the improvement is not caused by selection consistency and the central claim is wrong. A second falsifying pattern is a higher switch rate under our method despite the margin penalty, or an empirical Lipschitz constant L_hat such that gap > L_hat·dp fails for most sampled pairs, which would show the score field is not locally constant as assumed.

## References

1. FlashLVSM: A Constant-Time View-Synthesis Transformer
