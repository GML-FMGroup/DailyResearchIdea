# Unpaired Residual Consistency for Video Object Removal

## Motivation

Existing video object removal methods such as ROSE, EraseAnything, and MiniMax-Remover all depend on paired clean targets or successful stage-1 removals to supervise object-correlated side effects, so they cannot learn from the unpaired videos that dominate real deployments and must instead synthesize paired data with a 3D rendering engine or distill from a model that already succeeded. This paired-clean-data assumption is the shared residual gap: the supervision signal for shadows, reflections, light, translucency, mirror effects, and overlays is structurally unavailable without a clean counterpart. The root cause is that source-clean differences conflate the selected object, its correlated side effects, and the unknown clean background into one target, making the residual unidentifiable when no clean video exists.

## Key Insight

A clean target is not required to identify the removal residual if the residual is constrained to be the unique component that is temporally inconsistent with the unoccluded background and non-reconstructable from the object mask alone, which an occlusion-aware decomposition plus a cycle-consistency invariant enforces on unpaired videos.

## Method

## What it is

**URC-Remove** (Unpaired Residual Consistency for Removal) is a video object removal framework that takes a source video, a per-frame object mask, and an optional spatial or semantic selection cue, and outputs a reconstructed video with the selected object and its correlated side effects removed. It is trained without paired clean videos using only unpaired source videos, object masks, and synthetic compositing pairs generated on the fly.

**Load-bearing assumption (stated explicitly):** the residual predictor `E` must recover the true object-correlated side-effect region on real unpaired videos, because the three-way partition `R_obj / R_eff / R_bg` and the cycle-consistency fixed-point constraint are anchored to the pixels `E` selects. This assumption is not taken on faith: `E` is grounded by synthetic compositing (`L_pred`) and, on real unpaired video, by a pseudo-label derived from the temporal-inconsistency residual of the unoccluded background — the masked-flow re-projection error on `R_bg` warped into `R_obj ∪ R_eff` — which does not presuppose `E`. Synthetic compositing is therefore an auxiliary prior, not the sole supervision.

## How it works

```pseudocode
INPUT: source video V (T frames), object mask M, selection cue c
OUTPUT: removed video V_hat

# ---- Stage A: Occlusion-aware region decomposition (per frame) ----
1. Compute correlated-effect mask E = sigma(ResidualPredictor(F(V), M))   # learned side-effect residual predictor
   ResidualPredictor: 4-block conv encoder-decoder, channels 64/128/256/256,
   GroupNorm(8) + SiLU, single-channel sigmoid output at frame resolution;
   F(V) = frozen RAFT features (2 passes) concatenated with M and frame index
2. Partition frame into three disjoint regions:
     R_obj  = M
     R_eff  = E \ M                    # shadow / reflection / overlay / translucency
     R_bg   = 1 - (R_obj ∪ R_eff)      # unoccluded background
3. Compute visible-background flow F_bg by optical flow restricted to R_bg (masked RAFT, 2 passes)
4. Warp background from adjacent frames: B_t = warp(V_{t-1}, F_bg) masked to R_obj ∪ R_eff

# ---- Stage A': Pseudo-label for E on real unpaired video (no clean target) ----
4a. Re-projection error: r_t = || warp(V_{t-1}, F_bg) - V_t ||_1 on R_obj ∪ R_eff
4b. Pseudo-label: E_pseudo = 1[ r_t > tau ] with tau = 0.05 (per-pixel, per-frame),
    dilated by 3x3 and intersected with a 15-pixel dilation of M
4c. E_pseudo supervises the predictor on real unpaired video (L_pseudo below);
    synthetic compositing remains an auxiliary prior, not the only grounding

# ---- Stage B: Self-supervised consistency objectives (no clean target) ----
5. Temporal cycle-consistency loss:
     V_hat = Generator(V, M, c, E)
     V_hat_back = Generator(V_hat, M, c, E)   # re-apply same conditioning
     L_cycle = || warp(V_hat, F_fwd) - V_hat_back ||_1 on R_obj ∪ R_eff
   plus forward-backward flow cycle ||F_fwd + F_bwd|| on R_bg
6. Occlusion-aware decomposition loss:
     L_decomp = L_recon(V_hat, V) on R_bg
              + L_resid(E, V_hat - V) on R_eff      # residual predictor must explain the edit
              + L_area(E)                           # bounded-area prior replacing L1 sparsity
   L_area(E) = max(0, mean(E) - 0.25) + 0.01 * H(E), where H(E) is the binary entropy
   of E per frame; this does not penalize large cast shadows the way an L1 penalty does
7. Learned side-effect residual predictor on unpaired + synthetic compositing:
     sample object sprite O, alpha A, shadow/reflection operator S
     V_syn = Composite(V, O, A, S)                    # synthetic side effect
     L_pred = || ResidualPredictor(F(V_syn), M) - (A ∪ S) ||_1
     L_pseudo = || ResidualPredictor(F(V), M) - E_pseudo ||_1   # real unpaired grounding
     (trained jointly with L_decomp so E is anchored by synthetic ground truth and
      real pseudo-labels, and extrapolated to real unpaired videos via the
      residual-consistency and bounded-area terms)
8. Identity-breaking term (so the cycle fixed point cannot be the identity map):
     L_id = || V_hat - B_t ||_1 on R_obj ∪ R_eff
   where B_t is the warped background from step 4; an identity generator leaves
   V_hat = V and incurs L_id > 0 wherever the object/effect differs from B_t

# ---- Stage C: Joint objective ----
9. L = L_cycle + lambda_1 L_decomp + lambda_2 L_pred + lambda_2b L_pseudo + lambda_3 L_area + lambda_4 L_id
   lambda_1=1.0, lambda_2=0.5, lambda_2b=0.5, lambda_3=0.01, lambda_4=0.5
10. Train Generator (diffusion transformer backbone, same token-stream design as
    EraseAnything) and ResidualPredictor end-to-end for 4 Euler updates per step;
    final reconstruction loss backpropagates through all 4 updates.

# ---- Inference ----
11. E <- ResidualPredictor(F(V), M); V_hat <- Generator(V, M, c, E) in 4 Euler steps
```

## Why this design

We chose a **cycle-consistency invariant over a learned residual predictor** rather than a direct source-clean difference loss because the clean target is unobservable in unpaired data, accepting the cost that cycle-consistency alone admits a degenerate identity solution which the occlusion-aware decomposition loss, the identity-breaking term `L_id`, and the bounded-area prior must break. We chose **explicit three-way region decomposition (object / effect / background)** over a single learned mask because ROSE's differential-mask supervision requires paired videos to define the effect region, whereas a disjoint partition lets the background region supply a clean reconstruction anchor without any clean video, accepting the cost that the effect mask must be predicted and can under-segment translucent side effects. We chose **synthetic compositing as an auxiliary training-time prior for the residual predictor** rather than as a full paired dataset in the style of ROSE's 3D rendering engine, because rendering-engine data is expensive and domain-limited, accepting the cost that synthetic shadows and reflections may not cover all real side-effect physics; to limit that cost, `E` is additionally grounded on real unpaired video by the background temporal-inconsistency pseudo-label `E_pseudo`, which does not presuppose `E`. We chose **a diffusion transformer generator with the four-Euler-update connected training of EraseAnything** over MiniMax-Remover's minimax distillation because distillation still requires successful stage-1 removals as pseudo-clean targets, which reintroduces the paired-clean assumption we are removing, accepting the cost of slower inference than MiniMax-Remover's 6-step CFG-free sampling. A domain expert would not describe this as ROSE plus EraseAnything: ROSE generates paired clean data and supervises effects with differential masks, EraseAnything learns from source-clean differences, and MiniMax-Remover distills from stage-1 success videos, whereas URC-Remove never observes a clean target and instead defines the residual through a cycle-consistency invariant on unpaired videos.

## Why it measures what we claim

The temporal cycle-consistency loss `L_cycle` measures **removal consistency** because the assumption that re-applying the same mask and selection to an already-removed video is a fixed point of the removal operator makes cycle error equivalent to removal completeness; this assumption fails when the generator collapses to the identity map (zero cycle error but no removal), in which case `L_cycle` reflects trivial reconstruction rather than removal — which is why `L_id` is added to penalize the identity fixed point. The occlusion-aware decomposition term `L_decomp` on `R_bg` measures **background preservation** because the assumption that unoccluded background pixels are unaffected by removal makes reconstruction error on `R_bg` equivalent to unwanted edit leakage; this assumption fails when the predicted `R_eff` over-segments into true background, in which case the term reflects mask error rather than edit leakage. The residual predictor residual `E` and its `L_resid` term measure **side-effect attribution** because the assumption that the source-minus-removed difference is concentrated on object-correlated effects makes the predicted residual equivalent to the side-effect region; this assumption fails when the generator hallucinates unrelated content, in which case `E` reflects generator artifacts rather than object-correlated effects. The synthetic compositing loss `L_pred` and the real pseudo-label loss `L_pseudo` measure **side-effect predictor grounding** because the assumption that synthetic shadow and reflection operators plus background temporal-inconsistency pseudo-labels are drawn from the same conditional distribution as real side effects makes that supervision transfer to unpaired real videos; this assumption fails for side-effect types absent from the compositing library (e.g., mirror reflections with complex scene geometry), in which case `L_pred` reflects only the covered synthetic types. The bounded-area prior `L_area` measures **side-effect locality** because the assumption that object-correlated effects occupy a bounded fraction of the frame makes an area cap plus entropy penalty equivalent to a locality prior; this assumption fails for large occluders whose shadows span most of the frame, in which case the area cap suppresses genuine effects.

## Contribution

(1) URC-Remove, a video object removal framework that replaces paired-clean-data supervision with a cycle-consistency invariant, an occlusion-aware three-way region decomposition, and a learned side-effect residual predictor trained on unpaired videos with synthetic compositing. (2) A design principle showing that the removal residual for object-correlated side effects can be identified on unpaired videos when it is constrained to be the unique component temporally inconsistent with the unoccluded background and non-reconstructable from the object mask alone. (3) An unpaired training protocol and synthetic compositing generator for side-effect residual supervision that requires no 3D rendering engine and no stage-1 success videos.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | ROSE-Bench | Paired shadow/reflection cases with clean targets |
| Dataset | EraseKeep-Bench (200 backgrounds, 1,200 paired variants, six tasks) | Overlay and semantic-selection cases beyond shadows |
| Dataset | Unpaired real video set (500 clips, no clean targets) | Tests learning from unpaired data, not synthetic only |
| Primary metric | Side-effect-region LPIPS | Isolates correlated effects, not whole-frame fidelity |
| Secondary metric | PSNR/SSIM on `R_bg` | Measures background preservation |
| Secondary metric | Effect-mask IoU vs. paired differential mask | Measures side-effect attribution |
| Baseline | ROSE | Paired-data inpainting with differential-mask supervision |
| Baseline | EraseAnything | Source-clean difference supervision baseline |
| Baseline | MiniMax-Remover | Fast distilled remover, no side-effect modeling |
| Ablation-of-ours | URC-Remove w/o L_pred | Tests whether synthetic grounding drives effect masks |
| Ablation-of-ours | URC-Remove w/o L_pseudo | Tests whether real pseudo-label grounding drives effect masks |
| Ablation-of-ours | URC-Remove w/o L_id | Tests whether the identity fixed point is broken |
| Ablation-of-ours | URC-Remove w/o L_area | Tests whether the bounded-area prior matters |
| Diagnostic | Cycle error on identity-mapped videos | Verifies the idempotence assumption behind `L_cycle` |

### Why this setup validates the claim

The central claim is that an unpaired cycle-consistency invariant plus an explicitly predicted effect region can remove object-correlated side effects without ever observing a clean video. ROSE tests the paired-supervision ceiling: if our unpaired method approaches it on shadow and reflection cases, the claim that paired data is not necessary gains support. EraseAnything tests the source-clean-difference route, whose supervision is unavailable to us; a gap in our favor on effect regions would show the residual predictor substitutes for that signal. MiniMax-Remover tests whether fast distillation without side-effect modeling is sufficient; we expect it to match us on plain object removal but lose where effects extend beyond the mask. The unpaired real video set is the direct test of the load-bearing assumption: `E` is grounded there by the background temporal-inconsistency pseudo-label `E_pseudo`, and effect-mask IoU against paired differential masks on the held-out paired subsets quantifies the synthetic-to-real gap. The ablations isolate `L_pred`, `L_pseudo`, `L_id`, and `L_area`, so any gain can be attributed to the intended term rather than to the cycle term alone. The identity-mapped diagnostic checks that `L_cycle` is not trivially minimized by a no-op generator. Side-effect-region LPIPS is the right metric because it restricts error to the correlated-effect pixels that distinguish the claim, rather than rewarding whole-frame reconstruction that an identity-like generator could achieve.

### Expected outcome and causal chain

**vs. ROSE** — On a case where a cast shadow extends well beyond the mask across a textured floor, ROSE produces clean object removal but leaves a faint shadow ghost because its differential-mask supervision is tied to the rendered paired distribution and does not transfer to unpaired real footage. Our method instead predicts the effect region explicitly through the residual predictor, anchored by synthetic compositing and real background temporal-inconsistency pseudo-labels and refined by the residual-consistency and bounded-area terms, so the generator is conditioned on the shadow area. We expect a clear side-effect-region LPIPS gap on shadow and reflection subsets, with near parity on plain object removal.

**vs. EraseAnything** — On a case where a reflection in a window is only weakly indicated by the mask, EraseAnything produces a plausible reconstruction that retains the reflection because its supervision comes from source-clean differences that never mark correlated effects as a distinct target. Our method instead decomposes the frame into object, effect, and background regions and penalizes residual mismatch on the effect region, forcing the predictor to attribute the reflection. We expect our advantage to concentrate on the five ROSE side-effect categories, especially reflection and translucency, rather than on ordinary occlusion cases.

**vs. MiniMax-Remover** — On a case where an object's light spill falls outside the mask, MiniMax-Remover produces a clean hole but keeps the spill because its distillation inherits stage-1 successes that were optimized for object removal, not effect attribution. Our method instead supplies the generator with an explicit effect mask and a residual-consistency term that ties the edit to the predicted effect area. We expect parity on plain object removal and a consistent gap on side-effect subsets, with our slower four-step inference accepted as the cost.

### What would falsify this idea

If the ablation removing `L_pred` or `L_pseudo` shows no degradation on real side-effect subsets, then grounding of `E` is not what drives effect attribution and the central residual-predictor claim fails. Equally, if our gains over ROSE and EraseAnything are uniform across plain object removal and side-effect subsets rather than concentrated where correlated effects occur, the improvement is generic reconstruction quality rather than the claimed side-effect mechanism; and if the identity-mapped diagnostic shows `L_cycle` is already near zero for a no-op generator, the cycle term is not measuring removal completeness.

## References

1. EraseAnything: A Unified Video Eraser for Objects and Overlays
