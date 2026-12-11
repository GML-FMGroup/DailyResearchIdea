# Real-Pair Calibration of Instruction-Contrast Directions for Instruction-Guided Character Animation

## Motivation

EditAnimate's instruction-contrast term is optimized exclusively on rendered video pairs, so the instruction-conditioned motion-difference direction it learns is never anchored to the distribution of edits that occur in real footage; the abstract itself reports only rendered-pair fine-tuning with partially characterized generalization to real people. This is a shared, structural residual: because no branch in the instruction-guided video generation line supplies real edited-video supervision, further rendered-only training cannot close the gap — the contrast direction is identifiable only up to what rendered rendering pipelines happen to expose. The same identifiability gap recurs across instruction-guided video work that supervises control signals from synthetic or annotated sources (e.g., SG-I2V's reliance on annotated motion and GameGen-X's instruction tuning on collected gameplay), making real-pair calibration a meta-level bottleneck rather than one tree's local defect.

## Key Insight

The instruction-contrast direction is only identifiable up to the rendering pipeline's motion-difference manifold, so a distribution-shift regularizer that ties the rendered-pair contrast direction to the direction estimated from matched real edited pairs removes exactly the component of the learned direction that rendering cannot certify.

## Method

**What it is.** RealPair-EditAnimate (RPE) is a fine-tuning procedure for EditAnimate-style instruction-guided character animation that keeps the flow-matching instruction-contrast objective but adds a calibration loss over paired real videos. Inputs: a pre-trained image-to-video flow-matching model, rendered edit pairs (base clip, edited clip, text instruction), and a small set of real edit pairs (same base clip, one with a targeted motion edit — limb pose or movement direction — one without, plus the instruction). Output: updated flow-matching weights whose instruction-contrast direction is anchored to the real-pair direction.

**Load-bearing assumption (stated explicitly).** The method assumes that the top-k (k=32) PCA subspace of rendered-pair instruction-contrast directions contains the motion-relevant axes of real-pair contrast directions, so that aligning the parallel components and penalizing the perpendicular residual calibrates the instruction-conditioned motion-edit direction rather than only its appearance-consistent projection. This assumption is load-bearing: if false (e.g., for subtle limb rotation under occlusion), the real-only motion signal is relegated to the perpendicular penalty, which is down-weighted (lambda_perp=0.1) and unsupervised, and the calibration term cannot recover it. The method therefore includes a preliminary measurement (Phase 0) to quantify subspace containment and a diagnostic (Phase 2b) to report out-of-subspace energy per real pair, so the assumption is tested rather than asserted.

**How it works.**

```pseudocode
# Phase 0: preliminary measurement study to set k and lambda_perp
# (run once on a held-out subset of real pairs, not used in training)
for each real pair (I, V_ref, V_edit, c) in D_real_heldout:
    d_real = mean_t [ eps_theta(V_edit_t, t | I, V_ref, c)
                    - eps_theta(V_edit_t, t | I, V_ref, c_empty) ]
for k in {8, 16, 32, 64, 128}:
    P_k = topk_pca({d_r from D_render}, k)
    energy_captured[k] = mean_{real pairs} || project(d_real, P_k) ||^2 / || d_real ||^2
# choose smallest k such that energy_captured[k] >= 0.8 (target);
# set lambda_perp = 0.1 * (1 - energy_captured[k]) / energy_captured[k]  (heuristic)
# report energy_captured[k] curve in paper; use chosen k and lambda_perp below.

# Phase 1: estimate contrast directions on both pair families
for each rendered pair (I, V_ref, V_edit, c) in D_render:
    d_r = mean_t [ eps_theta(V_edit_t, t | I, V_ref, c)
                 - eps_theta(V_edit_t, t | I, V_ref, c_empty) ]   # instruction-contrast direction
for each real pair (I, V_ref, V_edit, c) in D_real:
    d_real = mean_t [ eps_theta(V_edit_t, t | I, V_ref, c)
                    - eps_theta(V_edit_t, t | I, V_ref, c_empty) ]

# Phase 2: distribution-shift calibration
# project both directions onto the shared motion-difference subspace
# (spanned by the top-k PCA components of rendered-pair contrast directions, k chosen in Phase 0)
P = topk_pca({d_r})                       # rendered motion-difference subspace
r_par, r_perp = project(d_r, P)
q_par, q_perp = project(d_real, P)
L_shift = || normalize(r_par) - normalize(q_par) ||^2      # parallel alignment
        + lambda_perp * || r_perp - q_perp ||^2            # perpendicular residual penalty, lambda_perp set in Phase 0

# Phase 2b: diagnostic (no gradient) — report out-of-subspace energy per real pair
for each real pair in D_real:
    out_energy = || q_perp ||^2 / (|| q_par ||^2 + || q_perp ||^2)
    log out_energy  # used to detect failure mode F (subtle occluded limb rotation)

# Phase 3: joint objective
L = L_flow(rendered, real) + beta * L_contrast(rendered, real) + gamma * L_shift
# beta = 0.5, gamma = 1.0; L_contrast is the original EditAnimate term

# Phase 4: update only the LoRA adapters (rank 64) on the flow-matching transformer;
# freeze the base model and the image/reference encoders.
for step in 1..N:
    sample mixed batch (rendered + real, ratio 4:1)
    update LoRA with AdamW, lr = 1e-4, cosine schedule
```

**Why this design.** We chose to calibrate the *direction* of the instruction-contrast term rather than to simply fine-tune on real pairs because the reference shortcut documented in EditAnimate re-emerges when real pairs are few and the image/reference video dominate the target; anchoring the direction preserves the contrastive mechanism while correcting its orientation, accepting the cost that we must estimate a stable direction per pair (mitigated by mean-over-t averaging). We chose a subspace projection (top-k PCA of rendered contrast directions, k chosen by Phase 0 to capture ≥80% of real-pair contrast energy) over a full-vector L2 match because rendered and real pairs differ in incidental appearance and camera statistics that are irrelevant to the motion-edit direction; projecting onto the rendered motion-difference subspace isolates the component that rendered supervision can certify, accepting the cost that edits whose motion-difference lies mostly outside this subspace are under-constrained. We chose a separate perpendicular penalty (lambda_perp set by Phase 0, default 0.1) over a single isotropic loss because the perpendicular residual carries the genuinely real-only motion information that should be *learned from* real pairs, not forced to match rendered pairs; the small weight lets it drift toward real statistics without destabilizing the parallel alignment. We chose LoRA-only updates (rank 64) over full fine-tuning because the base model already encodes the rendering manifold, and full fine-tuning on a small real set would overfit; the cost is limited capacity to absorb large real-vs-rendered appearance shifts. This differs from naive rendered+real mixing (the obvious composition) in that the calibration term is a *directional* constraint on the contrast quantity, not an additional data term — a domain expert would not describe it as 'EditAnimate + more data' because the loss operates on the contrast direction itself, not on the flow-matching residual.

**Why it measures what we claim.** The parallel alignment term `||normalize(r_par) - normalize(q_par)||^2` measures *identifiability of the instruction-conditioned motion-difference direction under real-world shift* because it assumes the top-k PCA subspace of rendered contrast directions contains the motion-relevant axes and that real-pair contrast directions share those axes up to scale; this assumption fails when a real edit (e.g., a subtle limb rotation under occlusion) produces a contrast direction whose motion-relevant component lies outside the rendered subspace, in which case the term reflects only appearance-consistent components and the real-only motion signal is relegated to the perpendicular penalty. The perpendicular residual `||r_perp - q_perp||^2` measures *the real-only motion information not certifiable by rendering* because it assumes the orthogonal complement of the rendered subspace is where rendering-pipeline artifacts and real-world motion statistics separate; this assumption fails when rendering artifacts leak into the perpendicular component (e.g., renderer-specific shading differences correlated with motion), in which case the penalty penalizes genuine real motion as if it were artifact. The `L_contrast` term retains EditAnimate's original claim that the contrast between instruction-conditioned and unconditioned predictions isolates instruction-induced motion change; it fails when the instruction and reference video are correlated (the reference shortcut), which is why the calibration term is needed rather than the contrast term alone. The Phase 0 measurement `energy_captured[k]` measures *the fraction of real-pair contrast-direction energy lying in the top-k rendered PCA subspace* because it assumes that real-pair contrast directions are drawn from a distribution whose motion-relevant axes are a subset of the rendered subspace; this assumption fails when real edits involve motion components absent from rendered pairs (e.g., subtle occluded limb rotation), in which case `energy_captured[k]` will be low and the calibration term's parallel component will not capture the true motion direction. The Phase 2b diagnostic `out_energy` measures *per-real-pair out-of-subspace energy* because it assumes that high out-of-subspace energy indicates the failure mode F; this assumption fails when rendering artifacts inflate out-of-subspace energy for pairs that are actually well-contained, in which case the diagnostic would falsely flag them.

## Contribution

(1) A real-pair calibration objective for instruction-contrast flow matching that constrains the *direction* of the instruction-contrast term via a subspace-projected distribution-shift regularizer, rather than adding real data to the flow-matching loss. (2) A design principle: rendered supervision certifies only the motion-difference component lying in the rendered contrast subspace, and the orthogonal residual should be learned rather than matched — operationalized as separate parallel-alignment and perpendicular-residual penalties with asymmetric weights. (3) A paired real-video calibration protocol (same base clip, one targeted motion edit) for evaluating whether instruction-contrast directions transfer from rendered to real footage.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Rendered edit pairs + small real-pair set (held-out real edits) | Tests generalization to real-world motion shift |
| Primary metric | Instruction-following motion-edit fidelity on real held-out pairs | Directly measures calibrated contrast direction |
| Baseline | Naive rendered+real fine-tuning (no calibration) | Tests whether directional constraint matters |
| Baseline | EditAnimate rendered-only (reference shortcut) | Tests whether real-pair calibration escapes shortcut |
| Baseline | Full fine-tuning on real pairs | Tests LoRA capacity vs overfitting tradeoff |
| Ablation-of-ours | RPE without L_shift (contrast + data mixing only) | Isolates the calibration term's contribution |
| Ablation-of-ours | RPE with fixed k=32 and lambda_perp=0.1 (no Phase 0 tuning) | Tests sensitivity to subspace choice |
| Diagnostic | Out-of-subspace energy per real pair (Phase 2b) | Detects failure mode F (subtle occluded limb rotation) |

### Why this setup validates the claim

The central claim is that anchoring the instruction-contrast direction to real-pair directions—rather than merely adding real data—produces instruction-following motion edits that survive the real-world shift. The held-out real edit pairs are the only place where the reference shortcut and the rendered-to-real appearance shift both bite, so they are the right test bed. EditAnimate rendered-only establishes the shortcut floor: if our method does not beat it on real pairs, the calibration did nothing beyond what rendered supervision already achieves. Naive rendered+real mixing is the critical baseline because it holds data and LoRA capacity fixed while removing the directional constraint; any gap between it and RPE is attributable to L_shift itself, not to seeing real videos. Full fine-tuning on real pairs tests the overfitting hypothesis that motivated LoRA-only updates: if it matches or exceeds RPE, the capacity argument collapses. The ablation (RPE minus L_shift) is the sharpest test—it is exactly our pipeline with the calibration removed, so the delta isolates the mechanism. The fixed-k ablation tests whether Phase 0 tuning of k and lambda_perp matters. The out-of-subspace energy diagnostic directly tests the load-bearing assumption: if high out-of-subspace energy correlates with low instruction-following gain, the assumption is false and the mechanism is not doing what we claim. Instruction-following motion-edit fidelity on held-out real pairs is the right metric because it is the only quantity that the parallel-alignment term is designed to move; visual quality, fidelity to the reference, and appearance metrics should be near-parity by construction, so any gain concentrated there would be suspicious rather than supportive.

### Expected outcome and causal chain

**vs. EditAnimate rendered-only** — On a real clip where the instruction asks for a limb-pose change that the reference video contradicts, the rendered-only model reproduces the reference motion and ignores the instruction because the reference shortcut dominates its contrast term. Our method instead reorients the contrast direction using real-pair supervision, so the instruction-conditioned branch is pulled away from the reference-motion direction. We expect a clear gap on instruction-following fidelity for real pairs with strong reference-instruction conflict, and near-parity on rendered pairs where the shortcut was already weak.

**vs. Naive rendered+real fine-tuning** — On a real edit whose motion difference is subtle (small limb rotation under mild occlusion), naive mixing learns an averaged contrast direction dominated by the rendered pairs' appearance statistics, producing edits that drift toward the rendered motion manifold and under-shoot the requested change. Our method projects onto the rendered motion-difference subspace and aligns the parallel component, so the real-only residual is not washed out by appearance mismatch. We expect a moderate but consistent advantage on subtle-edit real pairs, with the gap shrinking on large, unambiguous edits where both methods can succeed.

**vs. Full fine-tuning on real pairs** — On the small real set, full fine-tuning overfits: it drives flow-matching loss down by absorbing real appearance statistics, degrading rendered-pair behavior and producing unstable motion on held-out real clips. Our LoRA-only update with the calibration term preserves the base rendering manifold while shifting only the contrast direction. We expect full fine-tuning to show a visible rendered-pair regression alongside no real-pair gain, whereas our method keeps rendered-pair performance near EditAnimate while improving real-pair instruction-following.

**vs. RPE without L_shift (ablation)** — This is the sharpest test: it is exactly our pipeline with the calibration removed, so the delta isolates the mechanism. We expect RPE to outperform this ablation on real-pair instruction-following, with the gap concentrated on pairs where the out-of-subspace energy is low (i.e., where the rendered subspace contains the motion-relevant axes). If the gap is uniform across all real pairs, the calibration term is not doing what we claim.

**vs. RPE with fixed k=32 and lambda_perp=0.1 (no Phase 0 tuning)** — This ablation tests whether the Phase 0 measurement study matters. We expect the tuned version to perform at least as well as the fixed version, with the largest improvement on real pairs whose out-of-subspace energy is high under k=32 but low under the tuned k. If the fixed version matches the tuned version, the Phase 0 tuning is unnecessary and the load-bearing assumption is robust to k.

### What would falsify this idea

If RPE's gain over naive rendered+real mixing is uniform across real-pair subsets—including edits whose motion difference lies mostly outside the rendered PCA subspace (high out-of-subspace energy)—rather than concentrated where the predicted parallel-alignment failure mode occurs, then the calibration term is not doing what we claim and the central mechanism is wrong. Equivalently, if removing L_shift (the ablation) leaves real-pair instruction-following unchanged, or if the Phase 0 measurement shows that the top-k rendered PCA subspace captures less than 50% of real-pair contrast-direction energy for any k up to 128, the load-bearing assumption is false and the method needs redesign.

## References

1. Beyond Motion Copying: Instruction-Guided Character Animation via Instruction Contrast
