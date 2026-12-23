# Trajectory-Consistent Pixel-Text Flow Matching via Bidirectional Cross-Modal Cycle Alignment

## Motivation

Unified multimodal diffusion and flow models—including Dual Diffusion (arXiv:2501.00289), Diffuse Everything (e66bca35), and PITA (arXiv:2612.30448)—rely on a shared flow-matching loss to couple image and text branches, which supervises each modality's marginal trajectory but imposes no constraint that the intermediate pixel-flow state and the corresponding text-decoding state remain mutually consistent at the same flow timestep. PITA's dual-teacher alignment injects geometric and semantic priors only at a single middle layer during training and leaves the joint denoising trajectory unconstrained, so at inference the confidence-gated text decoder can emit text that is globally plausible yet locally inconsistent with the image state being denoised at intermediate timesteps. This structural gap recurs across the lineage because shared-loss training treats cross-modal coupling as an emergent property of marginal objectives rather than an explicit, checkable invariant.

## Key Insight

Enforcing a cycle-consistency invariant between the pixel-flow state and the text state at every flow timestep makes the two modalities' trajectories mutually reconstructible, so a text token that is inconsistent with the current image state cannot survive the invariant even when both marginal losses are low.

## Method

**What it is.** Cross-Modal Cycle-Consistent Flow Matching (C3FM) augments PITA's single pixel-text flow Transformer with a trajectory-level cycle-consistency constraint: at sampled flow timesteps it maps the intermediate pixel state to a text embedding via a lightweight cross-modal bridge and reconstructs the pixel state from the decoded text, penalizing reconstruction error alongside the flow-matching loss. Inputs are a raw-pixel image x0, its caption y0, and a sampled timestep t; outputs are the standard flow velocities plus a scalar cycle-consistency residual used for training and as an inference-time verifier.

**Load-bearing assumption (stated explicitly).** L_cyc is only a valid measurement of cross-modal trajectory inconsistency if the jointly trained PixelBridge and TextBridge are near-inverses on the intermediate flow states x_tc and y_tc, so that a small relative reconstruction error ||x_hat - x_tc||/||x_tc|| reflects genuine inconsistency rather than bridge capacity or caption incompleteness. This assumption is checked, not presumed: (i) the bridges are trained on the actual noisy states at each t_c (not only on clean x0, y0), (ii) a per-timestep bridge reconstruction floor is measured on held-out (x0, y0) pairs and subtracted from L_cyc, and (iii) the confidence gate is replaced by a calibrated, held-out reliability estimate. Where the assumption fails (under-trained bridges, caption incompleteness, overconfident wrong text, distribution shift), L_cyc reflects bridge capacity or caption incompleteness rather than true inconsistency, and the diagnostics below are what detect that.

**How it works.**
```pseudocode
# C3FM training step (PITA backbone unchanged)
for (x0, y0) in batch:
    t  ~ Uniform(0,1)                     # flow timestep
    xt = (1-t)*x0 + t*eps_x               # pixel flow state
    yt = (1-t)*y0 + t*eps_y               # text flow state (discrete diffusion path)
    vx, vy = Transformer(xt, yt, t)       # PITA single-pass velocities
    L_flow = ||vx - (eps_x-x0)||^2 + ||vy - (eps_y-y0)||^2
    L_dual = dual_teacher_alignment(mid_layer)   # retained PITA prior

    # --- trajectory-level cycle consistency ---
    t_c  ~ Uniform(0.1, 0.9)              # sample a check timestep
    x_tc = flow_step(x0, t_c)             # intermediate pixel state
    y_tc = flow_step(y0, t_c)             # intermediate text state
    e_txt = TextBridge(y_tc)              # text state -> 256-d embedding
    x_hat = PixelBridge(e_txt)            # embedding -> predicted pixel state
    L_cyc = ||x_hat - x_tc||^2 / ||x_tc||^2   # relative reconstruction error

    # bidirectional: image -> text -> image
    e_img = ImageBridge(x_tc)
    y_hat = TextBridgeInv(e_img)
    L_cyc += ||y_hat - y_tc||^2 / ||y_tc||^2

    # subtract the bridge's own reconstruction floor at this timestep
    # (floor_tc is precomputed on held-out (x0, y0) pairs, see diagnostics)
    L_cyc = max(0, L_cyc - floor_tc)

    # calibrated reliability gate (replaces raw sigmoid confidence gate):
    # conf_cal(y_tc) is temperature-scaled on a 512-example held-out calibration set
    w = sigmoid((conf_cal(y_tc) - tau) / T)   # tau=0.5, T=0.1
    L_total = L_flow + L_dual + lambda * w * L_cyc   # lambda=0.1
    update(L_total)

# Bridge training (same optimizer step, reconstruction objective on noisy states)
# PixelBridge: 2-layer MLP, hidden=256, GeLU; TextBridge: 2-layer MLP, hidden=256, GeLU
# TextBridgeInv: 2-layer MLP, hidden=256, GeLU; all trained with L_cyc on x_tc, y_tc
# at t_c ~ U(0.1,0.9), so the bridges see off-manifold noisy states during training.

# Inference-time verifier
at each flow step t:
    compute L_cyc(x_t, y_t)  # with floor_t subtracted
    if L_cyc > delta:  # delta=0.15, calibrated on 512-example held-out set
        resample text token with highest local cycle residual
```

**Why this design.** We chose a cycle-consistency residual over a contrastive or mutual-information objective because cycle consistency is directly computable from the two intermediate states without negative sampling, avoiding the false-negative problem that contrastive alignment faces when two captions legitimately describe the same image; the cost is that the PixelBridge and TextBridge must be trained jointly and add a small parameter overhead. We chose to gate the consistency term by the text decoder's confidence (sigmoid gate at tau=0.5) rather than applying it uniformly because early in training the text state is uninformative and an ungated cycle loss would pull the pixel trajectory toward noise; the cost is that genuinely low-confidence but correct text states receive weaker supervision. We retained PITA's dual-teacher middle-layer alignment as a prior rather than replacing it because it supplies the geometric/semantic grounding that the cycle bridges rely on to be meaningful; the cost is that the two constraints can conflict when the teacher priors disagree with the cycle reconstruction, which we resolve by keeping lambda small (0.1). Unlike Dual Diffusion's shared-loss coupling or Diffuse Everything's decoupled noise schedules, C3FM does not treat cross-modal consistency as emergent from marginal losses—it makes consistency an explicit, checkable residual at every timestep; a domain expert would not describe this as a variant of either, since neither defines a trajectory-level reconstruction invariant.

**Why it measures what we claim.** The relative reconstruction error L_cyc measures cross-modal trajectory consistency because the assumption that the PixelBridge and TextBridge are near-inverses on the data manifold makes ||x_hat - x_tc|| small exactly when the text state encodes the same visual content as the pixel state; this assumption fails when the bridges are under-trained or when the caption omits visual details present in the image, in which case L_cyc reflects bridge capacity or caption incompleteness rather than true inconsistency. The confidence gate w measures the reliability of the text state because the assumption that decoder confidence is monotone in text-state informativeness makes w high exactly when the text state is trustworthy; this assumption fails for confidently wrong text (overconfident decoding), in which case the gate admits an inconsistent text state at full weight. The inference-time threshold delta measures per-step consistency because the assumption that held-out calibration transfers across domains makes delta a valid detector of trajectory drift; this assumption fails under distribution shift, in which case delta flags benign domain variation as inconsistency. The bridge-floor subtraction and the calibrated gate are the concrete checks on these assumptions: floor_tc is measured per timestep on held-out (x0, y0) pairs, and conf_cal is temperature-scaled on a 512-example held-out set, so L_cyc measures excess inconsistency above bridge capacity rather than the bridge's own reconstruction floor.

## Contribution

['C3FM, a trajectory-level cross-modal cycle-consistency constraint for unified pixel-text flow matching that couples intermediate pixel-flow and text-decoding states at every timestep via bidirectional reconstruction bridges, with a confidence-gated weighting scheme and an inference-time consistency verifier.', 'A design principle showing that explicit per-timestep cycle-consistency residuals are computable without negative sampling and can be layered onto a shared-loss flow-matching objective without replacing the backbone, establishing that cross-modal coupling need not be left to emerge from marginal losses.', 'A calibrated per-step consistency residual (delta) that serves as a verifiable invariant at inference, enabling detection and targeted resampling of locally inconsistent text tokens.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Text-image pairs with held-out domain split | Tests transfer and caption-incompleteness failure mode |
| Primary metric | Joint generation-understanding score (FID + captioning/VQA) | Detects both trajectory drift and comprehension degradation |
| Diagnostic metric | Bridge invertibility error on held-out (x0, y0) pairs, per timestep | Validates the near-inverse assumption before trusting L_cyc |
| Diagnostic metric | Confidence calibration (ECE) of the text decoder on held-out set | Validates the reliability gate before trusting w |
| Baseline | PITA (raw-pixel unified flow) | Isolates cycle-consistency gain over backbone |
| Baseline | Dual Diffusion (shared-loss coupling) | Tests explicit residual versus emergent consistency |
| Baseline | Diffuse Everything (decoupled schedules) | Tests native multimodal generation without cycle invariant |
| Ablation-of-ours | C3FM without L_cyc (lambda=0) | Isolates the trajectory-level consistency term |
| Ablation-of-ours | C3FM with naive cycle loss at t=0 only | Isolates the trajectory-level (intermediate-timestep) contribution |
| Ablation-of-ours | C3FM with uncalibrated sigmoid gate | Tests whether calibration of w matters |

### Why this setup validates the claim

The central claim is that an explicit trajectory-level cycle-consistency residual improves cross-modal alignment beyond what marginal flow losses produce. PITA is the right backbone baseline because C3FM modifies only the training objective, so any gain over PITA is attributable to L_cyc rather than architecture. Dual Diffusion and Diffuse Everything test the competing hypothesis that consistency emerges from shared-loss coupling or decoupled noise schedules; if C3FM beats them on the same data, the explicit residual is doing work those mechanisms do not. The lambda=0 ablation is the sharpest falsifier: if removing L_cyc changes nothing, the cycle term is inert regardless of headline scores. The t=0-only ablation isolates the trajectory-level contribution from a cycle loss that only checks clean states. The bridge-invertibility and calibration diagnostics are run first, on held-out (x0, y0) pairs, to establish that L_cyc and w measure what they claim before any headline comparison is interpreted. The joint generation-understanding metric is chosen because the claim concerns cross-modal alignment, not image quality alone; a method that improves FID while degrading captioning or VQA would reveal that the cycle loss is pulling the pixel trajectory toward text states that are confidently wrong, which is exactly the failure mode the confidence gate is meant to prevent.

### Expected outcome and causal chain

**vs. PITA** — On a case where the caption omits fine visual detail (e.g., a textured object described only by category), PITA produces a pixel trajectory that drifts from the text state because its single-pass flow loss never checks whether the two intermediate states remain mutually reconstructible. Our method instead computes L_cyc at sampled timesteps and penalizes the bridge reconstruction error, forcing the pixel state to stay within the text bridge's inverse manifold. We expect a noticeable gap on caption-incomplete subsets in joint alignment, with near-parity on captions that fully specify the image, where the residual is already small. The bridge-floor subtraction is what makes this gap interpretable: on caption-complete pairs the residual should sit near floor_tc, and on caption-incomplete pairs it should sit above it.

**vs. Dual Diffusion** — On a case requiring tight image-text coupling at intermediate timesteps, Dual Diffusion produces states that are individually plausible under its shared cross-modal likelihood but not mutually reconstructible, because its loss couples marginals rather than enforcing a trajectory-level invariant. Our method instead makes the residual directly checkable at every timestep via the PixelBridge and TextBridge, so inconsistent states receive explicit gradient. We expect C3FM to show a larger alignment gain on instances with high visual-text ambiguity, while Dual Diffusion remains competitive on pure generation quality where its shared loss is well matched.

**vs. Diffuse Everything** — On a case with limited data and heterogeneous modalities, Diffuse Everything produces coupled samples whose cross-modal correspondence is only as good as its decoupled noise schedules allow, because consistency is never explicitly measured. Our method instead adds a confidence-gated cycle residual that supervises the correspondence directly, with the gate suppressing noise-dominated early text states. We expect a modest but consistent improvement in joint alignment on low-data regimes, and a smaller gap on abundant-data regimes where the marginal losses already induce consistency.

### What would falsify this idea

If the gain over PITA is uniform across caption-complete and caption-incomplete subsets rather than concentrated where the predicted reconstruction failure occurs, the cycle term is not measuring cross-modal consistency. Likewise, if the lambda=0 ablation matches C3FM on joint alignment while differing only in FID, the claimed trajectory-level invariant is not the source of the improvement. If the bridge-invertibility diagnostic shows floor_tc is comparable to L_cyc on held-out pairs, or the calibration diagnostic shows ECE is high, then L_cyc and w are not valid measurements and the claim fails before any headline comparison.

## References

1. PITA: Unified Multimodal Flow Modeling in Raw Pixel Space
