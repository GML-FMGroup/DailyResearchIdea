# Temporal-Spatial Fusion Consistency for Streaming Vision-Language Pretraining

## Motivation

Vision-language pretraining still treats spatial feature fusion and temporal context modeling as independent modules: Florence-VL's depth-breadth fusion (DBFusion) combines multi-depth, multi-prompt visual features but has no mechanism enforcing that these fused semantics remain stable as a video stream unfolds, while CausalViT's constant-history recurrent state and Mixture-of-Time Attention bound recent temporal context without ever constraining the spatial fusion pathway. The root cause is structural — neither architecture contains an invariant coupling the spatial fusion output to the temporal state, so consistency between the two is out of scope for both. This leaves a concrete failure: a DBFusion-style encoder applied frame-by-frame to streaming video can drift in its fused representation across long horizons even when the causal backbone's state is bounded, because nothing ties the two surfaces together.

## Key Insight

Coupling DBFusion's fused spatial features to CausalViT's causal recurrent state through a drift penalty against a slow exponential-moving-average reference makes the fused representation a contraction toward a stable temporal anchor, so spatial fusion cannot drift independently of the bounded temporal state it is conditioned on.

## Method

**What it is.** We introduce **TSFC (Temporal-Spatial Fusion Consistency)**, a pretraining-time regularizer that couples the depth-breadth fused visual features of a Florence-VL-style encoder to the causal recurrent state of a CausalViT-style backbone. Inputs: a video-text batch, per-frame multi-depth/multi-prompt features, and the recurrent state sequence. Outputs: a fused feature sequence used for the standard vision-language pretraining loss, plus an auxiliary consistency loss that constrains drift of the fused representation relative to its own slow EMA.

**Load-bearing assumption (stated explicitly).** TSFC assumes that a slow EMA of the per-frame fused DBFusion representation approximates the stationary component of the fused feature distribution, so that squared deviation from it measures temporal drift rather than legitimate scene/content variation, and that driving the fused map toward this anchor (gated by the causal state) yields features that transfer better to long-video understanding. This assumption is the load-bearing object of the method; the calibration and verification story below is designed to test it directly rather than assume it.

**How it works.**

```pseudocode
# Per training step, video clip of T frames, batch B
# Encoders: E_dbf (DBFusion, depths D=4, prompts P=3), E_causal (KDA+MoTA, state h_t)
# EMA reference: theta_ema, updated with decay rho=0.999 per step
# Projections: W_z, W_h: linear C -> C'=256; gate g: 2-layer MLP (C'->256->1, GeLU, sigmoid)

for t in 1..T:
    F_t = E_dbf(x_t)                       # [B, N, C] multi-depth, multi-prompt fused
    z_t = FusePromptDepth(F_t)             # [B, N, C] single fused map (learned 1x1 proj)
    h_t = E_causal(x_t, h_{t-1})           # [B, S] causal recurrent state (KDA)
    m_t = MoTA(h_t)                        # [B, S] bounded recent-neighborhood context
    # Cross-surface coupling: project both to shared dim C'
    u_t = W_z z_t                          # [B, N, C']
    v_t = W_h [h_t ; m_t]                  # [B, N, C'] broadcast over patches
    # Drift reference: slow EMA of the FUSED representation (not weights)
    r_t = EMA_Fused(z_t)                   # rho=0.999, stop-gradient
    # Consistency: fused features must track their slow EMA, conditioned on temporal state
    L_cons = mean_t || u_t - sg(r_t) ||^2 * g(v_t)   # g = sigmoid(MLP(v_t)), init to 1
    # Temporal-spatial alignment: fused map must be predictable from causal state
    L_align = mean_t || u_t - v_t ||^2
    L_vl  = standard image-text / video-text pretraining loss on z_t
    L = L_vl + lambda_c * L_cons + lambda_a * L_align   # lambda_c=0.1, lambda_a=0.05
    update E_dbf, E_causal, W_z, W_h, g by AdamW
    EMA_Fused.update(z_t, rho=0.999)
```

**Why this design.** We chose a *feature-space* EMA drift penalty over a *weight-space* EMA (as in BYOL-style targets) because the fused representation is what downstream vision-language alignment consumes, and weight averaging does not constrain the per-frame output surface; the cost is that the EMA must be maintained per fused batch, adding memory proportional to the fusion map. We chose to condition the drift penalty on the causal state via a learned gate `g(v_t)` rather than applying a uniform penalty, because frames where the recurrent state carries strong recent context should be allowed larger legitimate variation (e.g., scene cuts), while frames with weak temporal context should be held tightly to the anchor; the cost is that the gate can learn to suppress the penalty, which we mitigate by initializing it to 1 and regularizing its mean toward 1. We chose an explicit alignment term `L_align` between the fused map and the causal state projection over a late-fusion concat, because alignment on the same surface is what makes the two pathways share a representation and thus makes the drift penalty meaningful; the cost is that forcing alignment may compress fine-grained spatial detail, which we accept because CausalViT's PatchSelector already discards 60–75% of tokens downstream. A domain expert would not describe this as 'DBFusion + CausalViT' because the load-bearing object is the *drift invariant between the fused map and its slow reference, gated by the causal state* — a quantity neither component computes, and one that changes the optimization landscape rather than merely stacking two encoders.

**Why it measures what we claim.** The quantity `||u_t - sg(r_t)||^2` measures *temporal stability of the fused spatial representation* because the assumption is that a slowly-moving EMA of the fused features approximates the stationary component of the fused distribution, so deviation from it is drift; this assumption fails when the video contains genuine distribution shift (e.g., abrupt scene changes) where the EMA lags, in which case the penalty reflects scene-change magnitude rather than instability. The gate `g(v_t)` measures *how much temporal context licenses spatial variation* because the assumption is that the causal recurrent state's magnitude encodes the amount of recent evidence available, so a strong state should permit larger legitimate deviation; this assumption fails when the recurrent state is saturated by irrelevant history, in which case the gate reflects state saturation rather than contextual license. The alignment term `||u_t - v_t||^2` measures *coupling between spatial fusion and temporal modeling* because the assumption is that a shared projection space with low distance implies the two pathways encode compatible information, so minimizing it enforces a common representation; this assumption fails when the two pathways collapse to a trivial constant, in which case the term reflects representational collapse rather than genuine coupling — which is why `L_vl` is retained as the anchor against collapse.

**(D) Operationalization of the gate's 'contextual license' assumption.** The gate `g(v_t)` is a 2-layer MLP (C'=256 -> 256 -> 1, GeLU, sigmoid) initialized to output 1.0. Its mean is regularized toward 1 by `L_gate = (mean_t g(v_t) - 1)^2` with weight 0.01. The assumption A that recurrent-state magnitude monotonically encodes usable recent evidence is tested by a saturation diagnostic: we log the per-frame L2 norm of `h_t` and the gate value `g(v_t)`; if the correlation between `||h_t||` and `g(v_t)` is not positive on held-out long videos, A is violated and the gate is not measuring contextual license. The failure mode F is state saturation by irrelevant history: we detect it by measuring the entropy of the KDA recurrent state over a long horizon; if entropy drops below a threshold (e.g., 0.1 nats) while `g(v_t)` remains high, the gate is reflecting saturation rather than license. The alignment term's collapse failure mode is checked by a collapse diagnostic: we compute the per-dimension variance of `u_t` and `v_t` across the batch; if variance falls below 1e-4 for any dimension, the alignment term is reflecting representational collapse rather than genuine coupling.

## Contribution

(1) TSFC, a pretraining-time regularizer that introduces a drift invariant between a depth-breadth fused visual representation and a causal recurrent state, gated by the temporal state, with an explicit EMA-of-fused-features reference. (2) A design principle showing that gating the drift penalty on the causal state is necessary to avoid penalizing legitimate scene changes, and that a shared projection alignment term is required for the drift penalty to be non-vacuous. (3) An open recipe and consistency-loss implementation that can be dropped into existing two-stage vision-language pretraining pipelines without changing either encoder's architecture.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Video-text pretraining corpus with captions and QA (e.g., WebVid-10M + VideoQA) | Matches CausalViT two-stage pretraining mixture |
| Primary metric | Frozen-encoder long-video understanding accuracy (horizon ≥ 64 frames) | Tests whether fused drift-stable features transfer |
| Baseline | Florence-VL DBFusion encoder | Isolates contribution of causal-state gating |
| Baseline | CausalViT frozen backbone | Isolates contribution of depth-breadth fusion |
| Baseline | Naive DBFusion + CausalViT concat | Tests whether coupling, not stacking, matters |
| Ablation-of-ours | TSFC with uniform (ungated) drift penalty | Tests whether the gate carries the benefit |
| Diagnostic | Per-frame representation variance of DBFusion features over horizons 8/32/128 | Confirms drift exists at claimed magnitude |
| Diagnostic | Gate-value vs. recurrent-state-norm correlation; state entropy; projection variance | Tests contextual-license and collapse assumptions |

### Why this setup validates the claim

The central claim is that the load-bearing object is a gated drift invariant between the fused spatial map and its slow reference, not the mere presence of two strong encoders. Each baseline removes exactly one sub-claim. Florence-VL DBFusion alone tests whether depth-breadth fusion without causal-state conditioning already suffices; if it matches us, the coupling is redundant. CausalViT alone tests whether the causal recurrent state without fusion already captures the needed temporal stability. The naive concat baseline is the critical control: it gives the model both encoders but no drift penalty and no alignment, so any gap between it and TSFC isolates the regularizer rather than the architecture. The ungated ablation tests whether the gate's conditioning on causal state is doing real work or whether a uniform penalty would suffice. The primary metric — frozen-encoder long-video understanding — is the right detector because the predicted effect is temporal stability of the fused representation under long context; a metric measured on the frozen backbone after pretraining directly reflects whether the drift-stable fused features transferred, whereas fine-tuned downstream accuracy could mask a degraded representation. If the mechanism is real, gains should concentrate on long-video subsets where drift accumulates, not on short clips. The diagnostic rows are included because the load-bearing assumption (EMA approximates stationary component) is unverified in prior work: the representation-variance diagnostic measures whether DBFusion features actually drift over horizons 8/32/128, and the gate/state diagnostics measure whether the gate tracks contextual license rather than saturation or collapse.

### Expected outcome and causal chain

**vs. Florence-VL DBFusion encoder** — On a case where a long video contains gradual scene evolution, the DBFusion baseline produces fused features that drift frame-to-frame because its contrastive-trained encoder has no temporal anchor and no recurrent state to condition on, so per-frame fusion is recomputed independently and accumulates inconsistency. Our method instead holds the fused map to its slow EMA, gated by the causal state, because the drift penalty explicitly constrains the per-frame output surface rather than only the weights. We expect a noticeable gap on long-video subsets with scene evolution but near-parity on short single-scene clips, where drift has no time to accumulate. The representation-variance diagnostic should show DBFusion variance growing with horizon (e.g., >2x from 8 to 128 frames) while TSFC variance remains flat.

**vs. CausalViT frozen backbone** — On a case where fine-grained spatial detail matters (dense perception, OCR-style chart reading), the CausalViT baseline produces a strong temporal state but a coarse spatial surface because its 3:1 hybrid backbone and PatchSelector discard 60–75% of tokens, so fine spatial semantics are compressed away before the LLM sees them. Our method instead carries the multi-depth, multi-prompt fused map as the primary spatial surface while using the causal state only to gate drift, because alignment is enforced on the fused map rather than replacing it. We expect a gap concentrated on spatially detailed subsets but parity on coarse scene-recognition subsets.

**vs. Naive DBFusion + CausalViT concat** — On a case where the two pathways disagree about a frame (fusion says one thing, recurrent state another), the concat baseline produces conflicting representations that the downstream loss must reconcile on its own, because late fusion with no coupling term leaves the two surfaces free to encode incompatible information. Our method instead minimizes the alignment distance between the projected fused map and the causal-state projection, because the shared projection space forces the two pathways onto a common representation. We expect the concat baseline to trail on long-video understanding while matching on short clips, and the ungated ablation to show an intermediate result, confirming the gate adds value beyond a uniform penalty. The gate diagnostic should show a positive correlation between `||h_t||` and `g(v_t)` on held-out long videos; if not, the gate is not measuring contextual license and the ungated ablation is the honest comparison.

### What would falsify this idea

If the gain over the naive concat baseline is uniform across short and long clips rather than concentrated on long-video subsets where drift accumulates, the drift-invariant claim is wrong and the benefit is just extra capacity. If the ungated ablation matches TSFC, the causal-state gate is not the mechanism and the load-bearing object is merely a uniform EMA penalty. If the representation-variance diagnostic shows no drift in the DBFusion baseline, the targeted failure does not exist at the claimed magnitude and the method's premise is unsupported.

## References

1. CausalViT: A Native Causal Vision Encoder at Million-Token Scale
