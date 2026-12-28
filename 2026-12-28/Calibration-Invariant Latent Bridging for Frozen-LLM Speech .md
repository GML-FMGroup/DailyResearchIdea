# Calibration-Invariant Latent Bridging for Frozen-LLM Speech Models

## Motivation

Skydive Duo's low-rank additive bridge between a frozen LLM and a shared speech tower guarantees zero text-path drift only on the training distribution, because the projection is fit to the training acoustic manifold and is neither identifiable nor calibration-invariant when unseen acoustic domains or speakers shift the speech-tower latents relative to the frozen LLM's activation manifold. The same structural gap recurs across the field: SyllableLM's coarse-token interface (E1) and SLED's continuous-latent objective (E8) both certify only in-distribution behavior, leaving distribution-shift robustness as a shared residual rather than a property of the interface itself.

## Key Insight

If the bridge projection is constrained to be a polar-factor alignment between the speech-tower latent subspace and the frozen LLM's layer-wise activation subspace, then the projection's action is determined up to an orthogonal rotation by the two subspaces alone, so the text-path drift is structurally zero for any acoustic input whose latent lies in the speech subspace and the residual misalignment is a directly measurable certificate rather than a training-distribution artifact.

## Method

## Calibration-Invariant Latent Bridge (CILB)

### (A) What it is
CILB is a test-time constraint and lightweight regularizer on Skydive Duo's layer-wise low-rank additive projections. It takes the frozen LLM's per-layer activation subspace and the speech tower's latent sequence, and outputs a bridge projection whose residual misalignment is certified at inference; the projection is the polar-aligned low-rank factor, and the certificate is the residual norm of the speech latent after projecting onto the LLM activation subspace.

**Load-bearing assumption (stated explicitly):** CILB assumes that the frozen LLM's per-layer activation subspace P_l is domain-invariant and semantically sufficient, so that the residual ||(I - P_l) M_l s_l|| / ||s_l|| is a valid certificate of bridge misalignment rather than a measurement of acoustic-domain shift or subspace truncation. Because P_l is estimated from held-out activations across multiple acoustic domains (not from the weight matrix W_l), this assumption is testable: we report principal angles between per-domain subspaces and treat the certificate as reliable only when those angles are small. When an unseen acoustic domain pushes speech-tower latents outside P_l, the residual reflects acoustic shift rather than bridge misalignment; we therefore report the residual before and after any correction so the certificate cannot be trivially satisfied by the correction itself.

### (B) How it works
```pseudocode
Input: frozen LLM layers {W_l}, speech tower S, bridge projections {A_l, B_l} (rank r), calibration batch D_cal (held-out acoustic domains/speakers, 512 utterances spanning >=4 domains)
Output: constrained {A_l, B_l}, per-utterance certificate c(x), per-domain subspace diagnostics

Phase 1 — Subspace extraction (once, frozen):
  for each layer l:
    # activation-derived, domain-conditional subspace (NOT weight-derived)
    H_l = stack of layer-l activations on D_cal (N=512 x d), centered
    U_l = top-k left singular vectors of H_l (k = 64), orthonormal
    P_l = U_l U_l^T  # projector onto LLM activation subspace
    # per-domain subspaces for diagnostics
    for each domain d in D_cal:
      U_{l,d} = top-k left singular vectors of H_{l,d} (k = 64)
      P_{l,d} = U_{l,d} U_{l,d}^T
    # principal angles between per-domain subspaces (reported, not optimized)
    theta_l(d1,d2) = arccos(sigma(U_{l,d1}^T U_{l,d2}))
    # union subspace for certificate reporting
    U_l^union = orthonormal basis of span({U_{l,d}}_d), truncated to k_union = 128
    P_l^union = U_l^union (U_l^union)^T

Phase 2 — Polar-aligned bridge (training):
  for each layer l:
    M_l = A_l B_l^T  # current low-rank additive bridge (rank r = 8)
    # manifold-alignment regularizer: pull bridge image into LLM subspace
    L_align = sum_l || (I - P_l) M_l S(x) ||^2  over x in D_cal and training dialogues
    # invariance objective: bridge output must not vary with acoustic-domain label d
    L_inv = sum_l || M_l S(x) - M_l S(x') ||^2 for (x,x') same transcript, different domain d
    L_total = L_task + lambda_align * L_align + lambda_inv * L_inv   # lambda_align=0.1, lambda_inv=0.05
  update A_l, B_l only; LLM frozen

Phase 3 — Test-time certificate (report-only; no residual-zeroing correction):
  for input x:
    s_l = S(x) at layer l
    c_l(x) = || (I - P_l) M_l s_l || / (||s_l|| + eps)          # residual vs single subspace
    c_l^union(x) = || (I - P_l^union) M_l s_l || / (||s_l|| + eps)  # residual vs union subspace
    c(x) = max_l c_l(x)
    c^union(x) = max_l c_l^union(x)
    ood_flag(x) = 1 if c^union(x) > tau_union (tau_union = 0.15, set on D_cal 95th percentile) else 0
    # certificate is emitted BEFORE any correction; correction is gated, not applied to zero residual
    if c(x) > tau (tau = 0.15, set on D_cal 95th percentile):
      # gating signal only: apply polar projection to bridge, but report pre-correction residual
      M_l <- polar(P_l M_l)  # project bridge onto LLM subspace, no gradient
      c_l^post(x) = || (I - P_l) M_l s_l || / (||s_l|| + eps)  # reported alongside c_l(x)
    emit c(x), c^union(x), ood_flag(x), and c^post(x) as alignment certificate
```

### (C) Why this design
We chose a polar-factor constraint over a learned invariance head because the bridge is a linear map between two subspaces, and the polar factor is the unique nearest orthogonal alignment; a learned head would re-introduce the distribution dependence that Skydive Duo's training already has, accepting the cost that the constraint is only exact when the speech latent lies in the speech subspace. We chose a held-out acoustic-domain invariance objective over adversarial domain training because adversarial training on 27B/313B MoE backbones is prohibitively expensive and can destabilize the frozen-LLM path, accepting the cost that invariance is enforced only for domain pairs present in D_cal. We chose a residual-norm certificate over a learned confidence score because the residual is a direct geometric quantity with no calibration assumption, accepting the cost that it certifies subspace alignment rather than downstream task correctness. We estimate P_l from held-out activations across multiple acoustic domains rather than from the weight matrix W_l because the activation manifold is input- and context-dependent and a static weight-space subspace has no reason to contain it; we report principal angles between per-domain subspaces so the domain-invariance assumption is measured rather than asserted, and we report the residual before and after any polar correction so the certificate cannot be trivially satisfied by the correction itself. This differs from Skydive Duo's unconstrained low-rank additive projections, which are fit to the training acoustic manifold and provide no test-time identifiability or calibration-invariance signal; a domain expert would not describe CILB as a variant of Skydive Duo because the projection is no longer a free low-rank factor but a polar-aligned map with a measurable certificate.

### (D) Why it measures what we claim
The certificate c_l(x) = ||(I - P_l) M_l s_l|| / ||s_l|| measures calibration-invariance of the bridge because the assumption that the frozen LLM's activation subspace P_l is domain-invariant makes the residual equivalent to the out-of-subspace component of the speech latent; this assumption fails when an unseen acoustic domain shifts the speech tower's latent into directions outside the LLM subspace, in which case c_l reflects the acoustic shift magnitude rather than bridge misalignment. The invariance loss L_inv measures domain invariance because the assumption that same-transcript pairs across domains share the linguistic content makes their bridge outputs comparable; this assumption fails when the transcript alignment is noisy, in which case L_inv reflects transcription error rather than domain sensitivity. The alignment loss L_align measures manifold alignment because the assumption that the LLM subspace P_l captures the relevant activation manifold makes the projection residual a valid distance; this assumption fails when the LLM's relevant activations lie outside the top-k subspace, in which case L_align reflects subspace truncation rather than true misalignment. The principal-angle diagnostic theta_l(d1,d2) measures the domain-invariance of P_l because the assumption that per-domain activation subspaces overlap makes small angles evidence of a shared manifold; this assumption fails when domains are genuinely disjoint, in which case theta_l reflects domain separation rather than estimation noise. The union-subspace residual c_l^union(x) measures out-of-distribution acoustic shift because the assumption that the union of per-domain subspaces covers the in-distribution manifold makes a large union residual evidence of OOD input; this assumption fails when the union is truncated at k_union=128, in which case c_l^union reflects truncation rather than OOD shift.

## Contribution

(1) A calibration-invariant latent bridge (CILB) that constrains Skydive Duo's layer-wise low-rank additive projections to a polar-aligned map between the speech-tower latent subspace and the frozen LLM activation subspace, with a test-time residual certificate. (2) A design principle that distribution-shift robustness of a frozen-LLM speech bridge can be operationalized as a geometric subspace-alignment certificate rather than a learned invariance head. (3) A held-out acoustic-domain invariance objective and certificate thresholding procedure for evaluating bridge calibration under unseen domains and speakers.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Held-out acoustic-domain dialogue evaluation set (512 utterances, ≥4 domains: speakers and channels) | Tests bridge alignment under unseen speaker and channel shifts |
| Primary metric | Domain-gap in speech continuation quality (matched-domain minus shifted-domain continuation score) | Directly detects calibration-invariance failure |
| Secondary metric | Principal angles theta_l(d1,d2) between per-domain activation subspaces P_{l,d} | Tests the load-bearing domain-invariance assumption directly |
| Secondary metric | Pre- vs post-correction residual c_l(x), c_l^post(x), and OOD flag rate | Prevents certificate from being trivially satisfied by correction |
| Baseline | Skydive Duo unconstrained bridge | Tests whether free low-rank projections are already invariant |
| Baseline | Discrete-text harness chaining | Tests whether text bottleneck removes acoustic-domain sensitivity |
| Baseline | Learned-invariance head variant | Tests whether explicit learned invariance matches geometric constraint |
| Ablation-of-ours | CILB without test-time certificate | Isolates the contribution of inference-time projection |
| Ablation-of-ours | CILB with weight-derived P_l (top-64 left singular vectors of W_l) | Isolates activation-derived vs weight-derived subspace |
| Ablation-of-ours | CILB with single-subspace certificate only (no union/OOD flag) | Isolates the union-subspace OOD diagnostic |

### Why this setup validates the claim

This design tests the central claim that a polar-aligned, subspace-constrained low-rank bridge yields measurable calibration invariance at inference and improves speech continuation under acoustic-domain shift. The Skydive Duo unconstrained bridge baseline isolates whether free low-rank additive projections already provide domain-invariant behavior; if CILB only matches it, the geometric constraint adds no value. The discrete-text harness baseline tests the opposite failure path, where paralinguistic cues are stripped and domain effects may vanish for the wrong reason—through information loss rather than bridge alignment. The learned-invariance head tests whether a data-driven invariance objective can substitute for the geometric certificate. The ablation without test-time certification isolates the inference-time polar projection from the training-time regularizer. The weight-derived-P_l ablation directly tests the load-bearing assumption: if the activation-derived subspace does not outperform the weight-derived subspace, the assumption that P_l captures the activation manifold is unsupported. The principal-angle diagnostic measures whether P_l is actually domain-invariant, and the pre/post residual reporting ensures the certificate is not trivially zeroed by the correction. The primary metric, domain-gap in speech continuation quality, is chosen because it directly measures the predicted effect: if CILB works, the gap between matched-domain and shifted-domain continuations should shrink specifically where the certificate flags high residual, while matched-domain quality remains at parity. This combination makes the claim falsifiable rather than merely descriptive.

### Expected outcome and causal chain

**vs. Skydive Duo unconstrained bridge** — On a case where an unseen speaker or channel shifts the speech tower latent outside the LLM activation subspace, the baseline produces degraded continuation coherence because its low-rank projections were fit only to the training acoustic manifold and carry no test-time correction. Our method instead computes the residual certificate and applies the polar projection when the residual exceeds the calibrated threshold, pulling the bridge image back toward the frozen LLM subspace. We expect a noticeable reduction in the domain-gap on high-certificate utterances, with parity on low-certificate matched-domain utterances, and we report pre-correction c_l(x) alongside post-correction c_l^post(x) so the gain is attributable to the correction rather than to the certificate being zeroed.

**vs. Discrete-text harness chaining** — On a case where paralinguistic cues and acoustic-domain information are carried in the speech signal, the baseline produces overly neutral or text-like continuations because the discrete text bottleneck strips continuous attributes and severs gradients. Our method instead preserves the continuous speech tower path and constrains only the bridge geometry, so domain shift is corrected without discarding paralinguistic information. We expect the baseline to show low domain-gap but poor naturalness and speaker similarity, while CILB shows both low domain-gap and preserved naturalness on the same utterances.

**vs. Learned-invariance head variant** — On a case where the calibration set contains limited domain pairs, the baseline produces inconsistent invariance because its learned head must extrapolate the domain-invariance mapping from observed pairs. Our method instead uses the residual norm as a direct geometric certificate and re-solves the polar factor at inference, so it does not rely on the learned head generalizing to unseen domains. We expect the learned head to match CILB on calibration-seen domain pairs but show a larger domain-gap on unseen domain pairs, with CILB's advantage concentrated on high-certificate utterances.

**vs. CILB without test-time certificate** — On high-certificate utterances, the ablation retains the training-time regularizer but cannot correct at inference, so we expect a larger domain-gap than full CILB concentrated on the same utterances, isolating the inference-time projection.

**vs. CILB with weight-derived P_l** — If the activation-derived subspace is load-bearing, the weight-derived variant should show larger principal angles across domains and a weaker correlation between certificate and domain-gap; if the two match, the load-bearing assumption is unsupported.

**vs. CILB with single-subspace certificate only** — We expect the union-subspace OOD flag to separate genuinely OOD utterances from in-distribution high-residual utterances, so the single-subspace variant should mislabel OOD inputs as bridge misalignment.

### What would falsify this idea

If CILB's gain over the unconstrained bridge is uniform across low- and high-certificate utterances rather than concentrated where the predicted subspace-misalignment failure occurs, then the certificate is not measuring the claimed mechanism and the central claim is wrong. Likewise, if the learned-invariance head matches CILB on unseen domains without any test-time projection, the geometric constraint is unnecessary; and if principal angles between per-domain subspaces are large or the weight-derived P_l matches the activation-derived P_l, the load-bearing domain-invariance assumption is falsified.

## References

1. Skydive Duo: Bridge, Don't Swallow -- Differentiable Latent Bridging for Drift-Free Multimodality and Full-Duplex Speech
