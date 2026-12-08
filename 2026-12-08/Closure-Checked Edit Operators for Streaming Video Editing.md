# Closure-Checked Edit Operators for Streaming Video Editing

## Motivation

Streaming video editors such as Vidu S3-Editing expose a menu of per-task edit heads (subject replacement, background replacement, style transfer, local edit) but provide no mechanism that guarantees a sequence of edits remains well-defined: each head is trained independently, so composing two edits can silently violate the invariants each single edit satisfies (e.g., subject replacement assumes the background is untouched, background replacement assumes the subject mask is valid). GenProp similarly propagates a single edited first frame through an image-to-video model, with no representation of what happens when a second, incompatible edit is applied to the propagated stream. The structural root cause is that edit state lives only implicitly inside MoE task heads and the video latent, so there is no shared surface on which composition can be defined, checked, or rejected before pixels are generated.

## Key Insight

Every single-edit head in a streaming editor implicitly satisfies a set of state invariants on a canonical edit-state buffer (mask disjointness, region ownership, stylistic coherence), and these invariants are closed under a defined operator composition precisely because each operator is a partial function whose domain is characterized by the invariants — so closure can be checked symbolically on the buffer before any video is rendered, rather than hoped for after the fact.

## Method

**What it is.** We introduce **CEA (Compositional Edit Algebra)**, a wrapper around a Vidu-S3-style MoE streaming editor that turns each edit head into a typed partial operator on a canonical edit-state buffer `B = (S, M, R, C)`: `S` is the current RGB latent stream, `M` is a per-region ownership mask stack, `R` is a region-attribute table (subject id, background id, style id, local-edit id), and `C` is a style-coherence vector. CEA takes as input a stream and an ordered list of edit requests, and outputs either a rendered edited stream or a typed rejection identifying which invariant a requested composition would violate.

**(B) How it works.**

```pseudocode
# One-time per head h: derive pre/post-condition signature and interference certificate by probing
function CALIBRATE(head h, probe_set P, heldout_set Q):
    # P = 64 synthetic clips with known ground-truth masks (calibration)
    # Q = 64 held-out synthetic clips (validation)
    for each probe p in P:
        B_before, B_after = h.run(p.stream, p.request)
        sigma_h.pre  += infer_invariants(B_before, p.request)   # e.g., M_subj ∩ M_bg = ∅
        sigma_h.post += infer_invariants(B_after,  p.request)
        # measure actual spatial support of effect: pixel-difference between B_after.S and B_before.S
        touched_h += support(|B_after.S - B_before.S| > 0.05)   # threshold 0.05 on latent diff
    # interference certificate: per-region leakage statistics from held-out probes
    for each probe q in Q:
        B_before, B_after = h.run(q.stream, q.request)
        for each region r in M:
            leak_h[r] += mean(|B_after.S - B_before.S| over pixels in r not in declared mask)
    # calibrate leakage threshold tau_leak on Q to achieve false-accept rate <= 0.05
    tau_leak = calibrate_threshold(leak_h, target_fa=0.05)
    return sigma_h = (pre_h, post_h, touched_h, leak_h, tau_leak)

# Composition rule: operator h2 is applicable after h1 on buffer B iff
function APPLICABLE(h1, h2, B):
    # (i) h2's pre-condition holds on h1's post-state
    if not sigma_h2.pre.eval(B): return Reject("precondition", violated=sigma_h2.pre.failed)
    # (ii) region ownership is preserved: no region is claimed by both heads
    #     and measured cross-region leakage from h1 into h2's touched regions is below tau_leak
    overlap = sigma_h1.touched ∩ sigma_h2.touched
    if overlap != ∅:
        if not DISJOINT_OK(sigma_h1.touched, sigma_h2.touched):
            return Reject("ownership", regions=overlap)
        # quantitative leakage check: h1's measured leakage into h2's regions
        if max_{r in overlap} leak_h1[r] > tau_leak:
            return Reject("leakage", regions=overlap, leak=max leak_h1[r])
    # (iii) style-coherence contract: C must remain within tau=0.15 of the pre-composition C
    return Accept()

# Streaming composition at inference
function CEA_STREAM(stream, edits, heads):
    B = init_buffer(stream)                     # S=latent, M=all-ones, R=default, C=0
    for (h, req) in edits:
        if not APPLICABLE(prev_h, h, B): return Reject(...)
        B = heads[h].apply(B, req)              # MoE head operates on B, not raw pixels
        B.C = CLIP(B.C + delta_h, -1, 1)        # delta_h from head's style signature
        prev_h = h
    return render(B.S)
```

**(C) Why this design.** We chose to derive each head's pre/post-condition signature by *probing with synthetic clips of known ground truth* rather than by hand-specifying invariants, because hand-specification would not survive the MoE backbone's opaque routing and would be brittle across heads; the cost is that a head whose behavior is not captured by 64 probes will have an under-approximated signature, causing spurious rejections. We chose *symbolic invariant checking on the buffer* over a learned composition verifier (which would reduce to the Anti-Pattern-1 independence head), because the invariants are set-theoretic properties of masks and region tables that can be evaluated exactly in milliseconds — accepting the cost that invariant failures outside the mask/region vocabulary are invisible to the checker. We chose a *typed rejection* over silent best-effort composition because a streaming editor that silently corrupts state is worse than one that refuses an incompatible edit; the cost is that users see refusals on legal-but-unmodeled compositions, which we mitigate by logging the failed invariant for signature refinement. A domain expert would not describe CEA as a variant of Toolformer-style retrieval or of a MoE router, because the mechanism is a *partial-function domain check* on an explicit state buffer, not a learned selection among heads: the heads are unchanged, and what is new is the buffer and the closure rule.

**(D) Why it measures what we claim.** `sigma_h.pre.eval(B)` measures *compositional applicability* because the probing assumption makes the inferred pre-condition equivalent to the head's true domain on the probe distribution; this assumption fails when a head's behavior on out-of-probe streams diverges from its probe signature, in which case the check reflects probe-coverage rather than true applicability. `sigma_h1.touched ∩ sigma_h2.touched` measures *edit independence* because disjoint region ownership is assumed to be sufficient for non-interference (each head only writes its owned regions); this assumption fails when a head's effect leaks into unowned regions (e.g., style transfer's global tone shift), in which case the intersection reflects mask bookkeeping rather than true pixel independence. The style-coherence distance `|C - C_pre|` measures *stylistic compatibility* because the style signature `delta_h` is assumed to be additive and bounded; this assumption fails when two styles interact non-additively (e.g., two competing color grades), in which case the scalar reflects a linearized proxy rather than perceptual coherence. **Load-bearing assumption (explicit):** The entire closure rule rests on the assumption that each head's true domain and region-touch set can be recovered as a set-theoretic invariant signature over the buffer's mask/region vocabulary by probing with 64 synthetic clips, such that symbolic pre/post-condition checking on B is equivalent to the head's actual applicability and non-interference on real streams. This assumption is unverified and may be false because diffusion/DiT editors are not region-local functions: cross-attention and self-attention couple all spatial tokens, so a head nominally editing its 'owned' mask still perturbs unowned pixels (attention-leakage / mask-bleed). A 64-clip probe set cannot certify a set-theoretic invariant over a high-dimensional latent stream; it can only under-approximate it, so `sigma_h.pre.eval(B)` measures probe coverage, not the head's true domain, and the ownership check measures mask bookkeeping, not pixel independence. To ground the closure rule in measured head behavior rather than assumed invariants, we replace the probed set-theoretic signature with an empirically measured, per-head interference certificate: for each head, we estimate (via held-out probes with pixel-difference statistics) the actual spatial support of its effect, including leakage outside its nominal mask, and define `touched` as that measured support rather than the declared mask; the ownership check becomes a quantitative overlap/leakage budget (reject when measured cross-region perturbation exceeds a calibrated threshold `tau_leak`), and we report the calibration curve of threshold vs. false-accept/false-reject so the closure rule is grounded in measured head behavior rather than assumed invariants.

## Contribution

['A typed edit-operator algebra (CEA) for streaming video editors, in which each MoE task head is wrapped as a partial operator on a canonical edit-state buffer with a probe-derived pre/post-condition signature and an explicit composition-closure rule.', 'A design principle for compositional streaming editing: closure is checked symbolically on the buffer before rendering, so incompatible edit sequences are rejected at the state level rather than manifesting as corrupted pixels.', 'An invariant vocabulary (mask disjointness, region ownership, style-coherence contract) and a calibration procedure that derives it from black-box heads without retraining.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Streaming multi-edit clips with ground-truth region masks | Enables exact invariant and ownership checks |
| Primary metric | Composition success rate under typed rejection | Directly measures applicability vs. silent corruption |
| Baseline | Vidu S3-Editing (unguarded sequential edits) | Tests whether guarding beats raw streaming composition |
| Baseline | Sequential single-head application (no closure rule) | Isolates value of precondition/ownership checks |
| Baseline | Learned composition verifier | Tests symbolic invariants against a learned alternative |
| Ablation-of-ours | CEA without ownership check | Isolates the region-disjointness contribution |
| Ablation-of-ours | CEA with declared-mask ownership (no leakage certificate) | Isolates the measured-support contribution |
| Calibration metric | Probe-domain fidelity: false-accept and false-reject rates vs. probe count (16/64/256) | Validates the load-bearing assumption |
| Human study | Correlation of |C - C_pre| with perceptual coherence ratings | Validates the style-coherence proxy |

### Why this setup validates the claim

The central claim is that a typed partial-operator closure rule over an explicit edit-state buffer makes streaming multi-head composition *predictable*: incompatible edit orders are rejected rather than silently corrupting the stream, and accepted orders produce coherent output. The dataset is chosen because ground-truth region masks let us compute the true domain of each head, so `sigma_h.pre.eval(B)` can be scored against ground truth rather than against itself. The primary metric — success rate under typed rejection — is the right one because it jointly penalizes two failure directions: accepting a composition that corrupts state (false accept) and rejecting a legal composition (false reject). Unguarded Vidu S3-Editing tests whether guarding matters at all; sequential single-head application tests whether the closure rule (not merely applying heads in order) drives the gain; the learned verifier tests whether symbolic invariants are actually needed or whether a learned check suffices; and the no-ownership ablation isolates the mask-intersection mechanism from the precondition mechanism. The additional ablation with declared-mask ownership (no leakage certificate) directly tests the load-bearing assumption by comparing the original binary mask-intersection check against the measured-support leakage budget. The calibration-fidelity experiment measures the gap between probe-inferred pre/post-conditions and ground-truth domain on held-out streams, reporting false-accept and false-reject rates as a function of probe count (16/64/256), which quantifies whether the probing assumption holds. The human study correlates `|C - C_pre|` against perceptual coherence ratings to validate the additive style-delta assumption. Together these form a falsifiable test: if CEA's advantage comes from the closure rule, it must appear specifically on compositions whose edit orders violate invariants or overlap regions, and vanish on compositions that are already compatible.

### Expected outcome and causal chain

**vs. Vidu S3-Editing (unguarded sequential edits)** — On a case where a subject-replacement edit is followed by a background-replacement edit that reuses the subject's mask region, the baseline applies both heads in order and produces a stream where the replaced background overwrites the new subject's boundary pixels, because it has no representation of region ownership between heads. Our method instead checks `sigma_h1.touched ∩ sigma_h2.touched` before applying the second head and rejects or reorders, because the buffer's mask stack records ownership explicitly. We expect a large gap concentrated on overlapping-region compositions and near-parity on disjoint-region compositions.

**vs. Sequential single-head application (no closure rule)** — On a case where a style-transfer head is applied after a local-edit head whose post-state violates the style head's precondition (e.g., the local edit introduced a region the style head cannot address), the baseline applies the style head anyway and produces a globally tinted stream with the local edit washed out, because it never evaluates the second head's domain. Our method instead evaluates `sigma_h2.pre.eval(B)` on the first head's post-state and refuses the composition, because the precondition signature was derived by probing. We expect a gap on precondition-violating chains and parity on chains where preconditions hold.

**vs. Learned composition verifier** — On a case where two edits are individually legal and region-disjoint but stylistically incompatible (competing color grades), the learned verifier accepts them because its training signal rewards smooth outputs rather than invariant satisfaction, producing a stream that passes visual plausibility but drifts outside the style-coherence band. Our method instead checks `|C - C_pre|` against tau and flags the violation, because the style signature is a scalar contract rather than a learned preference. We expect the learned verifier to match CEA on mask-level violations but lose on style-coherence violations, and the no-ownership ablation to lose specifically on overlapping-region cases. The ablation with declared-mask ownership (no leakage certificate) is expected to show higher false-accept rates on cases where a head's effect leaks outside its declared mask, confirming the need for measured support.

### What would falsify this idea

If CEA's gain over the unguarded baseline were uniform across all composition subsets rather than concentrated on overlapping-region and precondition-violating chains, the closure rule would not be doing the causal work and the central claim would be wrong. Likewise, if the no-ownership ablation matched full CEA, the mask-intersection mechanism would be inert and the buffer's ownership stack would be unjustified. Additionally, if the calibration-fidelity experiment shows that false-accept rates remain high (>0.2) even with 256 probes, the load-bearing assumption that probe-inferred signatures capture the true domain would be falsified, undermining the closure rule's validity.

## References

1. Vidu S3: Real-Time Interaction, Editing, and Code-Driven Gaming
