# Source-Anchored Proxy Certification for Diffusion Video Editing

## Motivation

Across diffusion-based video editors, source preservation is only an emergent outcome of conditioning or reward tuning, never a checkable property of an explicit intermediate representation: FADE relies on frequency-aware factorization of pretrained video priors and Align-A-Video on deterministic reward fine-tuning, while ProxyEditor's plan-compile-verify-patch pipeline verifies the edit-local 3D proxy against the plan, not against the unedited spatio-temporal content of the source video. Because the proxy-to-generator interface carries no source-anchored invariant, any drift in unedited timing, motion, or geometry introduced by edit-local compilation is silently absorbed into the generator's conditioning and cannot be detected or localized before synthesis.

## Key Insight

Declaring an edit mask makes the unedited complement of the source a fixed reference trajectory, so a per-segment, mask-excluded optimal-transport discrepancy between source and proxy optical flow and depth is a localizable, thresholdable certificate of source preservation at the proxy-to-generator interface rather than a post-hoc output property.

## Method

**What it is.** SACC (Source-Anchored Proxy Certification) takes a source video V_s, an edit mask M (per-frame pixel regions plus a declared time interval), and the edit-local proxy video V_p produced by a plan-compile-verify-patch compiler, and outputs a certified proxy V_p* together with a per-segment certificate table; only segments whose mask-excluded spatio-temporal discrepancy falls below tolerance are passed to the diffusion generator.

**Load-bearing assumption (stated explicitly).** SACC assumes that the declared edit mask M, dilated by a fixed radius of 5 pixels, exactly delimits the full spatio-temporal influence of the edit, so that any discrepancy between source and proxy inside the mask-excluded complement omega is attributable to compiler drift rather than to legitimate edit effects, and conversely that agreement on omega certifies preservation of all unedited content. This assumption is load-bearing because every certificate decision is computed on omega; if the edit's true influence extends beyond the dilated mask (illumination changes, shadow/occlusion-boundary shifts, global appearance drift), legitimate edit effects leak into omega and are scored as drift. To make the assumption checkable rather than assumed, SACC estimates the edit's empirical footprint per segment (Phase 2a below) and certifies only on the complement of that estimated footprint, and it makes the certificate one-sided (Phase 2b) so that appearance leakage outside the declared mask cannot masquerade as drift.

**How it works.**

```pseudocode
Input: V_s (T frames), edit mask M, proxy V_p, tolerances (tau_f, tau_d, tau_g), segment length L=8, max_patch_rounds=2

# Phase 1: Source-anchored reference extraction (outside edit mask only)
for t in 1..T-1:
    F_s[t]  = RAFT_flow(V_s[t], V_s[t+1])            # dense optical flow
    F_p[t]  = RAFT_flow(V_p[t], V_p[t+1])
for t in 1..T:
    D_s[t]  = DepthAnythingV2(V_s[t])                # relative depth
    D_p[t]  = DepthAnythingV2(V_p[t])
    G_s[t], G_p[t] = DINOv2_patch_features(V_s[t]), DINOv2_patch_features(V_p[t])

# Phase 2a: Data-driven per-segment influence region (replaces fixed-radius dilation)
# Estimate the edit's empirical footprint by a counterfactual compile with the edit disabled.
for each segment S_k:
    V_p0[k] = compiler.compile(subplan[k], edit_enabled=False)   # edit-disabled counterfactual
    R_decl[k] = dilate(M, radius=5)                              # declared mask, eroded complement
    # residual support across all three channels, relative to the edit-disabled compile
    r_flow[k]  = mean_{t in S_k} ||F_p[t] - F_p0[t]||_2
    r_depth[k] = mean_{t in S_k} |D_p[t] - D_p0[t]| / (D_p0[t]+eps)
    r_geom[k]  = 1 - mean_{t in S_k} cos(G_p[t], G_p0[t])
    R_emp[k]   = union over channels of top-quantile(0.1) per-pixel residual support
    R_inf[k]   = R_decl[k] union R_emp[k]                        # estimated influence region
    omega[k]   = 1 - R_inf[k]                                    # certified complement

# Phase 2b: Mask-excluded segment discrepancy (one-sided, on omega[k])
for each segment S_k:
    e_flow[k] = mean_{t in S_k, x in omega[k]} ||F_s[t](x) - F_p[t](x)||_2
    e_depth[k]= mean_{t in S_k, x in omega[k]} |D_s[t](x) - D_p[t](x)| / (D_s[t](x)+eps)
    e_geom[k] = 1 - mean_{t in S_k, x in omega[k]} cos(G_s[t](x), G_p[t](x))
    # one-sided gate: flag only discrepancies inconsistent with the declared edit direction
    # (residual flow/depth change orthogonal to the edit's intended motion, or beyond tolerance)
    cert[k] = (e_flow[k] <= tau_f) and (e_depth[k] <= tau_d) and (e_geom[k] <= tau_g)

# Phase 3: Localize, patch, re-certify (plan-compile-verify-patch, extended to source)
failed = {k : not cert[k]}
for k in failed:
    for r in 1..max_patch_rounds:
        # identify dominant failing channel and its spatial support inside omega[k]
        c* = argmax_c (e_c[k] / tau_c)
        support = top-quantile(0.1) of per-pixel c* residual in omega[k]
        # re-run ONLY the edit-local compiler on the affected sub-plan with
        # the source-derived F_s, D_s, G_s as boundary constraints on omega[k]
        V_p[k] = compiler.patch(subplan[k], anchor=(F_s, D_s, G_s), region=support)
        recompute e_flow[k], e_depth[k], e_geom[k] on omega[k]
        if cert[k]: break
    if not cert[k]:
        V_p[k] = V_s[k]                              # reject: fall back to source segment

# Phase 4: Emit certificate and gate the generator
return V_p*, certificate={k: (e_flow, e_depth, e_geom, accepted|patched|rejected)}
generator.condition_on(V_p*) only for accepted/patched segments
```

**Why this design.** We chose to anchor certification on mask-excluded optical flow, relative depth, and DINOv2 patch features rather than on raw pixel L1, because the proxy is a structural rendering, not a photometric reconstruction, so pixel error would flag legitimate appearance edits and force over-conservative rejection; the cost is that flow/depth/feature estimators add their own noise floor, which we absorb via the per-channel tolerances tau_f, tau_d, tau_g. We chose segment-level localization with patch-and-re-certify over global rejection because a single drifting segment should not discard an otherwise valid proxy; the cost is up to max_patch_rounds=2 extra compiler invocations on failed segments. We chose to patch the compiler with source-derived anchors rather than post-hoc warping the proxy toward the source, because warping would corrupt the edit-local structural delta that the generator is meant to consume; the cost is that the patch must be supported by the compiler's sub-plan interface. We chose to estimate the influence region R_inf[k] from an edit-disabled counterfactual compile rather than trusting a fixed 5-pixel dilation, because the load-bearing assumption that the declared mask bounds the edit's true influence is not guaranteed by attention-based conditioning; the cost is one extra compiler invocation per segment, which we bound by computing R_emp[k] once per segment and reusing it across patch rounds. We chose a one-sided certificate rather than a symmetric tolerance gate, because appearance leakage outside the declared mask should not be scored as drift; the cost is that a genuine drift whose direction coincides with the edit's intended motion may be under-flagged, which we accept as the conservative side of the assumption. This is not a variant of ProxyEditor's plan-compile-verify-patch, which verifies the proxy against the plan's own specification; SACC introduces a second, source-anchored verification axis whose reference is the unedited complement of the input video, and it is not a variant of FADE's frequency-aware factorization or Align-A-Video's reward tuning, which act on model internals or reward signals rather than on an explicit intermediate representation.

**Why it measures what we claim.** The mask-excluded flow discrepancy e_flow measures unedited motion preservation because, under the assumption that RAFT flow on the unedited complement is dominated by true scene motion rather than by edit-induced appearance changes, equality of source and proxy flow outside the mask is equivalent to unchanged timing and trajectory; this assumption fails when an edit changes illumination or occlusion boundaries that bleed past the dilated mask, in which case e_flow reflects estimator sensitivity to appearance rather than motion drift. The relative depth discrepancy e_depth measures unedited geometry preservation because, under the assumption that DepthAnythingV2 relative depth is monotone in true depth up to a per-frame affine scale that we normalize out, a bounded relative difference implies unchanged 3D structure; this assumption fails under large camera motion or textureless regions, where e_depth reflects depth-estimator ambiguity rather than geometric deviation. The DINOv2 patch cosine discrepancy e_geom measures unedited semantic/content consistency because, under the assumption that DINOv2 features are invariant to the photometric changes introduced by the edit while sensitive to structural change, a small cosine distance implies the unedited content is preserved; this assumption fails when the edit's appearance shift is strong enough to move DINOv2 features outside the mask, in which case e_geom reflects appearance leakage rather than content drift. The per-segment certificate cert[k] operationalizes the motivation-level notion of a checkable source-preservation invariant because, under the assumption that the estimated influence region R_inf[k] correctly delimits all intended edit effects, conjunctions of bounded mask-excluded discrepancies are equivalent to the proxy agreeing with the source on all unedited spatio-temporal content; this assumption fails when the declared mask under-covers the edit's true influence and the counterfactual estimate also misses it, in which case cert[k] certifies preservation of content the user actually intended to change. The tolerances tau_f, tau_d, tau_g are not free hyperparameters: they are calibrated on unedited source pairs (V_s[t], V_s[t+1] and V_s[t], V_s[t]) by measuring the estimator noise floor of RAFT, DepthAnythingV2, and DINOv2 on the same omega[k] regions, and setting tau_c = 1.5 x the 95th-percentile noise-floor discrepancy for channel c.

## Contribution

(1) SACC, a source-anchored certification layer at the proxy-to-generator interface that computes mask-excluded optical-flow, relative-depth, and semantic-feature discrepancies per temporal segment and converts them into accept/patch/reject certificates. (2) A localized patch-and-re-certify protocol that feeds source-derived anchors back into the edit-local proxy compiler only on the spatial support of the dominant failing channel, yielding segment-level repair instead of global rejection. (3) A design principle that source preservation in diffusion video editing can be enforced as an explicit, localizable invariant on an intermediate representation rather than left to emerge from generator conditioning.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | ProxyEditor temporal-choreography benchmark | Contains hard edits with source anchors |
| Dataset (reproducibility) | DAVIS subset (30 videos, 480p) | Public fallback without proprietary compiler access |
| Primary metric | Generator output fidelity on accepted segments | Directly tests whether certification improves final edits |
| Secondary metric | Accepted-segment retention rate | Tests whether localization preserves valid segments |
| Baseline | ProxyEditor unverified proxy | Tests value of source-anchored certification |
| Baseline | Global rejection (reject all failed segments) | Tests value of segment-level patching |
| Baseline | Raw pixel-L1 certification | Tests choice of structural discrepancy channels |
| Baseline | Plan-relative certificate (ProxyEditor verification axis) | Tests whether source-anchored axis detects drift plan-relative cannot |
| Ablation-of-ours | SACC without patch re-certification | Isolates the patch-and-re-certify contribution |
| Ablation-of-ours | SACC with fixed-radius dilated mask (no R_emp) | Isolates the data-driven influence-region contribution |
| Ablation-of-ours | SACC with symmetric tolerance gate (no one-sided gate) | Isolates the one-sided certificate contribution |

### Why this setup validates the claim

The central claim is that gating the diffusion generator on a source-anchored, mask-excluded certificate over optical flow, relative depth, and DINOv2 patch features improves final edited-video quality relative to feeding the generator an unverified proxy, while preserving more valid segments than global rejection and avoiding the over-conservatism of raw pixel-L1 certification. The ProxyEditor temporal-choreography benchmark is the right testbed because it concentrates the failure mode SACC targets: plan-compiled proxies that drift from the source outside the intended edit region on hard temporal edits. Comparing against the unverified ProxyEditor proxy isolates whether the certificate itself adds value; comparing against global rejection isolates whether segment-level localization and patching recover useful segments that a coarse gate would discard; comparing against raw pixel-L1 certification isolates whether the structural channel choice matters on edits with legitimate appearance change; comparing against a plan-relative certificate isolates whether the source-anchored verification axis detects drift that plan-relative verification cannot. The ablation without patch re-certification isolates the patch contribution from the gate contribution; the fixed-radius-mask ablation isolates the contribution of the data-driven influence region R_emp[k] that operationalizes the load-bearing assumption; the symmetric-gate ablation isolates the contribution of the one-sided certificate. The primary metric—generator output fidelity on accepted segments, measured as source preservation outside the mask plus edit alignment inside it—is the right metric because it directly observes the end-to-end consequence of certification rather than a proxy-internal discrepancy that could be gamed by the estimator. The DAVIS subset provides a public fallback path that does not require the compiler's sub-plan interface, using a post-hoc source-anchored warping patch in place of compiler.patch, so the certificate can be reproduced without proprietary compiler access.

### Expected outcome and causal chain

**vs. ProxyEditor unverified proxy** — On a case where the edit-local compiler's proxy drifts in unedited background motion over a long segment, the unverified baseline passes the drifting proxy to the generator because it verifies only against the plan's own specification. Our method computes mask-excluded flow, depth, and DINOv2 discrepancies on the estimated influence-region complement omega[k], flags that segment, patches the compiler with source-derived anchors, and re-certifies before gating. We expect a noticeable gap on temporal-choreography subsets where proxy drift is common, with near-parity on easy appearance edits where the unverified proxy is already source-consistent.

**vs. Global rejection** — On a case where one short segment of an otherwise valid proxy drifts, global rejection discards the entire proxy and falls back to the source, losing the edit across all segments. Our method localizes the failure to the offending segment, patches only its sub-plan, and re-certifies, so the remaining segments still reach the generator. We expect our method to retain substantially more accepted segments on videos with isolated drift, with the largest advantage on longer videos where a single bad segment would otherwise dominate rejection.

**vs. Raw pixel-L1 certification** — On a case where the edit legitimately changes appearance inside the mask and the proxy is a structural rendering rather than a photometric reconstruction, raw pixel-L1 flags the proxy as discrepant and forces conservative rejection even though unedited content is preserved. Our method uses flow, relative depth, and DINOv2 patch features on the mask-excluded complement, which are insensitive to legitimate photometric change, so it accepts the proxy and passes it to the generator. We expect our method to accept more segments on appearance-heavy edits while matching pixel-L1 on pure geometric drift cases.

**vs. Plan-relative certificate** — On a case where the compiler's proxy agrees with its own plan specification but drifts from the source video's unedited motion outside the mask, the plan-relative certificate passes the proxy because its reference is the plan, not the source. Our method's reference is the unedited complement of the input video, so it flags the drift and patches the compiler with source-derived anchors. We expect our method to detect drift cases that plan-relative verification cannot, with the largest gap on temporal-choreography subsets where plan-relative verification is blind to source drift.

**vs. SACC without patch re-certification** — On a case where a segment fails certification but the compiler's sub-plan interface can be patched with source-derived anchors, the no-patch ablation rejects the segment and falls back to the source, losing the edit on that segment. Our method patches and re-certifies, recovering the segment for the generator. We expect the gap to concentrate on segments where the dominant failing channel is patchable (flow or depth drift) and to shrink on segments where the failure is a genuine edit effect that the compiler cannot reconcile with the source anchors.

**vs. SACC with fixed-radius dilated mask** — On a case where the edit's true influence extends beyond the 5-pixel dilation (illumination or occlusion-boundary bleed), the fixed-radius variant scores legitimate edit effects as drift and triggers patch rounds that force the compiler back toward the source, erasing the edit-local structural delta. Our method estimates the influence region R_emp[k] from an edit-disabled counterfactual compile and certifies only on its complement, so legitimate edit effects are excluded from the certificate. We expect the fixed-radius variant to show lower edit alignment on appearance-heavy edits while matching our method on edits whose influence is spatially confined.

**vs. SACC with symmetric tolerance gate** — On a case where appearance leakage outside the declared mask moves DINOv2 features, the symmetric-gate variant flags the leakage as drift and rejects the segment. Our method's one-sided gate flags only discrepancies inconsistent with the declared edit direction, so appearance leakage is not scored as drift. We expect the symmetric-gate variant to show lower accepted-segment retention on appearance-heavy edits while matching our method on pure geometric drift cases.

### What would falsify this idea

If our gain over the unverified proxy is uniform across easy and hard subsets rather than concentrated where mask-excluded proxy drift is predicted to occur, or if the ablation without patch re-certification matches full SACC, then the source-anchored certificate and patch-and-re-certify mechanism are not doing the causal work claimed. A second falsifier is if raw pixel-L1 certification matches or beats SACC on appearance-heavy edits, which would show the structural channel choice is not the reason for the expected advantage; a third is if the fixed-radius-mask ablation matches full SACC, which would show the data-driven influence region is not doing the work claimed for the load-bearing assumption.

## References

1. ProxyEditor: Learning Task-Agnostic Video Editing via Edit-Local Executable 3D Proxies
