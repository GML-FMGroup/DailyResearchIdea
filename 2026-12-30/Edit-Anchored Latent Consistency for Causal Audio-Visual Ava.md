# Edit-Anchored Latent Consistency for Causal Audio-Visual Avatar Rollouts

## Motivation

Across the current audio-driven talking head mainline, causal autoregressive generation is trained with teacher forcing plus few-step ODE distillation and windowed distribution-matching distillation, as in YiMu v1, but none of these signals defines a persistent invariant that survives an instruction-driven scene edit mid-rollout. Because the conditioning stream changes while the latent history is only implicitly carried forward, the rollout has no structural reference against which post-edit drift in identity, body motion, or object interaction can be penalized; teacher forcing and distribution matching constrain one-step or window-local statistics, not long-horizon consistency relative to the pre-edit state. The same structural gap recurs across the mainline: a static reference image plus a conditioning stream is assumed to suffice even after the stream is edited, so identity preservation is never coupled to motion-latent history at the moment conditioning changes.

## Key Insight

An instruction edit is a legitimate discontinuity in the conditioning stream but not in the avatar's identity-and-scene state, so anchoring the post-edit rollout to a frozen pre-edit latent keyframe and projecting each subsequent motion latent back onto the span of that keyframe's identity subspace converts edit-induced drift into a measurable, trainable residual that one-step distillation and windowed distribution matching cannot express.

## Method

**What it is.** We introduce EALC (Edit-Anchored Latent Consistency), a closed-loop controller and training objective for causal autoregressive audio-visual avatar generation. Its inputs are a reference image, a voice reference, a stream of text instructions with edit timestamps, and the causal backbone's motion-latent rollout; its outputs are the same rollout with each post-edit motion latent projected onto an edit-anchored identity-and-scene manifold, plus an edit-augmented rollout loss used during training.

**Load-bearing assumption (stated explicitly).** EALC assumes that the top-k singular subspace of the pre-edit motion-latent window spans the avatar's identity-and-scene factors, and that instruction-driven edits (wardrobe, lighting, object interaction, body motion) lie in its orthogonal complement. This assumption is not taken on faith: it is measured directly on held-out edits before the projector is trusted (see the calibration step in the pseudocode and the subspace-overlap diagnostic in the experiment). If edit-direction energy is not concentrated outside the top-k span, the projector is not used for that edit type and the closed-loop feedback is disabled for that sequence.

**How it works.**

```pseudocode
# Backbone: causal autoregressive motion-latent generator (YiMu-style)
# z_t in R^d: motion latent at step t; c_t: conditioning (audio + text instruction)
# K: keyframe buffer; E: set of edit timestamps in the instruction stream

# --- Step 0: subspace calibration (run once, on held-out edits, before training) ---
# For each held-out edit e with known edit type (wardrobe / lighting / object / body):
#   delta_e = z_t^{post} - z_t^{pre}   (latent displacement across the edit boundary)
#   U_e = TopK_SVD( pre-edit window of length W=8, k=16 )
#   overlap_e = || U_e^T delta_e ||^2 / (|| delta_e ||^2 + 1e-6)
# Report overlap_e per edit type. If overlap_e > 0.5 for an edit type, that type is
# flagged as identity-adjacent: for flagged types the projector is bypassed
# (z_hat_t = z_t, r_t = 0) and the closed-loop feedback is disabled for that sequence.

for each training sequence (reference image I_ref, voice v, instructions u_{1:T}, edits E):
    K = []                                  # keyframe buffer, capacity 4
    h_0 = Encoder(I_ref)                    # static identity embedding
    for t = 1..T:
        c_t = Fuse(audio_t, instruction_t)
        z_t = Backbone(h_{t-1}, c_t)        # causal rollout, no teacher forcing
        if t in E:                          # instruction-driven scene edit
            K.append( (t, z_{t-1}, h_{t-1}) )   # freeze pre-edit keyframe
        if K nonempty and edit_type(t) not flagged:
            # identity subspace from the most recent keyframe's latent history
            U = TopK_SVD( stack(z_{tau-1-W..tau-1}) for (tau,_,_) in K[-1] ), k=16 )
            P = U @ U^T                     # orthogonal projector onto identity span
            z_hat_t = P @ z_t + (I - P) @ z_t * 0.0   # project onto manifold
            r_t = || z_t - z_hat_t ||_2^2   # edit-drift residual
        else:
            z_hat_t = z_t ; r_t = 0
        h_t = Update(h_{t-1}, z_hat_t)
        L_roll += || z_hat_t - z_t ||_2^2 * 0  # placeholder, see loss below
    # Edit-augmented rollout loss (no teacher forcing on z)
    L_edit = mean_{t in post-edit windows} ( r_t / (||z_t||^2 + eps) )
    L_task = reconstruction + sync loss on decoded z_hat
    L = L_task + lambda_edit * L_edit + lambda_kf * KeyframeConsistency(K)
    # lambda_edit = 0.5, lambda_kf = 0.1, W = 8, k = 16, eps = 1e-6
    # KeyframeConsistency: || z_hat_t - z_{tau-1} || penalized only on identity
    #   subspace coordinates, so speech/body/object changes stay unpenalized.
```

Concretely: (1) at each edit timestamp the controller stores the pre-edit motion latent and hidden state as a keyframe; (2) it estimates a low-rank identity subspace from the last W=8 pre-edit latents via top-k SVD with k=16 and builds an orthogonal projector P; (3) every subsequent motion latent is split into an in-subspace component (identity-and-scene-consistent) and an out-of-subspace residual (edit-induced change); (4) the residual norm, normalized by latent energy, is the edit-drift signal fed into the edit-augmented rollout loss, while the in-subspace component is regularized toward the keyframe; (5) the projected latent, not the raw one, is fed back into the causal hidden state, closing the loop. The projector is only applied to edit types whose calibration overlap_e is at most 0.5; flagged identity-adjacent edit types bypass projection entirely so the objective cannot reward suppressing them.

**Why this design.** We chose a frozen pre-edit keyframe with an orthogonal projector over a learned edit-gate or a second consistency network because the projector is determined by the latent history itself rather than by a learned head that could collapse onto the identity of the conditioning stream, accepting the cost that a fixed rank k=16 may underfit avatars with unusually rich identity variation. We chose an SVD-derived subspace over a nearest-neighbor keyframe library because we need a continuous residual that can be backpropagated through the rollout, not a retrieval lookup, accepting the cost of an eigendecomposition per edit. We chose to feed the projected latent back into the causal state rather than applying the projector only at loss time because closed-loop correction is what distinguishes this from post-hoc filtering, accepting the cost that projection error compounds if the subspace estimate is stale. We chose an edit-augmented rollout loss computed without teacher forcing over post-edit windows rather than extending YiMu's causal ODE distillation or windowed distribution matching because those signals constrain step-wise or window-local distributions and cannot express a residual relative to a specific pre-edit state; a domain expert would not describe EALC as a variant of YiMu's distillation because the supervision target is a state-relative invariant, not a distributional match.

**Why it measures what we claim.** The normalized edit-drift residual r_t measures post-edit identity-and-scene drift because it assumes that the top-k singular subspace of the pre-edit latent window spans the avatar's identity-and-scene factors while edit-relevant speech, body, and object changes lie in its orthogonal complement; this assumption fails when an edit legitimately alters an identity-adjacent attribute (e.g., a wardrobe or lighting edit that overlaps the estimated subspace), in which case r_t reflects intended edit magnitude rather than unwanted drift. The keyframe-consistency term measures identity preservation across the edit because it assumes the pre-edit keyframe latent is a faithful summary of the avatar's identity state at the edit boundary; this assumption fails when the pre-edit rollout was already drifting, in which case the term anchors to a corrupted reference. The in-subspace versus out-of-subspace split measures controllability because it assumes edits are expressible outside the identity span; this assumption fails for edits that require identity change, in which case the projector suppresses the requested edit and the metric reflects over-regularization rather than consistency. The calibration step makes the first assumption checkable rather than assumed: overlap_e is the fraction of a known edit's latent displacement that falls inside the top-k span, and edit types with overlap_e above 0.5 are excluded from projection, so r_t is only reported on edits whose displacement is empirically concentrated outside the span.

## Contribution

['EALC, a closed-loop edit-consistency controller that freezes a pre-edit motion-latent keyframe, estimates a low-rank identity subspace via top-k SVD, and projects each post-edit causal latent back onto that subspace before feeding it into the autoregressive state.', 'An edit-augmented rollout loss that penalizes normalized out-of-subspace latent drift relative to the keyframe instead of relying solely on teacher forcing or few-step ODE and windowed distribution-matching distillation, giving a state-relative consistency signal for mid-rollout instruction changes.', 'A design principle for causal audio-visual avatar generation: conditioning-stream edits should be treated as discontinuities in the conditioning surface but not in the identity-and-scene state, with the projector acting as the structural coupling between motion-latent history and identity preservation.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | Edited avatar rollout benchmark: 50 identities, 10-second rollouts, timestamped edits (wardrobe, lighting, object insertion, body motion) | Provides timestamped edits and identity references |
| Primary metric | Normalized edit-drift residual r_t (mean over post-edit windows) | Directly measures claimed post-edit drift |
| Guardrail metric | Edit fidelity (CLIP image-text similarity to the edit instruction) and lip-sync (LSE-C/LSE-D) | Prevents lower drift by suppressing edits |
| Diagnostic metric | Subspace overlap overlap_e = ||U^T delta_e||^2 / ||delta_e||^2 per edit type, plus singular-value spectrum of pre-edit windows | Tests the load-bearing subspace-separation assumption |
| Baseline | YiMu-style causal backbone | Tests need for edit-anchored correction |
| Baseline | Keyframe-latent retrieval | Tests continuous projector versus discrete anchor |
| Baseline | Post-hoc latent projection | Tests closed-loop correction versus loss-only filtering |
| Ablation-of-ours | EALC without feedback projection | Tests whether feeding projected latents matters |
| Ablation-of-ours | EALC with learned edit-gate replacing the SVD projector | Isolates the fixed-subspace design |
| Ablation-of-ours | EALC with k=8 and k=32 | Tests sensitivity to subspace rank |

### Why this setup validates the claim

The central claim is that anchoring post-edit motion latents to a pre-edit identity-and-scene subspace, and feeding the projected latent back into the causal state, reduces post-edit identity-and-scene drift without suppressing requested edits. A timestamped edit benchmark with 50 identities and 10-second rollouts is the right test because it creates a known pre-edit boundary and lets the same instance be evaluated before and after an instruction-driven change, while remaining small enough for a pilot within the 3–6 month budget. The YiMu-style causal backbone tests whether the proposed correction adds value beyond the underlying causal generator. Keyframe-latent retrieval tests whether a continuous SVD-derived projector is better than a discrete nearest-keyframe constraint. Post-hoc projection tests whether closed-loop feedback, rather than loss-time filtering alone, is necessary. The ablation removes feedback projection while retaining the edit-augmented loss, isolating the causal contribution of closed-loop correction. The learned edit-gate ablation tests whether the fixed SVD subspace is doing work that a learned gate cannot. The subspace-overlap diagnostic is the load-bearing check: it measures, per edit type, how much of a known edit's latent displacement falls inside the top-k span, and edit types with overlap above 0.5 are excluded from projection, so the primary metric is only reported on edits whose displacement is empirically concentrated outside the span. The normalized edit-drift residual is the right primary metric because it is computed relative to the pre-edit latent state and therefore detects the specific failure the method claims to fix; edit fidelity and lip-sync checks are guardrails so that lower drift cannot be achieved merely by suppressing edits.

### Expected outcome and causal chain

**vs. YiMu-style causal backbone** — On a case where a scene or wardrobe edit arrives mid-rollout and the causal state begins to drift, the baseline produces a plausible but slowly diverging identity-and-scene trajectory because its autoregressive state has no explicit pre-edit anchor and no residual signal tied to the edit boundary. Our method instead stores the pre-edit keyframe, estimates the identity subspace from the preceding latent window, and feeds the projected latent back into the causal state, so drift is corrected at each subsequent step. We expect a noticeable reduction in normalized edit-drift residual concentrated in post-edit windows, with near parity before the edit and only a small edit-fidelity cost.

**vs. Keyframe-latent retrieval** — On a case where the avatar has rich identity variation and the nearest stored keyframe is not a good match, the retrieval baseline produces either an over-constrained rollout or a discontinuous jump because it snaps to a discrete latent rather than representing a continuous identity manifold. Our method instead uses a top-k SVD subspace from the recent pre-edit latent history and projects continuously, so it can preserve identity while allowing smooth post-edit motion. We expect lower drift and fewer temporal discontinuities than retrieval, especially on avatars with larger identity variation, while remaining comparable on simple identities.

**vs. Post-hoc latent projection** — On a case where projection error would compound over a long post-edit rollout, the post-hoc baseline produces a corrected output only at evaluation time, but its causal hidden state has already absorbed the unprojected drift, so later frames continue to diverge. Our method instead feeds the projected latent back into the causal state at every step, preventing the error from entering the rollout in the first place. We expect the gap to grow with post-edit rollout length: small differences immediately after the edit, but a clear advantage in normalized edit-drift residual over longer horizons, with the ablation without feedback projection falling between the two.

**vs. EALC with learned edit-gate** — On an edit type whose displacement is empirically concentrated outside the top-k span, the learned edit-gate baseline can collapse onto the conditioning stream and attenuate the edit, showing lower drift but also lower edit fidelity. Our method's fixed SVD subspace is determined by the latent history rather than a learned head, so it should show comparable drift with higher edit fidelity on those edit types; if the learned gate matches EALC on both metrics, the fixed-subspace design is not justified.

### What would falsify this idea

If EALC's gain in normalized edit-drift residual is uniform across all post-edit windows rather than concentrated where the predicted drift mechanism occurs, or if the gain disappears once edit fidelity is held constant, then the central claim that edit-anchored closed-loop projection specifically reduces identity-and-scene drift is wrong. Likewise, if the subspace-overlap diagnostic shows edit-direction energy is not concentrated outside the top-k span (overlap_e above 0.5 for most edit types), or if the no-feedback ablation matches EALC, the claimed benefit of closed-loop correction is not supported.

## References

1. YiMu: Direct Your Avatar in Real Time with Versatile Control
