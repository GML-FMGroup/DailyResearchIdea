# Proxy-Refinement Invariance for Generative Video Rendering

## Motivation

The specification-ladder framing of video models as generative renderers organizes systems by input tier but supplies no closure or well-formedness criterion for tier-3 external structural proxies, so tier assignment remains descriptive rather than operational. This is a structural gap shared across the generative-renderer survey (which compares 72 systems by input type without formal proxy semantics), the world-model/VRAG branch (which reports that naive autoregressive generation with extended context and retrieval-augmented generation are less effective due to limited in-context learning), and the long-video branch (LongDiff's temporal position ambiguity and information dilution). Because no branch states when two proxies must induce the same conditional frame distribution, claims about 3a fixed-clip conditioning and 3b streamed-state conditioning cannot be compared or mutually verified.

## Key Insight

Conditional video rendering is invariant under an admissible proxy refinement precisely when the refinement preserves the proxy's conditioning-sufficient statistic, which makes the specification ladder operational by turning tier transitions into statistic-preserving maps rather than input-type labels.

## Method

**What it is.** PRI (Proxy-Refinement Invariance) is an evaluation-and-diagnostic framework for conditional video renderers. Its inputs are a renderer R (a frozen video diffusion or autoregressive model), a tier-3 proxy state s (either a fixed clip 3a or a streamed evolving state 3b), and a refinement operator ρ that maps s to a finer proxy s'. Its outputs are (i) an admissibility verdict for each proxy state, (ii) an empirical refinement-invariance score between R(·|s) and R(·|s'), and (iii) a localization of which proxy channels break invariance.

**How it works.**

```pseudocode
# Phase 1: Proxy representation
# Encode tier-3 proxy s into per-channel conditioning tensors
channels = [appearance_ref, motion_clip, spatial_layout, timing_text]
C(s) = {c: Encoder_c(channel_c(s)) for c in channels}
# Encoder_c: frozen CLIP ViT-L/14 for appearance_ref and spatial_layout;
# frozen VideoMAE-V2 for motion_clip; frozen T5-large for timing_text.
# Each Encoder_c outputs a 768-d vector per frame (or per token for timing_text).

# Phase 2: Admissibility predicate
# A proxy is admissible iff every channel has bounded entropy and
# every required channel is present for its sub-tier.
def admissible(s, subtier):
    req = {3a: [appearance_ref, motion_clip, spatial_layout],
           3b: [appearance_ref, spatial_layout, timing_text]}[subtier]
    return all(c in C(s) for c in req) and \
           all(H(C(s)[c]) < H_max for c in req)   # H_max = 0.9 * log(dim)
# H is estimated as the differential entropy of a Gaussian fit to C(s)[c]
# over the proxy set; dim = 768 for all channels.

# Phase 3: Refinement preorder
# s' refines s (s <= s') iff s' is admissible and every channel of s
# is recoverable from s' by a fixed Lipschitz decoder D_c:
#   ||D_c(C(s')[c]) - C(s)[c]|| <= eps_c  for all c in channels(s)
# D_c: 2-layer MLP (hidden=512, GeLU) trained once per channel on a held-out
# proxy set of 512 pairs to minimize MSE; Lipschitz constant constrained to 1.0
# via spectral normalization. eps_c = 90th percentile of decode error on that
# held-out set.
def refines(s, s_prime, eps):
    return admissible(s_prime, subtier(s_prime)) and \
           all(norm(Decode_c(C(s_prime)[c]) - C(s)[c]) <= eps[c]
                for c in channels(s))

# Phase 4: Invariance test
# Sample N=32 frame sequences from R conditioned on s and on s'
# at matched seeds; measure per-channel divergence of conditioning
# effect via the renderer's own cross-attention / conditioning readout.
# For diffusion renderers, the readout is the mean cross-attention map
# over the final 4 denoising steps; for autoregressive renderers, it is the
# mean attention weight from generated tokens to each channel's tokens.
# channel_divergence(F_s, F_sp, c) = 1 - cosine_similarity of the
# channel-c attention maps averaged over the 8-frame window.
for seed in seeds(N):
    F_s   = R(s,  seed)
    F_sp  = R(s_prime, seed)
    d_cond[c] += channel_divergence(F_s, F_sp, c)
invariance_score = mean over c of (1 - normalized(d_cond[c]))

# Phase 5: Localization
# Rank channels by d_cond[c]; report the top channel as the
# invariance-breaking proxy channel for this renderer.
```

Hyperparameters: N=32 seeds per pair, H_max=0.9·log(dim) for the entropy bound, ε_c set per channel to the 90th percentile of decode error on a held-out proxy set of 512 pairs, and a channel-divergence window of 8 frames for 3b streamed states. The decoders D_c are 2-layer MLPs (hidden=512, GeLU) with spectral normalization (Lipschitz constant 1.0), trained for 10k steps with Adam (lr=1e-4, batch size=64).

**Why this design.** We chose a channel-wise sufficient-statistic representation over an end-to-end learned proxy embedding because a learned embedding would collapse the very channel structure whose preservation defines refinement, accepting the cost that hand-specified channels may miss renderer-specific conditioning paths. We chose a Lipschitz-decoder refinement preorder over a set-inclusion preorder because set inclusion cannot express the 3a→3b transition where a fixed clip is replaced by a streamed evolving state, accepting the cost that ε_c must be calibrated per renderer. We chose matched-seed paired sampling over independent sampling because paired seeds isolate the conditioning effect from the renderer's stochastic prior, accepting the cost that invariance is only measured along the seed manifold the renderer actually visits. Unlike retrieval-augmented generation as diagnosed in the world-model branch (E2/E7), which retrieves a global state and conditions on it without any criterion for when the retrieved state is equivalent to the intended one, PRI supplies that criterion as an explicit admissibility-and-refinement predicate; a domain expert would not describe PRI as a variant of VRAG because PRI does not retrieve anything — it tests whether two given proxies are interchangeable for a given renderer.

**Why it measures what we claim.** The channel divergence d_cond[c] measures conditioning sufficiency of channel c because we assume that a renderer's cross-attention readout is a faithful summary of which proxy channel drives each generated frame region; this assumption fails when a renderer mixes channels internally (e.g., an autoregressive model that folds timing into the motion token stream), in which case d_cond[c] reflects channel entanglement rather than channel-specific conditioning. The refinement-score (1 − normalized d_cond) measures refinement invariance because we assume that matched-seed sampling cancels the renderer's stochastic prior so that any residual divergence is attributable to the proxy change; this assumption fails when the renderer's seed-to-output map is itself proxy-dependent (as in LongDiff's temporal-position-ambiguity regime, E1), in which case the score reflects seed sensitivity rather than proxy sensitivity. The admissibility entropy bound H_max measures proxy well-formedness because we assume that an admissible proxy must not be underdetermined relative to the renderer's conditioning capacity; this assumption fails for renderers with very low conditioning capacity, in which case the bound rejects proxies the renderer could in fact consume.

**(D) Assumption and failure mode.** The central equivalence d_cond measures is proxy interchangeability: two proxies s and s' are interchangeable for R if R(·|s) and R(·|s') induce the same conditional frame distribution. This equivalence relies on assumption A: the renderer's cross-attention/conditioning readout is a faithful and non-entangled summary of each proxy channel's causal effect on generated frames. Assumption A fails under failure mode F: autoregressive renderers that fold timing into the motion token stream (e.g., MAGI's hybrid masked-causal modeling, E3) or LongDiff-style proxy-dependent seed-to-output maps (E1), where the readout reflects channel entanglement or seed sensitivity rather than channel-specific conditioning. When A fails, d_cond[c] is unidentifiable and the localization output (Phase 5) is not meaningful; we therefore report a channel cross-talk matrix (see experiment) and declare localization only for channels whose cross-talk falls below a calibrated threshold.

## Contribution

['A formal admissibility predicate and Lipschitz-decoder refinement preorder over tier-3 external structural proxies (fixed clips 3a and streamed evolving states 3b), turning the specification ladder from a descriptive taxonomy into an operational preorder with explicit channel-wise sufficient statistics.', "A paired-seed channel-divergence protocol that empirically tests refinement invariance of a frozen renderer's conditional frame distribution and localizes invariance-breaking proxy channels, applicable to both diffusion and autoregressive video models.", 'A diagnostic finding principle: renderers whose conditioning path entangles channels (e.g., timing folded into motion tokens) will show lower refinement invariance, giving a renderer-agnostic signature of which tier-3 sub-tier a model actually supports.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | Tier-3 proxy pairs from generative-renderer survey corpus (72 systems, tiers 1–3) | Matches the 3a/3b specification ladder PRI targets |
| Primary metric | Refinement-invariance score (1 − normalized d_cond) | Directly quantifies proxy interchangeability per channel |
| Baseline | Naive set-inclusion preorder | Tests whether Lipschitz-decoder preorder adds discriminating power |
| Baseline | VRAG-style global-state conditioning | Tests whether retrieval conditioning lacks an equivalence criterion |
| Baseline | Unpaired independent sampling | Tests whether matched-seed pairing isolates conditioning effect |
| Baseline | MMD-based conditional-independence test between proxy channel and generated frames | Tests whether PRI's channel-localized verdict strictly dominates a statistical-sufficiency baseline on 3a→3b pairs |
| Ablation-of-ours | PRI without admissibility entropy bound | Tests whether the H_max gate drives the verdict pattern |
| Ablation-of-ours | PRI with interventional channel edits (counterfactual single-channel perturbation) instead of cross-attention readout | Tests whether the readout-faithfulness assumption A holds; reports channel cross-talk matrix and entanglement rate |

### Why this setup validates the claim

The central claim is that refinement invariance is a measurable, channel-localizable property that distinguishes admissible tier-3 proxies from inadmissible ones, and that this distinction predicts renderer behavior better than retrieval-style conditioning or set-inclusion refinement. The set-inclusion baseline tests the sub-claim that the Lipschitz-decoder preorder captures the 3a→3b transition that set inclusion cannot express; if set inclusion already separates the same proxy pairs, our preorder adds nothing. The VRAG-style baseline tests the sub-claim that PRI's explicit equivalence criterion is doing work that retrieval conditioning lacks; if VRAG-style conditioning yields the same invariance verdicts, the criterion is redundant. The unpaired-sampling baseline tests the sub-claim that matched-seed pairing is what isolates the conditioning effect from stochastic prior; if unpaired sampling yields identical scores, the pairing choice is cosmetic. The MMD-based baseline tests whether PRI's channel-localized verdict strictly dominates a global statistical-sufficiency test on 3a→3b pairs; if MMD yields the same separation, the channel localization is not adding value. The interventional-edit ablation directly tests assumption A: by injecting a known single-channel perturbation and measuring whether d_cond localizes to that channel, we quantify the entanglement rate (fraction of channels with cross-talk above threshold) for one diffusion and one autoregressive renderer. The admissibility ablation tests whether the H_max gate, rather than the invariance score alone, is what flags underdetermined proxies. The refinement-invariance score is the right primary metric because it is computed from the renderer's own conditioning readout, so it can detect the predicted channel-specific divergence that a global FVD-style metric would average away.

### Expected outcome and causal chain

**vs. Set-inclusion preorder** — On a case where a fixed clip proxy (3a) is replaced by a streamed evolving state (3b) with the same appearance reference, set inclusion either rejects the pair outright or accepts it without checking channel recoverability, because it has no decoder to test whether the streamed state preserves the clip's motion channel. Our method instead applies the Lipschitz-decoder refinement test per channel, so it accepts the 3b state when motion is recoverable and flags it when timing text substitutes for motion clip. We expect a noticeable gap on the 3a→3b subset but parity on 3a→3a pairs.

**vs. VRAG-style global-state conditioning** — On a case where a retrieved global state is visually similar but temporally offset, VRAG-style conditioning conditions on it with no criterion for equivalence, so the renderer produces frames that drift in motion phase while appearance stays plausible. Our method instead first checks admissibility and refinement against the intended proxy, rejecting the offset state before any sampling, so the invariance score stays high on accepted pairs. We expect VRAG-style conditioning to show a large d_cond on the motion channel specifically, while PRI shows a small one.

**vs. Unpaired independent sampling** — On a case where the renderer's stochastic prior dominates frame content, unpaired sampling attributes prior variance to the proxy change, inflating d_cond uniformly across channels. Our method instead uses matched seeds so the prior cancels, leaving residual divergence attributable to the proxy. We expect unpaired sampling to show a roughly channel-uniform divergence floor, whereas PRI concentrates divergence on the actually broken channel.

**vs. MMD-based conditional-independence test** — On 3a→3b pairs, the MMD test provides a global verdict (dependent vs. independent) without channel localization, so it cannot distinguish a pair where only the motion channel is broken from one where only the timing channel is broken. Our method instead reports per-channel d_cond and localizes the break. We expect MMD to achieve similar overall separation but to fail on pairs with a single broken channel, where PRI's channel-localized verdict strictly dominates.

**vs. Interventional channel edits (ablation of assumption A)** — On a diffusion renderer with documented cross-attention, injecting a single-channel perturbation should yield d_cond concentrated on that channel (entanglement rate < 10%). On an autoregressive renderer (e.g., MAGI-style), timing and motion may be fused, so the cross-talk matrix will show high off-diagonal entries; we expect the entanglement rate to exceed 30% for the timing–motion pair, and we will report this as a quantified failure statistic rather than a caveat. When cross-talk exceeds the calibrated threshold, PRI's localization output is declared invalid for that channel pair.

### What would falsify this idea

If the refinement-invariance score fails to separate admissible from inadmissible proxy pairs on the 3a→3b subset — i.e., if the gain over set inclusion is uniform across all subsets rather than concentrated where the preorder's channel-recoverability test is predicted to matter — then the Lipschitz-decoder preorder is not capturing the property that defines refinement, and the central claim is wrong. Additionally, if the interventional-edit ablation shows entanglement rates above 50% for both diffusion and autoregressive renderers on all channels, then assumption A fails broadly and the channel-localization output is not meaningful.

## References

1. Video Models as Generative Renderers: Foundations, Interfaces, Systems, and Beyond
