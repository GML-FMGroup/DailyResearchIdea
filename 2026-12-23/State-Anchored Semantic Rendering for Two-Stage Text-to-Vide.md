# State-Anchored Semantic Rendering for Two-Stage Text-to-Video Generation

## Motivation

Two-stage representation-space generators such as WorldFlow (arxiv:2612.35523) condition a first-stage flow model on text to produce a V-JEPA latent world state and then hand that state to a second-stage VAE-space flow model that was optimized only for reconstruction fidelity, so nothing in the pipeline ever penalizes a rendered video whose compositional semantics diverge from the state it was supposed to render. Because compositionality is only measured post hoc at the final output by benchmarks such as T2V-CompBench (venue:cvpr:2025:70a38c9f485e), a rendering decoder can silently rebind attributes, relocate objects, or drop interactions while still achieving low reconstruction error, and the pipeline provides no verifiable invariant tying pixels back to the text-conditioned state. The structural cause is that the renderer's objective is defined in pixel/VAE reconstruction space while the semantic content lives in a different representation space, leaving the representation-to-pixel stage unconstrained with respect to the semantics it is meant to preserve.

## Key Insight

Semantic preservation across the representation-to-pixel stage is enforceable without any new supervision because the JEPA encoder is already fixed and differentiable, so re-encoding a rendered video and comparing it to the conditioning world state yields a text-anchored, state-specific consistency signal that reconstruction loss cannot supply.

## Method

## Semantic-Anchored Rendering Flow (SARF)

**What it is.** SARF augments the second-stage VAE-space rendering flow of a WorldFlow-style two-stage T2V pipeline with a text-conditioned, V-JEPA-state-anchored semantic consistency loss and a matching inference-time guidance term. Inputs: the text prompt $c$, the first-stage world state $s_0 \in \mathbb{R}^{T\times N\times D}$ in native V-JEPA space, and a noisy VAE-space video latent $z_t$. Output: a VAE-space velocity prediction whose denoising trajectory is pulled toward renderings that re-encode to the conditioning state and to the text.

**Load-bearing assumption (stated explicitly).** SARF assumes that the frozen, differentiable V-JEPA encoder $E_{JEPA}$ is a sufficient statistic for compositional scene semantics, i.e., that minimizing a distance between $E_{JEPA}(\hat{x})$ and $s_0$ forces the rendered pixels to preserve attribute bindings, spatial relations, and object interactions rather than merely coarse scene similarity. This assumption is not taken on faith: before any SARF loss is used, $E_{JEPA}$ and the slot extractor $\Phi_{text}$ are calibrated on a held-out set of deliberately corrupted renderings (attribute swap, spatial swap, dropped interaction) and their per-category detection AUC is reported; the per-category weights $w_k$ in the compositional loss are set from this calibration so that the loss cannot be satisfied by coarse similarity alone.

**How it works.**

```pseudocode
# Fixed components (frozen, shared across stages)
E_JEPA   : video -> V-JEPA state s in R^{T x N x D}   (frozen, differentiable)
E_VAE    : video -> VAE latent z                      (frozen)
Phi_text : (text, state) -> semantic slot logits      (frozen MLLM/detector/tracker suite)

# --- Probe calibration (run once, before training) ---
# Held-out calibration set: 512 videos from OpenVid-1M, each with 3 controlled corruptions
# (attribute swap, spatial swap, dropped interaction) = 1536 corrupted clips.
# For each T2V-CompBench category k, compute detection AUC of:
#   (a) pooled cosine distance 1 - cos(pool_t(E_JEPA(x)), pool_t(E_JEPA(x_corrupt)))
#   (b) per-slot soft mismatch 1 - p_k(slot_k(c, x) == slot_k(c, x_corrupt))
# Set per-category weights w_k = AUC_k / sum_j AUC_j (normalized, clipped to [0.05, 0.5]).
# Report AUC table; categories with AUC < 0.6 are flagged and down-weighted.

# Stage-2 rendering flow, trained with SARF
for (c, s0, video) in loader:
    z_t   = add_noise(E_VAE(video), t)                 # standard flow-matching noise
    v_hat = F_theta(z_t, t, c, s0)                     # rendering flow: predicts VAE velocity
    z_hat = z_t + (1 - t) * v_hat                      # one-step clean-latent estimate
    x_hat = D_VAE(z_hat)                               # differentiable decode (gradient checkpointed)

    # (1) reconstruction / flow-matching objective (inherited)
    L_rec = ||v_hat - v_target||^2

    # (2) state-anchored semantic consistency
    s_hat  = E_JEPA(x_hat)                             # re-encode the rendering
    L_state = 1 - cos( pool_t(s_hat), pool_t(s0) )     # pooled spatiotemporal alignment
             + lambda_fine * || s_hat - s0 ||_1        # per-token, per-frame alignment

    # (3) text-anchored compositional consistency (differentiable surrogate)
    #     Phi_text returns continuous slot logits p_k over a fixed slot vocabulary:
    #     attribute bindings, spatial relations, object interactions, action bindings
    #     (T2V-CompBench categories). Soft mismatch = 1 - p_k(slot_k(c, s0) == slot_k(c, x_hat)).
    slots_c   = Phi_text(c, s0)                        # slot logits grounded on the conditioning state
    slots_hat = Phi_text(c, x_hat)                     # same extractor on the rendering
    L_comp = sum_k w_k * (1 - p_k(slot_k(c, s0) == slot_k(c, x_hat)))   # per-category soft mismatch

    L_total = L_rec + alpha * L_state + beta * L_comp
    update theta by gradient descent on L_total

# Inference-time guidance (no retraining of the flow)
for step t in denoising schedule:
    v = F_theta(z_t, t, c, s0)
    v_guided = v - eta * grad_{z_t}[ alpha * L_state(x_hat(z_t)) + beta * L_comp(x_hat(z_t)) ]
    z_{t-1} = flow_step(z_t, v_guided, t)
```

Hyperparameters: $\alpha=0.5$, $\beta=0.3$, $\lambda_{fine}=0.1$, guidance scale $\eta=0.2$ applied only for $t \in [0.2, 0.8]$; gradient checkpointing on $D_{VAE}$ and $E_{JEPA}$ keeps memory overhead bounded. Slot targets $\Phi_{text}(c, s_0)$ and JEPA states $s_0$ are precomputed offline once per training example and cached, so the MLLM/detector/tracker suite is not run inside the training loop; the lighter fixed detector/tracker pipeline is used for the differentiable slot logits during training, with the full MLLM suite used only for the calibration AUC table and final evaluation. Estimated compute: ~120 GPU-hours for calibration + training on 8×A100-80GB, ~8 GPU-hours for inference-time guidance evaluation.

**Why this design.** We chose to anchor the consistency loss on the *conditioning* world state $s_0$ rather than on a re-encoded version of the ground-truth video because the renderer's job is to render the state it was given, not to re-derive a state from pixels; anchoring on $s_0$ makes the invariant state-specific and prevents the renderer from drifting toward the training-video distribution, accepting the cost that first-stage state errors are faithfully propagated rather than corrected. We chose a frozen, differentiable JEPA encoder as the consistency probe rather than training a learned semantic discriminator because a learned probe can co-adapt with the renderer and collapse to a trivial invariant, accepting the cost that the probe inherits any blind spots of the pretrained representation — which is why the probe is calibrated on controlled corruptions before use and the per-category weights $w_k$ are set from that calibration. We chose a slot-level compositional loss extracted by a fixed MLLM/detector/tracker suite rather than a single global embedding distance because global distances are insensitive to attribute rebinding and spatial swap, accepting the cost of noisy, discretized slot extraction and the need for per-category weights; to keep the loss optimizable we use continuous slot logits rather than hard mismatch indicators. We chose to apply the same consistency terms as inference-time guidance rather than only as a training loss because the invariant should hold at test time on unseen prompts, accepting extra sampling cost. This is not a variant of WorldFlow's reconstruction-trained renderer, nor of post-hoc T2V-CompBench-style evaluation: the consistency signal is injected into the renderer's optimization and denoising trajectory, changing the mapping from state to pixels rather than only measuring its output.

**Why it measures what we claim.** The pooled cosine distance between $E_{JEPA}(\hat{x})$ and $s_0$ measures *state preservation* because the assumption is that the pretrained JEPA representation is a sufficient statistic for scene semantics and dynamics, making equality of encodings equivalent to equality of compositional content; this assumption fails when the JEPA encoder is insensitive to a semantic attribute (e.g., small object interactions), in which case the metric reflects coarse scene similarity instead of true semantic fidelity — the calibration AUC table quantifies exactly this sensitivity per category. The per-slot soft mismatch $L_{comp}$ measures *compositional adherence to the text-conditioned state* because the assumption is that the fixed slot extractor faithfully reads attribute bindings, spatial relations, and interactions from both the state and the rendered video on a common surface; this assumption fails when the extractor's slot vocabulary misses a relation present in the prompt, in which case the metric reflects extractor coverage rather than true compositionality. The reconstruction term $L_{rec}$ measures *perceptual fidelity* under the standard flow-matching assumption that the VAE latent is a lossless-enough encoding; this fails for high-frequency detail, in which case it reflects latent-space proximity rather than visual quality. Together, the three quantities operationalize the motivation-level concept of a semantics-preserving renderer only under the joint assumption that the JEPA encoder and slot extractor are jointly sufficient probes of the state's semantic content.

## Contribution

['A state-anchored semantic rendering framework (SARF) that adds a text-conditioned, V-JEPA-state-anchored consistency loss and matching inference-time guidance to the second-stage VAE-space rendering flow of a two-stage representation-space T2V pipeline, turning the renderer from a reconstruction decoder into a semantics-preserving renderer with a verifiable state-to-pixel invariant.', "A compositional slot-mismatch objective grounded on the conditioning world state rather than on ground-truth pixels, which makes the renderer's semantic fidelity measurable against the intermediate representation and exposes first-stage state errors separately from rendering errors.", 'An analysis protocol that decomposes end-to-end compositional failures into state-generation errors versus rendering errors by comparing slot mismatches at the state level and at the rendered-video level.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | OpenVid-1M with T2V-CompBench prompts | Large high-quality pairs plus compositional stress prompts |
| Primary metric | Slot-level compositional adherence | Directly detects attribute, spatial, and interaction errors |
| Baseline | WorldFlow two-stage renderer | Isolates value of injected semantic consistency |
| Baseline | ByTheWay training-free quality boost | Tests whether post-hoc guidance suffices |
| Baseline | StreamingT2V autoregressive long-video generator | Tests consistency under long-horizon chunking |
| Ablation-of-ours | SARF without state anchor | Isolates state-anchored JEPA consistency term |
| Ablation-of-ours | SARF with hard-indicator $L_{comp}$ | Tests differentiable slot surrogate necessity |
| Diagnostic | Probe calibration AUC on 1536 corrupted clips | Verifies JEPA/slot sufficiency before use |

### Why this setup validates the claim

This design tests the central claim that injecting a state-anchored semantic consistency signal into the second-stage rendering flow improves compositional fidelity beyond what either the base renderer or post-hoc quality boosting can achieve. WorldFlow is the right baseline because SARF modifies its renderer directly; any gain over WorldFlow must come from the added consistency terms rather than from the underlying two-stage architecture. ByTheWay tests the competing hypothesis that training-free attention and motion adjustments alone can close the same gap, while StreamingT2V tests whether the effect survives long-video autoregressive generation where temporal drift is most likely. The slot-level compositional adherence metric is chosen because it directly operationalizes the failure modes the method targets—attribute rebinding, spatial swaps, and interaction errors—rather than global perceptual similarity, which would be insensitive to those errors. The ablation without the state anchor is the critical control: if removing it erases the gain, the state-anchored signal is doing the work; if the gain persists, the text-slot term alone explains it and the central mechanism claim is weakened. The probe-calibration diagnostic is the load-bearing check: it measures whether $E_{JEPA}$ cosine distance and slot soft-mismatch actually detect controlled attribute swaps, spatial swaps, and dropped interactions at the claimed per-category sensitivity (AUC ≥ 0.6), and the hard-indicator ablation tests whether the differentiable slot surrogate is what makes $L_{comp}$ optimizable.

### Expected outcome and causal chain

**vs. WorldFlow two-stage renderer** — On a prompt such as "a red cube left of a blue sphere while a hand rotates the cube," the baseline renderer can decode a plausible-looking video whose VAE-space trajectory drifts from the conditioning state, producing attribute rebinding or a spatial swap because its reconstruction objective never penalizes semantic divergence from $s_0$. Our method instead pulls the denoising trajectory toward renderings that re-encode to $s_0$ and match the text-grounded slots, so we expect a clear gap on T2V-CompBench compositional categories—especially spatial relations and attribute binding—with near-parity on simple single-object prompts where drift is rare.

**vs. ByTheWay training-free quality boost** — On a near-static or temporally inconsistent clip, ByTheWay improves motion amplitude and cross-block attention consistency, but it has no mechanism that compares the rendered video against the conditioning world state, so it can amplify motion while preserving a wrong attribute binding or swapped spatial relation. Our method instead applies state-anchored and slot-level guidance during denoising, directly correcting the semantic mismatch. We expect ByTheWay to improve motion and temporal-consistency metrics but to leave a compositional-adherence gap relative to SARF, with the largest SARF advantage on prompts involving multiple objects and interactions.

**vs. StreamingT2V autoregressive long-video generator** — Over a two-minute prompt, StreamingT2V's chunked autoregressive generation can accumulate appearance drift and lose track of object identities across chunks because its memory modules preserve coarse scene features rather than a per-state semantic anchor. Our method instead conditions each rendering step on the fixed $s_0$ and re-checks slot adherence, so we expect SARF to show smaller degradation in compositional adherence as video length grows, with the gap widening on later chunks where drift compounds.

**Probe calibration diagnostic** — On the 1536 corrupted clips, we expect $E_{JEPA}$ pooled cosine distance to detect attribute swaps and spatial swaps with AUC ≥ 0.7 but dropped interactions with lower AUC (reported per category); the slot soft-mismatch is expected to detect all three at AUC ≥ 0.7. Categories with AUC < 0.6 are down-weighted via $w_k$, and the reported AUC table is the evidence that the state anchor is binding-sensitive rather than coarse-similarity-only.

### What would falsify this idea

If SARF's compositional-adherence gain over WorldFlow is uniform across simple and compositional subsets rather than concentrated on the attribute-binding, spatial-relation, and interaction categories where the predicted failure mode occurs, the state-anchored mechanism is not doing what we claim. Likewise, if removing the state anchor leaves the gain essentially unchanged while the text-slot term alone accounts for it, the central claim that state-anchored JEPA consistency drives the improvement is falsified; and if the calibration AUC table shows $E_{JEPA}$ cosine distance is insensitive (AUC < 0.6) to the targeted corruptions, the load-bearing sufficiency assumption is falsified.

## References

1. States Before Pixels: Large-scale Text-to-Video Generation in Representation Space
