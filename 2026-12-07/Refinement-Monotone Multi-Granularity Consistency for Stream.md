# Refinement-Monotone Multi-Granularity Consistency for Streaming Text-to-Motion

## Motivation

Multi-granularity text-to-motion systems such as GC-Motion and MG-MotionLLM supervise token-, clip-, and class-level captions with disjoint objectives, so a single motion window can satisfy each granularity independently while violating their joint conjunction; no existing work enforces that finer-granularity predictions remain consistent with coarser ones. This is a structural gap: multi-granularity alignment is treated as training-signal augmentation rather than as a loss-level or inference-time constraint, so refinement monotonicity — coarse predictions must not be contradicted by the finer predictions they are supposed to refine — is never guaranteed.

## Key Insight

Because token-, clip-, and class-level predictions on the same motion window are nested conditionings of one underlying trajectory, refinement monotonicity is an invariant that can be enforced as a differentiable projection onto a convex per-window constraint set, making the three granularity heads jointly satisfiable rather than independently satisfiable.

## Method

**What it is.** RM-MGC (Refinement-Monotone Multi-Granularity Consistency) augments a GC-Motion-style streaming generator with a joint consistency loss and an inference-time projection. Input: a motion window $w$ with token-level aligned captions, a clip-level caption, and a class-level caption. Output: a motion block whose token-, clip-, and class-level decoded predictions are mutually consistent under a refinement-monotonicity ordering.

**How it works.**

```pseudocode
# Training step for window w with granularities g in {token, clip, class}
for each window w:
    # 1. Three disjoint heads (inherited from GC-Motion)
    z_token  = denoise_token(w, aligned_captions)      # token-level diffusion forcing
    z_clip   = denoise_clip(w, clip_caption)           # whole-window denoising
    z_class  = denoise_class(w, class_caption)         # whole-window denoising

    # 2. Granularity-specific reconstruction losses (unchanged)
    L_task = L_rec(z_token, w) + L_rec(z_clip, w) + L_rec(z_class, w)

    # 3. Refinement-monotonicity penalty (NEW)
    #    Define coarse->fine refinement operator R: class -> clip -> token
    #    R is a fixed, differentiable temporal upsampling + re-encoding map
    #    (linear interpolation + shared motion encoder), NOT a learned head.
    r_class_to_clip  = R_clip(z_class)      # coarse predicts clip surface
    r_clip_to_token  = R_token(z_clip)      # clip predicts token surface
    L_consistency = || z_clip  - r_class_to_clip  ||_2^2
                  + || z_token - r_clip_to_token ||_2^2
    # monotonicity weight lambda ramps 0 -> 0.5 over first 20% of steps
    L_total = L_task + lambda * L_consistency

# Inference: per emitted block, project onto consistent set
z_class, z_clip, z_token = heads(w)
z_clip  = Proj(z_clip,  R_clip(z_class))    # nearest point on constraint
z_token = Proj(z_token, R_token(z_clip))    # nearest point on constraint
emit(z_token)  # then GC-Motion contact-guided decoder adjusts root displacement
```

Hyperparameters: consistency weight $\lambda$ ramps $0\to0.5$ over 20% of training; projection uses Euclidean nearest-point (closed form, one step, no iteration).

**Why this design.** We chose a fixed differentiable refinement operator $R$ over a learned cross-granularity adapter because a learned adapter would absorb the consistency signal into its own parameters and leave the three heads independently satisfiable — the exact failure mode of GC-Motion's disjoint objectives; the cost is that $R$'s temporal upsampling is a modeling assumption whose mismatch appears as residual consistency error, which we report rather than hide. We chose a squared-error consistency penalty over an adversarial or contrastive alignment because squared error has a closed-form nearest-point projection at inference, giving a single deterministic reconciliation step rather than an iterative solver; the cost is that it penalizes magnitude deviations, not semantic contradictions, so a semantically wrong but numerically close prediction can pass. We chose to keep the GC-Motion generator and latents fixed during contact-guided decoding (as in the inherited design) rather than jointly fine-tuning, because the consistency constraint is meant to be a loss-level and inference-time add-on that composes with existing decoders; the cost is that the constraint cannot reshape the generator's latent geometry, only its outputs. A domain expert would not describe this as 'GC-Motion plus a regularizer' because the projection step is a hard constraint on the emitted motion, not a soft training prior — the emitted block is guaranteed to lie on the consistency set regardless of training.

**Why this measures what we claim.** The consistency residual $\|z_{clip} - R_{clip}(z_{class})\|^2$ measures refinement monotonicity because we assume the fixed operator $R$ is a faithful coarse-to-fine predictor of the finer surface; this assumption fails when a class-level caption underdetermines the clip-level motion (e.g., a 'walking' class label on a window containing a turn), in which case the residual reflects the caption's information deficit rather than a genuine cross-granularity contradiction. The projection step's distance-to-constraint measures the degree of joint violation because we assume the Euclidean nearest point on the constraint set is the minimal correction that restores monotonicity; this assumption fails when the heads' errors are correlated across granularities, in which case the projection removes a shared bias and the residual underestimates true inconsistency. The $\lambda$ ramp measures how much consistency pressure the model receives because we assume early training should prioritize task reconstruction before constraint tightening; this assumption fails if the task loss and consistency loss are in direct conflict from step one, in which case the ramp merely delays the conflict rather than resolving it.

## Contribution

(1) RM-MGC, a joint multi-granularity consistency loss with a fixed differentiable refinement operator that binds token-, clip-, and class-level denoising objectives under an explicit refinement-monotonicity penalty, plus a closed-form inference-time projection that reconciles granularity-level outputs before emission. (2) The design principle that refinement monotonicity is enforceable as a convex per-window constraint rather than a learned alignment, yielding a deterministic reconciliation step that composes with existing streaming decoders without retraining them. (3) A diagnostic residual (consistency error per granularity pair) that separates caption-information deficit from genuine cross-granularity contradiction.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | Mixed-annotation motion corpus (token/clip/class captions) | Directly exercises granularity-aware conditioning and refinement monotonicity |
| Primary metric | Cross-granularity consistency residual + stance-ankle speed | Residual tests monotonicity claim; ankle speed tests decoder composition |
| Baseline | GC-Motion (granularity-aware conditioning) | Isolates the disjoint-objective failure mode we target |
| Baseline | DART (autoregressive primitive control) | Tests streaming realism without multi-granularity consistency |
| Baseline | LaMP-conditioned generator | Tests whether better text embeddings alone close the gap |
| Ablation-of-ours | RM-MGC without inference projection | Separates training-time penalty from hard constraint |

### Why this setup validates the claim

The central claim is that disjoint granularity heads in a GC-Motion-style streaming generator produce mutually inconsistent predictions, and that a fixed refinement operator plus a monotone consistency penalty and a hard projection step reduce that inconsistency without sacrificing streaming motion realism. GC-Motion is the correct primary baseline because it shares the exact architecture (three heads, token-level diffusion forcing, whole-window denoising, contact-guided decoding) but lacks any cross-granularity coupling, so any measured gap isolates our contribution rather than confounding it with architecture. DART tests the alternative hypothesis that autoregressive primitive generation alone yields coherent streaming motion; if consistency residual still separates us from DART, the effect is not merely streaming. LaMP tests whether stronger language-motion embeddings substitute for explicit consistency, ruling out the trivial explanation that better text conditioning is doing the work. The ablation without projection is the decisive control: if the training penalty alone matches the full method, the hard-constraint claim is false and the projection is decorative. The consistency residual is the right metric because it directly quantifies the refinement-monotonicity property we assert, and stance-ankle speed, held fixed in the inherited decoder, confirms the constraint composes with rather than disrupts contact-guided decoding.

### Expected outcome and causal chain

**vs. GC-Motion** — On a window where a class-level caption ("walking") underdetermines a clip containing a turn, GC-Motion's three heads denoise independently, so the class head predicts straight-ahead motion while the token head predicts the turn, yielding a large cross-granularity residual and visible heading discontinuity at block boundaries. Our method instead pulls the clip and token surfaces toward the class surface through the monotone penalty and, at inference, projects each finer head onto the coarser prediction, so we expect a markedly lower consistency residual concentrated on mixed-annotation windows, with near-parity on windows whose class label fully determines the motion.

**vs. DART** — On a long streaming sequence with alternating text prompts, DART autoregressively emits primitives conditioned on history, but its single latent space has no notion of granularity ordering, so prompt transitions produce drift and its emitted motion has no reason to satisfy a coarse-to-fine refinement relation. Our method instead enforces that relation explicitly, so we expect our consistency residual to be substantially lower on prompt-transition segments while DART may remain competitive on motion realism, revealing that our gain is specifically in cross-granularity coherence rather than raw smoothness.

**vs. LaMP-conditioned generator** — On a case where the token-level caption describes a specific body-part action but the clip caption is generic, a LaMP-conditioned generator improves text-motion alignment yet still decodes each granularity independently, so the finer surface can contradict the coarser one despite better embeddings. Our method instead reconciles the surfaces after decoding, so we expect LaMP to reduce the residual somewhat relative to GC-Motion but to leave a clear remaining gap to ours, concentrated where granularities conflict rather than where text is simply impoverished.

### What would falsify this idea

The idea is falsified if the ablation without inference projection achieves the same consistency residual as the full method, showing the hard constraint is inert, or if our residual gain over GC-Motion is uniform across all windows rather than concentrated on mixed-annotation and granularity-conflict subsets where the predicted failure mode lives.

## References

1. GC-Motion: Streaming Text-to-Motion with Granularity-Aware Conditioning and Contact-Guided Decoding
