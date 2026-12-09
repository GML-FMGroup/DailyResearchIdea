# Latent Shape Decomposition for Image-Conditioned 3D Program Generation

## Motivation

Existing image-to-3D-program methods such as Code-Any-Shape assume a single image uniquely determines a canonical program decomposition, so the model must marginalize over all valid decompositions implicitly during autoregressive generation. This underdetermined conditioning-to-structure mapping makes the one-to-many relation unidentifiable: the model cannot commit to a specific part structure, and diverse valid decompositions for the same image are neither sampled nor scored. The same ambiguity recurs in ArtFormer, where text conditioning leaves part structure underdetermined, confirming a structural gap rather than a single-model artifact.

## Key Insight

Making the shape decomposition an explicit discrete latent variable sampled before program generation turns an unidentifiable marginalization into an identifiable two-stage factorization, so each sampled decomposition yields a distinct, internally consistent GeoFunc program.

## Method

**What it is.** We introduce LSD-CAS (Latent Shape Decomposition for Code-Any-Shape), a two-stage image-conditioned generator that outputs a GeoFunc program via an explicit discrete decomposition variable. Inputs: a single RGB image. Outputs: a decomposition token sequence z (which sub-parts exist and their parameterization roles) and a GeoFunc program p generated conditionally on z.

**How it works.**

```pseudocode
# Stage 1: decomposition posterior q_phi(z | image)
#   encoder: ViT-B/16 image encoder -> 512-d feature
#   head: 8-layer transformer decoder over a learned decomposition vocabulary
#         (K=64 part-slot tokens, each with role labels from a fixed set of 12)
#         plus an explicit out-of-vocabulary (OOV) escape token per slot
z ~ q_phi(z | image)            # sampled via Gumbel-Softmax, tau annealed 1.0 -> 0.1

# Stage 2: program decoder p_theta(p | image, z)
#   Code-Any-Shape VLM backbone, cross-attends to [image tokens ; z tokens]
p = autoregressive_decode_GeoFunc(image, z)   # temperature 0.8 at inference

# Training (two objectives, jointly)
L = L_program(p, p_gt) + beta * L_decomp(z, z_gt) + gamma * L_align(q_phi(z|image), p_theta(p|image,z))
#   L_program: token-level cross-entropy on GeoFunc programs
#   L_decomp:  set-valued cross-entropy on part-slot role labels, where for each image
#              the target set Z_gt contains all decompositions parsed from CAS-600K programs
#              that are consistent with the image (mined by the GeoFunc parser);
#              loss = -log sum_{z' in Z_gt} q_phi(z'|image)  (multi-reference objective)
#   L_align:   KL between q_phi(z|image) and the decomposition induced by the generated program,
#              computed by a fixed GeoFunc parser that extracts part structure from p
#   beta=0.5, gamma=0.1

# Inference: sample M=8 decompositions per image, generate one program each,
# rank by execution-grounded reward from the Code-Any-Shape RL head; return top-k.
```

**Why this design.** We chose an explicit discrete decomposition variable over an implicit continuous style code because part existence and role assignment are combinatorial and need to be scored per-configuration, accepting the cost that the decomposition vocabulary must be finite and hand-specified. We chose to supervise z with decompositions parsed from CAS-600K programs rather than learn it purely from the program loss because the alignment term alone leaves z unidentifiable up to permutation of slots, accepting the cost that the parser's part-extraction heuristic bounds decomposition quality. We chose a KL alignment term between the image-conditioned posterior and the program-induced decomposition rather than a separate discriminator because it directly enforces that the sampled z is the one the decoder actually used, accepting the cost that a parser error propagates into the alignment gradient. A domain expert would not describe this as a variant of Code-Any-Shape: Code-Any-Shape generates programs in a single forward pass with no latent structure variable, whereas LSD-CAS factorizes generation into an identifiable two-stage process whose first stage is a sampled discrete object; nor is it a variant of ArtFormer, which uses a tree of tokens for articulated objects but does not model decomposition as a latent distribution conditioned on an image.

**Why it measures what we claim.** The decomposition posterior q_phi(z|image) measures decomposition ambiguity because sampling z from a distribution over part configurations is equivalent to enumerating the distinct valid decompositions of the image under the assumption that the decomposition vocabulary spans the space of part structures; this assumption fails when the image depicts a shape whose natural decomposition uses a part role outside the 12-role set, in which case q_phi collapses to the nearest role (or the OOV token) and the measured ambiguity understates the true ambiguity. The alignment KL term measures whether the sampled decomposition is the one the program actually realizes because it compares q_phi(z|image) to the decomposition parsed from the generated program under the assumption that the GeoFunc parser exactly recovers part structure; this assumption fails when the program uses nested parametric operations that the parser flattens, in which case the KL reflects parser flattening rather than decomposition mismatch. The execution-grounded reward used for ranking measures program-image geometric alignment because it is computed by rendering the executed program and comparing to the input image under the assumption that rendering-based comparison captures geometric fidelity; this assumption fails for occluded regions, in which case the reward reflects visible-region agreement only.

## Contribution

['A two-stage image-conditioned 3D program generator (LSD-CAS) that introduces a discrete latent decomposition variable sampled before GeoFunc program generation, with a KL alignment term tying the sampled decomposition to the decomposition realized by the generated program.', 'A design principle: explicit latent decomposition makes the one-to-many image-to-structure mapping identifiable by construction, enabling sampling of diverse valid decompositions for a single image rather than marginalizing over them implicitly.', 'A decomposition supervision pipeline that mines part-slot role labels from existing CAS-600K programs via a GeoFunc parser, providing the training signal for the decomposition posterior.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | CAS-600K / CAS-Bench | Native image-3D-code triplets for the target output format. |
| Primary metric | Execution-grounded geometric accuracy | Directly scores rendered program vs. input image geometry. |
| Baseline | Code-Any-Shape (single-pass) | Tests whether latent decomposition beats direct program generation. |
| Baseline | Agent-based image-to-program | Tests whether feedforward sampling beats iterative render-compare search. |
| Baseline | Frontier proprietary VLM | Tests whether our method exceeds general-purpose priors. |
| Baseline | Continuous-latent Code-Any-Shape (VQ-style, no discrete slots) | Tests whether discrete combinatorial slots beat continuous latents. |
| Ablation-of-ours | LSD-CAS without z (no decomposition) | Isolates the contribution of the discrete latent variable. |
| Ablation-of-ours | LSD-CAS with parser-flattening injection | Quantifies how much gain is parser artifact. |

### Why this setup validates the claim

The central claim is that an explicit, sampled discrete decomposition variable makes image-conditioned program generation more geometrically faithful, especially on shapes whose part structure is ambiguous or multi-part. CAS-600K/CAS-Bench is the right arena because it supplies both the program supervision needed to mine decomposition labels and the execution-grounded scoring needed to detect geometric fidelity, so the test is on the same output format the method produces. Code-Any-Shape isolates the sub-claim that factorizing generation through z helps beyond a single forward pass; the agent-based baseline isolates the sub-claim that sampling decompositions beats iterative render-and-compare search; the proprietary VLM tests whether the gain is a genuine structural advantage rather than a scale artifact. The continuous-latent baseline directly tests the identifiability claim: if discrete combinatorial slots are necessary, they should outperform a continuous VQ-style latent on multi-part decomposition accuracy, so novelty rests on a measured mechanism difference rather than an asserted one. The no-z ablation is the decisive control: if removing z does not hurt, the decomposition variable is doing no work and the mechanism story collapses. The parser-flattening ablation injects controlled flattening of nested parametric operations into the GeoFunc parser to quantify how much of the reported gain is parser artifact, directly testing the alignment-KL assumption. Execution-grounded geometric accuracy is the correct metric because the predicted effect is specifically about part-level geometric alignment, which a token-level or perceptual metric would blur.

### Expected outcome and causal chain

**vs. Code-Any-Shape (single-pass)** — On a case with an ambiguous multi-part shape (e.g., a tool with a detachable-looking head), the single-pass baseline commits to one program trajectory and cannot revise part boundaries once decoding starts, so it produces a plausible but mis-segmented program. Our method instead samples M=8 decompositions and ranks by execution reward, so it can select the decomposition whose realized geometry matches the image. We expect a noticeable gap on multi-part and ambiguous-decomposition subsets but near parity on single-part objects, where z carries little information.

**vs. Agent-based image-to-program** — On a case needing precise parametric operations (e.g., a bracket with specific hole placement), the agent baseline iterates render-and-compare, incurring high inference cost and often stalling at a locally consistent but globally wrong program because each edit is greedy. Our method amortizes decomposition into a single sampled forward pass and generates conditionally on z, so it reaches a coherent part structure without iterative search. We expect comparable or better geometric accuracy at a large inference-cost reduction, with the accuracy gain concentrated on shapes where greedy editing traps the agent.

**vs. Frontier proprietary VLM** — On a case whose natural decomposition uses a part role outside the 12-role vocabulary (e.g., a compliant hinge), the proprietary model has strong general priors but no explicit part-slot structure, so it produces fluent programs with drifted part geometry. Our method's q_phi collapses to the nearest role or the OOV token, so we expect it to match but not exceed the proprietary model on such out-of-vocabulary cases, while beating it on in-vocabulary multi-part shapes. This split is the diagnostic signal: a uniform gain would undercut the role-vocabulary story.

**vs. Continuous-latent Code-Any-Shape** — On multi-part shapes with ambiguous decomposition, the continuous-latent baseline encodes decomposition as a dense vector without explicit slot-role structure, so it cannot score or sample distinct part configurations independently and should show lower decomposition accuracy (measured by parser-recovered part-structure F1) and more part-boundary errors. Our discrete slots with set-valued supervision should outperform it specifically on multi-part subsets, confirming that combinatorial discreteness, not just latent capacity, drives the gain.

**vs. LSD-CAS without z** — On ambiguous multi-part shapes, the no-z ablation must infer part structure implicitly from the program loss alone, which leaves decomposition unidentifiable up to slot permutation, so its generated programs should show part-swapping and boundary errors. Our full model's supervised and KL-aligned z resolves this, so we expect the ablation to lose most of the multi-part gain while matching on single-part shapes, confirming z is the causal ingredient.

**vs. LSD-CAS with parser-flattening injection** — When we inject controlled flattening of nested parametric operations into the GeoFunc parser (e.g., flatten depth-2 nesting with probability 0.5), the alignment KL term receives corrupted targets, so we expect a measurable drop in multi-part geometric accuracy proportional to the flattening rate. This quantifies the parser-artifact component of the reported gain: if the full-model gain over Code-Any-Shape shrinks substantially under flattening, part of the gain is parser artifact rather than true decomposition improvement.

### What would falsify this idea

If the gain over Code-Any-Shape is uniform across single-part and multi-part subsets rather than concentrated where decomposition ambiguity is predicted to bite, the decomposition-variable explanation is wrong. Likewise, if the no-z ablation matches the full model on multi-part shapes, z is doing no measurable work; and if the continuous-latent baseline matches the discrete-slot model on multi-part decomposition accuracy, the combinatorial-discreteness claim is unsupported.

## References

1. Code Any Shape: Feedforward 3D Program Generation from a Single Image
