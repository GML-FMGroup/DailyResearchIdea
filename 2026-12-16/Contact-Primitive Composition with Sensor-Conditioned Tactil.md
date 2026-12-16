# Contact-Primitive Composition with Sensor-Conditioned Tactile Adapters for Visuotactile Manipulation

## Motivation

Existing visuotactile policies such as TouchCompass (Touch in the Loop) and DreamTacVLA learn a monolithic Interaction State or a unified visuo-tactile-language-action policy over a fixed task corpus, so a contact behavior learned for one task cannot be re-specified, re-ordered, or recombined for a novel task without retraining the full policy; moreover, tactile encoders are tied to the specific gripper/sensor configuration used for training, so the same contact primitive cannot be transferred to a different tactile sensor without collecting new demonstrations. The root cause is structural: the Interaction State is an entangled latent that indexes whole task contexts rather than reusable contact-behavior primitives, and the tactile front-end has no explicit sensor-conditioning variable that separates sensor physics from contact semantics.

## Key Insight

If contact behavior is represented as a sequence of discrete primitives drawn from a shared codebook whose emission model is conditioned on an explicit sensor-identity embedding, then task specification becomes a composition operation over the codebook and cross-sensor transfer becomes a change of the conditioning variable rather than a change of the policy, because the contact semantics are shared while the sensor-specific observation mapping is factored out.

## Method

## Contact-Primitive Composition with Sensor-Conditioned Adapters (CPC-SA)

**(A) What it is.** CPC-SA takes as input a stream of visuotactile observations (wrist/third-person RGB frames plus tactile images from an arbitrary vision-based tactile sensor), a sensor-identity token, and a compositional task specification expressed as a sequence of contact-behavior primitive symbols; it outputs an action chunk and an updated Interaction State that is a weighted composition of primitive embeddings, not a monolithic latent.

**Load-bearing assumption (stated explicitly).** CPC-SA assumes that a shared, sensor-identity-conditioned adapter trained only on paired cross-sensor calibration events can map any vision-based tactile sensor's stream into a single sensor-invariant primitive space in which the same contact event yields the same codebook index, so that contact semantics are genuinely separable from sensor physics. This assumption is load-bearing because the cross-sensor transfer claim rests entirely on it. It is expected to fail when a target sensor has a nonlinear response regime (e.g., saturation or shear-induced marker occlusion under high force) not represented in the calibration pairs, or when the paired calibration set is too small to make the alignment map injective off-manifold. We therefore treat it as a hypothesis to be measured, not a guarantee: the calibration protocol below is sized and instrumented so that calibration-set coverage and off-manifold behavior are reported alongside every transfer number.

**(B) How it works.**

```pseudocode
# Phase 1: Primitive codebook construction (offline, from TouchAtlas-like corpus)
# Corpus: 26 contact-behavior labels; first evaluation scoped to 8-10 behaviors.
for each trajectory segment with contact-behavior label b in {26 behaviors}:
    z_t = VisuoTactileEncoder(o_t)                # shared encoder, no sensor id
    q_t = Quantize(z_t, codebook C_b)             # per-behavior residual VQ codebook,
                                                  # K=64 codes, 2 residual levels, code dim 128
    store (q_t, b)
# Codebook C = {C_b} is the reusable primitive vocabulary.
# Codebook is open-set: if the nearest-code distance for a segment exceeds
# tau_new = 0.35 (cosine distance, calibrated on held-out in-distribution segments),
# a new code is appended to C_b (online code addition) so that behaviors outside
# the 26 labels are not forced onto an existing index.

# Phase 2: Sensor-conditioned adapter training (self-supervised, cross-sensor)
# Calibration set: 512 paired contact events per sensor pair, collected by mounting
# two sensors on the same finger during a calibration phase; each pair is annotated
# with contact type (6 classes) and peak force bin (5 bins, 0-20 N).
for each sensor s in {GelSight, DIGIT, TacTip, ...}:
    e_s = SensorEmbedding(s)                       # learned 16-d sensor identity vector
    h_t^s = Adapter(x_t^s, e_s)                    # FiLM-conditioned conv adapter:
                                                   # 4 conv blocks (32/64/128/128 ch, 3x3, stride 2),
                                                   # FiLM scale/shift from e_s at each block,
                                                   # output 128-d
    L_align = || h_t^s1 - h_t^s2 ||_2^2            # cross-sensor alignment on shared contact events
    L_cycle = || Adapter^{-1}(h_t^s, e_s) - x_t^s ||_1   # reconstruction preserves sensor physics
    update Adapter, e_s by L_align + 0.1*L_cycle
# Adapter maps any sensor's tactile stream into the shared primitive space.
# Training: Adam, lr 1e-4, batch 64, 20k steps, 1 GPU (A100), ~6 GPU-hours per sensor pair.
# Calibration-set coverage diagnostic (reported, not assumed): for each target sensor,
# report fraction of contact types and force bins covered by the 512 calibration pairs,
# and the fraction of evaluation contact events falling outside that covered range.

# Phase 3: Compositional task specification and execution
spec = [b_1, b_2, ..., b_m]                        # user-supplied primitive sequence
w = Softmax(CompositionWeights(spec))              # learned per-position weights, m x 1
# CompositionWeights: 2-layer MLP (hidden 128, GeLU) over one-hot spec positions,
# supervised by primitive-progress labels derived from contact-event detection.
u = sum_i w_i * C_{b_i}[argmax_k sim(h_t, C_{b_i}[k])]   # composed Interaction State
# At each control step t:
for t in rollout:
    h_t = Adapter(x_t^{s}, e_s)                    # sensor-conditioned tactile embedding
    v_t = VisionEncoder(o_t^{rgb})                 # visual embedding
    r_t = RetrievePrimitive(h_t, v_t, C, spec)     # nearest code per active primitive
    u_t = Compose(r_t, w)                          # weighted primitive-state composition
    a_t = PolicyHead(v_t, h_t, u_t)                # action chunk (horizon 8, 7-DoF delta pose + gripper)
    if contact_event_detected(h_t):
        spec = ReplanPrimitiveOrder(spec, h_t)     # reorder remaining primitives on slip/failure
```

**Why this design.** We chose a discrete per-behavior residual-VQ codebook over a continuous monolithic Interaction State because discrete primitives are the only representation that supports *recomposition* (reordering and substitution) without retraining, accepting the cost that quantization introduces a reconstruction gap that must be absorbed by the residual codebook depth (we use 2 residual levels, K=64 per behavior). We chose FiLM-conditioned sensor adapters over training a separate encoder per sensor because a shared adapter with an explicit sensor-identity embedding forces the contact semantics to live in the shared latent while sensor physics lives in the conditioning path, accepting the cost that the adapter must see paired cross-sensor data for alignment, which we obtain by mounting two sensors on the same finger during a calibration phase rather than requiring full demonstrations. We chose a learned soft composition weight over hard concatenation of primitive embeddings because soft weights allow partial activation when a primitive is only partially executed (e.g., a grasp that has not yet achieved force closure), accepting the cost that weights must be supervised by primitive-progress labels derived from contact-event detection rather than being free parameters. This is not a variant of TouchCompass's Interaction State modulation: TouchCompass aggregates live corrections into a single latent that modulates denoising, whereas CPC-SA's Interaction State is an explicit weighted sum over a discrete codebook whose indices are task-specification symbols, so the same policy can execute a primitive sequence never seen in training by changing only the symbol sequence; it is also not a variant of Sparsh's self-supervised tactile pretraining, because Sparsh learns a sensor-agnostic representation via masking without an explicit sensor-identity conditioning variable or a cross-sensor alignment objective on paired contact events, so it cannot guarantee that the same contact event maps to the same latent across sensors.

**Why it measures what we claim.** The composition success rate on held-out primitive sequences measures *compositional generalization* because we assume that the primitive codebook is a sufficient statistic for contact behavior, i.e., that any contact-rich task decomposes into a sequence of the 26 labeled behaviors; this assumption fails when a novel task requires a contact behavior outside the codebook (e.g., a rolling contact not present in TouchAtlas), in which case the metric reflects codebook coverage rather than composition ability. The cross-sensor transfer success rate measures *calibration-transfer validity* because we assume that paired cross-sensor alignment on a calibration set of shared contact events induces an adapter that is invariant to sensor physics for unseen contact events; this assumption fails when a target sensor has a nonlinear response regime (e.g., saturation under high force) not represented in the calibration pairs, in which case the metric reflects calibration-set coverage rather than true cross-sensor transfer. The primitive retrieval accuracy (top-1 code match against ground-truth behavior labels) measures *primitive faithfulness* because we assume that the residual-VQ codebook assigns each contact event to a unique behavior code; this assumption fails when two behaviors produce overlapping tactile signatures (e.g., light grasp vs. incipient slip), in which case retrieval accuracy reflects codebook separability rather than behavioral correctness. To keep these assumptions auditable rather than implicit, we report alongside every success rate: per-behavior codebook utilization (fraction of the K=64 codes used per behavior), the inter-codebook confusion matrix on held-out contact events, the calibration-set coverage diagnostic (contact-type and force-bin coverage per target sensor), and the fraction of evaluation contact events that fall outside the calibration-covered range.

## Contribution

(1) A compositional task-specification layer that represents contact behavior as sequences of discrete primitives from a per-behavior residual-VQ codebook and composes them via learned soft weights into an Interaction State, enabling execution of primitive sequences never seen during training without policy retraining. (2) A sensor-conditioned tactile adapter with an explicit sensor-identity embedding trained via cross-sensor alignment and cycle reconstruction on paired contact events, which factors sensor physics from contact semantics and enables zero-shot deployment of the same primitive policy on a new tactile sensor after a short calibration phase. (3) A held-out composition and cross-sensor evaluation protocol that separates compositional generalization from codebook coverage and calibration-set coverage.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Held-out contact-rich manipulation suite; first evaluation scoped to 8-10 behaviors and 2 sensors (GelSight, DIGIT), with TacEx/Isaac Sim as simulation fallback for cross-sensor alignment | Tests unseen primitive sequences, not memorized tasks |
| Primary metric | Composition success rate | Directly measures recomposition, the central claim |
| Secondary metrics | Cross-sensor transfer success rate; primitive retrieval accuracy (top-1); per-behavior codebook utilization; inter-codebook confusion matrix; calibration-set coverage (contact-type and force-bin coverage per sensor); fraction of evaluation events outside calibration-covered range | Ties claims to measured coverage, not assumed sufficiency |
| Baseline | TouchCompass | Monolithic interaction-state baseline; tests recomposition gap |
| Baseline | OmniVTLA | Vision-tactile-language baseline; tests primitive structure gap |
| Baseline | Adaptive Visuo-Tactile Fusion | Attention-fusion baseline; tests sensor-conditioning gap |
| Baseline | VQ skill library without sensor conditioning | Isolates sensor conditioning from discrete codebook |
| Baseline | Sensor-agnostic tactile pretraining (masked, no sensor id) | Isolates explicit sensor-identity conditioning |
| Ablation-of-ours | CPC-SA without sensor adapter | Isolates cross-sensor conditioning contribution |
| Ablation-of-ours | CPC-SA with continuous latent of matched capacity (no discrete codebook) | Isolates codebook contribution from adapter contribution |

### Why this setup validates the claim

The central claim is that an explicit discrete primitive vocabulary, conditioned on sensor identity, enables recomposition of contact behaviors into sequences never seen in training. Composition success rate on held-out primitive sequences is the right metric because it is the only one that can rise without any new demonstrations; a monolithic policy can memorize tasks but cannot reorder primitives it never saw composed. TouchCompass tests the recomposition sub-claim directly: if its single aggregated interaction latent can match our success on held-out sequences, the discrete codebook buys nothing. OmniVTLA tests whether a strong vision-tactile-language model already supplies implicit compositional structure, and Adaptive Visuo-Tactile Fusion tests whether adaptive attention fusion alone suffices without explicit sensor conditioning. The VQ-skill-library-without-sensor-conditioning baseline and the sensor-agnostic tactile pretraining baseline isolate the two halves of the mechanism: the former has a discrete codebook but no sensor-identity variable, the latter has sensor-agnostic pretraining but no explicit conditioning or paired alignment, so any gap between them and full CPC-SA is attributable to the combination of per-behavior codebook plus explicit sensor-identity conditioning plus paired cross-sensor alignment. The ablation removing the sensor-conditioned adapter while keeping the codebook isolates the conditioning mechanism, and the continuous-latent ablation of matched capacity isolates the codebook from the adapter. The coverage and separability diagnostics (codebook utilization, confusion matrix, calibration-set coverage, out-of-coverage event fraction) are reported next to every success rate so that gains are tied to measured coverage rather than assumed sufficiency. Together these form a falsifiable test: the predicted gain must be concentrated on held-out sequences and cross-sensor transfers, not uniform across all conditions.

### Expected outcome and causal chain

**vs. TouchCompass** — On a case where a held-out sequence reorders two primitives seen only in a fixed order during training, TouchCompass produces a blended latent that drifts toward the training order because its interaction state aggregates live corrections into one monolithic vector with no symbol-level structure. Our method instead retrieves each primitive's codebook entry and composes them with task-specification weights, so the reordered sequence is executed as written. We expect a noticeable gap on held-out-sequence composition success but near parity on in-distribution sequences, where the monolithic latent is sufficient.

**vs. OmniVTLA** — On a case where a contact-rich task requires a precise transition from incipient slip to force-closure grasp, OmniVTLA produces a delayed or over-force response because its tactile encoder is trained for semantic alignment with language, not for separating fine-grained contact phases. Our method instead retrieves the slip and grasp primitives from separate per-behavior codebooks and weights them by progress, so the transition is explicit. We expect a clear advantage on tasks whose success depends on phase-boundary timing, with smaller differences on coarse contact tasks.

**vs. Adaptive Visuo-Tactile Fusion** — On a case where the same contact event is observed through a sensor not seen during policy training, Adaptive Visuo-Tactile Fusion produces degraded tactile features because its fusion weights are learned per-sensor without an explicit identity variable, so a new sensor physics regime shifts the feature distribution. Our method instead routes the tactile stream through a sensor-identity-conditioned adapter aligned on paired calibration events, preserving contact semantics across sensor physics. We expect a marked gap on cross-sensor transfer success while matching on the training sensor.

**vs. VQ skill library without sensor conditioning** — On a cross-sensor transfer case, the VQ skill library has the same discrete codebook but no sensor-identity variable, so a new sensor's tactile stream is quantized against codes built from a different sensor's physics and retrieval degrades. Our method conditions the adapter on the sensor identity, so the same contact event maps to the same codebook index across sensors. We expect the gap to appear only on cross-sensor transfer, with parity on the training sensor, which is the signature that sensor conditioning rather than the codebook is doing the work.

**vs. Sensor-agnostic tactile pretraining** — On a case where the same contact event is observed through two sensors, sensor-agnostic pretraining (masked reconstruction, no sensor id) produces features that are sensor-agnostic in the sense of being invariant to masking but not aligned across sensors, so the same event can land on different codebook indices. Our method adds an explicit sensor-identity embedding and a paired cross-sensor alignment loss, so the same event is pulled to the same index. We expect a gap on cross-sensor retrieval accuracy and transfer success, with parity on single-sensor in-distribution tasks.

### What would falsify this idea

If CPC-SA's advantage over TouchCompass and OmniVTLA is uniform across held-out and in-distribution sequences rather than concentrated on held-out recompositions, the codebook is not providing compositional structure and the central claim is wrong. Likewise, if the sensor-adapter ablation matches full CPC-SA on cross-sensor transfer, or if the continuous-latent ablation matches full CPC-SA on held-out composition, the mechanism we attribute the gain to is not doing the work; and if the calibration-set coverage diagnostic shows evaluation events largely outside the covered force/contact range, the transfer numbers reflect calibration coverage rather than cross-sensor invariance.

## References

1. Touch in the Loop: Hierarchical Visuo-Tactile World Action Models for Contact-Rich Manipulation
2. Adaptive Visuo-Tactile Fusion with Predictive Force Attention for Dexterous Manipulation
3. OmniVTLA: Vision-Tactile-Language-Action Models With Semantic-Aligned Tactile Sensing
4. Learning to Feel the Future: DreamTacVLA for Contact-Rich Manipulation
5. 3D-ViTac: Learning Fine-Grained Manipulation with Visuo-Tactile Sensing
6. Self-Supervised Visuo-Tactile Pretraining to Locate and Follow Garment Features
7. FoAR: Force-Aware Reactive Policy for Contact-Rich Robotic Manipulation
8. Sparsh: Self-supervised touch representations for vision-based tactile sensing
