# Instruction-Conditioned Cross-View Semantic Anchoring for Edge-Expert VLA

## Motivation

Decoupled single-token visual experts such as those in Edge-Expert VLA bypass the host vision-language model, so their compact camera tokens are never constrained to be semantically aligned with the language instruction or mutually consistent across views; OTTER achieves instruction-conditioned visual feature alignment only inside the host VLM and only for the main visual pathway. Across CoT-VLA, OTTER, Knowledge Insulation, and EE-VLA, no mechanism establishes an instruction-conditioned semantic consistency invariant over the full set of visual evidence tokens, so additional camera experts can contribute complementary geometry while remaining semantically unanchored and mutually contradictory.

## Key Insight

Projecting every decoupled expert token into the host VLM's frozen language-aligned embedding space and enforcing an instruction-conditioned cross-view agreement invariant during training makes the compact tokens behave as semantically consistent evidence for the same instruction rather than independent, ungrounded feature summaries.

## Method

**What it is.** We introduce ICVA (Instruction-Conditioned View Anchoring), a lightweight training-time module that takes each Edge-Expert VLA compact camera token, the host VLM's instruction embedding, and the host VLM's main-view visual token, and outputs a projected expert token plus an auxiliary anchoring loss; at inference the projected token replaces the raw expert token in the action-conditioning input with no extra latency-critical computation beyond one small projection.

**Load-bearing assumption (stated explicitly).** ICVA assumes that a single shared projection MLP can map each decoupled expert's compact token into the host VLM's frozen language-aligned embedding space such that cosine agreement with the frozen instruction embedding and with the frozen main-view token is a valid proxy for instruction-grounded, cross-view-consistent semantics, even though the expert tokens were never trained in that space and the anchors are frozen. This assumption is not free: Knowledge Insulation (E5/E11) shows that adding untrained continuous action-expert parameters to a pretrained VLM backbone can harm training speed and knowledge transfer unless the backbone is insulated, and EE-VLA's experts (E2/E7) are trained only through the action loss and bypass the VLM entirely, so their token geometry is shaped by control gradients rather than by the VLM's semantic manifold. OTTER (E4/E10) achieves text-aware alignment only inside the host VLM's own vision-language pathway with jointly pretrained frozen encoders, a property the decoupled experts lack. We therefore treat the frozen-anchor premise as a hypothesis to be verified, not a given, and add the calibration and diagnostic checks specified below inside the existing training procedure.

**How it works.**
```pseudocode
Inputs:
  e_k        # raw compact token from expert k, k = 1..K  (d_e)
  v_0        # host VLM main-view visual token (d_v)
  t          # host VLM text embedding of the instruction (d_t)
  W_p        # projection MLP: d_e -> d_v, shared across experts
             #   2-layer MLP, hidden=256, GeLU, LayerNorm after
  W_q        # linear map: d_t -> d_v, frozen
  tau        # temperature, 0.07
  lambda_c   # cross-view consistency weight, 0.1
  lambda_t   # instruction alignment weight, 0.1
  m_kl       # view-overlap gate in [0,1] for pair (k,l), estimated from
             #   cosine similarity of raw expert tokens e_k, e_l (threshold 0.5)
  Q_neg      # memory queue of 1024 past instruction embeddings for negatives

# 1. Shared-space projection (one shared MLP for all experts)
z_k = LayerNorm(W_p(e_k))                  # d_v, language-aligned space
z_0 = LayerNorm(v_0)                       # host main-view token, frozen
q   = LayerNorm(W_q(t))                    # linear map d_t -> d_v, frozen

# 2. Instruction-conditioned alignment: each expert token must be
#    closer to its own instruction than to a mismatched instruction.
#    Negatives are drawn from the in-batch instructions plus Q_neg.
L_inst = -log( exp(sim(z_k, q)/tau) /
               (exp(sim(z_k, q)/tau) + sum_{j in batch U Q_neg} exp(sim(z_k, q_j)/tau)) )
#    Diagnostic split: L_inst_hard uses only the 8 hardest negatives in the
#    batch; L_inst_rand uses random negatives. The gap L_inst_rand - L_inst_hard
#    is logged to separate batch discriminability from instruction grounding.

# 3. Cross-view consistency: expert tokens must agree with the host
#    main-view token and with each other, conditioned on the instruction
#    via a shared attention read-out over the instruction. The pairwise
#    term is gated by m_kl so legitimately disjoint views are not forced
#    into cosine agreement.
h = MultiHeadAttn(query=q, key=stack([z_0, z_1..z_K]), value=stack([z_0, z_1..z_K]))
L_view = mean_k (1 - cos(z_k, h)) + mean_{k<l} m_kl * (1 - cos(z_k, z_l))

# 4. Total auxiliary loss added to the host VLA training loss
L_aux = lambda_t * L_inst + lambda_c * L_view
L_total = L_vla_action + L_aux

# 5. Calibration / verification story (training-time diagnostics, no new
#    inference cost): every 500 steps, fit a linear probe from z_k (and
#    from raw e_k) to instruction-relevant object attributes on a held-out
#    calibration set of 512 examples, and log nearest-neighbor retrieval
#    accuracy of the true instruction embedding. These probes are reported
#    alongside task success to test the load-bearing assumption that z_k
#    lies in the host VLM's language-aligned manifold.

# Inference: replace e_k with z_k in the action-conditioning input;
# no contrastive batch, no attention read-out, no extra host-VLM pass.
```

**Why this design.** We chose a single shared projection MLP over per-expert projections because a shared map forces all camera tokens into one coordinate system, which is exactly what makes cross-view cosine agreement meaningful, accepting the cost that experts cannot specialize their embedding geometry. We chose a contrastive instruction objective over a regression-to-text objective because regression would collapse all tokens toward the instruction mean and destroy view-specific geometry, accepting the cost of requiring batch-level negatives; we add a memory queue of 1024 past instruction embeddings so negatives are not limited to the current batch. We chose a frozen host text embedding and frozen main-view token as anchors rather than jointly fine-tuning them because EE-VLA's efficiency claim depends on the host VLM's language pathway remaining intact, accepting the cost that anchors cannot adapt to the expert distribution; we explicitly flag this as the load-bearing assumption and verify it with linear probes on z_k versus raw e_k. We chose to apply the projected token at inference and drop the auxiliary heads entirely, rather than keeping a learned consistency scorer at test time, because the anchoring is a training-time invariant that should be internalized by the projection rather than enforced by an extra module. We gate the pairwise cosine term by an estimated view-overlap m_kl because disjoint complementary views should not be forced into agreement. This is not a variant of OTTER: OTTER performs text-aware visual feature selection inside the host VLM's own vision-language pathway, whereas ICVA operates entirely outside the host VLM on decoupled single-token experts and enforces a cross-view agreement invariant among them, which OTTER's architecture has no surface to express.

**Why it measures what we claim.** The contrastive quantity L_inst measures instruction-conditioned semantic alignment of an expert token because it assumes that a token whose embedding is closest to its own instruction among batch instructions carries instruction-relevant semantics; this assumption fails when two instructions in a batch are near-duplicates or when the expert token encodes mostly geometry, in which case L_inst reflects batch-discriminability rather than task grounding. We therefore log the gap between L_inst computed with random negatives and with the 8 hardest in-batch negatives, and a linear probe on z_k for instruction-relevant object attributes, to separate these effects. The pairwise cosine agreement term in L_view measures cross-view semantic consistency because it assumes that semantically aligned views of the same scene under one instruction should have high cosine similarity in the language-aligned space; this assumption fails when two cameras legitimately observe disjoint regions with no shared content, in which case the term penalizes correct complementary evidence, which is why the term is gated by m_kl estimated from raw expert-token similarity. The instruction-conditioned attention read-out h measures whether expert tokens are jointly interpretable under the instruction because it assumes that attention weights over the token set identify the instruction-relevant consensus; this assumption fails when the instruction is ambiguous, in which case h reflects an arbitrary weighted average rather than a semantic anchor.

## Contribution

(1) ICVA, a training-time instruction-conditioned cross-view anchoring module that projects decoupled single-token camera experts into the host VLM's frozen language-aligned embedding space and enforces both instruction contrastive alignment and cross-view agreement without adding inference-time host-VLM computation. (2) A design principle showing that decoupled expert tokens can be made semantically consistent with the host language pathway through a shared projection and an auxiliary invariant rather than by routing them through the host VLM, preserving EE-VLA's efficiency profile. (3) An auxiliary loss formulation with explicit failure-mode analysis of its proxy assumptions (batch discriminability, disjoint-view penalty, ambiguous-instruction averaging).

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | RoboCasa-GR1-Tabletop-Tasks | Five-camera manipulation with occlusions and complementary views. |
| Primary metric | Multi-view task success rate | Directly measures whether anchored tokens improve control. |
| Baseline | EE-VLA raw expert tokens | Isolates the effect of our projection alone. |
| Baseline | Conventional full multi-view VLA | Tests whether compact anchored tokens match dense processing. |
| Baseline | EE-VLA with shuffled-instruction training | Tests whether instruction conditioning is doing real work. |
| Ablation-of-ours | ICVA without L_view | Isolates cross-view consistency from instruction alignment. |
| Ablation-of-ours | ICVA without m_kl gating | Tests whether view-overlap gating prevents disjoint-view penalty. |
| Diagnostic | Linear probe on z_k vs. raw e_k for instruction-relevant object attributes (512-example calibration set) | Tests whether projected tokens lie in the language-aligned manifold. |
| Diagnostic | L_inst with random vs. 8 hardest in-batch negatives | Separates batch discriminability from instruction grounding. |

### Why this setup validates the claim

The central claim is that a compact expert token can be made instruction-grounded and cross-view coherent without expanding the host VLM's vision-language pathway, and that this yields better multi-view control than raw compact tokens. RoboCasa-GR1-Tabletop-Tasks is the right testbed because it is the benchmark where EE-VLA's five-camera compact tokens are already evaluated against full multi-view processing, so any gain is attributable to token quality rather than to extra views or extra compute. Comparing against raw EE-VLA isolates the projection's contribution; comparing against conventional full multi-view processing tests whether anchored single tokens can recover the complementary evidence that dense processing gets for free. The shuffled-instruction baseline is the key falsification control: if ICVA's gain survives when the instruction signal is destroyed, the mechanism is not instruction conditioning but generic regularization. The no-L_view and no-m_kl ablations separate the two loss terms and test whether the overlap gate prevents the disjoint-view failure mode. The linear-probe and hard-vs-random-negative diagnostics directly test the load-bearing assumption that z_k lies in the host VLM's language-aligned manifold and that L_inst reflects grounding rather than batch discriminability. Success rate is the right primary metric because the claim is about control outcomes, not about the auxiliary losses themselves.

### Expected outcome and causal chain

**vs. EE-VLA raw expert tokens** — On a case where the instruction names a target among visually similar objects and the relevant camera is partially occluded, the baseline produces an action conditioned on a raw expert token whose geometry is not tied to the instruction, because each expert token is trained only through the action loss and never required to be instruction-discriminative. Our method instead projects the token into the language-aligned space and pulls it toward its own instruction via L_inst, so the token that reaches the action head carries instruction-relevant semantics. We expect a noticeable success-rate gap concentrated on instruction-sensitive, occlusion-heavy tasks, with near-parity on tasks where the target is unambiguous from the main view alone. The linear probe on z_k should exceed the probe on raw e_k, and the gap should correlate with the success-rate gap.

**vs. Conventional full multi-view VLA** — On a case where two cameras see disjoint but complementary regions of the workspace, the baseline succeeds because it feeds all visual tokens into the host VLM, at substantially higher encoding and inference cost. Our method instead relies on one compact anchored token per expert, so it should approach the baseline's success rate on complementary-view tasks while retaining EE-VLA's efficiency, because the projection plus L_view forces each expert token to be jointly interpretable with the main view under the instruction. We expect parity or a small deficit on the hardest multi-view tasks and clear efficiency advantage, with the gap narrowing as K grows. The no-m_kl ablation should show a larger deficit on disjoint-view tasks, confirming the gate's role.

**vs. EE-VLA with shuffled-instruction training** — On a case where the instruction is the only disambiguating signal, the shuffled baseline produces actions that ignore the instruction because its expert tokens are never contrasted against mismatched instructions. Our method instead uses batch negatives in L_inst, so the token embedding is pushed away from other instructions in the batch. We expect ICVA's gain over raw EE-VLA to shrink sharply under instruction shuffling; if it does not, the gain is not instruction grounding. The hard-vs-random-negative diagnostic should show a larger L_inst gap for ICVA than for the shuffled baseline, confirming that the contrastive signal is instruction-specific.

### What would falsify this idea

If ICVA's success-rate gain over raw EE-VLA is uniform across instruction-sensitive and instruction-insensitive task subsets, or if the shuffled-instruction baseline matches ICVA, then the claimed instruction-conditioned anchoring mechanism is not what produces the improvement. Likewise, if removing L_view changes nothing while the full method still gains, the cross-view consistency claim is unsupported; if the linear probe on z_k does not exceed raw e_k, the load-bearing manifold assumption is false.

## References

1. Edge-Expert VLA: Efficient Multi-View Integration for Vision-Language-Action Models
