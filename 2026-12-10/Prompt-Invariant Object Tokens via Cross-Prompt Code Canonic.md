# Prompt-Invariant Object Tokens via Cross-Prompt Code Canonicalization

## Motivation

SAMTok-v2 maps point, box, and mask prompts into a shared two-token representation, but this sharing is only an architectural hope: nothing in its training objective forces the code assigned to an object to be identical across prompt modalities, so the tokenizer can silently learn modality-specific codes that happen to share a vocabulary. The same structural gap recurs across the grounding-and-segmentation tree — GeoPixel and ReasonGrounder likewise fuse heterogeneous prompt/feature modalities (RS masks, SAM masks, CLIP embeddings) into shared spaces without an invariance constraint, assuming that co-embedding yields a canonical object identity. This meta-level pattern leaves every downstream consumer (region captioning, dense grounded captioning, mask generation) exposed to prompt-dependent object tokens whose identity shifts with the prompt modality rather than with the object.

## Key Insight

Prompt-modality invariance of object identity is a property of the code partition, not of the encoder's shared weights, so it can be enforced as an equivalence constraint on the discrete code space itself rather than hoped for from co-training.

## Method

**What it is.** PICTO (Prompt-Invariant Code Canonicalization for Object Tokens) augments SAMTok-v2's flexible-prompt tokenizer with an explicit cross-prompt invariance objective. Input: an image plus, for each object, a set of prompt modalities {point, box, mask}. Output: a single canonical two-token code per object, plus a canonicalization head that maps any single prompt's code to that canonical code.

**Load-bearing assumption (stated explicitly).** PICTO assumes that the canonical code derived from the mask prompt is a faithful, prompt-independent identity for each object. This assumption is load-bearing: the hard equality and CE losses train point and box codes to match the mask code, so if the mask code is noisy (e.g., under partial occlusion or eroded boundaries), the invariance objective collapses all modalities onto mask-annotation idiosyncrasies rather than object identity. To mitigate this, we replace the fixed mask reference with a consensus code computed over all three prompt codes, and we weight the invariance losses by a mask-uncertainty score so that low-quality masks do not dominate the target. The primary metric (cross-prompt code agreement rate) is reported against this consensus code, not against the mask code.

**How it works.**

```pseudocode
# Per training step, for each annotated object o in image I:
P_o = {point_prompt, box_prompt, mask_prompt}          # all three modalities
codes = {}
hidden = {}
for p in P_o:
    h_p = FlexiblePromptTokenizer(I, p)                # SAMTok-v2 encoder -> 2-token logits
    hidden[p] = h_p
    codes[p] = argmax_quantize(h_p)                    # hard codes c_p in V^2

# (0) Consensus canonical code (replaces fixed mask reference)
# Compute pairwise Hamming distances between the three codes.
# Select the medoid code (the code with minimal sum of distances to the other two).
# If all three codes are distinct, use the mask code as tie-breaker.
c_star_o = medoid(codes[point], codes[box], codes[mask])

# (0b) Mask-uncertainty weight w_o in [0,1]
# w_o = 1 - min(1, boundary_uncertainty(mask_prompt) / tau_mask)
# where boundary_uncertainty = fraction of boundary pixels with predicted IoU < 0.5
# from a frozen SAM mask-quality predictor; tau_mask = 0.3.
w_o = 1 - min(1, boundary_uncertainty(mask_prompt) / 0.3)

# (1) Hard quantization sharing: penalize codes that differ from consensus
L_share = w_o * sum_{p in P_o} 1[codes[p] != c_star_o]   # discrete equality penalty

# (2) Soft consistency in code space (contrastive over vocabulary)
L_cons = w_o * sum_{p in P_o} CE( softmax(h_p / tau), onehot(c_star_o) )   # tau = 0.1

# (3) Canonicalization head: any modality -> consensus code
for p in P_o:
    g_p = CanonicalHead(h_p)                           # 2-layer MLP, 256 hidden, GeLU
    L_canon += w_o * CE( softmax(g_p / tau), onehot(c_star_o) )

# (4) Downstream task losses from SAMTok-v2 retained (segmentation, captioning, VQA)
L_total = L_task + lambda_share * L_share + lambda_cons * L_cons + lambda_canon * L_canon
# lambda_share = 1.0, lambda_cons = 0.5, lambda_canon = 0.5
# L_share surrogate: straight-through Gumbel-softmax with temperature annealed from 1.0 to 0.1 over first 10K steps.
```

**Why this design.** We chose a *hard* discrete equality penalty over a purely soft contrastive loss because the failure we target is a partition-level failure — two prompts landing in different vocabulary cells — and a soft loss can drive logits close while leaving the argmax codes distinct, accepting the cost that the discrete term is non-differentiable and must be applied as a straight-through / REINFORCE-style surrogate. We chose a consensus code (medoid over the three prompt codes) rather than a fixed mask reference because the mask prompt is not always the most reliable (partial occlusion, eroded boundaries), accepting the cost that the consensus can be pulled by a noisy point or box prompt when the mask is also uncertain; the mask-uncertainty weight w_o down-weights such objects. We chose a separate canonicalization head over directly tying encoder weights across modalities because tying weights does not guarantee output-code identity when the input distributions differ, accepting the cost of an extra small module that must itself be trained. A domain expert would not describe this as a variant of SAMTok-v2: SAMTok-v2's objective never contains a term that references two prompt modalities for the same object simultaneously, whereas PICTO's core signal is exactly that cross-modal pairing.

**Why this measures what we claim.** `L_share` (hard code inequality count against the consensus code) measures *prompt-modality invariance of object identity* because it assumes that the consensus code is a faithful reference for the object's identity and that the mask-uncertainty weight correctly down-weights ambiguous masks; this assumption fails when all three prompts are noisy (e.g., severe occlusion), in which case the metric reflects consensus noise rather than invariance. `L_cons` (softmax CE toward the consensus code) measures *code-space proximity under prompt change* because it assumes that a peaked softmax over the vocabulary is a valid proxy for discrete code agreement; this assumption fails during early training when logits are flat, in which case the loss reflects calibration rather than identity agreement. `L_canon` (canonical head CE) measures *the existence of a modality-agnostic mapping to one code* because it assumes the canonical head can recover the consensus code from any modality's hidden state; this assumption fails when a modality's hidden state has discarded object-specific information, in which case the head reflects information loss rather than canonicalizability.

## Contribution

(1) A cross-prompt invariance objective for flexible-prompt object tokenizers, combining a hard discrete code-equality penalty, a soft code-space consistency loss, and a canonicalization head that maps any prompt modality to a shared two-token code. (2) A design principle: object-token identity should be enforced as an equivalence constraint on the discrete code partition, not left to emerge from shared encoder weights. (3) An evaluation protocol that measures prompt-modality invariance of object tokens directly (code agreement rate across point/box/mask prompts) alongside downstream segmentation and region-captioning metrics.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | DenseWorld-v2 / SA-1B object-prompt triples (fixed subset: 500K SA-1B images) | Provides point, box, mask per object; subset controls compute |
| Primary metric | Cross-prompt code agreement rate (against consensus code) | Directly measures prompt invariance of identity |
| Secondary metric | Downstream mask generation mIoU and dense grounded captioning CIDEr on DenseWorld-v2 val | Links code agreement to downstream performance |
| Diagnostic metric | Near-tie disagreement rate: fraction of objects where soft-only argmax differs from consensus despite CE < 0.1 | Tests whether hard penalty is needed |
| Baseline | Original SAMTok (mask-only) | Isolates value of flexible-prompt tokenizer |
| Baseline | SAMTok-v2 (flexible prompt, no invariance loss) | Isolates the cross-prompt pairing signal |
| Baseline | SAMTok-v2 + soft-only consistency | Tests whether hard partition penalty is needed |
| Ablation-of-ours | PICTO without canonicalization head | Tests necessity of modality-agnostic mapping |
| Ablation-of-ours | PICTO with fixed mask reference (no consensus, no uncertainty weight) | Tests the load-bearing assumption repair |

### Why this setup validates the claim

The central claim is that SAMTok-v2's tokenizer maps the same object to different two-token codes depending on which prompt modality is supplied, and that an explicit cross-prompt pairing objective collapses those codes onto one canonical identity. The setup isolates that claim at three levels. Original SAMTok tests the lower bound: with mask-only inputs it cannot even express a cross-prompt disagreement, so any gain over it is attributable to prompt flexibility rather than invariance. SAMTok-v2 without our losses is the decisive comparison, because it already has the flexible-prompt tokenizer and dense data but never sees two modalities for the same object in one objective — so a gap between it and PICTO on code agreement isolates exactly the pairing signal we add. The soft-only baseline tests our design argument that a differentiable consistency loss alone leaves argmax codes distinct; if soft-only matches PICTO, our hard-partition rationale is wrong. The canonicalization-head ablation tests whether the head adds anything beyond the shared-code training pressure. The fixed-mask-reference ablation tests whether the consensus code and uncertainty weighting are necessary to avoid collapsing onto mask-annotation noise. Cross-prompt code agreement rate is the right primary metric because it is the quantity the losses are defined on and the quantity downstream segmentation inherits; a method that improves downstream mIoU without moving agreement would be exploiting a confound rather than demonstrating invariance. The secondary downstream metrics (mask mIoU, captioning CIDEr) anchor the significance claim by showing that prompt-dependent codes cause measurable degradation.

### Expected outcome and causal chain

**vs. Original SAMTok (mask-only)** — On an object whose mask prompt is slightly eroded at the boundary, the baseline produces a code that is self-consistent but unavailable under point or box prompting, because it has no mechanism to accept or align non-mask prompts at all. Our method instead produces one canonical code reachable from all three modalities because the flexible tokenizer plus the shared-code objective forces the point and box hidden states toward the consensus reference. We expect a large agreement gap on objects with noisy masks and near-parity on clean, large, unoccluded objects, since the baseline's single-modality consistency is already near-perfect there.

**vs. SAMTok-v2 (no invariance loss)** — On a small object where the point prompt lands a few pixels off-center and the box prompt is tight, the baseline produces two different vocabulary cells for the same object because its objective never pairs the two prompts, so nothing penalizes the partition disagreement. Our method instead drives both hidden states toward the consensus code via L_share and L_cons, so we expect agreement to rise most sharply on small and partially occluded objects — the subset where prompt-modality disagreement is largest — while staying flat on large centered objects where the baseline already agrees.

**vs. SAMTok-v2 + soft-only consistency** — On an object where the point and mask logits are close but the argmax still differs, the soft-only baseline produces distinct codes because a peaked softmax can be driven near the reference while the discrete argmax stays in a neighboring cell. Our method instead applies the hard equality penalty that directly targets the partition boundary, so we expect the gap to appear specifically as a residual disagreement rate on near-tie objects, with both methods matching on objects where logits are far apart. The near-tie diagnostic reports the fraction of such objects where soft-only argmax differs from consensus despite low CE.

**vs. PICTO with fixed mask reference** — On objects with partially occluded or eroded masks, the fixed-mask-reference variant will show higher agreement with the mask code but lower agreement with the consensus code, because it trains point and box codes to reproduce mask noise. Our method with consensus code and uncertainty weighting will show higher agreement against the consensus code and better downstream mIoU on occluded objects, confirming that the load-bearing assumption repair is effective.

### What would falsify this idea

If PICTO's agreement gain over SAMTok-v2 is uniform across object size and occlusion subsets rather than concentrated on the small, occluded, and noisy-mask objects where prompt-modality disagreement is predicted to be largest, the cross-prompt pairing mechanism is not what is driving the improvement. Equally, if the soft-only baseline matches PICTO on residual near-tie disagreement, the hard discrete penalty is unnecessary and the design rationale collapses. Additionally, if the fixed-mask-reference ablation matches PICTO on downstream mIoU for occluded objects, the consensus code and uncertainty weighting are unnecessary and the load-bearing assumption is not a practical bottleneck.

## References

1. SAMTok-v2: A Flexible-Prompt Object Tokenizer with Dense Grounded Data at Scale
