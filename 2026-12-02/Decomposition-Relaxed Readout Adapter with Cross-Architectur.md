# Decomposition-Relaxed Readout Adapter with Cross-Architecture Invariance for Latent Visual Reasoning

## Motivation

LIFE-VLR diagnoses a readout bottleneck — task information is retained in latent visual reasoning states but underutilized for answer prediction — yet its repair (visually aligned layer selection + staged curriculum) is trained and validated only within the LVR and M frameworks that already assume a fixed formation→evolution→readout lifecycle. The structural problem is meta-level: every latent-reasoning architecture exposes a different state surface (which layer, which step, which subspace), so any readout fix conditioned on one lifecycle decomposition cannot transfer, and readout preservation of task information remains untested as a property across heterogeneous state sources. This is the recurring forest-level gap: the readout stage is the shared residual bottleneck, but it is being repaired per-tree rather than probed architecture-agnostically.

## Key Insight

Task information preserved in latent states is recoverable by a single readout adapter if and only if the adapter's output distribution is invariant to which architecture's state surface produced the input, which can be enforced as a cross-architecture invariance constraint rather than assumed from a fixed three-stage lifecycle.

## Method

**What it is.** DRRA (Decomposition-Relaxed Readout Adapter) is a small meta-trained readout head that takes as input a *state collection* — a set of latent vectors harvested from an arbitrary frozen latent-reasoning architecture at every (layer, step) it exposes — and outputs an answer distribution, without requiring the architecture to declare which vectors are 'formation', 'evolution', or 'readout'. It is trained across a pool of heterogeneous latent-reasoning backbones simultaneously, with a cross-architecture invariance objective that forces the adapter's answer distribution to be stable when the same task is answered from different backbones' state collections.

**Load-bearing assumption (stated explicitly).** DRRA assumes that two heterogeneous frozen latent-reasoning backbones that answer the same task correctly expose state collections containing a common task-relevant sufficient statistic, so that a single permutation-invariant pooler plus an invariance/alignment loss can map them to the same point in a shared z-space without any stage or layer labels. This assumption is verified per backbone before that backbone is allowed to contribute to the invariance and alignment losses (Phase 0 below); backbones whose state collections do not linearly decode the task answer are excluded from L_invar and L_align rather than forced together.

**How it works.**

```pseudocode
# Frozen backbones B_1..B_K (heterogeneous latent-reasoning architectures)
# Task set T; each task t has input x_t, answer y_t, and a task-cluster id c_t

Input: state collector S(B_k, x) -> {h_{l,s} : l in layers_k, s in steps_k}
       (all latent vectors the backbone exposes; no stage labels)

Phase 0 - Per-backbone sufficiency gate (run once, before meta-training):
  for each backbone B_k:
    fit a linear probe W_k (logistic regression, L2=1e-3) on {Pool_init(S(B_k, x_t)) -> y_t}
    over a calibration split of 512 tasks drawn from T (stratified by task-cluster c_t)
    record probe accuracy a_k on a held-out 256-task split
    gate_k = 1 if a_k >= tau_gate else 0   # tau_gate = 0.70 of the backbone's own readout accuracy
  # Only backbones with gate_k = 1 contribute to L_invar and L_align in Phase 3.
  # All backbones (gated or not) still contribute to L_task.

Phase 1 - Decomposition-relaxed pooling:
  for each (B_k, x_t):
    H = S(B_k, x_t)                       # variable-size set
    z = SetTransformerPool(H; d=256, 4 heads, 2 blocks)  # permutation-invariant
    # no layer/step index is fed to the pooler; only vector content

Phase 2 - Task readout:
  logits = MLP(z; hidden=512, dropout=0.1)   # answer distribution p(y | z)

Phase 3 - Cross-architecture invariance training (meta-objective):
  for each task t, sample two backbones B_a, B_b != a with gate_a = gate_b = 1:
    z_a = Pool(S(B_a, x_t));  z_b = Pool(S(B_b, x_t))
    L_task   = CE(logits(z_a), y_t) + CE(logits(z_b), y_t)
    L_invar  = || softmax(logits(z_a)/T) - softmax(logits(z_b)/T) ||_2^2   # T=2.0
    L_align  = || z_a - z_b ||_2^2          # representation-level anchor
    L = L_task + lambda_invar * L_invar + lambda_align * L_align
        # lambda_invar = 1.0, lambda_align = 0.1
  update Pool, MLP only (backbones frozen)

Phase 4 - Readout-closure probe at test time:
  given a NEW backbone B_new (unseen during meta-training):
    z = Pool(S(B_new, x));  y_hat = argmax logits(z)
  # closure score: accuracy on held-out tasks vs. the backbone's own readout
```

**Why this design.** We chose a permutation-invariant SetTransformer pooler over a stage-indexed concatenation because the whole point is to *not* assume the formation/evolution/readout decomposition that LIFE-VLR relies on — accepting the cost that the pooler must learn which state vectors matter purely from content, which needs more meta-training tasks than a stage-aware head would. We chose a cross-architecture invariance loss over per-architecture fine-tuning because the motivation-level claim is that readout preservation is an architecture-agnostic property; per-architecture tuning would re-validate the bottleneck inside each tree, accepting the cost that the adapter is trained once and frozen for new backbones rather than adapted to each. We chose a frozen-backbone adapter over end-to-end retraining because we want to *test* whether task information is already present in the state surface (the LIFE-VLR finding) rather than re-inject it through the backbone, accepting the cost that if the backbone's states genuinely lack task information the adapter cannot manufacture it — which is exactly the falsification condition. A domain expert would not describe this as a variant of LIFE-VLR's staged curriculum: LIFE-VLR trains a readout stage *within* LVR and M using their own lifecycle labels, whereas DRRA never sees stage labels and is meta-trained across architectures with an invariance constraint that LIFE-VLR does not have; nor is it a retrieval scheme, because the pooler is trained to *produce a shared representation space* in which two backbones' state collections for the same task map to the same point — a coupling between backbones that nearest-neighbor retrieval over a descriptor library does not establish. The Phase 0 sufficiency gate is a calibration step inside this design, not a new mechanism: it uses the same pooler and the same task labels to verify that a backbone's state collection linearly decodes the answer before that backbone is allowed to constrain the shared space, so L_invar and L_align are computed only on backbones for which the shared-sufficient-statistic assumption is empirically supported.

**Why it measures what we claim.** The cross-architecture invariance loss L_invar measures *readout preservation as an architecture-agnostic property* because it assumes that two backbones solving the same task with the same answer have state collections that contain the same task-relevant sufficient statistic; this assumption fails when one backbone's states encode task information in a form the other's do not (e.g., a spatial-reasoning backbone vs. an OCR backbone on a math task), in which case L_invar reflects representational mismatch rather than a failure of readout preservation — which is why Phase 0 gates each backbone on linear decodability (probe accuracy a_k >= tau_gate) before it enters L_invar, and why a control reports L_invar on task pairs where both backbones are known to succeed, separating mismatch from preservation failure. The closure score (Phase 4 accuracy on an unseen backbone vs. that backbone's own readout) measures *whether the bottleneck is closed for a new architecture* because it assumes the held-out backbone's own readout is a fair reference ceiling; this assumption fails when the backbone's native readout is itself under-trained, in which case closure score reflects adapter quality relative to a weak reference rather than absolute readout preservation. The representation alignment term L_align measures *that the pooled state is a shared sufficient statistic* because it assumes Euclidean proximity in z-space corresponds to task-relevant equivalence; this fails when two backbones' task-relevant subspaces are rotated relative to each other, in which case L_align penalizes a rotation that does not harm readout — which is why it is down-weighted (0.1) relative to L_invar and why L_align is computed only over gated backbones.

## Contribution

['A decomposition-relaxed readout adapter (DRRA) that consumes variable-size latent-state collections from any frozen latent-reasoning backbone without stage labels, trained with a cross-architecture invariance objective so readout preservation is enforced as a property rather than assumed from a fixed lifecycle.', "A readout-closure probe protocol that evaluates on backbones unseen during meta-training, turning 'is task information preserved in latent states?' into a transferable, falsifiable measurement across heterogeneous architectures rather than a per-framework re-validation.", 'An empirical characterization of which state surfaces (early vs. late layers, single vs. multi-step) the adapter relies on when stage labels are removed, isolating whether the LIFE-VLR readout bottleneck is architecture-specific or a general property of latent visual reasoning.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Nine-benchmark latent-reasoning suite (LIFE-VLR set) | Matches prior lifecycle analysis for comparability |
| Primary metric | Closure score: DRRA accuracy vs. backbone's own readout | Directly measures whether bottleneck is closed |
| Baseline (source) | LIFE-VLR unified training procedure | Tests whether stage labels are actually necessary |
| Baseline (naive) | Final-layer-only linear readout | Tests whether pooling the full state set matters |
| Baseline (retrieval) | Nearest-neighbor over pooled descriptors | Tests whether learned shared space beats retrieval |
| Ablation-of-ours | DRRA without L_invar (λ_invar=0) | Isolates cross-architecture invariance contribution |
| Ablation-of-ours | DRRA without Phase 0 gate (all backbones enter L_invar) | Tests whether sufficiency gating is necessary |
| Diagnostic | Per-backbone linear probe accuracy a_k (Phase 0) | Grounds the recoverability assumption in measurement |
| Control | L_invar on task pairs where both backbones succeed | Separates representational mismatch from preservation failure |

### Why this setup validates the claim

The central claim is that readout preservation is an architecture-agnostic property recoverable from an unlabeled state surface, so the design must separate three sub-claims. LIFE-VLR's staged curriculum tests whether explicit formation/evolution/readout labels are required: if DRRA, which never sees those labels, matches or exceeds it, the decomposition assumption is unnecessary rather than merely untested. The final-layer-only linear readout tests whether the full state collection carries information the default final layer discards, which is the LIFE-VLR formation finding restated as a falsifiable baseline. The retrieval baseline tests whether a learned shared representation space is doing real work beyond descriptor matching. The λ_invar=0 ablation is the sharpest test: if removing the cross-architecture invariance term leaves closure score unchanged, then the invariance constraint — the method's distinctive mechanism — is not what produces the effect. The Phase 0 diagnostic (per-backbone linear probe accuracy a_k on a 512-task calibration split, evaluated on a 256-task held-out split) grounds the load-bearing assumption in measurement: a backbone is admitted to L_invar/L_align only if a_k ≥ 0.70 of its own readout accuracy, so the shared-sufficient-statistic premise is verified per backbone rather than assumed from LIFE-VLR. The no-gate ablation tests whether this gating matters: if removing the gate leaves closure score unchanged, the sufficiency check is unnecessary; if it degrades closure score, the gate is doing the work of excluding backbones whose states encode task information in a form the other lacks. The control reporting L_invar on task pairs where both backbones are known to succeed separates representational mismatch from preservation failure: if L_invar is already high on those pairs, the invariance term is misreading mismatch as readout failure. Closure score is the right primary metric because it normalizes against each backbone's own readout, so gains cannot be an artifact of a weak reference, and it is measured on held-out backbones unseen during meta-training, which is precisely the generalization the architecture-agnostic claim asserts.

### Expected outcome and causal chain

**vs. LIFE-VLR unified training** — On a case requiring fine-grained spatial grounding, LIFE-VLR's readout stage, trained within a single framework's lifecycle labels, inherits that framework's visual-recovery bottleneck: it reads out from a stage the backbone designated as readout, which may not be the layer retaining strongest visual alignment. Because it trusts the stage index, it cannot exploit earlier visually-aligned states. DRRA instead pools all exposed vectors by content and lets the SetTransformer weight earlier visually-aligned states without any stage prior. We expect DRRA to show a clear closure-score advantage concentrated on spatial and fine-grained-cue subsets, with near-parity on perception-light subsets.

**vs. Final-layer-only linear readout** — On a case where task-relevant information is present in mid-stack states but diluted by the final layer, the linear readout produces a confident but wrong answer because it is restricted to the default final-layer source that LIFE-VLR identified as suboptimal. DRRA's permutation-invariant pooler can attend to the earlier layers directly, so we expect a visible accuracy gap on tasks whose answer depends on fine visual detail, and roughly parity on tasks solvable from coarse semantics.

**vs. Nearest-neighbor retrieval over pooled descriptors** — On a case where two backbones encode the same task in rotated task-relevant subspaces, retrieval matches against a descriptor library built from one backbone's geometry and returns a neighbor from the wrong region, because nearest-neighbor has no mechanism to couple backbones. DRRA's invariance and alignment losses explicitly pull the two backbones' pooled states together, so we expect the retrieval baseline to degrade most on the cross-backbone closure setting and DRRA to hold its accuracy there — a gap that widens as backbone heterogeneity increases.

**vs. DRRA without Phase 0 gate (all backbones enter L_invar)** — On a case where a spatial-reasoning backbone and an OCR backbone are paired on a math task, the ungated model forces their state collections together even though the OCR backbone's states do not linearly decode the answer (a_k below tau_gate), so L_invar reflects representational mismatch and the pooled z-space is distorted for both. The gated DRRA excludes that backbone from L_invar/L_align while still training it on L_task, so we expect the gated model to show higher closure score on heterogeneous backbone pairs, with the gap largest on task-cluster pairs where the Phase 0 probe accuracy differs most between the two backbones.

### What would falsify this idea

The idea would be falsified if DRRA's gain over the final-layer-only readout is uniform across all subsets rather than concentrated where the predicted formation-stage information loss occurs, or if removing L_invar (λ_invar=0) leaves closure score on unseen heterogeneous backbones statistically indistinguishable from the full model — either pattern would show the invariance mechanism is not what closes the bottleneck. It would also be falsified if the Phase 0 gate admits backbones whose linear probe accuracy a_k is below tau_gate yet the gated and ungated models show identical closure scores, which would show the sufficiency check is not doing the work of excluding mismatched backbones.

## References

1. LIFE-VLR: Revisiting Formation, Evolution, and Readout in Visual Latent Reasoning
