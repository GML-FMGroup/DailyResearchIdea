# Merge/Split-Aware Canonical Coordinates for Persistent Identity in Generative World Renderers

## Motivation

Generative world renderers such as MemoRenderer key canonical coordinate maps (CCMs) and memory-bank entries to fixed instance IDs, so once two objects merge, split, or are destroyed, the renderer can no longer retrieve the correct historical appearance for the resulting entity. The same unexamined assumption of stable, enumerable instance identity underlies Unbounded's single-character IP-Adapter, which has no mechanism for identity continuity when the character is absorbed into or composed with another object. This shared residual gap is structural: both branches treat composition as an appearance problem rather than as a change of identity that must be tracked in the memory index.

## Key Insight

Compositional identity continuity can be made a first-class, indexable property by re-parameterizing CCMs through a merge/split-aware continuity operator that maps pre- and post-composition surfaces into a shared canonical frame, so that retrieval by compositional identity is invariant to topological change rather than requiring a fixed instance key.

## Method

**What it is.** We introduce CIC (Compositional Identity Continuity), a drop-in extension to MemoRenderer's memory bank. Its inputs are engine-provided instance maps and surface correspondences (WCMs/CCMs) at each chunk, plus the current memory bank; its output is a set of merge/split-aware identity records whose canonical coordinates are re-parameterized so that historical patches remain retrievable after objects compose.

**Load-bearing assumption (stated explicitly).** The method assumes that surviving surface correspondences between pre- and post-composition instances can be aligned by a single 2D similarity transform (least-squares/RANSAC) whose residual r is a sufficient statistic for 'same physical surface', so that a canonical hash of (parent_ids, event_type, F) uniquely and stably identifies the composed entity's historical patches. This assumption is load-bearing: if it fails, the residual-gated fallback routes composition cases back to parent-key lookup, collapsing CIC to the MemoRenderer baseline. We therefore (i) replace the raw fitted transform F in the identity key with a quantized, robust correspondence signature so that re-detections of the same event hash identically, and (ii) add a calibration experiment (see experiment section) that directly tests the sufficiency of r as an identity signal against engine ground-truth provenance.

**How it works.**

```pseudocode
# Per chunk t, given engine instance map I_t and surface correspondences C_t
# (WCMs + instance-level CCMs), and existing memory bank M_{t-1}:

1. DETECT COMPOSITION EVENTS
   For each pair of instances (a, b) in I_t with shared boundary of length > tau_b (tau_b = 8 px):
       mark candidate merge (a,b) -> c
   For each instance a in I_{t-1} whose surface splits into {b1..bk} in I_t
       with each fragment area > tau_a (tau_a = 0.05 * area(a)):
       mark candidate split a -> {b1..bk}
   Destroyed instances = present in I_{t-1}, absent in I_t, not in any merge/split.

2. CONTINUITY OPERATOR (shared canonical frame)
   For each composition event, solve for a shared canonical frame F:
       - For merge (a,b)->c: fit a 2D similarity transform T_a: CCM_a -> CCM_c and
         T_b: CCM_b -> CCM_c by least-squares on surviving surface correspondences
         (RANSAC, inlier threshold 2 px, max 1000 iterations, confidence 0.99); record residual r_ab.
       - For split a->{b1..bk}: fit T_bi: CCM_a -> CCM_bi jointly with a shared
         origin; record per-fragment residual r_bi.
   Store F = (T_a, T_b, r_ab) or (T_bi, r_bi) as the continuity record.
   Additionally, compute a correspondence signature S = (n_inliers, quantized mean residual
   q(r) with q(r) = round(r / 0.5 px) * 0.5 px, quantized scale s_q = round(log2(scale) * 4) / 4,
   quantized rotation theta_q = round(theta / (pi/36)) * (pi/36)) for use in the identity key.

3. IDENTITY RECORD CONSTRUCTION
   New identity key = canonical hash of (parent_ids, event_type, S) — NOT the engine instance ID
   and NOT the raw floating-point F. For merges, key = H(sort(a,b), 'merge', S); for splits,
   key = H(a, 'split', S). Destroyed instances get a tombstone key that keeps
   their memory entries retrievable by parent lookup.

4. MEMORY BANK UPDATE (deduplication by compositional identity)
   For each new identity key k:
       if k exists in M_{t-1}: append new patches to its key-value entry
       else: create entry with key k, value = patches from parents mapped through F
   Deduplicate patches whose mapped CCM coordinates overlap > tau_o (tau_o = 0.9).

5. RETRIEVAL FOR RENDERING
   For each surface point in the new chunk, compute its compositional identity
   key via the current continuity record, then retrieve patches from M by that key.
   Fallback to parent-key lookup when residual r > tau_r (tau_r = 3 px).
```

**Why this design.** We chose an explicit geometric continuity operator over a learned identity classifier because the engine already provides exact surface correspondences (WCMs/CCMs), so the composition event is a solvable alignment problem rather than a recognition problem; the cost is that the operator fails when surfaces do not survive composition (e.g., complete occlusion), which we handle via tombstone keys rather than pretending identity persists. We chose a canonical hash of (parents, event, quantized correspondence signature S) over a learned embedding for the identity key because it makes deduplication exact and auditable, accepting that near-duplicate events with different residuals produce separate keys; the quantization of S (0.5 px residual bins, 1/4-octave scale bins, 5-degree rotation bins) is chosen to consolidate re-detections of the same physical event while keeping distinct events separate. We chose residual-gated fallback to parent lookup over unconditional trust in the continuity record because a bad alignment would otherwise poison the memory bank; the cost is extra retrieval calls when composition is ambiguous. A domain expert would not describe this as a variant of MemoRenderer's instance-based memory bank, because the bank's key is no longer an engine instance ID but a compositional identity derived from a continuity operator — a structural change to the index, not an added module.

**Why this measures what we claim.** The continuity residual r measures identity continuity because the assumption is that surviving surface correspondences under a similarity transform are a sufficient statistic for the same physical surface; this assumption fails when a surface is stretched non-rigidly during composition (e.g., fluid merging), in which case r reflects geometric deformation rather than identity break. The compositional identity key measures merge/split-aware identity because the assumption is that the canonical hash of (parent set, event type, quantized correspondence signature S) uniquely determines which historical patches belong to the composed entity; this assumption fails when two distinct composition events yield the same hash (collision), in which case the key reflects a spurious identity link. The deduplication overlap threshold tau_o measures memory consistency because the assumption is that overlapping mapped CCM coordinates indicate redundant observations; this assumption fails when two genuinely different surfaces project to the same canonical coordinates, in which case deduplication reflects accidental co-location rather than redundancy. The retrieval accuracy metric (fraction of surface points whose retrieved patch matches engine ground-truth provenance) measures correct historical-patch retrieval because the assumption is that engine provenance labels the true source patch for each surface point; this assumption fails when provenance is ambiguous (e.g., patches from multiple parents overlap), in which case retrieval accuracy reflects provenance ambiguity rather than retrieval failure.

## Contribution

['A merge/split-aware continuity operator that re-parameterizes instance-level CCMs into a shared canonical frame under topological change, turning compositional identity into an indexable quantity.', "A compositional identity key and memory-bank deduplication scheme that is invariant to object merging, splitting, and destruction, replacing MemoRenderer's fixed instance keys.", 'CodeMemBench-Compose, an extension of CodeMemBench with merge/split/destruction events for evaluating appearance consistency under topological change.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | CodeMemBench dynamic code-driven worlds | Contains merges/splits and motion |
| Primary metric | Contextual appearance consistency | Directly measures retrieval-driven visual continuity |
| Secondary metric | Retrieval accuracy (fraction of surface points whose retrieved patch matches engine ground-truth provenance) | Directly tests whether consistency reflects correct historical-patch retrieval |
| Calibration metric | Precision-recall curve for tau_r threshold on identity-break labels from engine provenance | Tests sufficiency of continuity residual r as identity signal |
| Baseline | MemoRenderer instance-ID memory bank | Tests whether compositional keys beat engine IDs |
| Baseline | Learnable memory baseline | Tests explicit geometry vs learned memory |
| Baseline | Recent-context streaming renderer | Tests long-horizon memory necessity |
| Baseline | Learned identity classifier trained on same engine correspondences | Tests whether geometric operator's advantage is not merely supervision |
| Ablation-of-ours | CIC without continuity operator (raw IDs) | Isolates the continuity operator's contribution |
| Ablation-of-ours | CIC with raw floating-point F in key (no quantization) | Tests whether quantization of correspondence signature stabilizes identity keys |

### Why this setup validates the claim

The central claim is that re-keying MemoRenderer's memory bank by compositional identity — rather than engine instance ID — preserves retrievability of historical patches after objects merge or split. CodeMemBench is the right dataset because it is the only described benchmark that explicitly evaluates visual memory in dynamic code-driven worlds, i.e. exactly the regime where instance identities change. The primary metric, contextual appearance consistency, is the right detector because the predicted effect is a retrieval failure: if composition breaks the index, the renderer cannot find the correct historical patches and appearance drifts, which this metric captures directly. The secondary metric, retrieval accuracy against engine ground-truth provenance, directly tests the missing equivalence that appearance consistency measures correct historical-patch retrieval: it isolates index failure from synthesis or conditioning confounds. The calibration metric, a precision-recall curve for tau_r on identity-break labels from engine provenance, empirically grounds the sufficiency assumption for the continuity residual r rather than assuming it. The instance-ID baseline tests the sub-claim that engine IDs are the binding constraint; the learnable-memory baseline tests the sub-claim that explicit geometric correspondence beats learned memory under identical conditioning; the learned identity classifier baseline tests whether the geometric operator's advantage is merely supervision; the streaming baseline tests the sub-claim that the effect is about long-horizon memory rather than recent context. The ablation — CIC with the continuity operator removed, keeping compositional bookkeeping — isolates whether gains come from the geometry-aligned re-parameterization or merely from extra bookkeeping, which is the key alternative explanation. The quantization ablation tests whether the quantized correspondence signature S stabilizes identity keys against re-detection noise.

### Expected outcome and causal chain

**vs. MemoRenderer instance-ID memory bank** — On a case where two objects merge into one instance and later separate, the baseline produces appearance drift because its memory key is the engine instance ID, which is destroyed at the merge and cannot retrieve pre-merge patches for the composed entity. Our method instead constructs a compositional identity key from parent IDs, event type, and the quantized correspondence signature S, so pre-merge patches remain retrievable through the continuity record. We expect a noticeable consistency gap concentrated on merge/split-heavy scenes, with near-parity on scenes without composition events. Retrieval accuracy should show the same pattern, confirming that the consistency gap is due to index failure rather than synthesis quality.

**vs. Learnable memory baseline** — On a case where a surface survives composition but shifts in canonical coordinates, the baseline produces inconsistent texture because its learned memory must infer correspondence implicitly from conditioning and blurs across similar-looking surfaces. Our method instead uses exact engine-provided WCMs/CCMs to solve a similarity transform and re-parameterize canonical coordinates, so patches map deterministically. We expect our gain to be largest where surfaces are geometrically similar but compositionally distinct, and small where surfaces are visually unique. Retrieval accuracy should be higher for our method on these cases, showing that the geometric operator provides correct correspondences beyond what a learned memory can infer.

**vs. Recent-context streaming renderer** — On a case where an object is occluded for many chunks and reappears after composition, the baseline produces re-synthesized or inconsistent appearance because its recent context no longer contains the object's historical observations. Our method instead retrieves from the persistent memory bank via compositional identity and parent-key fallback, reaching observations outside the streaming window. We expect a gap that grows with occlusion duration and composition depth, and near-parity on short-horizon chunks. Retrieval accuracy should degrade gracefully with occlusion duration for our method but drop sharply for the streaming baseline.

**vs. Learned identity classifier trained on same engine correspondences** — On a case where two composition events are geometrically similar but have different parent sets, the learned classifier may confuse them because it relies on appearance features, while our method uses exact parent IDs and event type in the key. We expect our method to have higher retrieval accuracy on such cases, demonstrating that the geometric operator's advantage is not merely supervision. On cases where the classifier has seen many similar events, it may match our performance, but our method remains auditable and deterministic.

**vs. CIC without continuity operator (raw IDs)** — This ablation keeps compositional bookkeeping but uses raw engine instance IDs as keys. It should perform similarly to the instance-ID baseline, confirming that the continuity operator (and its quantized signature) is the component that enables retrieval after composition. We expect a large gap between full CIC and this ablation on merge/split-heavy scenes.

**vs. CIC with raw floating-point F in key (no quantization)** — This ablation uses the raw fitted transform F in the identity key instead of the quantized signature S. It should produce fragmented identity keys for the same physical event re-detected across chunks, leading to lower retrieval accuracy and consistency. We expect full CIC with quantization to outperform this ablation, especially on scenes with noisy correspondences.

### What would falsify this idea

If our gain over the instance-ID baseline is uniform across composition-free and composition-heavy subsets rather than concentrated where merges/splits occur, the claim that compositional re-keying is the causal mechanism is wrong. Likewise, if the no-continuity-operator ablation matches full CIC, the continuity operator is not doing the work we attribute to it. Additionally, if the precision-recall curve for tau_r shows that the residual r is not predictive of identity breaks (e.g., AUC near 0.5), the sufficiency assumption for r is false and the residual-gated fallback would not isolate composition cases as intended.

## References

1. MemoRenderer: Code-Driven Generative World Rendering with Geometry-Aligned Memory
