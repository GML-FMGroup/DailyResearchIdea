# Closure-Guided Token Selection for Shared-KV Transformers

## Motivation

LossSlice preserves gradients while skipping unsupervised positions only when upper-layer context access is mediated solely by shared KV; when upper layers also exchange local states, its replay-window heuristic is not tied to the dependency structure of supervised positions, so distant context sensitivity persists and omission can distort gradients. This is a structural failure: the update set must be the closure of supervised positions under every cross-layer dependency channel, not merely the shared-KV channel. The same localization assumption recurs in efficient fine-tuning analyses that treat adaptation dependencies as locally separable, including LoRA computational-limit work (E3/E7), so the bottleneck is a missing dependency-closure operator rather than a missing heuristic.

## Key Insight

A position's parameter gradient is unaffected by omitting its update exactly when it is not in the transitive closure of supervised positions over the union of shared-KV and local-state-exchange edges, so computing that closure yields the minimal gradient-preserving update set.

## Method

**What it is.** Closure-Guided Token Selection (CGTS) takes a Shared-KV Transformer's layer graph, the supervised position set S, and the set of local-state exchange edges, and outputs a per-layer update mask U_l that is the transitive closure of S under all context-dependency edges; only positions in U_l receive updates, and all parameter gradients are preserved above a stated tolerance ε. The load-bearing assumption is stated explicitly: the declared static edge set E_KV ∪ E_local (read from the architecture spec, with a fixed declared local window w_l) is treated as a complete representation of cross-layer information flow, so reachability in G is treated as equivalent to nonzero gradient contribution and masking positions outside the closure is treated as leaving parameter gradients unchanged. Because softmax attention weights are strictly positive over the entire context, reachability is in practice a thresholded notion; CGTS therefore calibrates the edge set on a small batch and reports the guarantee as 'preserves gradients above tolerance ε' rather than exact equivalence.

**How it works.**

```pseudocode
# Layer graph G = (V, E), V = {(l, t): layer l, position t}
# E_KV: shared-KV edges from (l', t) to (l, t) for l' < l
# E_local: local-state exchange edges from (l, t') to (l, t) where |t'-t| <= w_l
# S: supervised positions at the output layer
# Calibration: 512 examples from the training set, one forward+backward pass each
# Threshold: ε = 1e-5 (relative gradient-magnitude tolerance)

1. Build dependency graph G from the model's attention/KV-sharing and
   local-state-exchange configuration (read from the architecture spec;
   w_l is the declared local window at layer l).
   - Extract E_KV from the config's kv-sharing / cross-layer KV fields.
   - Extract E_local from the config's sliding-window / local-attention fields.
   - Fallback for undocumented routing: treat the layer as fully connected
     (E_local = all pairs within the sequence) and flag it in the log.
2. Calibrate the edge set on 512 examples: for each supervised position s in S,
   compute the gradient-magnitude sensitivity of s to each ancestor position
   via one backward pass; keep edge (u -> v) only if the measured sensitivity
   exceeds ε = 1e-5. Record the calibrated edge set E_cal.
3. Initialize frontier F_0 = S, U = empty set.
4. Repeat until F is empty:
     F_next = { v in V : exists u in F with (u -> v) in E_cal }
     U = U union F_next
     F = F_next
5. For each layer l, set update_mask[l, t] = 1 iff (l, t) in U.
6. During backprop, zero the gradient contribution of positions with
   update_mask = 0 at that layer; accumulate gradients for all parameters
   from positions with update_mask = 1.
7. Forward pass still computes full context access (KV and local states)
   for all positions; only the update/gradient path is masked.
```

**Why this design.** We chose an explicit graph closure over LossSlice's replay-window heuristic because a fixed window cannot represent transitive dependencies through local-state exchange, accepting the cost of a one-time graph traversal per training step. We chose to read edge sets from the architecture specification rather than learn them because the dependency structure is a property of the forward computation, not of the data, accepting that architectures with undocumented dynamic routing cannot be handled; the calibration step on 512 examples and the ε = 1e-5 threshold make the declared graph's incompleteness measurable rather than assumed away. We chose to mask only the gradient path while keeping full forward context access, rather than pruning computation, because gradient preservation requires the full forward values at all dependency positions, accepting that the speedup comes from reduced backward work rather than reduced forward FLOPs. This is not a variant of LossSlice: LossSlice defines its update rule under the assumption that upper-layer context access is solely shared KV and falls back to replaying a window when local-state exchange exists; CGTS replaces that fallback with a closure operator over an explicitly represented local-state edge set, so the update set is derived from the dependency graph rather than from a distance heuristic.

**Why it measures what we claim.** The per-layer update mask U_l measures dependency-necessity of a position because the edge set E_cal (E_KV ∪ E_local, calibrated at ε = 1e-5) is assumed to be a complete representation of all cross-layer information flow in the forward pass; this assumption fails when a layer uses an undocumented dynamic or data-dependent routing channel, in which case U_l reflects only the declared dependency graph and may omit positions whose gradients are in fact nonzero. The closure size |U| measures the minimal gradient-preserving update set because reachability in G is assumed to be equivalent to nonzero gradient contribution; this assumption fails when gradient cancellation makes a reachable position's contribution zero, in which case |U| overestimates the necessary update set. The masked-gradient norm relative to full-training gradient norm measures gradient preservation because masking positions outside U is assumed to leave parameter gradients unchanged above ε; this assumption fails when numerical accumulation order or layer-norm coupling introduces small discrepancies, in which case the ratio reflects floating-point noise rather than true gradient distortion.

## Contribution

(1) A dependency-closure operator for Shared-KV Transformers that augments shared-KV tracing with explicit local-state exchange edges and produces a per-layer gradient-preserving update mask. (2) A design principle that the minimal gradient-preserving token-update set is the transitive closure of supervised positions over all declared cross-layer dependency channels, replacing distance-based replay heuristics. (3) An implementation that masks only the backward path while preserving full forward context access, enabling backward-work reduction without altering forward computation.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
|---|---|---|
| Dataset | Gemma-4-E4B multi-turn agent corpora | Matches shared-KV with local-state exchange |
| Dataset (open-weight supplement) | Gemma-2 and Mistral with sliding-window attention | Reproducible open-weight architectures with declared local windows |
| Primary metric | Gradient-preservation ratio (masked-gradient norm / full-training gradient norm) | Directly tests closure correctness |
| Secondary metric | |U| / total position count, and number of positions with empirically nonzero gradient | Tests whether reachability over-covers the necessary update set |
| Baseline | Full training | Upper bound on gradient fidelity |
| Baseline | LossSlice (fixed replay window) | Tests heuristic vs closure update sets |
| Baseline | LossSlice (no local replay) | Isolates local-exchange handling |
| Ablation-of-ours | CGTS with E_local removed | Tests whether local edges matter |
| Ablation-of-ours | CGTS with ε swept over {1e-3, 1e-5, 1e-7} | Reports gradient-preservation ratio as a function of the threshold |

### Why this setup validates the claim

The central claim is that a transitive closure over declared shared-KV and local-state edges yields a per-layer update mask that preserves parameter gradients above tolerance ε while updating fewer positions than full training. Full training anchors the gradient-preservation ratio at one, so any departure by CGTS is directly attributable to masking rather than to a different optimizer or objective. LossSlice with a fixed replay window tests the sub-claim that a distance heuristic over-covers or under-covers when local-state exchange creates transitive dependencies; LossSlice without local replay tests the sub-claim that ignoring local edges drops necessary updates. The ablation removing E_local isolates whether the closure's gains come from the local-edge representation specifically. Gradient-preservation ratio is the right primary metric because the method's stated guarantee is gradient equivalence above ε, not loss or accuracy; a method that speeds up training while distorting gradients would look fine on downstream accuracy but fail this ratio. The agent corpora are the right data because they produce the sparse supervised-position pattern (short actions alternating with long tool outputs) that makes the closure non-trivial. The open-weight supplement (Gemma-2, Mistral with sliding-window attention) provides a reproducible check where E_KV and E_local are declared in the model configuration, and the ε sweep reports the guarantee as a function of the threshold rather than as exact equivalence.

### Expected outcome and causal chain

**vs. Full training** — On a multi-turn agent instance where a supervised action depends on a long tool output several layers below through both shared KV and a local exchange edge, full training updates every position at every layer, including the large unsupervised tool-output span. Our method computes the closure from the supervised set and masks positions outside it, so the backward pass touches only the reachable subset. Because the edge set is declared and calibrated at ε = 1e-5 for this architecture, the masked gradient should equal the full gradient up to floating-point accumulation order, giving a gradient-preservation ratio near one (small deviations at the 1e-5 level) while the update-set size |U| is a small fraction of the full position count. The ε sweep is expected to show the ratio approaching one as ε decreases, with |U| growing correspondingly.

**vs. LossSlice (fixed replay window)** — On an instance where a supervised position reaches an earlier token through a chain of two or more local-exchange hops, the fixed replay window covers only a fixed distance and misses the transitive ancestor, so LossSlice either under-updates (dropping a nonzero gradient contribution) or over-updates (replaying tokens that are not actually reachable). Our closure follows the declared edges transitively and includes exactly the reachable set. We expect CGTS to show a higher gradient-preservation ratio than the fixed-window baseline specifically on instances with multi-hop local chains, with parity on instances where all dependencies are within one window.

**vs. LossSlice (no local replay)** — On an instance where upper-layer context access includes a local-state exchange edge, dropping local replay removes the ancestor's contribution from the update set, so the baseline's masked gradient diverges from full training on the parameters that consume that local state. Our method retains E_local in the graph and includes those ancestors in U. We expect the no-replay baseline to show a visible gradient-preservation drop on the local-exchange subset while CGTS stays near one, and the ablation without E_local to reproduce the baseline's drop, confirming the local-edge term is the source of the difference.

### What would falsify this idea

If the gradient-preservation ratio of CGTS is uniform across instances regardless of whether multi-hop local-exchange chains are present, rather than degrading specifically on the subsets where the declared graph is incomplete or where reachability over-covers, then the closure is not tracking dependency structure and the central claim that U measures dependency-necessity is wrong. Likewise, if the ablation removing E_local shows no gradient-preservation change on local-exchange instances, the local-edge representation is not doing the work the method claims.

## References

1. LossSlice: Decoupling Context Access from Token Updates in Shared-KV Transformers
