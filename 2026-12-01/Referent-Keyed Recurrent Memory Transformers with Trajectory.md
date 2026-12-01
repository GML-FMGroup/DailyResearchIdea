# Referent-Keyed Recurrent Memory Transformers with Trajectory Equivariance

## Motivation

MeT (E1) gives vision Transformers a bounded hierarchical recurrent memory whose capacity scales independently of the backbone, but the retained state is validated only as a capacity buffer: nothing ties a stored state to the spatial content that wrote it, so the same memory trajectory is not guaranteed to be identifiable or composable when frames are reordered, truncated, or streamed across sessions. This is the visual instance of a field-level gap: memory-augmented transformers (MeT, Memo (E2), NAMM (E3)) all add or compress memory but none enforce a content-derived identity invariant that makes the memory state an auditable, composable referent rather than an opaque recurrent buffer.

## Key Insight

If each write to MeT's recurrent state carries a content-derived referent key and the state is constrained to be equivariant under reordering, truncation, and streaming of the same underlying trajectory, then the bounded state becomes a semantically stable, composable referent whose identity is determined by what wrote it rather than by the order in which frames arrived.

## Method

**What it is.** Referent-Keyed Memory Transformer (RK-MeT) augments MeT's hierarchical recurrent memory with a persistent content-derived state key and a trajectory-equivariance consistency loss. Inputs: a sequence of spatial feature maps from a ViT backbone plus their frame timestamps; outputs: the usual per-frame residual readout plus a per-slot referent key and a key-conditioned memory state that is invariant to reorder/truncation/streaming of the same trajectory.

**Load-bearing assumption (stated explicitly).** The method assumes that the referent key k_{l,s,t} is a sufficient statistic for the semantic identity of the referent that wrote slot (l,s): the same referent yields the same key and distinct referents yield distinct keys across reordering, truncation, and cross-session streaming. This assumption is load-bearing because the write gate, readout, registry nearest-key retrieval, and L_eq all condition on k. It is verified empirically by the key-fidelity diagnostic in the experiment section (same-referent vs different-referent key-space separation, reported as AUC of cosine similarity), and the collision threshold tau is calibrated on a held-out set of 512 frame pairs before any composability claim is made.

**How it works.**

```pseudocode
# Per frame t, for each memory slot s in hierarchy level l
# Backbone: standard ViT patch features F_t (D-dim) from MeT backbone
# MeT recurrent state: h_{l,s,t} (width W_mem, decoupled from backbone)

1. REFERENT KEY (content-derived, order-free):
   k_{l,s,t} = LayerNorm( MLP_key( Pool( F_t ) ) )      # D_key = 64
   # Pool = mean over spatial tokens; MLP_key = 2-layer, 256 hidden, GeLU
   # Key is a deterministic function of F_t only -- no timestep, no position
   # Key-fidelity calibration: tau set to the 5th percentile of same-referent
   # cosine similarity on a 512-pair held-out calibration set (see experiment)

2. KEY-CONDITIONED WRITE (replaces MeT's unconditional recurrent update):
   g_{l,s,t} = sigmoid( MLP_gate( [h_{l,s,t-1} ; k_{l,s,t}] ) )   # write gate
   h_{l,s,t} = (1 - g) * h_{l,s,t-1} + g * MLP_write( [F_t ; k_{l,s,t}] )
   # MLP_gate: W_mem + D_key -> W_mem, 2-layer, 256 hidden, GeLU
   # MLP_write: D + D_key -> W_mem, 2-layer, 512 hidden, GeLU

3. KEY-CONDITIONED READOUT (residual reinjection, preserved from MeT):
   r_{l,s,t} = MLP_read( [h_{l,s,t} ; k_{l,s,t}] )      # W_mem + D_key -> D
   F'_t = F_t + sum_{l,s} r_{l,s,t}                       # residual readout into backbone
   # MLP_read: W_mem + D_key -> D, 2-layer, 512 hidden, GeLU

4. PERSISTENT KEY REGISTRY (cross-session composability):
   registry.update( k_{l,s,t}, h_{l,s,t} )  # keyed by k; collision threshold tau=0.98 cosine
   # On new session, slots are initialized by nearest-key readout from registry
   # Registry capacity: 4096 entries per (l,s); eviction = least-recently-written

5. TRAJECTORY-EQUIVARIANCE CONSISTENCY LOSS:
   for each training trajectory X (length T):
     h_full   = rollout(X)                              # canonical order
     h_reord  = rollout(permute(X, pi))                 # random permutation pi
     h_trunc  = rollout(X[t0:T])                        # random suffix truncation,
                                                        # restricted to suffixes whose
                                                        # referents are all present in X
     h_stream = rollout(stream(X, chunk=4))             # chunked streaming
     L_eq = sum_{l,s} [ ||phi(h_full) - phi(h_reord)||_1
                      + ||phi(h_full) - phi(h_trunc)||_1
                      + ||phi(h_full) - phi(h_stream)||_1 ]
     # phi = key-conditioned slot readout (step 3), so loss is on observable readouts
   L_total = L_task + lambda_eq * L_eq                   # lambda_eq = 0.1
   # Training: 2 rollouts per step (canonical + one randomly sampled perturbation)
   # for compute-matched comparison; 4-rollout version reported as ablation
```

**Why this design.** We chose a content-derived key over a learned positional or timestep embedding because the motivation is cross-session composability, and a positional key would make the same semantic referent hash differently after truncation, accepting the cost that the key MLP must be trained to be stable under benign appearance variation. We chose to condition both write and readout on the key rather than only the readout, because a key-conditioned write gate is what prevents a reordered trajectory from overwriting a slot with the wrong content; the cost is a modest increase in per-step parameters (two small MLPs) that we keep below 3% of backbone FLOPs. We chose an explicit consistency loss over architectural hard-wiring of permutation invariance because hard-wiring would force the recurrent state to be order-free, destroying MeT's temporal recurrence that drives its accuracy gains; the consistency loss instead enforces equivariance on the observable readout while leaving the recurrent dynamics free, accepting the cost that the loss is a soft constraint whose weight lambda_eq must be tuned. A domain expert would not describe this as "Memo (E2) plus a hash" or "NAMM (E3) plus a loss": Memo interleaves summarization tokens and NAMM learns to drop context, whereas RK-MeT adds no token and drops nothing; it attaches an identity invariant to an existing recurrent slot and enforces it with a trajectory-level consistency signal, which neither prior method computes.

**Why it measures what we claim.** The consistency loss L_eq measures trajectory equivariance because it compares the same key-conditioned slot readout phi(h) across four rollouts of the identical underlying frame set, under the assumption that the four rollouts are genuine interventions on order/truncation/streaming rather than on content; this assumption fails when the truncation removes frames whose referents were never written into the registry, in which case L_eq reflects missing coverage rather than a violation of equivariance. To control this, the truncation rollout is restricted to suffixes whose referents are all present in the canonical rollout. The referent key k measures semantic identity because it is a deterministic function of pooled spatial features under the assumption that pooled features are a sufficient statistic for the referent; this assumption fails when two distinct referents share pooled statistics (e.g., visually similar objects), in which case the key reflects appearance similarity rather than object identity. This failure mode is measured directly by the key-fidelity diagnostic (same-referent vs different-referent AUC), and the collision threshold tau is calibrated on 512 held-out pairs before composability is claimed. The registry nearest-key readout measures cross-session composability because it retrieves the state written by the most similar prior referent under the assumption that key-space cosine similarity is monotone in referent identity; this assumption fails under distribution shift between sessions, in which case the registry reflects surface similarity rather than the same referent.

## Contribution

['A referent-keyed recurrent memory mechanism for vision Transformers that attaches a content-derived, order-free state key to each MeT memory slot and conditions both write and readout on it, yielding a bounded memory state whose identity is auditable and composable across sessions.', "A trajectory-equivariance consistency loss that constrains the key-conditioned slot readout to agree across reordered, truncated, and streamed rollouts of the same frame trajectory, turning MeT's opaque recurrent buffer into a semantically stable referent without sacrificing its decoupled capacity scaling.", 'A persistent key registry with a cosine collision threshold that enables cross-session memory initialization and provides an audit surface for inspecting which referents a bounded state represents.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | SSv2 + THUMOS14 | Long temporal sequences stress memory persistence and recurrence. |
| Dataset | Multi-session streaming subset (SSv2 split into 3 sessions per video) | Tests cross-session registry composability directly. |
| Primary metric | Accuracy on truncated/reordered/streamed subsets | Directly probes the equivariance claim, not just raw accuracy. |
| Primary metric | Key-fidelity AUC (same-referent vs different-referent cosine similarity) | Measures whether the key is a sufficient statistic for identity. |
| Baseline | MeT-Large | Tests whether key-conditioning adds value over plain recurrence. |
| Baseline | TRecViT-L | Tests against an alternative recurrent-memory transformer. |
| Baseline | Same-size ViT | Tests whether memory helps at all on long context. |
| Baseline | Keyed external memory (same capacity, no equivariance loss) | Tests whether RK-MeT is reducible to prior keyed-memory work. |
| Ablation-of-ours | RK-MeT w/o consistency loss | Isolates architectural keying from the equivariance signal. |
| Ablation-of-ours | RK-MeT with 2-rollout vs 4-rollout L_eq | Tests compute-matched reproducibility of the equivariance signal. |

### Why this setup validates the claim

MeT-Large is the crucial baseline: it shares our backbone and recurrent memory but lacks the referent key and consistency loss, so any gain we show isolates the contribution of key-conditioned writes/readouts and trajectory equivariance rather than memory capacity. TRecViT-L tests whether our specific identity-invariant mechanism beats a different recurrent-memory design at matched scale, while the same-size ViT establishes that long-context memory is doing real work. The keyed external memory baseline (same capacity, no L_eq) tests whether RK-MeT is reducible to prior keyed-memory work: if that baseline matches RK-MeT on reordered/streamed subsets, the equivariance property is not unique to our mechanism. The multi-session streaming subset is the only setting where registry-based slot initialization can transfer state across sessions, so it anchors the cross-session composability claim empirically rather than by assertion. The key-fidelity AUC diagnostic directly measures whether the referent key is a sufficient statistic for identity: we construct controlled pairs of same-referent/different-appearance and different-referent/same-appearance frames and report the AUC of same-referent vs different-referent cosine similarity, plus the write gate's behavior as a function of this separation. The ablation (removing L_eq but keeping the keys) separates the architectural keying from the soft consistency constraint, telling us whether equivariance emerges from structure or must be trained. The 2-rollout vs 4-rollout comparison shows whether the equivariance signal survives at lower training cost. Measuring accuracy on truncated/reordered/streamed subsets is the right metric because the central claim is that the observable readout is invariant to order and truncation of the same trajectory; a metric averaged over canonical-order inputs could rise for reasons unrelated to equivariance, whereas subset-conditional accuracy on the perturbed rollouts directly detects the predicted effect and would stay flat if the mechanism fails.

### Expected outcome and causal chain

**vs. MeT-Large** — On a case where a long trajectory is streamed in chunks and an early referent reappears after the recurrent state has been overwritten by intervening frames, MeT's unconditional update lets later content dominate the slot, so its readout for the reappearing referent drifts and accuracy on that streamed subset drops. Our method instead writes under a content-derived key so the reappearing referent re-activates its own slot via the key-conditioned gate, and L_eq pulls the streamed readout toward the canonical one, so we expect a clear gap on the streamed/truncated subsets with near-parity on canonical-order inputs.

**vs. TRecViT-L** — On a case where a trajectory is randomly permuted, TRecViT's recurrent state depends on the order in which frames arrive, so permuted rollouts produce different readouts and its accuracy on reordered subsets degrades relative to its canonical accuracy. Our method keeps recurrent dynamics order-free at the observable level through key-conditioned readout plus the equivariance loss, so we expect RK-MeT to show a smaller canonical-to-reordered accuracy gap than TRecViT-L, with the advantage concentrated on the reordered subset rather than uniform.

**vs. Same-size ViT** — On a case where relevant evidence sits far back in a long sequence and exceeds the ViT's effective context, the ViT attends only to recent frames and its accuracy collapses on the long-horizon subset. Our method carries a bounded persistent memory keyed by referent identity, so it retains the old referent and reinjects it residually, giving a large gap on the long-horizon subset while matching the ViT on short sequences where context fits.

**vs. Keyed external memory (same capacity, no equivariance loss)** — On a case where a trajectory is reordered or streamed, the keyed external memory baseline has keys but no L_eq, so its readouts across rollouts are less aligned than RK-MeT's. We expect RK-MeT to show a smaller canonical-to-perturbed accuracy gap than this baseline on reordered/streamed subsets, with near-parity on canonical-order inputs, demonstrating that the trajectory-equivariance property is not reducible to keyed memory alone.

**vs. RK-MeT w/o consistency loss** — On a case where truncation removes the frames that established a referent, the no-loss variant's key-conditioned write still helps, but without L_eq its readouts across rollouts are less aligned, so we expect the ablation to recover part but not all of the full method's gain on perturbed subsets, confirming the loss contributes beyond architecture.

**vs. RK-MeT with 2-rollout L_eq** — On the same perturbed subsets, the 2-rollout variant uses canonical plus one randomly sampled perturbation per step, so its equivariance signal is noisier but cheaper. We expect it to recover at least 80% of the 4-rollout gain on reordered/streamed subsets at roughly half the training compute, confirming the recipe is reproducible within normal resources.

**Key-fidelity diagnostic** — On controlled pairs of same-referent/different-appearance and different-referent/same-appearance frames, we expect the key-fidelity AUC to be well above chance (target >0.85) and the write gate's activation to track this separation rather than surface similarity; if AUC is near chance, the key is not a sufficient statistic and the identity claim fails.

### What would falsify this idea

If our accuracy gain over MeT-Large is uniform across canonical and perturbed subsets — or if the ablation without L_eq matches the full method on perturbed subsets — then the equivariance mechanism is not what drives performance and the central claim is wrong. Likewise, if the gain disappears when we control for memory capacity, or if the key-fidelity AUC is near chance, the referent key is not doing the work we attribute to it.

## References

1. Native Scalable Memory Models with Transformers
