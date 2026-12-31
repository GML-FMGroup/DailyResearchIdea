# CastLedger: Stateful Attention-Route Rebinding for Subject-Driven Streaming Video Generation

## Motivation

Streaming reference-to-video methods such as StreamingR2V handle cast changes only by subtracting reference-explainable identity from value vectors while explicitly leaving the attention map untouched, so they cannot prevent history tokens from continuing to attend to subjects that have already left the cast or from failing to attend to a newly inserted subject whose identity has no history support. Feedforward customization methods such as OmniVCus and VideoMage fix identity binding at initialization through frame embeddings or subject LoRAs, leaving no mechanism that re-binds attention routes when the reference set mutates mid-stream. The root cause is that identity binding is treated as a static property of embeddings or value suppression rather than as an explicit, mutable routing state over the streaming horizon.

## Key Insight

Maintaining a per-subject membership ledger that gates key/query attention routes gives an explicit binding invariant — every active subject owns a disjoint, ledger-verified attention route and every inactive subject owns none — which value-space suppression cannot establish because it never changes which tokens attend to which references.

## Method

**What it is.** CastLedger is a stateful attention-level identity-binding router for reference-to-video diffusion Transformers that generates long videos with an interactive cast. Its inputs are the streaming reference set (added/removed subjects with reference images), the current chunk's query tokens, the KV cache of history tokens, and a per-token subject assignment `a(q) ∈ {0..S}` produced by an external tracker/segmentation of the reference subjects (the non-appearance binding signal); its outputs are per-head gated key/query routing masks applied at every cross-attention layer, plus an updated per-subject membership ledger carried across chunks. It is designed to sit alongside StreamingR2V's reference reflective value gate, which remains a complementary value-space suppressor.

**Load-bearing assumption (stated explicitly).** CastLedger assumes that a per-subject, per-head query-side gate multiplied by a ledger mask can make attention mass a faithful, checkable proxy for subject identity binding. Because a gate that is a linear projection of the query token can only infer 'which subject is this token' from appearance, the gate is instead conditioned on the tracker/segmentation assignment `a(q)` (a correspondence signal, not an appearance cue), and route closure is soft and reversible within a chunk so a mis-specified removal or a mid-chunk appearance change can be corrected at the next attention step rather than irreversibly baked into the KV cache. The assumption still fails when the tracker mis-assigns a token (e.g., partial occlusion) or when two subjects share appearance and the tracker cannot separate them; in that case the gate reflects tracker error rather than subject identity.

**How it works.**

```pseudocode
# State carried across chunks
ledger = {s: {active: bool, ref_tokens: K_s, route_mask: M_s, decay: d_s}} for s in cast
# M_s is a soft mask in [0,1]^{|K_s|}; d_s in (0,1) is the per-subject decay rate
# a(q) in {0..S} is the per-token subject assignment from the external tracker/segmentation

# 1. Ledger update at a cast-change boundary (chunk t)
for s in added_refs:
    K_s = encode_reference(s)                      # reference image -> key tokens
    ledger[s] = {active: True, ref_tokens: K_s,
                 route_mask: ones(len(K_s)),        # full route on insertion
                 decay: 0.9}                        # soft, reversible closure rate
for s in removed_refs:
    ledger[s].active = False
    ledger[s].route_mask = 0.9 * ledger[s].route_mask  # soft route closure, not hard zero

# 2. Attention-route rebinding at each cross-attention layer l, head h
for query token q in chunk t:
    for subject s in ledger:
        # query-side gate conditioned on the non-appearance binding signal a(q)
        # one-hot e_{a(q)} in R^{S+1}; W_q[l,h] in R^{|K_s| x (d + S + 1)}
        g_q = sigmoid(W_q[l,h] @ [q ; e_{a(q)}] + b_s)   # dim = |K_s|
        route = g_q * ledger[s].route_mask               # ledger-verified soft route
        # attention scores restricted to this subject's route
        A_s = softmax( (q @ K_s.T) / sqrt(d) * route )
    # compose across subjects by normalized route mass
    A = concat_s( A_s * route_mass_s ) / sum_s(route_mass_s + eps)
    out = A @ V_refs
    # 3. Complementary value-space suppressor (inherited from StreamingR2V)
    out = out - alpha * ReflectiveValueGate(history_values, refs)   # alpha = 0.5

# 4. Ledger persistence and reversible closure
for s in ledger:
    if not ledger[s].active:
        ledger[s].route_mask = ledger[s].decay * ledger[s].route_mask  # decays toward 0 across steps
ledger = ledger   # masks, active flags, and decay rates persist to chunk t+1
```

The ledger is updated only at cast-change boundaries; between boundaries the route masks are frozen so that identity binding does not drift within a chunk, except that inactive subjects' masks continue to decay by `d_s = 0.9` per attention step so closure is reversible and a mis-specified removal can be corrected at the next step. The query gate `g_q` is a learned per-head linear projection of `[q ; e_{a(q)}]` trained with a binding-consistency loss that penalizes attention mass from a query to a subject whose ledger entry is inactive (target mass 0) and rewards mass to the query's ground-truth subject (target mass 1) on synthetic cast-change clips; the ground-truth subject for each query is taken from the tracker/segmentation assignment `a(q)`, not from appearance.

**Why this design.** We chose an explicit per-subject ledger with soft, reversible route closure over a learned soft suppression because StreamingR2V's reflective value gate already shows that value-space subtraction cannot change which tokens attend to which references; a ledger mask makes the binding invariant checkable, accepting the cost that a mis-specified removal takes several steps to fully close and that a subject whose appearance changes mid-chunk is not re-bound until the next boundary. We chose query-side gating combined with a key-side ledger mask over key-only masking because key-only masking cannot express that a query token should stop attending to a subject that is still present but no longer relevant to that token, accepting the cost of an extra per-head projection. We chose to freeze route masks between cast-change boundaries over continuous re-estimation because continuous re-estimation would let history override re-enter through the gate, accepting the cost that a subject whose appearance changes mid-chunk is not re-bound until the next boundary. We retain StreamingR2V's value gate rather than replacing it because the gate suppresses residual reference-explainable identity in values, which the routing mask does not touch; this is not a variant of StreamingR2V's gate because the gate's own abstract states it leaves the attention map untouched, whereas CastLedger's contribution is precisely the attention-map routing state that the gate cannot provide.

**Why it measures what we claim.** The ledger's active flag and route mask measure cast membership faithfulness because the assumption that a subject's presence in the cast is exactly its active ledger entry makes route closure equivalent to identity removal; this assumption fails when a subject is partially occluded or only mentioned in text without a reference, in which case the mask reflects ledger bookkeeping rather than rendered identity. The query gate mass `g_q * route_mask` measures identity-binding correctness because the assumption that ground-truth subject-query correspondence is identifiable from the tracker/segmentation assignment `a(q)` makes attention mass equivalent to binding; this assumption fails when the tracker mis-assigns a token or two subjects share appearance, in which case the gate reflects tracker error or appearance similarity rather than subject identity. The normalized route mass `route_mass_s` measures per-subject contribution to the output because the assumption that attention mass is proportional to identity influence makes normalization equivalent to attribution; this assumption fails when value norms differ sharply across subjects, in which case route mass reflects value magnitude rather than binding strength. The residual value-gate term measures reference-explainable identity leakage because the assumption that reference-explainable components are linearly separable in value space makes subtraction equivalent to leakage removal; this assumption fails when identity is entangled with motion, in which case the term reflects motion residual rather than identity leakage.

## Contribution

(1) CastLedger, a stateful attention-level identity-binding router that maintains a per-subject membership ledger over the streaming horizon and gates key/query attention routes at every cross-attention layer, coupled to but distinct from StreamingR2V's value-space reflective gate. (2) A binding-consistency training objective and cast-change evaluation protocol that operationalizes route-level identity binding as a measurable quantity under reference-set mutation. (3) A design principle: identity binding under cast mutation requires an explicit mutable routing state, not only value-space suppression or initialization-time embeddings.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | StreamingR2V cast-change benchmark | Matches interactive add/remove scenario directly |
| Dataset | Synthetic multi-subject cast-change scenes (appearance-matched pairs) | Tests similar-appearance failure mode directly |
| Dataset | Real-world reference-to-video cast-change clips | Checks long-horizon behavior beyond synthetic |
| Primary metric | Subject-identity consistency on post-change chunks | Detects binding drift after cast edits |
| Secondary metric | Route-mass vs. counterfactual output change correlation | Tests whether attention mass tracks influence |
| Secondary metric | Linear-probe accuracy of reference-explainable identity in history values | Tests value-space separability assumption |
| Secondary metric | Compute overhead vs. StreamingR2V (FLOPs, latency, memory) | Establishes practical deployability |
| Baseline | StreamingR2V | Tests value-gate-only suppression |
| Baseline | OmniVCus | Tests feedforward multi-subject customization |
| Baseline | VideoMage | Tests LoRA-based multi-subject customization |
| Baseline | Oracle: ground-truth subject masks at attention | Upper bound for attention-level routing |
| Ablation-of-ours | CastLedger without ledger masks | Isolates attention-routing contribution |
| Ablation-of-ours | CastLedger with fixed random query gate | Isolates learned gate vs. ledger mask |
| Ablation-of-ours | CastLedger with hard (non-decaying) route closure | Tests reversibility of closure |

### Why this setup validates the claim

The central claim is that attention-level identity binding, carried as explicit per-subject routing state across chunks, fixes failures that value-space suppression and feedforward or LoRA customization cannot. StreamingR2V is the closest baseline because it already handles streaming reference sets but leaves attention maps untouched; if CastLedger adds nothing beyond its value gate, gains over StreamingR2V should vanish. OmniVCus and VideoMage test whether the benefit is specific to stateful routing rather than generic multi-subject capacity. The oracle with ground-truth subject masks at attention establishes the upper bound that CastLedger's tracker-conditioned gate should approach without ground-truth supervision. The ablation removing ledger masks while keeping the query gate and value gate isolates hard route closure; the fixed-random-gate ablation isolates whether the learned gate contributes beyond the mask; the hard-closure ablation tests whether soft, reversible closure matters. Measuring identity consistency specifically on post-change chunks is the right metric because the predicted failure mode—history override and stale binding—peaks exactly at cast-change boundaries; a metric averaged over the whole clip would dilute the effect and fail to falsify the mechanism. The appearance-matched synthetic subset directly tests the load-bearing assumption that the gate uses correspondence rather than appearance similarity. The linear-probe and counterfactual-perturbation diagnostics directly test the value-space separability and route-mass-as-influence assumptions stated in the method.

### Expected outcome and causal chain

**vs. StreamingR2V** — On a case where a subject is removed and a new subject is inserted mid-clip, StreamingR2V produces leakage of the removed identity into the new chunk because its reflective value gate subtracts reference-explainable components in value space but leaves the attention map untouched, so history tokens still route to stale references. Our method instead closes the removed subject's route mask (softly, decaying by 0.9 per step) and opens the new subject's route at the boundary because the ledger persists membership state across chunks, so we expect a noticeable gap in post-change identity consistency, largest in the first chunk after each cast change and shrinking thereafter. We also expect CastLedger to approach the oracle's identity consistency on the appearance-matched subset, with the gap to oracle attributable to tracker error.

**vs. OmniVCus** — On a case where multiple subjects enter and leave across a long horizon, OmniVCus produces identity drift and subject confusion because its feedforward customization is trained on fixed reference sets and has no persistent per-subject membership state across chunks. Our method instead maintains an explicit ledger with active flags and per-subject route masks that persist across boundaries because routing state is carried, not recomputed from a fixed reference set, so we expect a clear advantage on long-horizon multi-change clips but near parity on short clips with a single static cast.

**vs. VideoMage** — On a case where two subjects with similar appearance interact after one is removed, VideoMage produces identity bleed between the remaining and removed subjects because its subject LoRAs encode appearance without a query-level routing mechanism that can close a subject's route. Our method instead gates each query's attention per subject using the tracker/segmentation assignment and softly closes the removed subject's route because the query gate and ledger mask operate at the attention layer, so we expect a concentrated gain on similar-appearance cast-change subsets and parity on visually distinct subjects.

**vs. Oracle (ground-truth subject masks at attention)** — The oracle uses ground-truth subject masks to route attention, so it should achieve the highest identity consistency on post-change chunks. CastLedger should approach the oracle on the appearance-matched subset, with the residual gap measuring tracker/segmentation error; a large gap would indicate the gate is not faithfully using the correspondence signal.

**Ablation: without ledger masks** — Removing ledger masks while keeping the query gate and value gate should degrade post-change identity consistency toward StreamingR2V, confirming that hard route closure is the causal contributor. **Ablation: fixed random query gate** — Replacing the learned gate with a fixed random projection should degrade performance if the learned gate contributes beyond the mask; parity would indicate the mask alone drives gains. **Ablation: hard non-decaying closure** — Hard closure should underperform soft decay on clips with mid-chunk appearance changes or mis-specified removals, confirming the reversibility benefit.

### What would falsify this idea

If CastLedger's gain over StreamingR2V is uniform across chunks rather than concentrated in the chunks immediately following cast changes, or if the ablation without ledger masks matches the full method, then the central claim that attention-level routing state causes the improvement is wrong. A further falsifier is parity with StreamingR2V on the similar-appearance subset while gaining only on distinct-appearance subsets, which would indicate the query gate is exploiting appearance similarity rather than identity binding; additionally, if the linear probe shows reference-explainable identity is not linearly separable in history values, the retained value-gate term's stated assumption is false.

## References

1. StreamingR2V: Towards Long and Interactive Reference-to-Video Generation
