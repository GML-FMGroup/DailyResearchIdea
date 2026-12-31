# Transition-Indexed Error Budgets for Interactive Multi-Subject Video Generation

## Motivation

Interactive reference-to-video systems such as StreamingR2V accumulate identity error through history-error banks indexed only by rollout depth, so the same depth receives the same correction whether or not a subject was inserted or removed at that chunk, even though the abstract identifies reference-set changes as the moment where unseen subjects are hardest to render. Multi-subject customization methods such as OmniVCus and VideoMage compose subjects and motion but expose no per-transition error accounting, leaving the residual error from a cast mutation to propagate silently into later compositions. The root cause is structural: error state is indexed by time depth rather than by the reference-set transition that produced it, so mutation-induced error is misattributed to ordinary rollout drift.

## Key Insight

Error accumulated at a reference-set mutation is attributable to that specific transition and not to rollout depth, so indexing residual budgets by transition events and propagating them through the shared attention values makes each subject's error contribution separable at the point where composition actually mixes subjects.

## Method

**What it is.** Transition-Indexed Error Budgets (TIEB) is a streaming reference-to-video mechanism that takes as input a stream of reference images with insertion/removal events, a running history of generated chunks, and per-chunk subject embeddings, and outputs generated chunks together with a per-transition error budget vector that is updated at every cast mutation and consumed by the value path of the diffusion Transformer.

**Load-bearing assumption (stated explicitly).** TIEB assumes that the per-subject identity residual measured at a cast-mutation chunk is attributable to that transition event alone, so that a budget vector seeded from the inserted subject's reference embedding and decayed as beta^(c-t) can be added into the shared value path to correct that subject's error without contaminating other subjects or other transitions. This assumption is not free: (i) the value path is shared across all tokens, so an additive budget perturbs every history token unless it is keyed to the subject's token span; (ii) the residual is computed against R_c, which mixes all active subjects; and (iii) StreamingR2V's own abstract states that history frames carry already-rendered identities that override newly inserted references and that the mutation chunk must render a subject unseen in history, so mutation error is entangled with history-carried identity and rollout-depth accumulation. We therefore (a) key the injection to per-subject token spans rather than the whole v_hist, (b) estimate B[t] from a counterfactual residual that subtracts the pre-mutation reference set's residual, and (c) treat beta as a measured per-subject absorption rate rather than a fixed constant, and report budgets as non-decaying attribution weights when the measured rate is not stable.

**How it works.**

```pseudocode
# State carried across chunks
H        = history of generated latents and tokens   # [T_hist, N_tok, d], d=1024
B        = {}                      # transition_id -> per-subject budget vector (dim d)
tau      = 0                       # current transition index
beta     = 0.85                    # initial budget decay per chunk; replaced by measured beta_s after chunk 1
lambda   = 0.5                     # blend weight for budget injection
M_s      = subject_token_mask(s)   # binary mask over N_tok, 1 on subject s's token span

for each incoming chunk c with reference set R_c:
    if R_c != R_{c-1}:             # cast mutation event
        tau += 1
        # allocate a fresh budget for the newly inserted subjects only
        B[tau] = zero_vector(d)
        for each subject s in R_c \ R_{c-1}:
            B[tau][s] = mean_pool(embed(s))   # seed from reference embedding; embed = CLIP ViT-L/14 image encoder, 1024-d

    # 1. Reference reflective value gate (inherited from StreamingR2V)
    #    subtract reference-explainable identity from history token values
    #    interface: value_gate(H: [T_hist, N_tok, d], R_c: list of ref embeddings [|R_c|, d]) -> v_hist: [T_hist, N_tok, d]
    v_hist = value_gate(H, R_c)

    # 2. Transition-indexed budget injection, keyed to each subject's token span
    #    each active transition contributes its decayed budget to the value path
    for t in active_transitions(B):
        decay = beta ** (c - t)
        for each subject s in B[t]:
            # broadcast B[t][s] only onto subject s's token span via mask M_s
            v_hist = v_hist + lambda * decay * (M_s[..., None] * B[t][s][None, None, :])

    # 3. Generate chunk with multi-subject embeddings (OmniVCus-style)
    #    and disentangled subject/motion LoRAs (VideoMage-style)
    #    interface: diffusion_step(v_hist: [T_hist, N_tok, d], subject_embeddings(R_c): [|R_c|, d], motion_lora) -> chunk: [T_chunk, N_tok, d]
    chunk = diffusion_step(v_hist, subject_embeddings(R_c), motion_lora)

    # 4. Update budgets from measured residual at this chunk
    #    residual_s = cosine distance between CLIP ViT-L/14 embedding of the generated
    #    subject crop (matched by the subject's token span / bounding box) and the reference image
    residual = identity_residual(chunk, R_c)   # per-subject embedding distance, shape [|R_c|]
    # counterfactual residual: same chunk generated with the pre-mutation reference set R_{c-1}
    residual_cf = identity_residual(diffusion_step(v_hist, subject_embeddings(R_{c-1}), motion_lora), R_{c-1})
    for t in active_transitions(B):
        for each subject s in B[t]:
            # subtract scene-change error so B[t] reflects cast-membership error, not scene change
            B[t][s] = beta * B[t][s] + (1 - beta) * (residual[s] - residual_cf[s])
            # measured absorption rate: beta_s = 1 - (residual[s] - residual_cf[s]) / (residual_prev[s] - residual_cf_prev[s])
            # clipped to [0.5, 0.99]; if the measured rate is unstable across 3 chunks, report B[t] as a non-decaying attribution weight

    H = append(H, chunk)
```

**Why this design.** We index budgets by transition event rather than by rollout depth because StreamingR2V's depth-indexed banks cannot distinguish a subject that has been present for many chunks from one inserted one chunk ago, accepting the cost of maintaining a growing sparse dictionary of transition vectors. We seed each new budget from the inserted subject's reference embedding rather than from a learned initialization because the mutation event itself supplies the identity signal, accepting the cost that budget quality depends on reference embedding quality. We inject budgets additively into the value path rather than through a separate controller or router because the value path is where history tokens are already modified by the reflective gate, collapsing the two-module decomposition into one surface and accepting the cost that budget magnitude must be tuned via lambda. We use exponential decay beta per chunk rather than a learned decay network because the decay should track how quickly a mutation's error is absorbed by subsequent generation, accepting the cost that a fixed beta may be suboptimal for long horizons. A domain expert would not describe this as StreamingR2V plus OmniVCus plus VideoMage because the transition-indexed budget propagation is a new state variable whose update rule couples mutation events to value-path injection, which none of those methods possess.

**Why it measures what we claim.** The per-transition budget B[t] measures mutation-attributable error because the assumption is that the identity residual measured immediately after a reference-set change is dominated by the newly inserted or removed subject; this assumption fails when a mutation coincides with a large scene change, in which case B[t] reflects scene-change error rather than cast-membership error — which is why we subtract the counterfactual residual computed with the pre-mutation reference set. The decayed injection lambda * beta^(c-t) * B[t] measures how much a past mutation still affects the current chunk because the assumption is that error absorption is exponential in chunk distance; this assumption fails when a subject is re-referenced or occluded, in which case the decayed budget understates the true residual, and we therefore report budgets as non-decaying attribution weights when the measured beta_s is unstable. The identity residual computed against R_c measures subject fidelity because the assumption is that embedding distance in the reference space is monotone in perceptual identity preservation; this assumption fails when two subjects share similar embeddings, in which case the residual reflects embedding collision rather than identity loss, and we therefore match generated crops to references by the subject's token span rather than by nearest-neighbor embedding.

## Contribution

(1) A transition-indexed error budget mechanism that maintains per-mutation residual vectors and injects them into the value path of a streaming diffusion Transformer, making error accumulation a function of cast-membership changes rather than rollout depth alone. (2) A design principle that mutation-induced error must be attributed at the transition event and propagated through the same value surface where history tokens are modified, enabling separable per-subject error accounting under multi-subject composition. (3) A streaming evaluation protocol that measures per-transition identity residual as a function of chunks since the last reference-set mutation.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | StreamingR2V cast-mutation benchmark (primary); synthetic cast mutations injected into OmniVCus and VideoMage test clips (secondary) | Contains mid-clip insertions and removals; tests generality |
| Primary metric | Post-mutation identity residual: cosine distance between CLIP ViT-L/14 embeddings of generated subject crops (matched by subject token span) and reference images, averaged over the 3 chunks immediately after each mutation | Directly measures cast-membership error |
| Secondary metric | Per-transition attribution accuracy: Pearson correlation between budget magnitude ||B[t][s]|| and measured post-mutation residual for subject s | Tests that the transition index, not extra state, drives the gain |
| Baseline | StreamingR2V | Depth-indexed banks, no transition attribution |
| Baseline | OmniVCus | Feedforward multi-subject, no streaming mutation state |
| Baseline | VideoMage | Static multi-subject LoRAs, no cast changes |
| Ablation-of-ours | TIEB without budget injection | Isolates value-path budget contribution |
| Ablation-of-ours | TIEB with depth-indexed bank of identical capacity and injection strength (no transition index) | Isolates transition indexing from extra state |
| Ablation-of-ours | TIEB with shared-value injection (no per-subject token mask) | Tests the load-bearing assumption that injection must be subject-indexed |
| Diagnostic | Mutation-only vs. mutation+scene-change split; residual measured with and without counterfactual subtraction | Tests the assumption that residual is dominated by the inserted subject |

### Why this setup validates the claim

The central claim is that indexing error budgets by cast-mutation event, rather than by rollout depth, lets a streaming generator attribute and correct identity drift specifically to newly inserted or removed subjects. The benchmark must therefore contain mid-clip reference-set changes, which is exactly what the StreamingR2V cast-mutation setting provides; a static multi-subject dataset would make the transition index vacuous. StreamingR2V is the right primary baseline because it shares our streaming, interactive setting and already uses history-error banks, so any gain we show is attributable to transition indexing rather than to streaming itself. OmniVCus and VideoMage test the complementary sub-claim that feedforward multi-subject conditioning and disentangled subject/motion LoRAs do not by themselves solve mutation-time drift. The ablation removes only the budget injection, so it isolates whether the value-path budget, not the inherited gate or LoRAs, produces the effect. The depth-indexed-bank ablation of identical capacity and injection strength is the decisive control for the novelty claim: if it matches full TIEB, the gain comes from extra state rather than from the transition index. The shared-value-injection ablation directly tests the load-bearing assumption that a budget added to the whole v_hist contaminates other subjects. Post-mutation identity residual is the right metric because it is computed on the chunks immediately after a cast change, the only place where the predicted mechanism should act; a whole-video average would dilute the signal. The diagnostic split of mutation-only versus mutation+scene-change clips, with and without counterfactual subtraction, tests whether the residual is dominated by the inserted subject rather than by scene change.

### Expected outcome and causal chain

**vs. StreamingR2V** — On a case where a new subject is inserted at chunk k after a long history, the baseline produces identity drift in the inserted subject's first few chunks because its depth-indexed banks cannot tell a subject present for many chunks from one inserted one chunk ago. Our method instead seeds a fresh transition budget from the inserted subject's reference embedding and injects it into the value path, so we expect a concentrated residual drop in the chunks immediately after insertion, with parity on chunks far from any mutation.

**vs. OmniVCus** — On a case where the reference set changes mid-stream, the baseline produces stale conditioning because its feedforward multi-subject framework assumes a fixed cast fixed before generation. Our method instead maintains a sparse transition dictionary that is updated at each mutation and decays with chunk distance, so we expect a visible gap on the mutation-adjacent subset but near-parity on static-cast clips.

**vs. VideoMage** — On a case where a subject is inserted and then must interact with an existing subject under a motion pattern, the baseline produces identity bleeding because its subject and motion LoRAs are fit to a fixed cast and have no mutation state. Our method instead combines the transition budget with multi-subject embeddings and disentangled motion LoRAs, so we expect better identity retention for the inserted subject specifically, with the largest gap on interactive-motion clips.

**vs. TIEB without budget injection** — On the same mutation-adjacent chunks, the ablation should show residual close to the StreamingR2V baseline, confirming that the reflective gate and LoRAs alone do not produce the gain; if the ablation matches full TIEB, the transition budget is not doing the claimed work.

**vs. TIEB with depth-indexed bank (identical capacity and injection strength)** — If the depth-indexed bank matches full TIEB on post-mutation residual, the gain is from extra state rather than from transition indexing; we expect full TIEB to win specifically on the mutation-adjacent subset and to tie on mutation-distant chunks.

**vs. TIEB with shared-value injection (no per-subject token mask)** — If the unmasked variant matches full TIEB, the load-bearing assumption that injection must be subject-indexed is false; we expect the unmasked variant to show cross-subject contamination, measured as a residual increase on non-mutated subjects in the same chunk.

**Diagnostic: mutation-only vs. mutation+scene-change** — We expect the counterfactual-subtracted budget to track the inserted subject's residual in mutation-only clips and to remove the scene-change component in mutation+scene-change clips; if the raw residual and the counterfactual residual are indistinguishable, the residual is not dominated by the inserted subject and the attribution claim fails.

### What would falsify this idea

If the identity-residual gain is uniform across mutation-adjacent and mutation-distant chunks rather than concentrated right after cast changes, or if the no-budget ablation matches full TIEB, then the transition-indexed budget is not attributing mutation error and the central claim is wrong. Likewise, if the depth-indexed bank of identical capacity matches full TIEB, or if the unmasked shared-value injection matches full TIEB, the gain is attributable to extra state or to non-subject-indexed perturbation rather than to transition-indexed attribution.

## References

1. StreamingR2V: Towards Long and Interactive Reference-to-Video Generation
