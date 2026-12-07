# Action-Indexed Associative Memory for Video World Models

## Motivation

Existing video world models that maintain long-horizon consistency — VRAG-style global-state conditioning (E6) and PokéWorld's stateful/paired-rollout training (E10) — both treat memory as conditioning over an externally supplied state representation, so recalled facts are only ever shown to be bound to a fixed schema (the Emerald program state) rather than to arbitrary action histories. Structurally this means the model never has to re-derive a recalled fact from the specific trajectory that produced it: a shared global state vector is read off identically regardless of which action sequence led there, so two divergent histories that reach superficially similar states become indistinguishable to the memory read. The binding between action history and recalled content is therefore never made learnable or testable, and long-context disagreement with distant history (the gap PokéWorld documents) is a direct consequence.

## Key Insight

If memory addressing is a function of the action-history embedding rather than of a shared global state, then two trajectories that diverge only in early actions necessarily retrieve different memory content, which forces recalled facts to be re-derived from the trajectory and makes action-to-fact binding directly testable via counterfactual divergence.

## Method

**What it is.** FARA (Fact Addressing by Retrieved Actions) is a video world model whose long-term memory is an action-indexed associative store rather than a conditioning vector over a fixed state schema. Inputs: current observation frame, action-history embedding h_t (a causal transformer over the action/input token sequence), and the current action a_t. Outputs: a retrieved memory key-value read m_t and the next predicted frame block. The store holds (key, value) pairs where keys are action-history embeddings and values are latent fact codes; retrieval is gated by h_t itself, so the read is a function of the trajectory, not of any externally supplied state.

**Load-bearing assumption (stated explicitly).** The action-history embedding h_t is assumed to be a sufficient and faithful index for memory retrieval: trajectories that diverge in early actions are assumed to map to distinguishable h_t and to retrieve proportionally different facts, so the divergence-ratio objective L_bind = ||m_A - m_B||^2 / ||h_A - h_B||^2 is a valid proxy for action-to-fact binding rather than a reward for arbitrary sensitivity to action noise. This assumption is unverified and is directly tested by the fact-equality-conditioned margin loss and the decoder-attribution check below.

**How it works.**
```pseudocode
# Phase 1: action-history encoder (causal, 512-dim, 12 layers)
h_t = ActionEncoder(a_1, ..., a_t)          # embedding of the whole trajectory prefix

# Phase 2: action-to-memory addressing
#   keys K in R^{N x 512}, values V in R^{N x 256}, N up to 4096 slots
q_t   = W_q h_t                              # query from trajectory, not from state
scores = (q_t @ K^T) / sqrt(512)            # addressing logits over all slots
gate   = sigmoid(W_g h_t + b_g)             # scalar per-slot write/read gate
w_t    = softmax(scores) * gate             # gated associative read weights
m_t    = w_t @ V                            # retrieved fact code

# Phase 3: conditioned generation
z_t    = FrameEncoder(x_t)                  # current frame latent
cond   = MLP([z_t ; m_t ; h_t])             # memory + trajectory conditioning
x_{t+1} = DiffusionDecoder(cond)            # predicts next frame block

# Phase 4: counterfactual paired-rollout training
#   two branches share prefix a_{1:k}, diverge at action k+1
h_A = ActionEncoder(a_{1:k}, a^A_{k+1}, ...)
h_B = ActionEncoder(a_{1:k}, a^B_{k+1}, ...)
m_A, m_B = retrieve(h_A), retrieve(h_B)
L_gen   = diffusion_loss(x_{t+1}, x^true)          # per branch
# fact-equality-conditioned margin loss (replaces raw divergence ratio)
#   label from PokéLogic program-state annotations: y=1 if facts differ, y=0 if facts equal
if y == 1:   # true fact-diverging pair
    L_bind = max(0, margin - ||m_A - m_B||^2 / (||h_A - h_B||^2 + eps))   # margin=0.5
else:        # fact-converging pair
    L_bind = ||m_A - m_B||^2                                              # attraction term
L_gate  = -log gate_A - log gate_B                  # keep gates active
L = L_gen + lambda_bind * L_bind + lambda_gate * L_gate   # lambda_bind=0.5, lambda_gate=0.01

# Phase 5: decoder-attribution check (inference-time diagnostic)
#   zero the read m_t and measure drop in history-dependent event consistency
m_t_zero = 0
x_{t+1}_zero = DiffusionDecoder(MLP([z_t ; m_t_zero ; h_t]))
```

**Why this design.** We chose an action-history embedding as the memory query over a global state vector (as in VRAG / PokéWorld) because the state vector is read identically for divergent histories, accepting the cost that the action encoder must be trained jointly and adds a second optimization surface. We chose a multiplicative gate `sigmoid(W_g h_t)` over a softmax-only read because softmax alone always mixes all slots and cannot express 'this fact is irrelevant to this trajectory', accepting the cost that the gate can collapse to zero and requires the `L_gate` regularizer. We chose the counterfactual binding loss `L_bind` over plain stateful training because stateful training only rewards recall when histories agree, accepting the cost that paired rollouts double generation compute. We chose a latent fact-code value store over raw pixel or frame storage because pixel storage would make retrieval a nearest-neighbor frame lookup (the Toolformer/Gorilla/RAG shape), accepting the cost that fact codes are not human-interpretable. A domain expert would not describe FARA as a variant of VRAG or PokéWorld because the memory read is a learned function of the trajectory embedding and is trained by a fact-equality-conditioned margin objective that neither prior method contains.

**Why it measures what we claim.** The quantity `L_bind` measures action-to-fact binding because we assume that two trajectories sharing a prefix and diverging only at action k+1 should retrieve proportionally different facts when their ground-truth facts differ, so the margin term isolates divergence attributable to the trajectory; this assumption fails when the two histories genuinely converge to the same fact (e.g., both actions lead to the same game event), in which case the ratio reflects spurious sensitivity to irrelevant action differences rather than binding — this is why the loss is conditioned on the program-state fact-equality label y, with an attraction term for y=0 pairs. The gate scalar `gate = sigmoid(W_g h_t)` measures trajectory-conditioned relevance because we assume a fact is relevant to a trajectory iff its key is close to the trajectory embedding; this assumption fails when a fact is relevant for reasons not encoded in the action history (e.g., a fact established before the context window), in which case the gate reflects recency rather than relevance. The retrieval weights `w_t` measure which stored facts the model attributes the current prediction to because we assume the decoder uses `m_t` linearly; this assumption fails when the decoder ignores `m_t` and relies on `z_t`, in which case `w_t` reflects an unused read path — this is directly tested by the Phase 5 decoder-attribution check (zeroing `m_t` at inference and measuring the drop in history-dependent event consistency). Block (D) closes the chain from these three quantities to the motivation-level concept of action-indexed binding.

## Contribution

['A video world model architecture (FARA) in which long-term memory is an action-indexed associative store with a learned action-to-memory addressing function and a trajectory-conditioned read gate, replacing global-state conditioning.', 'A counterfactual paired-rollout training objective (divergence-ratio binding loss plus gate regularizer) that forces recalled facts to be re-derived from the specific action trajectory rather than read off a shared state.', 'A diagnostic protocol that tests action-to-fact binding by measuring retrieval divergence under early-action counterfactuals, distinguishing genuine trajectory binding from schema-conditioned recall.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | PokéLogic (Pokémon Emerald long-context gameplay) | Hours-long history-dependent events stress distant-fact recall |
| Primary metric | History-dependent event consistency rate | Directly measures whether retrieved facts drive outcomes |
| Baseline | Standard training (PokéWorld pretrain-only) | Tests whether action-indexed memory beats no explicit memory |
| Baseline | VRAG-style global state conditioning | Tests whether trajectory queries beat fixed state schema |
| Baseline | Softmax-only retrieval (no gate) | Tests whether gating is needed for relevance selectivity |
| Ablation-of-ours | FARA without L_bind (paired-rollout binding loss) | Tests whether divergence-ratio objective drives binding |
| Ablation-of-ours | FARA with raw divergence-ratio L_bind (no fact-equality conditioning) | Tests whether fact-equality labels are necessary |
| Diagnostic | Zero-the-read ablation (m_t=0 at inference) | Tests whether m_t actually drives the decoder |

### Why this setup validates the claim

The central claim is that an action-history-indexed associative memory, trained with a fact-equality-conditioned margin binding objective, binds stored facts to trajectories better than conditioning on a fixed global state. PokéLogic is the right dataset because its events are genuinely history-dependent: the partner chosen at the start and story flags set minutes earlier determine what should appear on screen, so a model that cannot retrieve distant facts will visibly fail. The standard-training baseline isolates the contribution of explicit memory over none; the VRAG-style baseline isolates the contribution of a trajectory query over a fixed state vector, which is our specific design choice; the softmax-only baseline isolates the gating mechanism. The no-L_bind ablation is the load-bearing test: if the binding loss is what makes retrieval sensitive to action divergence, removing it should collapse the gain. The raw-ratio ablation tests whether the fact-equality conditioning (using PokéLogic's program-state annotations) is necessary to avoid training the store to separate memories that should be identical. The zero-the-read diagnostic directly tests the decoder-attribution assumption: if zeroing m_t at inference does not reduce history-dependent event consistency, the read path is unused and the binding claim is unsupported. History-dependent event consistency is the right metric because it is the only one that cannot be satisfied by local visual plausibility — it requires the retrieved fact to actually reach the decoder.

### Expected outcome and causal chain

**vs. Standard training (PokéWorld pretrain-only)** — On a case where the model revisits a town after a partner was chosen hours earlier, the baseline produces a partner-agnostic scene because its context window cannot carry the original choice forward. Our method instead retrieves the stored fact code keyed by the trajectory embedding that encoded the choice, because the associative store persists beyond the context window. We expect a noticeable gap on partner-recall and history-dependent event subsets but rough parity on short-horizon local-motion clips.

**vs. VRAG-style global state conditioning** — On a case where two playthroughs share a prefix but diverge at one action (e.g., choosing a different partner), the baseline produces identical retrieved state and therefore identical downstream events because its state vector is read the same way for both histories. Our method instead produces divergent memory reads because the query is the action-history embedding, which differs across the two branches. We expect a clear separation on the counterfactual paired-rollout subset, with the gap concentrated exactly where histories diverge.

**vs. Softmax-only retrieval (no gate)** — On a case where most stored facts are irrelevant to the current trajectory, the baseline produces a blurred read that mixes all slots because softmax always normalizes over the full store. Our method instead suppresses irrelevant slots via the trajectory-conditioned gate, so the read is dominated by the few relevant facts. We expect higher event consistency on long-tail, fact-sparse segments, with the advantage shrinking when many facts are simultaneously relevant.

**vs. FARA without L_bind** — On a case where two histories diverge only at action k+1 but should yield different facts, the ablation produces nearly identical reads because nothing forces the read to track trajectory divergence. Our method instead separates the reads proportionally to the divergence via the fact-equality-conditioned margin objective, so we expect the ablation to match ours on recall-when-histories-agree but to fall behind on counterfactual divergence cases.

**vs. FARA with raw divergence-ratio L_bind (no fact-equality conditioning)** — On a case where two divergent histories genuinely converge to the same fact (both actions lead to the same game event), the raw-ratio ablation produces unnecessarily separated reads because the ratio rewards spurious sensitivity to irrelevant action differences. Our method instead applies an attraction term for fact-converging pairs (y=0), so the reads remain close when the ground-truth facts are equal. We expect the raw-ratio ablation to show lower consistency on fact-converging pairs and no advantage on fact-diverging pairs, confirming that the fact-equality labels are necessary.

**vs. Zero-the-read diagnostic (m_t=0 at inference)** — On history-dependent event cases, zeroing the read should cause a large drop in event consistency if m_t drives the decoder. We expect a significant drop (e.g., >20 percentage points) on partner-recall and history-dependent event subsets, and a smaller drop on short-horizon local-motion clips. If the drop is small, the read path is unused and the binding claim is unsupported.

### What would falsify this idea

If FARA's gain over the VRAG-style baseline were uniform across all subsets rather than concentrated on the counterfactual divergence cases, the trajectory-query mechanism would not be doing the claimed work. Likewise, if removing L_bind left history-dependent consistency unchanged, the divergence-ratio binding objective would be unnecessary and the central claim would be wrong. Additionally, if the zero-the-read diagnostic shows no drop in history-dependent event consistency, the decoder does not use m_t and the binding claim is unsupported.

## References

1. PokéWorld: Training Video World Models for an Hours-Long Role-Playing Game
