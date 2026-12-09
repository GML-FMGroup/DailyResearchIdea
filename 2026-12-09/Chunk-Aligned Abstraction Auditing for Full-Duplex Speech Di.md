# Chunk-Aligned Abstraction Auditing for Full-Duplex Speech Dialogue

## Motivation

Across full-duplex speech-dialogue systems, the spoken channel commits to content before the reasoning channel is settled, and no existing work enforces that what is spoken is a sound abstraction of what is currently believed. In the anchor-producer architecture of 'Speak Early, Commit Late' (Sophon-Realtime v2), the anchor reads the EP's partial reasoning before each clause and a commitment policy blocks verdicts and numbers, but the anchor's clause boundaries are free and unverified, so a clause may verbalize a premise the EP later discards; SALMONN-omni (E3/E6) and Freeze-Omni (E1/E7) likewise produce fluent speech without any clause-level guarantee tying emitted content to the model's current belief state. The structural root cause is that reasoning-chunk boundaries and speech-clause boundaries are two independent schedules, so no compositional relation can be checked at emission time.

## Key Insight

If speech-clause boundaries are forced to coincide with EP reasoning-chunk boundaries via a shared chunking schedule, then each emitted clause has a single well-defined EP chunk it can be checked against, making clause-to-belief soundness a decidable local predicate at every clause boundary rather than a global property of the whole utterance.

## Method

**What it is.** We introduce CABA (Chunk-Aligned Belief Abstraction), a clause-emission gate for full-duplex anchor-producer dialogue. Inputs: the EP's streaming reasoning trace, the anchor's candidate clause, and the shared chunking schedule. Output: either an emitted clause certified as a sound abstraction of exactly one EP chunk, or a hold signal that returns the candidate to the anchor for regeneration against the same chunk.

**Load-bearing assumption (stated explicitly).** CABA assumes that the EP's learned reasoning-chunk delimiters mark genuine, semantically coherent reasoning-unit boundaries such that each emitted speech clause can be certified against exactly one chunk, making clause-to-belief soundness a well-defined local predicate. This assumption is load-bearing: if a chunk is later revised, an entailment check against that chunk at time t certifies a clause against a belief the EP subsequently discards. To make soundness conditional on chunk stability rather than assuming it, every EP chunk carries a monotonically increasing version/commit token, and any emitted clause whose source chunk is later revised is invalidated (re-verified or marked UNVERIFIED). The EP delimiter policy is trained and validated against a proposition-boundary criterion (a held-out set of 512 EP traces annotated for proposition boundaries; delimiter precision/recall reported) rather than a fixed budget k=1 alone.

**How it works.** The core operation is a three-phase loop at every clause boundary.

```pseudocode
# Shared chunking schedule: EP and anchor share one boundary clock
# EP emits a reasoning-chunk delimiter (learned; validated against proposition-boundary
# criterion on 512 annotated traces; fixed budget k=1 chunk per clause)
CHUNK_BOUNDARY = EP emits a reasoning-chunk delimiter

for each clause boundary t:
    c_t   = EP_reasoning_chunk[t]            # the single chunk the anchor may verbalize
    v_t   = EP_chunk_version[t]              # monotonically increasing commit token
    a_t   = Anchor.generate_clause(c_t)      # anchor conditioned ONLY on c_t (no lookahead)
    # Soundness predicate: a_t must be an abstraction of c_t
    ent   = Entailment(c_t, a_t)             # NLI verifier: does c_t entail a_t?
    cov   = Coverage(a_t, c_t)               # token-level attribution of a_t to c_t
    if ent == ENTAILED and cov >= tau_cov (=0.9):
        emit a_t; t += 1
    else:
        a_t = Anchor.regenerate(c_t, constraint=ent, cov)  # max 2 retries
        if still unsound: emit a_t but mark UNVERIFIED (logged, commitment policy still applies)
    # Revision-aware certification: if c_t is revised after emission, invalidate a_t
    if EP_chunk_version[t] > v_t:
        mark a_t REVISED; re-verify against new c_t (same predicate, max 1 re-check)
```

The shared schedule is enforced by a boundary controller that blocks the anchor from starting clause t+1 until the EP has closed chunk t; because the anchor is already paced by queued speech (Sophon-Realtime v2), this adds no wall-clock cost when the EP stays ahead. The commitment policy from the prior system remains in force on top of CABA: verdicts and numbers require EP support regardless of entailment.

**Why this design.** We chose a hard shared chunking schedule over independently-trained clause and chunk segmenters because the soundness predicate is only well-defined when each clause maps to exactly one chunk; the trade-off is that a slow EP stalls the anchor, costing latency when reasoning lags speech. We chose an entailment-plus-coverage predicate over a single scalar confidence because entailment alone permits a clause that drops critical content and coverage alone permits a clause that adds unsupported content; requiring both costs two verifier passes per clause but closes both failure directions. We chose regeneration-against-the-same-chunk over advancing to the next chunk on failure because advancing would let the anchor verbalize a premise the EP has not yet committed to, which is precisely the failure the design targets; the cost is a bounded retry budget (2) that can leave a clause UNVERIFIED. A domain expert would not describe this as a variant of 'Speak Early, Commit Late': that system's commitment policy gates only verdicts and numbers using EP support, whereas CABA gates every clause using a typed abstraction relation (entailment + coverage) against a boundary-aligned chunk, so the object being verified and the verification relation are both different.

**Why it measures what we claim.** `Entailment(c_t, a_t)` measures clause-to-belief soundness because we assume the NLI verifier's entailment judgment is a faithful proxy for 'a_t states nothing the EP chunk c_t does not support'; this assumption fails when the verifier is fooled by lexical overlap (e.g., a clause rephrasing a discarded premise with shared tokens), in which case it reflects surface similarity rather than belief fidelity. `Coverage(a_t, c_t)` measures abstraction faithfulness because we assume token-level attribution captures whether the clause preserves the chunk's load-bearing content; this fails when attribution misses implicit inferences, in which case it reflects lexical recall rather than semantic preservation. The shared `CHUNK_BOUNDARY` schedule measures the alignment invariant because we assume chunk delimiters mark genuine reasoning-unit boundaries; this fails when the EP's delimiter policy is mis-calibrated, in which case alignment is nominal rather than semantic. The revision-aware version token measures chunk stability because we assume a chunk's version is a faithful indicator of whether its content has been revised; this fails when the EP revises content without bumping the version, in which case a clause certified against a stale chunk is not invalidated.

## Contribution

['CABA, a clause-emission gate that enforces a typed clause-to-belief abstraction relation (entailment plus coverage) at every clause boundary in a full-duplex anchor-producer dialogue system.', 'A shared chunking schedule that forces speech-clause boundaries to coincide with EP reasoning-chunk boundaries, making clause-level soundness a local decidable predicate rather than a global utterance property.', 'A regeneration protocol that constrains the anchor to the same EP chunk on verification failure, preventing verbalization of premises the EP has not committed to.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Big Bench Audio (1,000 questions) | Same questions used for anchor-EP claims, enabling direct comparison. |
| Primary metric | Spoken-answer accuracy with retraction rate | Captures both correctness of what is said and unsupported-commitment failures. |
| Baseline | Speak-Early-Commit-Late (commitment policy only) | Tests whether clause-level gating beats verdict-only gating. |
| Baseline | Direct-answer full-duplex model | Tests whether anchor-EP structure alone accounts for gains. |
| Baseline | OpenAI realtime voice models | External reference point on the same public leaderboard. |
| Ablation-of-ours | CABA with entailment-only predicate | Isolates whether coverage closes the content-dropping direction. |
| Ablation-of-ours | CABA without revision-aware version tokens | Isolates whether chunk-stability invalidation closes the discarded-premise direction. |
| Calibration set | 512 held-out anchor-EP clause/chunk pairs, human-annotated for soundness | Grounds the NLI and coverage proxies empirically. |

### Why this setup validates the claim

The central claim is that gating every clause with a typed abstraction relation (entailment plus coverage against a boundary-aligned EP chunk) reduces unsupported spoken content beyond what a verdict-only commitment policy achieves. Big Bench Audio is the right dataset because it contains questions where partial reasoning is spoken before the verdict is settled, so unsupported intermediate clauses are the failure mode of interest, not a rarity. The Speak-Early-Commit-Late baseline tests the sub-claim that verdict-level gating is insufficient: if CABA's gain over it is concentrated on questions with multi-step reasoning, the clause-level mechanism is doing the work. The direct-answer baseline tests whether the anchor-EP structure alone, without any gating, explains the improvement; parity here would undercut the claim. The entailment-only ablation is the diagnostic: it should recover the coverage direction's benefit only on content-dropping failures, not on added-content failures, which is exactly the pattern predicted if the two verifier passes close two distinct directions. The revision-aware ablation tests the load-bearing assumption: if removing version tokens does not increase retractions on discarded-premise cases, chunk stability is not the mechanism. The 512-pair calibration set measures the NLI verifier's and coverage metric's agreement with human soundness judgments, reporting precision, recall, and false-accept rate on discarded-premise cases, so the proxy validity is empirically grounded rather than assumed. Spoken-answer accuracy is the right primary metric because CABA is designed to change what is actually said, not internal reasoning quality; retraction rate is reported alongside because the commitment policy still runs on top, so a gain that came only from suppressing all commitments would show as flat accuracy with collapsed retractions.

### Expected outcome and causal chain

**vs. Speak-Early-Commit-Late (commitment policy only)** — On a case where the EP has committed to premise A but is still evaluating discarded premise B, the baseline anchor can verbalize B as an intermediate clause because the commitment policy gates only verdicts and numbers, not premises. Our method instead regenerates that clause against the same chunk because entailment against the current EP chunk fails, so we expect a noticeable gap on multi-step reasoning subsets and near-parity on single-fact questions where no intermediate premise is ever spoken. The revision-aware version tokens should further reduce retractions on cases where the EP revises a chunk after the anchor has already spoken it, so we expect the gap to be largest on questions with late-arriving corrections.

**vs. Direct-answer full-duplex model** — On a case requiring several reasoning steps before a verdict, the direct-answer baseline produces a fluent but unsupported answer because it has no separation between private reasoning and spoken output. Our method instead paces the anchor behind verified EP chunks, so we expect a large accuracy gap on reasoning-heavy questions but only a modest gap on simple factual ones, with a small first-sound delay cost visible on the simple subset.

**vs. OpenAI realtime voice models** — On a case with context-dependent barge-in and a discarded premise, closed realtime models tend to answer from surface context because they lack an explicit typed abstraction check between reasoning and speech. Our method instead holds the clause until coverage and entailment both pass, so we expect competitive-or-better spoken accuracy on the reasoning subset and parity elsewhere, with the gap concentrated where retractions would otherwise occur.

**vs. CABA without revision-aware version tokens** — On a case where the EP revises a chunk after emission, the ablation cannot invalidate the already-spoken clause, so it should show higher retraction rates and lower spoken accuracy on late-correction questions. Our method instead re-verifies against the new chunk, so we expect the full system to match the ablation on stable-chunk questions and outperform it specifically on questions with mid-stream revisions, confirming that chunk stability is the mechanism the version tokens address.

### What would falsify this idea

If CABA's gain over the commitment-policy baseline is uniform across question types rather than concentrated on multi-step reasoning questions, or if the entailment-only ablation matches full CABA on content-dropping failures, or if the revision-aware ablation matches full CABA on late-correction questions, then the clause-level abstraction gate and its chunk-stability mechanism are not doing the work the claim assigns to them and the central claim is wrong.

## References

1. Speak Early, Commit Late: An Anchor-Producer Architecture for Thinking While Speaking in a Full-Duplex Voice Model
