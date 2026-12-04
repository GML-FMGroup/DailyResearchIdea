# Action-Tagged State Ledgers with Reversible Updates for Long-Horizon Video World Models

## Motivation

Long-horizon memory coherence in action-conditioned video world models is currently treated as a capacity problem: ABot-World-0.5 reports that multi-agent reactions and long-term memory plateau at 5B parameters and only unlock at 30B, while Learning World Models for Interactive Video Generation (VRAG) attributes long-term incoherence to insufficient memory mechanisms and compounding error that is 'inherently irreducible' in naive autoregression. Both branches therefore scale parameters or add retrieval rather than enforcing any structural property on how an action is allowed to revise remembered state, so nothing in either model prevents an action-conditioned update from silently overwriting or contradicting an earlier state entry — the plateau is a symptom of memory that is not closed under action-induced revision.

## Key Insight

If every remembered state entry is tagged with the action token that produced it and every revision is forced through a reversible action-conditioned update with a consistency check, then memory coherence becomes an invariant of the update operator rather than a function of parameter count, so a 5B model can maintain long-horizon consistency that previously required 30B.

## Method

**What it is.** We introduce LEDGER (Ledgered Event-consistent Dynamics with Guarded Editable Revision), a structured global-state memory for action-conditioned video world models. Inputs: a stream of action tokens $a_t$ and the model's per-step latent state $s_t$. Outputs: a global state ledger $L_t$ (a set of action-tagged entries) and a coherence score $c_t$ used to gate rollout continuation.

**Load-bearing assumption (stated explicitly).** LEDGER assumes that the extracted entity-level state deltas produced by an action-conditioned video model are additive and invertible in the extracted entity space, so that a recorded inverse delta ($-\delta$) exactly undoes an action-induced state revision and a replayed tag reproduces the recorded value within $\tau$. This assumption is exact only for entries whose update is additive in the extracted entity space; it fails for non-additive, contact-mediated dynamics (gravity, collisions, multi-agent reactions). To bound how often rollback is exact, we add a diagnostic that measures the fraction of extracted deltas that are non-additive on the ABot-World-0.5 contact subsets (see experiment). For entries where the assumption fails, LEDGER falls back to a flag-and-preserve path: the entry is flagged, its tag is replayed, and it is un-flagged only if the replay reproduces the recorded value within $\tau$; otherwise it remains flagged and is preserved without applying an inverse. The coherence score $c_t$ is calibrated against replay noise by running the replay step with $K=5$ seeds and modeling the variance of the replayed value; an entry is considered inconsistent only if the recorded value lies outside the $95\%$ confidence interval of the multi-seed replay distribution.

**How it works.**

```pseudocode
LEDGER rollout, given video model M, action stream a_1..a_T, horizon H=8, consistency threshold tau=0.15, replay seeds K=5
L_0 = {}                                  # empty ledger
for t = 1..T:
    s_t = M(s_{t-1}, a_t)                 # action-conditioned latent step
    # (1) PROPOSE: extract candidate state entries from the new latent
    entries_t = extract_entities(s_t)     # object poses (x,y,z,quaternion), contact flags (binary per pair), gravity state (3-vector)
    # (2) TAG: attach the producing action token to every entry
    for e in entries_t: e.tag = a_t
    # (3) REVISE with rollback: for each prior entry e' whose entity matches e,
    #     apply the action-conditioned update and record an inverse
    for e in entries_t:
        e' = match(L_{t-1}, e.entity)     # match by entity id from extract_entities; if multiple, use nearest in latent space (L2 distance < 0.1)
        if e' is None:
            L_t.add(e)
        else:
            delta = e.value - e'.value
            inverse = -delta             # rollback record (exact only for additive updates)
            if consistency_ok(e', e, tau):   # consistency_ok: L2 distance between e.value and e'.value + delta < tau
                L_t.replace(e', e, inverse=inverse, tag=a_t)
            else:
                L_t.flag(e', reason='contradiction', tag=a_t)
    # (4) CONSISTENCY CHECK: re-derive each flagged entry by replaying its tag
    for f in L_t.flagged:
        replay_values = [M(s_{f.t-1}, f.tag) for _ in range(K)]   # K=5 seeds
        mu = mean(replay_values); sigma = std(replay_values)
        if distance(f.value, mu) < 1.96 * sigma / sqrt(K) + tau:   # 95% CI + tau tolerance
            L_t.unflag(f)
    c_t = 1 - |L_t.flagged| / |L_t|
    if c_t < tau: break                  # gate rollout continuation
```

Hyperparameters: horizon $H=8$ between ledger flushes; consistency threshold $\tau=0.15$ in normalized latent distance (L2 on unit-normalized pose vectors); rollback records retained for the last $H$ steps; replay seeds $K=5$ for multi-seed unflagging. The ledger is a persistent keyed store (entity id → (value, tag, inverse)), not a learned module.

**Why this design.** We chose an explicit action-tagged ledger over VRAG-style retrieval augmentation because retrieval cannot represent the *inverse* of an update, so it cannot distinguish a state that was revised by action $a$ from one that merely resembles it — accepting the cost that the ledger must be maintained outside the video model and adds $O(|L|)$ bookkeeping per step. We chose a rollback record over a learned consistency head because a learned head cannot manufacture the algebraic inverse of an action-induced delta when the underlying dynamics are coupled (the anti-pattern of asserting independence over coupled variables), accepting the cost that rollback is exact only for entries whose update is additive in the extracted entity space. We chose a replay-based unflagging step over simply discarding flagged entries because discarding loses the causal trace that later steps need, accepting the cost of one extra forward pass per flagged entry. A domain expert would not describe LEDGER as a variant of VRAG or of ABot-World-0.5's EventAlign: VRAG retrieves past latents and EventAlign binds prompts to latents, whereas LEDGER enforces a *closure property* on the update operator (every revision has a recorded inverse and a re-derivable tag) that neither retrieval nor alignment provides.

**Why it measures what we claim.** The flagged-entry ratio $1 - c_t$ measures *memory coherence under action-induced revision* because we assume that an entry whose replayed tag fails to reproduce its recorded value within $\tau$ is one that was revised inconsistently; this assumption fails when the video model's replay is itself stochastic across seeds, in which case the ratio reflects replay noise rather than incoherence. To calibrate against this failure, we run the replay with $K=5$ seeds and model the variance of the replayed value, so that an entry is flagged only if the recorded value lies outside the $95\%$ confidence interval of the multi-seed replay distribution plus $\tau$. The rollback record measures *reversibility* because we assume the extracted entity deltas are additive in the entity space; this assumption fails when an action produces a non-additive (e.g., contact-mediated) state change, in which case the record reflects a linearized approximation rather than the true inverse. We quantify this failure by measuring the fraction of non-additive deltas on contact subsets. The tag on each entry measures *traceability* because we assume the action token is a sufficient statistic for the state transition that produced the entry; this assumption fails when two distinct actions yield the same latent (action aliasing), in which case the tag reflects an equivalence class of actions rather than a unique cause.

## Contribution

['A structured global-state ledger (LEDGER) for action-conditioned video world models in which every entry carries the action token that produced it and every revision carries an explicit inverse, making memory coherence an invariant of the update operator rather than a function of parameter count.', 'A rollback-and-replay consistency protocol that detects and re-derives incoherent state revisions at rollout time, yielding a per-step coherence score that can gate continuation.', 'An analysis of where the additivity and action-sufficiency assumptions behind ledger updates break (contact-mediated and aliased transitions), with a flagging mechanism that surfaces these cases rather than silently absorbing them.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | ABot-World-0.5 interaction suite, 150K subset (fixed) | Long-horizon dynamics expose compounding revision errors |
| Primary metric | Physical reliability score across dynamics | Directly probes action-induced state coherence |
| Baseline | Iris-5B (action-conditioned video) | Tests whether ledger improves scaling reliability |
| Baseline | VRAG retrieval augmentation | Tests whether explicit inverses beat retrieval |
| Baseline | No-memory autoregressive rollout | Tests whether ledger beats naive accumulation |
| Baseline | Capacity-matched learned memory (5B + 1M-param memory module) | Isolates structure from extra memory capacity |
| Ablation-of-ours | LEDGER without rollback records | Isolates the inverse-closure sub-claim |
| Ablation-of-ours | LEDGER with single-seed replay (K=1) | Isolates the effect of replay-noise calibration |

### Why this setup validates the claim

The central claim is that action-tagged entries with recorded inverses and re-derivable tags enforce a closure property that retrieval or alignment cannot, and that this closure is what sustains physical reliability as interaction data scales. The ABot-World-0.5 suite is the right substrate because it explicitly measures dynamics—gravity, local contact, multi-agent reactions, long-term memory—that fail when state revisions are inconsistent; these are exactly the dynamics where an action-induced delta must be invertible and traceable. Iris-5B tests whether the ledger lifts a same-capacity action-conditioned model, isolating memory structure from raw scale. VRAG tests the specific sub-claim that retrieval cannot represent inverses: if VRAG matches LEDGER on revision-heavy dynamics, our mechanism choice is unjustified. The no-memory autoregressive rollout tests whether any structured memory beats naive accumulation, guarding against the trivial explanation that the ledger merely adds parameters. The capacity-matched learned memory baseline (a 1M-parameter GRU-based memory module with the same state budget as the ledger) tests whether the gain comes from structure or from simply having more memory capacity. The no-rollback ablation isolates reversibility: if removing inverses costs nothing, the closure property is doing no work. The single-seed replay ablation isolates the effect of replay-noise calibration: if K=1 matches K=5, the multi-seed calibration is unnecessary. Physical reliability is the right metric because it is defined over precisely the long-horizon, contact-mediated transitions where compounding revision errors accumulate; a metric averaged over short clips would wash out the predicted effect. To bound the load-bearing additivity assumption, we add a diagnostic that measures the fraction of extracted deltas that are non-additive on the ABot-World-0.5 contact subsets (defined as the L2 norm of the residual between the observed delta and the best linear fit in entity space exceeding 0.1); this quantifies how often rollback is exact.

### Expected outcome and causal chain

**vs. Iris-5B** — On a long rollout where gravity or contact repeatedly revises an object's pose, Iris-5B accumulates uncorrected latent drift because it has no record of which action produced which state change, so earlier errors compound into physically implausible dynamics by the later horizon. Our method instead flags the contradictory entry, replays its tag with K=5 seeds, and unflags only if the replay reproduces the recorded value within the 95% confidence interval plus tau, so drift is caught at the revision rather than the rollout. We expect a noticeable physical-reliability gap concentrated on gravity and local-contact subsets, with parity on single-step or static subsets where no revision occurs.

**vs. VRAG** — On a case where an action reverses a prior state change (an object pushed then pulled back), VRAG retrieves a past latent resembling the target and treats it as the current state, because retrieval cannot represent the inverse of an update and so cannot distinguish a revised state from a merely similar one. Our method instead records the inverse delta and applies it, preserving the causal trace of both actions. We expect a gap concentrated on reversible-action and long-term-memory subsets, with VRAG and LEDGER converging on irreversible or one-shot dynamics where resemblance and revision coincide.

**vs. No-memory autoregressive rollout** — On a case where the model must retain an object's identity across many steps of intervening action, the naive rollout loses the entity because nothing persists across the context window, producing incoherence once the object re-enters the scene. Our method instead keeps a keyed entry with its tag and inverse, so the entity survives the intervening steps. We expect the gap to widen with horizon length and to be largest on multi-agent and long-term-memory subsets, while both methods stay close on short horizons.

**vs. Capacity-matched learned memory** — On a long rollout where an object's state is revised by a sequence of actions, the learned memory module (1M-parameter GRU) can store and update state but has no explicit inverse or tag, so it cannot distinguish a revised state from a merely similar one and may overwrite entries without trace. Our method instead enforces the closure property via recorded inverses and re-derivable tags. We expect LEDGER to outperform the capacity-matched baseline on revision-heavy and reversible-action subsets, with parity on static subsets, confirming that structure—not extra memory capacity—drives the gain.

**vs. LEDGER without rollback records** — On a contact-mediated state change where the delta is non-additive, the ablation cannot manufacture an inverse and so either discards the flagged entry or accepts it uncritically, losing the causal trace later steps need. Our method instead retains the rollback record and replays the tag, unflagging only on successful re-derivation. We expect the ablation to trail on contact-heavy subsets but to match on additive-motion subsets, confirming that reversibility—not bookkeeping volume—drives the gain.

**vs. LEDGER with single-seed replay (K=1)** — On a stochastic video model, single-seed replay may fail to reproduce the recorded value due to noise, inflating the flagged-entry ratio and incorrectly gating rollout. Our method uses K=5 seeds and a 95% confidence interval to calibrate against replay noise. We expect the K=1 ablation to show a higher false-flag rate and lower physical reliability on all subsets, with the gap largest on dynamics with high stochasticity (multi-agent reactions), confirming that multi-seed calibration is necessary for the coherence score to measure revision coherence rather than replay noise.

### What would falsify this idea

If LEDGER's gain over VRAG, no-memory rollout, and the capacity-matched learned memory is uniform across all dynamics subsets rather than concentrated on revision-heavy, reversible-action, and long-horizon subsets, then the closure property is not the causal driver and the central claim is wrong. Likewise, if removing rollback records produces no concentrated loss on contact-mediated subsets, the reversibility sub-claim is falsified. If the non-additivity diagnostic shows that the majority of deltas on contact subsets are non-additive, then the rollback mechanism is rarely exact and the method's applicability is limited to additive-motion regimes.

## References

1. ABot-World-0.5: Reliable Physical Intelligence via Scaling
