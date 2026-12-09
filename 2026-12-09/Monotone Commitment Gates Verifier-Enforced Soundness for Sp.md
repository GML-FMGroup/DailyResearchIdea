# Monotone Commitment Gates: Verifier-Enforced Soundness for Speak-Early, Commit-Late Full-Duplex Voice Models

## Motivation

Full-duplex speech LLMs are converging on a 'think while speaking' pattern in which a fast anchor surface emits speech while a slower reasoning process (the EP) catches up, as in Sophon-Realtime v2 (Speak Early, Commit Late), SALMONN-omni's dynamic thinking, and Freeze-Omni's multitask duplex training. Across this trajectory the safety of early commitment is enforced by a learned threshold or delay heuristic rather than any structural relation between what the anchor says and what the reasoner currently knows; consequently retractions persist at 2.2% even after the commitment policy is added, because nothing forbids the anchor from emitting a clause whose truth value a later refinement of the EP's belief state can reverse. The root cause is that emitted speech is not treated as an abstraction of the partial reasoning state, so monotone consistency of committed verdicts under belief refinement is never established.

## Key Insight

If every verdict-bearing clause must be entailed by a machine-checkable partial-order over the EP's current proof state, and refinement is constrained to only add literals downward-closed under that order, then retraction is structurally impossible rather than probabilistically suppressed, because a committed clause's truth value can no longer be flipped by any future refinement.

## Method

**What it is.** MCG (Monotone Commitment Gate) is a verifier that sits between the EP's partial reasoning state and the anchor's clause stream. Inputs: the EP's current proof state P_t (a set of asserted literals with support links and a partial order over them) and the anchor's candidate clause c. Output: COMMIT(c) or DEFER(c), plus, on COMMIT, a signed entailment certificate appended to an immutable commitment ledger.

**Load-bearing assumption (stated explicitly).** MCG's guarantee is *certified soundness relative to the emitted proof state*, not global retraction-freedom. Concretely, every committed verdict is certified to be entailed by P_t and unflippable by any refinement that is downward-closed under `<=_P`; this is a guarantee about the symbolic object the EP emits, and it is only as faithful as that object is to the EP's actual belief state. We therefore treat proof-state faithfulness as a measured quantity (see the gate-level checks and the parse-coverage calibration below), not as an assumed zero, and we report the residual retraction rate attributable to proof-state infidelity separately from the rate attributable to the gate.

**How it works.**

```pseudocode
# EP emits proof state as literals with support + a refinement partial order
# Schema (hand-specified, fixed across training): literal := (id, atom, polarity, support_edges: list[id], open: bool)
# order <=_P is a DAG over literal ids; Q is the EP's open-question set
def EP_step(audio, prior_P):
    return P_t  # literals L, support edges, order <=_P, open questions Q

# Anchor proposes a clause; gate decides before any speech is queued
def anchor_clause(P_t, queued_speech, ledger):
    c = propose(P_t, queued_speech)          # candidate clause
    verdict = extract_verdict(c)              # None if no number/verdict
    if verdict is None:
        return COMMIT(c, cert=None)           # non-committal filler allowed
    # (0) premise checks: certificate is conditional on these holding
    if not supported_literal_closure(P_t):   # every literal has a support edge to an asserted premise
        log_violation('unsupported_premise', P_t); return DEFER(c)
    if not Q_complete(P_t):                  # Q contains every question the EP has dropped without resolving
        log_violation('stale_Q', P_t); return DEFER(c)
    if not order_complete(P_t):              # <=_P covers all asserted inference edges the EP emitted
        log_violation('order_incomplete', P_t); return DEFER(c)
    # (1) entailment check: verdict must be derivable in P_t
    proof = backward_chain(verdict, P_t, max_depth=6)
    if proof is None:
        return DEFER(c)
    # (2) monotone-closure check: no literal in proof is 'open' in Q
    if any(l in P_t.open for l in proof.leaves):
        return DEFER(c)
    # (3) refinement-safety: verdict not flippable by any admissible refinement
    if flippable(verdict, P_t, order=<=_P):
        return DEFER(c)
    # (4) ledger conflict check: semantic, not lexical, verdict identity
    if ledger.conflicts_semantically(verdict):  # canonicalize verdict to (atom, value) before compare
        return DEFER(c)
    ledger.append(verdict, proof)
    return COMMIT(c, cert=proof)

# refinement is restricted: EP may only add literals downward-closed under <=_P
def refine(P_t, new_literal):
    assert downward_closed(new_literal, P_t)   # else reject refinement
    return P_t + new_literal
```

The gate is invoked before each clause is queued for the 2B speech model; pacing (write next clause only when queued speech is nearly exhausted) is retained from Sophon-Realtime v2. `max_depth=6` bounds proof search; `flippable` checks whether any admissible refinement (a downward-closed addition to P_t consistent with `<=_P`) contains the negation of the verdict. The three premise checks in block (0) are runtime invariant checkers: they assert the conditions under which the certificate is meaningful, and they log violations to a per-episode violation log that is reported as a measured quantity (violations per 1,000 clauses). `ledger.conflicts_semantically` canonicalizes each verdict to a normalized `(atom, value)` pair before comparison, so a restatement in different words is caught as a conflict rather than missed as a lexical non-match.

**Why this design.** We chose a symbolic entailment check over the EP's proof state rather than a learned commitment classifier (as in Sophon-Realtime v2) because a classifier can only make retraction probabilistically rare, while an entailment check makes retraction impossible *relative to the emitted proof state*, accepting the cost that the EP must emit a structured proof state rather than free-form reasoning and that proof search adds latency on deferred clauses. We chose a downward-closure restriction on EP refinement over unconstrained belief updates because it is the weakest restriction under which the flippability check is decidable in polynomial time, accepting the cost that the EP cannot retract its own earlier literals mid-stream (it must mark them open instead). We chose an immutable commitment ledger over re-checking past clauses because it lets the gate detect a would-be retraction as a ledger conflict and force DEFER, accepting the cost of unbounded ledger growth. A domain expert would not describe this as a variant of Sophon-Realtime v2's commitment policy: that policy is a learned delay/threshold over the EP's progress, whereas MCG is a verifier over a partial order and its refinement closure, and the two differ in what they can certify (probability of retraction vs. certified soundness relative to the emitted proof state).

**Why it measures what we claim.** The entailment depth `proof` measures soundness of the emitted clause relative to the EP's belief state because backward chaining from the verdict to asserted literals is equivalent to derivability under the assumption that the EP's literals are the only premises; this assumption fails when the EP asserts a literal with no support edge (a hallucinated premise), in which case the certificate reflects derivability from an unsupported premise rather than from grounded reasoning — which is why block (0) checks `supported_literal_closure` and logs violations. The open-literal check measures whether a verdict is provisional because membership in Q is equivalent to the EP having not yet resolved that premise under the assumption that Q is complete; this assumption fails when the EP silently drops a question without resolving it, in which case the check reflects a stale Q rather than current uncertainty — which is why block (0) checks `Q_complete` and logs violations. The flippability check measures monotone commitment because downward-closed refinement is equivalent to belief refinement that only adds entailed literals under the assumption that `<=_P` captures all admissible inferences; this assumption fails when the EP makes a non-monotone inference (e.g., default reasoning), in which case the check reflects monotonicity of the order rather than of the underlying reasoning — which is why block (0) checks `order_complete` and logs violations. The ledger conflict check measures retraction-freedom because a conflict is equivalent to a would-be retraction under the assumption that verdicts are compared by semantic identity; this assumption fails when a later clause restates the same verdict in different words, in which case the check reflects lexical rather than semantic conflict — which is why `ledger.conflicts_semantically` canonicalizes to `(atom, value)` before comparison.

## Contribution

["A monotone commitment gate (MCG) that replaces the learned commitment policy of Sophon-Realtime v2 with a verifier over the EP's partial proof state, enforcing entailment, open-literal, and refinement-flippability conditions before any verdict-bearing clause is queued for speech.", 'A downward-closure restriction on EP belief refinement that makes the flippability check decidable and turns retraction-freedom into a structural property of the anchor-EP interface rather than a tuning outcome.', "An immutable commitment ledger that converts would-be retractions into detected ledger conflicts, providing a per-clause audit trail from emitted speech back to the EP's supporting literals."]

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Big Bench Audio (spoken QA), 1,000 questions | Matches the anchor-EP benchmark with known retraction behavior |
| Primary metric | Spoken accuracy with retraction rate | Measures both correctness and the certified no-retraction claim |
| Secondary metric | Per-clause gate latency (ms) and deferral rate | Measures the cost the verifier pays for certification |
| Secondary metric | Premise-violation rate (violations per 1,000 clauses) | Measures proof-state infidelity as a separate quantity |
| Baseline A | Direct-answer full-duplex model | Tests whether structure, not just scale, drives gains |
| Baseline B | Sophon-Realtime v2 learned commitment policy | Isolates verifier-vs-classifier commitment mechanism |
| Baseline C | OpenAI realtime voice models | External leaderboard reference for plausibility |
| Baseline D | Monotone-abstraction fixpoint check (same partial order, no ledger) | Isolates the ledger from the fixpoint check |
| Ablation-of-ours | MCG with entailment check disabled (ledger only) | Isolates the proof-state verifier from ledger bookkeeping |
| Ablation-of-ours | MCG with premise checks (0) disabled | Measures how much the certificate depends on proof-state faithfulness |

### Why this setup validates the claim

The central claim is that replacing a learned commitment classifier with a symbolic entailment verifier over the EP's proof state makes retraction impossible *relative to the emitted proof state* rather than probabilistically rare, at the cost of latency on deferred clauses. Big Bench Audio is the right dataset because the anchor-EP paper already exhibits a retraction rate (11.6%) and a spoken-accuracy ceiling (83.1%) on the same weights, so any change in those numbers is attributable to the commitment mechanism rather than to backbone or data. The direct-answer baseline tests the sub-claim that the anchor-EP structure is necessary; the learned-policy baseline tests the sub-claim that the verifier, not merely the delay, is what removes retractions; the OpenAI reference tests whether the resulting system is competitive at all. The monotone-abstraction baseline (D) tests whether the ledger adds anything beyond a standard fixpoint check over the same partial order. The ablation with the entailment check disabled (ledger retained) is the critical control: if retractions drop only when the entailment check is active, the proof-state verifier is doing the work; if they drop even without it, the ledger alone suffices and our stated mechanism is wrong. The ablation with premise checks (0) disabled measures the residual retraction rate attributable to proof-state infidelity, which is the quantity the load-bearing assumption predicts is non-zero. Spoken accuracy paired with retraction rate is the right primary metric because it jointly captures the trade the design makes: a verifier that defers too aggressively would show high accuracy on committed clauses but a collapse in coverage, which a single accuracy number would hide.

### Expected outcome and causal chain

**vs. Direct-answer full-duplex model** — On a case where the user asks a multi-hop question whose answer requires combining two stated facts, the baseline answers immediately from a single forward pass and commits to a number before the second fact is integrated, producing a wrong spoken answer with no chance to correct. Our method instead defers the verdict clause until the EP's proof state contains a backward chain from the verdict to both asserted literals, so the committed clause is derivable by construction. We expect a large accuracy gap on multi-hop and arithmetic-style subsets, with near-parity on single-fact recall where the direct model already commits correctly.

**vs. Sophon-Realtime v2 learned commitment policy** — On a case where the EP's partial reasoning is confidently wrong early (a plausible but unsupported premise), the learned policy's delay threshold fires on apparent progress and the anchor states a verdict that must later be retracted, reproducing the reported 11.6% retraction rate. Our method instead refuses the verdict because backward chaining terminates at a literal with no support edge, forcing DEFER until the premise is grounded. We expect retractions to fall toward the residual attributable to proof-state infidelity (measured by the premise-violation rate), and spoken accuracy to rise toward the 97% range, with the cost appearing as a modest increase in time-to-first-verdict on the deferred subset.

**vs. OpenAI realtime voice models** — On a case with context-dependent barge-in and a mid-utterance correction from the user, the reference systems re-plan freely and can restate or contradict an earlier answer, since their commitment is implicit in generation. Our method instead treats the earlier verdict as a ledger entry and forces DEFER on any clause that would conflict with it, so contradictions surface as silence-plus-filler rather than as spoken retraction. We expect competitive spoken accuracy overall but a distinctive profile: parity on turn-taking and backchannel subsets, and a visible advantage specifically on the correction-heavy subset where retraction-freedom matters.

**vs. Monotone-abstraction fixpoint check (same partial order, no ledger)** — On a case where the EP refines its belief after a verdict has already been committed, the fixpoint check re-evaluates the current proof state and can re-commit a verdict that contradicts the earlier one, because it has no record of what was already said. Our method instead detects the contradiction as a ledger conflict and forces DEFER. We expect the two to agree on first-verdict accuracy and to diverge only on the retraction rate, with the fixpoint baseline showing retractions on the refinement-after-commit subset and MCG showing none there; this isolates the ledger's contribution from the fixpoint check's.

### What would falsify this idea

If retractions fall just as much with the entailment check disabled as with it enabled, then the ledger and pacing—not the proof-state verifier—are responsible, and the central claim about symbolic entailment is wrong. Likewise, if the accuracy gain is uniform across single-fact, multi-hop, and correction subsets rather than concentrated where unsupported premises and flippable verdicts occur, the mechanism is not doing what we claim; and if the premise-violation rate is high while the retraction rate is near zero, the certificate is sound only relative to a proof state that does not track the EP's beliefs, which is the load-bearing assumption failing.

## References

1. Speak Early, Commit Late: An Anchor-Producer Architecture for Thinking While Speaking in a Full-Duplex Voice Model
