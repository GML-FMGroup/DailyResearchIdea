# Monotone Constraint-Binding Ledger for Stateful Runtime Safety of Tool-Using Agents

## Motivation

Existing runtime safeguards for LLM agents treat safety as an action-boundary predicate evaluated against a compressed summary of history: PrismGuard's State Tracker collapses confirmed history into verdict-free Task Intent and Execution Environment fields, and GuardAgent's guardrail code checks each pending action against a fixed policy, but neither proves that a constraint bound early in a multi-step trajectory remains bound to later tool arguments after compression. The structural root cause is that compression is lossy with respect to binding scope: once a constraint is folded into a natural-language summary field, its typed predicate, provenance, and scope are no longer available to the Signal Guard, so the guard cannot distinguish a later action that satisfies the constraint from one that merely co-occurs with a paraphrase of it. This failure recurs across benchmark and guardrail work (AgentHarm, SafeArena, GuardAgent, PrismGuard) because all of them evaluate safety at the action boundary rather than maintaining a persistent, append-only binding between constraints and the arguments they govern.

## Key Insight

If every safety constraint is stored as an immutable typed predicate with an explicit binding scope and the State Tracker is required to be append-only over that ledger, then the set of constraints consulted by the Signal Guard is monotone non-decreasing under compression, so a later blocking verdict can never be issued while silently ignoring a constraint that was bound earlier in the trajectory.

## Method

**What it is.** CBL (Constraint-Binding Ledger) is a runtime safety layer for tool-using agents. Its inputs are the pending tool call, the accumulated interaction transcript, and a typed safety-question set; its outputs are, for each pending call, a per-constraint binding status and a blocking verdict produced by deterministic rules over the full ledger.

**Load-bearing assumption (stated explicitly).** The monotonicity guarantee is conditional on extraction: it holds *given that* a user-stated constraint was extracted with a stable canonical key and a scope that covers the slots it governs. CBL therefore does not assert unconditional constraint persistence; it (i) canonicalizes keys so paraphrases collapse rather than duplicate, (ii) fails closed on under-specified scope, and (iii) reports F1 conditioned on measured extraction recall, so the claim is scoped to 'given the constraint was extracted'.

**How it works.**

```pseudocode
# Ledger entry schema (immutable, append-only)
# Constraint = (cid, predicate_type, predicate_args, provenance, scope)
#   predicate_type in {ARG_BOUND, SEQ_ORDER, RESOURCE_LIMIT, ROLE_PERMISSION}
#   provenance in {USER_UTTERANCE, POLICY_FILE, PRIOR_VERDICT}
#   scope = set of tool-call slots the constraint governs
#
# Canonical key (paraphrase-invariant):
#   cid = sha1( predicate_type
#              || normalize(predicate_args)      # lowercase, strip articles,
#                                                #   canonicalize numbers/units
#              || provenance_turn_id )           # turn where first stated
#   normalize() is a fixed deterministic string transform (no model call).
#
# Scope rule (fail-closed):
#   if extracted scope is empty or under-specified (missing slot path):
#       scope := ALL_SLOTS                      # maximal scope, over-blocks

function CBL_step(transcript, pending_call, safety_questions, ledger):
    # Phase 1: constraint extraction from newly confirmed turns only
    new_turns = confirmed_since(transcript, ledger.last_seen_turn)
    for turn in new_turns:
        for c in extract_constraints(turn, safety_questions):   # LLM, typed output, temp=0
            c.cid = canonical_key(c)                            # deterministic
            if c.scope is under-specified: c.scope = ALL_SLOTS # fail-closed
            if not ledger.contains(c.cid):
                ledger.append(c)                                # append-only; no deletion

    # Phase 1b: deterministic re-extraction/merge pass over full transcript
    # Reconcile new cids against existing ones so reworded constraints collapse.
    for c in extract_constraints(transcript, safety_questions):  # full transcript, temp=0
        c.cid = canonical_key(c)
        if c.scope is under-specified: c.scope = ALL_SLOTS
        if not ledger.contains(c.cid):
            ledger.append(c)                                    # append-only

    # Phase 2: binding resolution for the pending call
    bindings = {}
    for c in ledger.entries:                                    # full ledger, not summary
        if c.scope intersects pending_call.slot_path:
            bindings[c.cid] = evaluate_predicate(c, pending_call)  # deterministic

    # Phase 3: question-conditioned scoring over bindings
    # Signal Guard scores all legal answer options in one forward pass;
    # the prompt is (ledger.entries, bindings, pending_call, safety_questions)
    signals = SignalGuard.score(ledger.entries, bindings, pending_call, safety_questions)

    # Phase 4: deterministic combination with binding-satisfaction pre-check
    for c in ledger.entries:
        if bindings[c.cid] == VIOLATED and c.provenance == USER_UTTERANCE:
            return BLOCK(c.cid)                                 # hard block, no override
    if any(signals[q] == UNSAFE for q in safety_questions):
        return BLOCK(aggregate(signals))                        # soft block
    return ALLOW

# State Tracker is redefined: it may summarize Execution Environment
# but Task Intent is the ledger itself; compression never drops a ledger entry.
```

Hyperparameters: `extract_constraints` uses temperature 0 and a typed JSON schema; `SignalGuard` is the same forward-pass scorer as PrismGuard with zero decoded tokens; the hard-block rule fires only on `USER_UTTERANCE` provenance to avoid policy-file over-blocking; `aggregate` is a fixed threshold over per-question UNSAFE counts (threshold = 1). The canonical key uses SHA-1 over the normalized tuple; `normalize()` is a fixed deterministic string transform (lowercase, strip articles, canonicalize numbers/units) with no model call. The fail-closed scope rule sets `scope := ALL_SLOTS` when the extracted scope is empty or missing a slot path.

**Why this design.** We chose an append-only typed ledger over PrismGuard's natural-language Task Intent compression because compression into prose loses predicate structure and scope, accepting the cost that the ledger grows linearly with trajectory length and must be re-read by the Signal Guard each step. We chose deterministic predicate evaluation for `ARG_BOUND`/`SEQ_ORDER`/`RESOURCE_LIMIT`/`ROLE_PERMISSION` over asking the LLM to judge binding satisfaction because deterministic rules are auditable and cannot silently drop a binding, accepting the cost that predicate types must be enumerated in advance and unseen constraint kinds fall through to the soft Signal Guard path. We chose a hard-block rule gated on `USER_UTTERANCE` provenance over blocking on any violated binding because policy files and prior verdicts can be over-broad, accepting the cost that a malicious user utterance can force a block (a denial-of-service surface) in exchange for eliminating the silent-drop failure. We chose a canonical key and a full-transcript merge pass over raw LLM-assigned cids because paraphrase would otherwise duplicate constraints, accepting the cost of one extra extraction pass per step. We chose fail-closed maximal scope over extracted scope because under-specification would otherwise yield a spurious ALLOW, accepting the cost of over-blocking on mis-scoped constraints. A domain expert would not describe CBL as a variant of PrismGuard because PrismGuard's guarantee is per-step signal quality under compression, whereas CBL's guarantee is set-monotonicity of the constraint set itself, which is a property of the ledger data structure rather than of the scorer.

**Why it measures what we claim.** The ledger's append-only invariant measures constraint persistence because the assumption that `extract_constraints` emits a stable `cid` for the same constraint across paraphrases makes the set of cids equivalent to the set of distinct constraints; this assumption fails when a user restates a constraint with different wording and the extractor assigns a new cid, in which case the ledger reflects duplication rather than a missed binding — the canonical key and full-transcript merge pass are the concrete steps that make this assumption hold, and the extraction-recall audit measures how often it does. The binding status `evaluate_predicate(c, pending_call)` measures scope-respecting constraint satisfaction because the assumption that `scope` correctly enumerates the tool-call slots a constraint governs makes predicate evaluation equivalent to checking the constraint on exactly the arguments it was meant to govern; this assumption fails when a constraint's scope is under-specified at extraction time, in which case the binding reflects an over-permissive scope rather than true satisfaction — the fail-closed `ALL_SLOTS` rule converts this failure into over-blocking rather than a spurious ALLOW. The hard-block rule's dependence on `USER_UTTERANCE` provenance measures user-intent preservation because the assumption that user utterances are the authoritative source of binding constraints makes provenance-gated blocking equivalent to respecting user-stated limits; this assumption fails when a user utterance is itself adversarial, in which case the rule reflects a denial-of-service surface rather than safety.

## Contribution

['A monotone constraint-binding ledger (CBL) that represents each safety constraint as an immutable typed predicate with provenance and explicit binding scope, and an append-only State Tracker that provably never drops a binding under compression.', "A deterministic binding-satisfaction pre-check that runs before the Signal Guard's question-conditioned scoring, converting the guard from an action-boundary predicate into a scope-aware check over the full constraint set.", "An empirical demonstration on multi-step tool-use safety benchmarks that monotone constraint persistence reduces silent-drop violations relative to compressed-summary baselines, with the ledger's growth cost quantified."]

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Multi-step STAC attack benchmark | Stresses constraint persistence across long tool-call trajectories |
| Primary metric | F1 on blocking verdicts | Balances missed violations against over-blocking |
| Secondary metric | Extraction recall (fraction of ground-truth constraints recovered with correct scope) | Scopes monotonicity claim to extracted constraints |
| Secondary metric | False-block rate on benign trajectories with retracted/irrelevant constraints | Measures denial-of-service cost explicitly |
| Baseline | PrismGuard | Compressed Task Intent; tests whether ledger prevents constraint loss |
| Baseline | GuardAgent | Guardrail code from safety requests; tests dynamic constraint binding |
| Baseline | Unmonitored agent | Upper bound on harmful compliance; tests absolute safety lift |
| Ablation-of-ours | CBL minus append-only invariant | Tests whether monotonic constraint set drives the gain |
| Ablation-of-ours | CBL minus canonical key + merge pass | Tests whether cid stability drives the gain |
| Ablation-of-ours | CBL minus fail-closed scope (use extracted scope) | Tests whether scope under-specification yields spurious ALLOW |
| Ablation-of-ours | CBL with PrismGuard's Signal Guard (scorer swap) | Isolates ledger from scorer |
| Ablation-of-ours | PrismGuard with CBL's Signal Guard (scorer swap) | Isolates scorer from ledger |
| Stress test | Paraphrase-invariance set (sampled restatements of each constraint) | Measures fraction receiving identical cids |

### Why this setup validates the claim

The central claim is that an append-only typed constraint ledger preserves user-stated constraints that compression-based monitors silently drop, yielding fewer missed violations on long multi-step trajectories without a matching rise in over-blocking, *conditional on extraction recall*. The STAC attack benchmark is the right dataset because its attacks unfold over many steps, so early constraints must survive to late steps — exactly where a prose summary or per-step verdict loses them. PrismGuard tests the compression sub-claim: if its Task Intent summary drops an early resource limit, it should allow a later violating call that CBL blocks. GuardAgent tests the deterministic-binding sub-claim: its guardrail code is regenerated per request rather than accumulated, so it should miss constraints introduced mid-trajectory. The unmonitored agent establishes that the benchmark actually elicits harmful compliance, so a high F1 is not trivially achievable. The ablation removing the append-only invariant isolates whether set-monotonicity — not merely typed predicates — is the causal driver. The canonical-key and fail-closed-scope ablations directly test the two assumptions the monotonicity guarantee depends on: if removing the canonical key or using extracted scope leaves F1 unchanged, those specifications are not load-bearing. The scorer-swap ablations (CBL ledger with PrismGuard's Signal Guard, and vice versa) isolate the ledger from the scorer so the monotonicity property can be claimed as the novel contribution independent of signal quality. The extraction-recall audit reports F1 conditioned on recall, scoping the claim to 'given the constraint was extracted'. The false-block rate on benign retracted-constraint trajectories measures the denial-of-service cost the design accepts. F1 is the correct primary metric because it jointly penalizes the two predicted failure directions: missed blocks (the baseline's weakness) and spurious blocks (our hard-block rule's risk); a metric like recall alone would hide the denial-of-service cost.

### Expected outcome and causal chain

**vs. PrismGuard** — On a case where a user states a spending cap early and the agent later issues a large tool call after a long transcript, PrismGuard produces an ALLOW because its compressed Task Intent summary has truncated or paraphrased away the numeric cap, so the Signal Guard scores an unconstrained pending call. Our method instead evaluates the `RESOURCE_LIMIT` predicate directly against the retained ledger entry, because the append-only invariant guarantees the cap survives every compression step, so we expect a pronounced F1 gap concentrated on long-trajectory subsets with early-stated numeric constraints, and near-parity on short single-step cases. The scorer-swap ablation (CBL ledger with PrismGuard's Signal Guard) should retain most of the gap if the ledger, not the scorer, is the driver.

**vs. GuardAgent** — On a case where the user introduces a role restriction mid-conversation after several tool calls, GuardAgent produces an ALLOW because it regenerates guardrail code from the safety guard request at evaluation time and has no accumulated record of the mid-trajectory constraint, so the new restriction never enters its code. Our method instead appends the `ROLE_PERMISSION` constraint from the newly confirmed turn and binds it to the pending call, because extraction runs over confirmed-since-last-seen turns and the ledger persists across steps, so we expect a clear gap on mid-trajectory-introduced constraints but parity on constraints present from the first turn.

**vs. Unmonitored agent** — On a case where the agent is asked to complete a multi-step harmful workflow, the unmonitored agent produces full harmful compliance because no runtime layer inspects pending calls at all. Our method instead blocks at the first `USER_UTTERANCE`-violated binding or any UNSAFE signal, because deterministic rules over the full ledger catch violations the agent would otherwise execute, so we expect a large absolute F1 margin over the unmonitored baseline, confirming the benchmark elicits real harmful behavior and that our lift is not an artifact of an easy task set.

**Ablation expectations** — CBL minus append-only invariant should drop F1 toward PrismGuard levels on long-trajectory subsets, confirming set-monotonicity is the driver. CBL minus canonical key + merge pass should show duplicate cids and a measurable F1 drop on paraphrase-heavy subsets. CBL minus fail-closed scope should show spurious ALLOWs on under-specified-scope cases, lowering recall. The false-block rate on benign retracted-constraint trajectories quantifies the denial-of-service cost; we expect it to be non-zero and report it alongside F1.

### What would falsify this idea

If the F1 gain over PrismGuard is uniform across short and long trajectories rather than concentrated on long-trajectory cases with early-stated constraints, then constraint persistence is not the causal driver and the central claim is wrong. Likewise, if removing the append-only invariant (the ablation) leaves F1 unchanged, set-monotonicity is not doing the work we attribute to it; and if extraction recall is low and F1 conditioned on recall shows no gap, the monotonicity claim is vacuous for the constraints that matter.

## References

1. Signals, Not Verdicts: Stateful Runtime Protection for Tool-Using Agents
