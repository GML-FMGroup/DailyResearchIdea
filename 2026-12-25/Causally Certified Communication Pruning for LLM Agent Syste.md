# Causally Certified Communication Pruning for LLM Agent Systems

## Motivation

Existing LLM agent frameworks prune or compact inter-agent communication using observed message statistics—AgentPrune performs one-shot pruning of redundant spatial-temporal message-passing graphs, and RSI-Galaxy evolves a Compact module per task—but neither method checks whether a removed message is causally necessary for a downstream subtask. The root cause is structural: redundancy is inferred from co-occurrence and token cost rather than from an intervention on the message itself, so a message that appears redundant under the observed trajectory may be the only carrier of information required by a later sub-task. This gap recurs across both communication-topology pruning and harness-compaction paper-trees, and becomes more consequential as agent systems scale to long-horizon, heterogeneous multi-agent deployments.

## Key Insight

A message is causally necessary for a downstream subtask exactly when replacing it with a matched non-informative control in the same structural slot changes the subtask's verifier outcome, so gating every pruning or compaction decision on a within-slot counterfactual ablation yields a monotone-safety invariant—the set of certified-necessary messages can only grow as certification is refined, and pruning is constrained to never remove a certified message.

## Method

**What it is.** CausalCert is a pruning-and-compaction certification layer for LLM agent frameworks. It takes as input an agent communication graph (or harness trace) plus a decomposition into verifiable downstream subtasks, and outputs a pruned/compacted graph together with a monotone certificate set C of messages that are causally necessary for at least one downstream subtask. It wraps existing pruners (AgentPrune-style graph pruning) and compactors (RSI-Galaxy-style Compact-module evolution) without changing their scoring functions.

**Load-bearing assumption (stated explicitly).** The certification rule assumes that replacing a message's payload with a length-matched placeholder in the same structural slot is a semantically inert control: any verifier-outcome difference between the observed run and the placeholder run is attributable to the removed payload's information content, not to the placeholder itself perturbing downstream agent behavior. This assumption is not taken on faith. Because LLM agents are sensitive to surface form (AgentOccam reports +26.6 points on WebArena from observation/action representation alignment alone), the placeholder can trigger error-recovery, re-asking, hallucinated tool arguments, or refusal. We therefore estimate the placeholder-induced perturbation directly, per slot type, and subtract it from every delta before certification (steps 2a-2c below). The assumption is then tested empirically by the placeholder-vs-paraphrase and placeholder-vs-deletion ablations in the experiment.

**How it works.**

```pseudocode
# Inputs: message graph G=(V,E), subtask set S with verifier V_s,
#         base pruner P, compactor K, ablation budget B, slot matcher M,
#         fixed rewriter R, calibration set Cal (messages known irrelevant),
#         margin eps
# Output: pruned graph G*, certificate set C, audit log

C <- empty set                      # monotone certificate set

# 0. Per-slot placeholder-perturbation calibration
#    For each slot type t = (sender_role, receiver_role, turn_index):
#      b_t <- mean over m in Cal with slot(m)=t of (y_obs - y_ctrl_placeholder(m))
#    Cal is drawn from messages flagged irrelevant by the base pruner (score < tau)
#    and confirmed irrelevant by a leave-one-out check; |Cal| = 256 messages.
#    b_t is stored per slot type and subtracted in step 3.

for each message m in G ordered by pruner score (ascending cost):
    # 1. Structural slot identification
    slot(m) <- M(m)                 # (sender_role, receiver_role, turn_index, subtask_id)
    # 2. Matched non-informative control (same slot, same length budget)
    m_ctrl <- replace_payload(m, placeholder_token_padded_to_len(m))
    # 2a. Information-preserving control: fixed rewriter R restates the same payload
    #     (paraphrase, same slot, same length budget) to estimate rewriter-induced variance
    m_para <- R(m)
    # 3. Counterfactual downstream-subtask ablation
    for each subtask s in downstream(m):
        y_obs  <- V_s(run_subtask(G, s))
        y_ctrl <- V_s(run_subtask(G with m replaced by m_ctrl, s))
        y_para <- V_s(run_subtask(G with m replaced by m_para, s))
        # 3a. Subtract per-slot placeholder perturbation and rewriter variance
        delta_s <- (y_obs - y_ctrl) - b_{slot(m)} - (y_obs - y_para)
    # 4. Causal-necessity certification (closed-form rule, margin eps=0.05)
    if max_s delta_s > eps:
        C <- C union {m}            # certified necessary; never prunable
    # 5. Monotone-safe pruning decision
    if m not in C and pruner_score(m) < tau:
        G <- prune(G, m)            # only non-certified, low-score messages

# 6. Compact-module evolution gated by the same certificate
for each candidate compaction k from K:
    affected <- messages_removed_by(k)
    if affected intersect C is empty:
        accept(k)
    else:
        reject(k)                   # monotone-safety constraint

return G*, C, audit_log
```

Hyperparameters: ablation budget B = number of counterfactual runs per candidate message (default 1 per downstream subtask, capped at |S|; budgeted variant certifies only the top-k=20 pruner-scored candidates per trace); pruner threshold tau inherited from the base pruner; slot matcher M is a deterministic structural key (sender role, receiver role, turn index, subtask id) rather than a learned classifier; fixed rewriter R is a single frozen instruction-tuned model with temperature 0 and a fixed paraphrase prompt; calibration set Cal has 256 messages; margin eps = 0.05 on the 0/1 verifier scale.

**Why this design.** We chose a within-slot matched control over a leave-one-out deletion because deleting a message changes the conversation length and turn structure, confounding the verifier outcome with positional effects; replacing the payload in the same slot isolates information content, accepting the cost that placeholder tokens still consume context. We chose a closed-form verifier-difference rule (max_s delta_s > eps) over a learned necessity classifier because the verifier outcome is the ground-truth signal for the downstream subtask and a learned head would reintroduce the statistical-redundancy assumption that AgentPrune already makes; the cost is that we need verifiable subtasks. We chose a monotone certificate set that only grows over refinement rounds over a one-shot prune because monotonicity is the safety property we claim, accepting that certification is conservative and may retain some genuinely redundant messages. We added the paraphrase control and per-slot calibration because the placeholder is known to be non-inert in some slots (AgentOccam), so a raw placeholder delta would conflate payload information with representation perturbation. A domain expert would not describe this as a variant of AgentPrune: AgentPrune scores redundancy from observed message statistics and prunes once, whereas CausalCert intervenes on each candidate message and gates pruning on a counterfactual verifier difference, so the two differ in the causal object being estimated, not in the pruning heuristic.

**Why it measures what we claim.** The quantity `delta_s = (y_obs - y_ctrl) - b_{slot(m)} - (y_obs - y_para)` measures causal necessity of message m for subtask s because the matched non-informative control holds slot, length budget, and turn structure fixed, the paraphrase control absorbs rewriter-induced variance, and the per-slot calibration b_t subtracts the placeholder's own perturbation; this assumption fails when the placeholder token itself alters downstream agent behavior in a way not captured by the calibration set (e.g., the model reacts to an empty or malformed message in a slot type absent from Cal), in which case delta_s reflects placeholder-induced perturbation rather than necessity. The certificate set `C` measures the monotone-safety invariant because membership is defined by a positive counterfactual delta and is only ever added to, so pruning constrained to `m not in C` cannot remove a certified-necessary message; this assumption fails when the verifier is noisy or the downstream subtask decomposition omits a subtask that depends on m, in which case C under-approximates true necessity and the invariant holds only relative to the declared subtask set. The slot matcher `M` operationalizes the notion of a structural slot because it uses a deterministic key over role, turn, and subtask identity; this assumption fails when two messages share a key but differ in conversational function, in which case the matched control is not a valid counterfactual for either message.

## Contribution

(1) CausalCert, a certification layer that wraps communication-topology pruners and harness compactors with a within-slot counterfactual ablation oracle and a monotone certificate set that constrains pruning to never remove causally necessary messages. (2) A design principle: causal necessity for downstream subtasks is identifiable from verifier-outcome differences under matched non-informative controls, and gating pruning on this signal yields a monotone-safety invariant that statistical redundancy scores cannot provide. (3) An audit log artifact recording per-message counterfactual deltas, certificate membership, and pruning decisions for reproducibility and post-hoc analysis of which messages carried downstream-necessary information.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | AutomationBench + MCPMark Verified | Verifiable subtasks with tool-use traces |
| Primary metric | Certified-necessity recall at fixed token budget | Detects retained truly necessary messages, not raw accuracy |
| Baseline | AgentPrune | Tests statistical-redundancy pruning without counterfactuals |
| Baseline | RSI-Galaxy Compact evolution | Tests compaction gated only by efficiency, not necessity |
| Baseline | ReAct scaffold | Tests unpruned reference behavior |
| Baseline | Leave-one-out deletion pruner | Tests positional-confounded counterfactual |
| Baseline | Learned necessity classifier | Tests statistical vs causal necessity object |
| Ablation-of-ours | CausalCert with placeholder control replaced by deletion | Isolates matched-control design |
| Ablation-of-ours | CausalCert with placeholder replaced by random-token control | Tests placeholder inertness assumption A |
| Ablation-of-ours | CausalCert without per-slot calibration b_t | Tests calibration contribution |
| Ablation-of-ours | CausalCert without paraphrase control | Tests rewriter-variance subtraction |
| Ablation-of-ours | CausalCert with LLM-judge verifier on weakly verifiable subtasks | Tests non-benchmark applicability |

### Why this setup validates the claim

The central claim is that a message certified necessary by a matched-slot counterfactual verifier difference can be protected from pruning and compaction without sacrificing task success, while still allowing aggressive token reduction. AutomationBench and MCPMark Verified supply the two ingredients the claim needs: multi-turn tool-use traces where messages occupy identifiable structural slots, and verifiable downstream subtasks whose outcomes can be scored 0/1. AgentPrune is the right comparator for the pruning sub-claim because it prunes on observed message statistics and would remove messages that are statistically redundant yet causally load-bearing; if our certificate protects those messages, the gap should appear specifically on traces containing such messages. RSI-Galaxy Compact evolution is the right comparator for the compaction sub-claim because it accepts compactions on efficiency grounds alone; gating on certificate intersection should reject exactly the compactions that delete necessary payloads. The leave-one-out deletion pruner and the learned necessity classifier are the two comparators that isolate the novel causal object: deletion confounds payload information with positional effects, and a learned classifier reintroduces the statistical-redundancy assumption. The deletion-control, random-token, no-calibration, and no-paraphrase ablations are diagnostic for the load-bearing assumption that the placeholder is inert: if replacing payload with a length-matched placeholder, a random-token control, and deletion produce the same verifier deltas, the matched-control rationale is unsupported; if removing b_t or the paraphrase control changes the certificate set C, the calibration is doing work. Certified-necessity recall at a fixed token budget is the right primary metric because it directly measures whether the certificate set C captures messages whose removal actually changes outcomes, rather than measuring overall accuracy which can be saturated by unrelated scaffold quality. The LLM-judge variant tests whether the certificate is non-empty and token reduction remains possible outside benchmark-style verifiable tasks.

### Expected outcome and causal chain

**vs. AgentPrune** — On a trace where a mid-conversation message carries a tool argument that later subtasks depend on but whose surface statistics look redundant (repeated phrasing, similar length to neighbors), AgentPrune scores it low and prunes it, causing the downstream subtask verifier to flip from pass to fail because the argument is no longer available. Our method runs the matched-slot counterfactual, observes a positive delta on that subtask, and adds the message to C, so pruning skips it. We expect a noticeable gap in certified-necessity recall concentrated on traces with statistically-redundant-but-necessary messages, with near-parity on traces where redundancy and necessity coincide. We also report where the within-slot matched control changes the pruning decision relative to the leave-one-out deletion pruner and the learned necessity classifier, and expect the gap to be largest on traces where deletion changes turn structure.

**vs. RSI-Galaxy Compact evolution** — On a harness where the Compact module proposes merging or dropping a memory entry that encodes a constraint introduced several turns earlier, the compactor accepts because token savings are large and average task score looks unchanged, but a subset of long-horizon subtasks fails because the constraint is gone. Our method computes the affected message set for that compaction, finds an intersection with C, and rejects the candidate, retaining the constraint while accepting other compactions that touch only uncertified messages. We expect our method to match the compactor's token reduction on most candidates but to show a clear success-rate advantage on the long-horizon subset where constraint-bearing messages are targeted.

**vs. ReAct scaffold** — The unpruned ReAct reference retains every message, so it succeeds on constraint-heavy subtasks but pays full token cost and is vulnerable to distraction from irrelevant messages on noisy traces. Our method prunes only uncertified low-score messages, so on constraint-heavy subtasks it should match ReAct's success rate while spending fewer tokens, and on noisy traces it should slightly exceed ReAct because irrelevant messages that fail the counterfactual test are removed. The observable signal is parity on the constraint-heavy subset combined with lower token cost overall, and a small positive gap on the noisy subset.

**vs. Leave-one-out deletion pruner** — Deletion changes conversation length and turn structure, so its verifier deltas conflate payload information with positional effects. We expect the deletion pruner to certify a different set of messages than CausalCert, with the disagreement concentrated on messages whose removal shifts turn indices; CausalCert's certificate should align more closely with the ground-truth necessary set on those traces.

**vs. Learned necessity classifier** — A classifier trained on observed message statistics reintroduces the statistical-redundancy assumption and cannot distinguish a statistically redundant but causally necessary message from a truly redundant one. We expect the classifier to match CausalCert on traces where redundancy and necessity coincide but to under-certify on the statistically-redundant-but-necessary subset.

**Ablations** — Replacing the placeholder with a random-token control should produce deltas close to the placeholder control if the placeholder is inert; a large gap indicates placeholder-specific perturbation and weakens assumption A. Removing the per-slot calibration b_t should inflate the certificate set C (more false certificates) on slot types with high placeholder perturbation. Removing the paraphrase control should increase variance in delta_s and reduce certified-necessity recall at fixed token budget. On the LLM-judge variant, we report how often C is non-empty and how much token reduction remains possible, expecting non-empty C on a majority of traces and token reduction within 10 points of the verifiable setting.

### What would falsify this idea

If the certified-necessity recall gain over AgentPrune is uniform across all trace subsets rather than concentrated on traces containing statistically-redundant-but-causally-necessary messages, the counterfactual mechanism is not doing the work and the claim is unsupported. Likewise, if the deletion-control, random-token-control, and placeholder-control ablations produce matching verifier deltas, or if removing the per-slot calibration b_t and the paraphrase control leaves C unchanged, the matched-slot counterfactual is not isolating payload information and the central measurement claim fails.

## References

1. RSI-Galaxy: Evolve, Scale and Internalize Harness for General Agents
