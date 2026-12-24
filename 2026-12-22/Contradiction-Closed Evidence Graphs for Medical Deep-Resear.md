# Contradiction-Closed Evidence Graphs for Medical Deep-Research Agents

## Motivation

Medical deep-research agents such as Ichnia-med maintain a structured research state whose supporting and conflicting evidence entries are checked only for consistency against retrieved tool outputs (E2), so the state can certify that a claim matches what a source said but never that the source outranks a conflicting one. The same structural gap recurs across the field: Search-R1 optimizes outcome correctness over retrieved passages without arbitrating their relative authority, and 2WikiMultiHopQA-style evidence paths record reasoning steps but not source-reliability precedence (E8). Because the evidence source is treated as an oracle, the final answer's support graph can remain internally consistent while containing an unresolved contradiction between, for example, a recent clinical guideline and an older case report.

## Key Insight

If every contradiction edge in the research state must be discharged by a deterministic, evidence-hierarchy-grounded resolution function before a candidate answer can be marked closed, then the final supporting-evidence graph is closed under contradiction resolution rather than merely consistent with tool outputs, and closure status becomes an auditable, machine-checkable property of the state itself.

## Method

## CCG-Ichnia: Contradiction-Closed Evidence Graphs

**(A) What it is.** CCG-Ichnia is a contradiction-resolution layer that wraps Ichnia-med's structured research state: it takes the agent's stream of tool-verified state updates (candidate answers, supporting/conflicting evidence entries, open questions) and emits a *closed* evidence graph in which every contradiction edge carries a typed conflict label, a source-reliability weight, and a resolution status (`resolved`, `explicitly_deferred`, or `unresolved_retrieval`), and a candidate answer is marked `closed` only when no contradiction edge incident to its support subgraph is unresolved. The load-bearing assumption, stated plainly: the ordinal `DESIGN_RANK` plus recency and citation-quality score is treated as a faithful, domain-invariant proxy for clinical authority, so that `argmax(reliability_w)` on a contradiction edge yields the clinically correct resolution and the resulting `resolved` status is a valid certificate of authority-resolved contradiction. This assumption is made explicit and is calibrated (Phase 0) rather than silently hard-coded.

**(B) How it works.**

```pseudocode
# Inputs: stream of Ichnia state updates U_t (candidate answers, evidence entries, open questions)
# Outputs: closed evidence graph G, per-answer closure status, deferred-edge ledger D, retrieval-failure ledger R

# --- Phase 0: Calibration of the authority proxy (run once, before deployment) ---
# Expert-annotated calibration set: 256 medical evidence pairs (128 conflict pairs, 128 non-conflict pairs)
# drawn from public guideline/case-report corpora; each pair labeled with the clinically preferred source
# (or 'tie') by 3 clinicians; majority label used; inter-annotator agreement reported (Cohen's kappa).
# Grid search over (lambda in {0.05, 0.10, 0.15, 0.20, 0.30}, tau_authority in {0.10, 0.15, 0.20, 0.25, 0.30})
# maximizing agreement between argmax(reliability_w) and expert preference; report the selected
# (lambda*, tau_authority*) and the full sensitivity table. DESIGN_RANK ordering is validated by
# reporting pairwise agreement per adjacent rank pair; ranks with <60% agreement are flagged.

# --- Phase 1: Evidence entry enrichment ---
for each evidence entry e in U_t:
    e.source_type   <- classify(e.source)        # guideline | systematic_review | rct | cohort | case_report | web | other
    e.recency_score  <- exp(-lambda * age_years(e.publication_date))   # lambda = lambda* from Phase 0 (default 0.15)
    e.design_rank    <- DESIGN_RANK[e.source_type]                     # fixed ordinal 1..7
    e.retraction_flag <- is_retracted(e.doi) or is_predatory_journal(e.venue)   # boolean, checked against Retraction Watch / DOAJ lists
    e.reliability_w  <- 0.0 if e.retraction_flag else (w_d * design_rank + w_r * recency_score + w_c * citation_quality(e))
    # w_d=0.6, w_r=0.25, w_c=0.15; retracted/predatory sources are zeroed, not merely down-weighted
    e.provenance     <- (tool_call_id, snapshot_hash, retrieval_timestamp)

# --- Phase 2: Conflict typing ---
for each pair (e_i, e_j) in U_t with opposing polarity on the same claim key k:
    edge <- (e_i, e_j, claim_key=k)
    edge.conflict_type <-
        DIRECT_NEGATION      if polarity(e_i) != polarity(e_j) and same outcome
        POPULATION_MISMATCH  if patient_population(e_i) disjoint patient_population(e_j)
        TEMPORAL_SUPERSESSION if e_j.publication_date > e_i.publication_date and same source_type
        DOSAGE_DISCREPANCY  if both are treatment claims and numeric values differ
        DEFINITIONAL         otherwise
    add edge to G

# --- Phase 3: Authority resolution (deterministic, fires before closure) ---
for each edge (e_i, e_j, claim_key=k):
    if edge.conflict_type == TEMPORAL_SUPERSESSION:
        winner <- argmax(publication_date); status <- resolved
    elif edge.conflict_type == POPULATION_MISMATCH:
        winner <- None; status <- explicitly_deferred   # both valid for their populations
    else:
        score_gap <- |reliability_w(e_i) - reliability_w(e_j)|
        if score_gap >= tau_authority:                  # tau_authority = tau_authority* from Phase 0 (default 0.20)
            winner <- argmax(reliability_w); status <- resolved
        elif score_gap < tau_authority and edge.conflict_type == DIRECT_NEGATION:
            # escalate: trigger one targeted retrieval for a higher-design-rank source
            new_e <- retrieve_authoritative(claim_key=k, min_design_rank=DESIGN_RANK[systematic_review])
            if new_e exists and reliability_w(new_e) > max(reliability_w(e_i), reliability_w(e_j)):
                winner <- new_e; status <- resolved
            else:
                status <- unresolved_retrieval   # distinct from explicitly_deferred: retrieval failed, not ambiguity
        else:
            status <- explicitly_deferred
    edge.resolution <- (winner, status, rule_fired)

# --- Phase 4: Closure check ---
for each candidate answer a in U_t:
    S(a) <- support_subgraph(a, G)                  # evidence entries cited by a + their contradiction edges
    if all(edge.status == resolved or edge.status == explicitly_deferred for edge in edges(S(a))):
        a.status <- closed
    else:
        a.status <- open; flag unresolved edges for next search step

return G, {a.status}, D = {edges with status == explicitly_deferred}, R = {edges with status == unresolved_retrieval}
```

**(C) Why this design.** We chose a deterministic ordinal evidence-hierarchy rule (`DESIGN_RANK` + recency + citation quality) over a learned adjudicator because the resolution must be auditable and reproducible across runs, accepting the cost that the fixed weights (`w_d=0.6`, `w_r=0.25`, `w_c=0.15`) may mis-rank sources in domains where study-design conventions differ; the weights are exposed as a single tunable vector rather than hidden parameters, and the recency decay `lambda` and threshold `tau_authority` are selected on the 256-pair expert calibration set (Phase 0) rather than asserted. We chose to fire authority resolution *before* a candidate answer can be marked `closed` rather than letting the agent emit an answer and attaching a post-hoc confidence note, because closure is what makes the state's support graph a certificate rather than a narrative, accepting the cost that the agent may spend extra retrieval rounds on low-gap direct negations. We chose `explicitly_deferred` as a first-class terminal status rather than forcing a winner on every edge, because population-mismatch conflicts are genuinely non-resolvable by authority alone and forcing resolution would manufacture false certainty, accepting the cost that the final answer must carry an explicit deferral ledger; we additionally separate `unresolved_retrieval` from `explicitly_deferred` so that retrieval failure is not confounded with genuine evidentiary ambiguity. We chose a single targeted retrieval escalation only for `DIRECT_NEGATION` edges below `tau_authority` rather than broad re-search, because the escalation is bounded and attributable to a specific edge, accepting the cost that other conflict types are left deferred rather than actively resolved. A domain expert would not describe CCG-Ichnia as a variant of Search-R1's outcome-reward RL or of standard RAG: those systems reward or retrieve against a final answer, whereas here the load-bearing object is a per-edge resolution status that gates answer closure, a state-level invariant neither system maintains.

**(D) Why it measures what we claim.** `edge.status == resolved` measures *authority-resolved contradiction* because the assumption is that the ordinal `DESIGN_RANK` plus recency ordering is a faithful proxy for clinical evidence hierarchy; this assumption fails when a high-design-rank source is itself retracted or when a guideline is outdated but recent, in which case the status reflects source-type precedence rather than true clinical authority. `edge.status == explicitly_deferred` measures *honest non-resolution* because the assumption is that deferral is only emitted when the reliability gap is below `tau_authority` or the conflict is population-scoped; this assumption fails when the retrieval escalation silently fails to find an authoritative source and the system defers a conflict that a human expert would resolve, in which case deferral reflects retrieval failure rather than genuine evidentiary ambiguity. `edge.status == unresolved_retrieval` measures *retrieval failure* because the assumption is that the escalation branch is only entered when a higher-design-rank source exists and is retrievable; this assumption fails when no such source exists for the claim key, in which case the status reflects absence of retrievable authority rather than evidentiary ambiguity. `a.status == closed` measures *contradiction-closed support* because the assumption is that the support subgraph `S(a)` captures every evidence entry the answer depends on; this assumption fails when the agent cites an evidence entry that was never added to the state, in which case closure reflects an incomplete graph rather than a fully resolved one. `reliability_w` measures *source reliability* because the assumption is that design rank, recency, and citation quality are jointly sufficient; this assumption fails for predatory-journal citations that score high on recency but low on trustworthiness, in which case the weight reflects bibliometric surface features rather than reliability; the `retraction_flag` zeroing is the concrete guard against this failure mode, and Phase 0 reports the residual agreement gap between the calibrated proxy and expert preference.

**(E) Integration with Ichnia.** The layer is a wrapper, not a replacement: it consumes Ichnia-med's existing consistency-checked state updates (E2) and adds Phases 1–4 as a post-update gate; the agent's RL/SFT trajectories are re-scored so that trajectories ending in `open` answers receive a closure penalty, and the deferral ledger `D` and retrieval-failure ledger `R` are emitted alongside the final report.

## Contribution

(1) CCG-Ichnia, a contradiction-resolution layer that extends Ichnia's tool-verified research state with typed conflict edges, source-reliability weights, and a deterministic authority-resolution rule that gates answer closure. (2) A closure invariant: a candidate answer is marked closed only when every contradiction edge in its support subgraph is resolved or explicitly deferred, yielding an auditable deferral ledger rather than a post-hoc confidence score. (3) A conflict-typed resolution taxonomy (direct negation, population mismatch, temporal supersession, dosage discrepancy, definitional) with a bounded retrieval-escalation rule for low-gap direct negations.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | MedQA + MedMCQA + contradiction-probe set (256 expert-adjudicated conflict pairs) | Answer accuracy plus conflict-rich medical QA coverage |
| Primary metric | Contradiction-closure accuracy (resolved/deferred correctness vs. expert adjudication) | Directly tests per-edge resolution, not answer-only accuracy |
| Secondary metric | Calibration agreement (argmax(reliability_w) vs. expert preference on 256 pairs) | Tests whether the authority proxy is grounded |
| Baseline | Ichnia-med | Tests whether closure layer adds over existing state |
| Baseline | Search-R1 | Tests whether outcome-reward RL handles edge-level conflict |
| Baseline | Cascaded LLM deferral | Tests whether confidence abstention substitutes for closure |
| Ablation | CCG-Ichnia without Phase 3 escalation | Isolates targeted retrieval's contribution to closure |
| Ablation | CCG-Ichnia without retraction_flag zeroing | Isolates retraction-aware adjustment |
| Ablation | CCG-Ichnia with fixed lambda=0.15, tau=0.20 (no Phase 0 calibration) | Isolates calibration contribution |

### Why this setup validates the claim

The central claim is that gating answer closure on per-edge contradiction status produces more reliable resolution of conflicting medical evidence than systems that only optimize final-answer correctness or confidence-based abstention. The dataset choice matters because MedQA and MedMCQA supply standard answer-accuracy signal, while the contradiction-probe set supplies the specific failure trigger—pairs of evidence with opposing polarity, population mismatch, or temporal supersession—that the claim predicts distinguishes our method. The 256-pair probe set is drawn from public guideline/case-report corpora and annotated by 3 clinicians with majority vote and reported Cohen's kappa, so the primary metric is scored against an adjudication that is independent of the method's own hard-coded ordering; the calibration agreement metric separately reports how closely `argmax(reliability_w)` tracks that adjudication, which is what distinguishes 'the rule is right' from 'the rule agrees with itself'. Each baseline isolates a sub-claim: Ichnia-med tests whether an existing consistency-checked research state already achieves closure without explicit edge typing; Search-R1 tests whether outcome-reward RL implicitly learns conflict handling; the cascaded deferral baseline tests whether confidence-threshold abstention is an adequate substitute for edge-level deferral. The ablations test whether the bounded retrieval escalation, the retraction-aware zeroing, and the Phase 0 calibration each drive resolution on the conflict types they target. Contradiction-closure accuracy is the right primary metric because it scores whether each contradiction edge is correctly labeled resolved, explicitly_deferred, or unresolved_retrieval against expert adjudication, which is the load-bearing object the idea claims to maintain; answer accuracy alone would not detect whether closure was achieved for the right reason.

### Expected outcome and causal chain

**vs. Ichnia-med** — On a case where two guidelines differ on a treatment recommendation and one supersedes the other temporally, the baseline produces a fluent answer that cites both without marking the conflict, because its research state records supporting and conflicting evidence but has no per-edge resolution status gating closure. Our method instead fires the temporal-supersession rule and marks the older guideline's edge resolved in favor of the newer source, so we expect a noticeable gap on the contradiction-probe set's supersession subset, with parity on single-source factual questions.

**vs. Search-R1** — On a case where a direct negation exists between two similarly ranked cohort studies, the baseline produces an answer that picks whichever evidence its outcome reward favored in training, because its RL signal rewards final-answer correctness rather than edge-level resolution and cannot represent an explicitly_deferred edge. Our method instead computes the reliability gap, finds it below tau_authority, triggers one targeted retrieval for a higher-design-rank source, and either resolves or explicitly defers the edge (or marks unresolved_retrieval if no source is found), so we expect higher closure accuracy specifically on low-gap direct-negation instances while answer accuracy stays comparable.

**vs. Cascaded LLM deferral** — On a case where two sources conflict because they apply to disjoint patient populations, the baseline produces either a forced answer or a whole-answer abstention, because its deferral policy operates on a scalar confidence score and cannot scope non-resolution to a single claim. Our method instead types the edge as population mismatch and marks it explicitly_deferred while still closing the answer's other support edges, so we expect the baseline to show inflated abstention on mixed-conflict cases and our method to show higher closure accuracy with a smaller, better-attributed deferral ledger.

### What would falsify this idea

If our closure-accuracy gain over Ichnia-med is uniform across the contradiction-probe set rather than concentrated on the conflict types the rules target—temporal supersession, population mismatch, and low-gap direct negation—then the improvement is not coming from per-edge resolution and the central claim is wrong. Likewise, if the ablation without Phase 3 escalation matches the full method on low-gap direct negations, or if the Phase 0 calibration agreement is near chance, the bounded escalation and the authority proxy are not doing the work we attribute to them.

## References

1. Ichnia: From General to Medical Deep Research
2. Search-R1: Training LLMs to Reason and Leverage Search Engines with Reinforcement Learning
3. MemAgent: Reshaping Long-Context LLM with Multi-Conv RL-based Memory Agent
4. HybridFlow: A Flexible and Efficient RLHF Framework
5. Active Retrieval Augmented Generation
