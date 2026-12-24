# Source-Agreement Gates for Plugin Evolution in Medical Tool-Using Agents

## Motivation

Medical tool-using agents are evaluated and evolved on task-level outcomes, so a plugin can be retained even when its cited drug-interaction or contraindication claims disagree with claims cited by other plugins. This recurs across the field: med-e1 keeps or rolls back plugin edits using validation-task outcomes, TxAgent synthesizes evidence from 211 tools and emphasizes cross-source validation without making agreement a structural acceptance constraint, and AgentMD judges curated clinical tools by benchmark accuracy rather than by consistency among the sources they cite. The root cause is structural: correctness is represented only as an aggregate score, which can hide source-level conflicts that later surface as unsafe or inconsistent tool behavior.

## Key Insight

Treating source agreement as a conjunctive acceptance invariant over the citation graph forces every retained plugin edit to be justified by the same evidence relation that the agent will later rely on, rather than allowing aggregate task accuracy to mask contradictory source claims.

## Method

# Source-Agreement Gate (SAG) for med-e1-style plugin evolution
# Inputs: plugin library L, candidate edit e proposed by step proposer,
#         validation tasks V, source registry S (each source has canonical ID and version)
# Outputs: keep/rollback decision d, conflict report C, audit record A
#
# Load-bearing assumption (stated explicitly): the citation-extraction,
# ontology-normalization, and fixed entailment-checker pipeline recovers a
# canonical (subject, relation, object, polarity, value) claim representation
# from free-text medical sources accurately enough that a zero-tolerance
# conflict edge between two plugins indicates genuine source disagreement
# rather than normalization or entailment error. Because the gate is
# conjunctive, a single false-positive conflict edge vetoes an edit; the
# calibration and adjudication steps below make this assumption measurable
# and bound its effect on acceptance rate.

1. EXTRACT_CITATIONS(e):
   for each claim c in e's rationale, tool-selection rule, or output template:
     parse (subject, relation, object, polarity, source_id, span)
     normalize drug/condition names to registry ontology (RxNorm/SNOMED-CT
     canonical IDs); attach source_id and span offsets
     attach normalization_confidence(q) in [0,1] from the normalizer
   return claim set Q_e

2. RESOLVE_CLAIMS(Q_e):
   for each claim q, retrieve the cited source span and verify span exists
   and its text entails q under a fixed entailment checker (rule-based
   for structured drug labels; LLM entailment for free text, with span
   offsets retained)
   attach entailment_confidence(q) in [0,1] from the checker
   mark q as verified or unsupported

3. BUILD_CONFLICT_GRAPH(L, e):
   nodes = plugins in L plus candidate e
   for each pair of claims (q_i from plugin i, q_j from plugin j) that share
   (subject, relation, object) after normalization:
     if polarity differs or numeric values differ beyond tolerance tau
     (tau=0 for contraindication booleans; tau=10% for dose thresholds):
        classify relation as context-free (e.g., contraindication boolean
        with explicit patient context matched) or context-dependent
        (dose thresholds, renal/hepatic qualifiers)
        add conflict edge (i, j, q_i, q_j, relation_class,
                           min(entailment_confidence(q_i), entailment_confidence(q_j)),
                           min(normalization_confidence(q_i), normalization_confidence(q_j)))
   return graph G

4. COMPUTE_AGREEMENT(G, Q_e):
   for each claim q in Q_e:
     support(q) = number of distinct plugins whose verified claims agree with q
     conflict(q) = number of conflict edges incident to q
   plugin_conflict_score(e) = sum over q in Q_e of conflict(q)
   unsupported_score(e) = count of unverified claims in Q_e
   blocking_conflict_score(e) = count of conflict edges incident to Q_e
     where relation_class == context-free AND both claims have
     entailment_confidence >= 0.9 AND normalization_confidence >= 0.9
   needs_reconciliation_score(e) = count of conflict edges incident to Q_e
     that are context-dependent OR below the confidence thresholds above

5. GATE(e, L, V):
   if unsupported_score(e) > 0: return ROLLBACK(reason=unsupported_citation)
   if blocking_conflict_score(e) > 0:
       # structural constraint: high-confidence context-free conflicts
       # must be resolved before keep
       return ROLLBACK(reason=source_conflict, report=G)
   if needs_reconciliation_score(e) > 0:
       # context-dependent or low-confidence conflicts are routed to
       # adjudication (human or LLM) rather than automatic rollback;
       # the edit is held until adjudication returns a reconciled citation
       return HOLD(reason=needs_reconciliation, report=G)
   # only conflict-free edits proceed to outcome validation
   score = run_validation_tasks(V, L with e)
   if score > current_score: return KEEP(e, audit=(Q_e, G, score))
   return ROLLBACK(reason=no_gain)

6. OUTER_PROPOSER_UPDATE(A):
   feed conflict reports, rollback reasons, and HOLD adjudication outcomes
   to outer proposer so the step proposer's strategy learns to cite agreed
   sources and avoid conflicting claims in future edits.

7. CALIBRATION (run once before evolution, and reported as a gate diagnostic):
   on a hand-labeled calibration set of 512 medical claims with known
   entailment and synonymy labels (drawn from structured drug labels and
   free-text labels), measure precision/recall of conflict-edge detection
   and the false-positive conflict rate on known-consistent source pairs;
   set the confidence thresholds (0.9) and tau (0 / 10%) from this set;
   report the gate's false-positive and false-negative conflict rates
   alongside acceptance rate so the acceptance-rate metric is interpretable.

**What it is.** SAG is a structural acceptance gate inserted into med-e1's plugin evolution loop. It takes a candidate plugin edit, the current plugin library, and the cited source spans, and returns a keep/rollback/hold decision plus a conflict report and audit record; only conflict-free edits reach outcome validation. The gate is conjunctive over high-confidence context-free conflicts, while context-dependent or low-confidence conflicts are held for adjudication rather than automatically rolled back.

**How it works.** The pseudocode above shows seven phases: citation extraction and normalization, source-span verification, conflict-graph construction across plugins, agreement scoring, the gate decision, feedback to the outer proposer, and a one-time calibration of the entailment checker and normalizer that sets the confidence thresholds and tolerance. The gate is conjunctive: any unsupported citation or any high-confidence context-free conflict forces rollback before validation-task scores are consulted; context-dependent or low-confidence conflicts route the edit to adjudication.

**Why this design.** We chose a conjunctive structural gate over a weighted score combining agreement and task accuracy because a weighted score lets a high validation accuracy compensate for a source conflict, which is exactly the failure mode that outcome-only acceptance permits; the cost is that some edits with genuine but unstated source disagreements are rolled back until the proposer supplies reconciled citations. We chose pairwise claim normalization and conflict edges over a single global consistency score because conflict edges localize which plugins disagree and can be fed back to the step proposer, accepting the cost of an ontology-normalization step and a fixed entailment checker. We chose to retain source spans and audit records over discarding rejected edits because the outer proposer needs the conflict report to revise its strategy, accepting additional storage. We chose to route context-dependent and low-confidence conflicts to adjudication rather than automatic rollback because a flat (subject, relation, object, polarity) tuple with a 10% numeric tolerance cannot represent context-dependent contraindications (renal function, co-medication, dose thresholds), so a zero-tolerance veto on such edges would be dominated by normalization and entailment error; the cost is a HOLD state and an adjudication step. This is not a variant of TxAgent's cross-source validation: TxAgent retrieves and synthesizes evidence at inference time for a single therapeutic query, whereas SAG imposes an acceptance invariant on the evolving plugin library itself and treats disagreement between plugins as a structural rollback condition, not a retrieval-time synthesis step.

**Why it measures what we claim.** `unsupported_score(e)` measures citation fidelity because it counts claims whose cited span fails to entail the claim under a fixed entailment checker; this assumes the checker's entailment relation matches the source's semantic content, and it fails when free-text labels are ambiguous or the checker misreads negation, in which case the score reflects checker error rather than citation fidelity. `plugin_conflict_score(e)` measures cross-source agreement because it counts conflict edges between normalized claims that share subject-relation-object but differ in polarity or value; this assumes ontology normalization maps drug and condition mentions to the same canonical entity, and it fails when synonymy or context-dependent dosing is mis-normalized, in which case the score reflects normalization error rather than genuine source disagreement. `blocking_conflict_score(e)` measures structural acceptance because it makes high-confidence conflict-free verified citation a necessary condition for keep; this assumes that conflict-free citations are a prerequisite for safe tool behavior, and it fails when two sources are both wrong in the same way, in which case the gate certifies agreement without correctness. `needs_reconciliation_score(e)` measures the residual conflict burden that the confidence thresholds and relation classification could not resolve; this assumes adjudication can reconcile context-dependent disagreements, and it fails when adjudication is unavailable or inconsistent, in which case the HOLD state reflects adjudication capacity rather than source disagreement.

## Contribution

(1) A source-agreement acceptance gate, SAG, that makes cross-plugin citation consistency a conjunctive structural constraint in plugin evolution rather than an emergent property of validation-task accuracy. (2) A conflict-graph construction and audit-record mechanism that localizes source disagreements between plugins and feeds them back to the outer proposer. (3) A design principle: in medical tool-using agent evolution, citation fidelity and cross-source agreement should be checked before outcome validation so that aggregate scores cannot mask contradictory source claims.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | MedXpertQA | Expert-level medical reasoning, hard for static knowledge |
| Dataset | Curated 20-30 plugin subset with structured drug-label sources | Tractable rule-based normalization for core conflict-graph validation |
| Dataset | Additional medical tool-use benchmark with explicit drug-interaction/contraindication labels | Tests conflict accumulation beyond MedXpertQA |
| Primary metric | Plugin-library acceptance rate with held-out clinical outcome score | Detects gate-induced quality shift, not raw accuracy |
| Primary metric | Conflict-accumulation curve over evolution rounds | Shows invariant changes long-horizon library behavior |
| Diagnostic metric | Conflict-edge precision/recall and false-positive conflict rate on 512-claim calibration set | Quantifies gate error rather than assuming it |
| Baseline | med-e1 (outcome-only acceptance) | Tests whether structural gate beats accuracy-only filtering |
| Baseline | TxAgent-style inference-time cross-source validation | Tests acceptance-invariant vs retrieval-time synthesis |
| Baseline | GEPA-style reflective prompt evolution | Tests plugin-library invariant vs prompt-level reflection |
| Baseline | Weighted agreement-plus-accuracy acceptance rule | Tests conjunctive invariant vs tuned trade-off |
| Ablation-of-ours | SAG without conflict graph (citation check only) | Isolates cross-plugin conflict gate contribution |
| Ablation-of-ours | SAG with context-dependent conflicts also blocking (no HOLD) | Isolates adjudication routing contribution |

### Why this setup validates the claim

The central claim is that a conjunctive structural gate on the evolving plugin library yields safer, more reliable medical tool use than outcome-only acceptance, and that this advantage is attributable to conflict detection rather than to citation checking alone. MedXpertQA is the right dataset because it contains expert-level cases where a plugin's tool-selection rule must reconcile conflicting drug or dose claims; a benchmark of easy recall questions would not exercise the conflict graph. The curated 20-30 plugin subset with structured drug-label sources is the right first scope because rule-based normalization is tractable there, so the core conflict-graph mechanism can be validated before free-text LLM entailment is introduced. The additional benchmark with explicit drug-interaction or contraindication labels is the right second scope because it tests whether the invariant changes long-horizon library behavior rather than single-run accuracy. The med-e1 baseline tests the sub-claim that outcome-only acceptance admits conflicting plugins that later degrade behavior; the TxAgent-style baseline tests the sub-claim that SAG's acceptance invariant is distinct from retrieval-time evidence synthesis; the GEPA-style baseline tests whether library-level structural constraints add anything beyond reflective prompt updates; the weighted agreement-plus-accuracy baseline tests whether the conjunctive invariant yields a qualitatively different conflict-accumulation trajectory rather than merely a tuned trade-off. The ablations isolate the conflict-graph contribution and the adjudication-routing contribution: if the citation-check-only variant matches full SAG, the conflict graph is doing no work; if the no-HOLD variant matches full SAG, adjudication routing is doing no work. The primary metric—acceptance rate paired with held-out clinical outcome score—is the right detector because SAG's predicted effect is a shift in which edits survive, not merely a higher average score; a method that raises outcome scores while accepting the same conflicting edits would not validate the mechanism. The conflict-accumulation curve is the right long-horizon detector because the invariant's claimed effect is to prevent conflict accumulation across evolution rounds. The calibration diagnostic is the right interpretability check because the gate is conjunctive and its acceptance rate is dominated by the false-positive conflict rate of the normalization and entailment pipeline.

### Expected outcome and causal chain

**vs. med-e1 (outcome-only acceptance)** — On a case where two plugins encode opposite contraindication polarity for the same drug-condition pair, the baseline keeps the newer plugin because its validation-task score is marginally higher, so the library silently contains a contradiction that later surfaces as an unsafe tool-selection rule. Our method instead builds a conflict edge between the two plugins, rolls back the candidate before validation, and feeds the conflict report to the outer proposer, so we expect a noticeably higher acceptance rate of conflict-free edits and a larger held-out outcome gain on the contraindication-heavy subset than on the subset without cross-plugin overlaps. We also expect the conflict-accumulation curve to stay flat for SAG and rise for med-e1 over evolution rounds.

**vs. TxAgent-style inference-time cross-source validation** — On a case where a therapeutic query requires reconciling a dose threshold from two sources, the baseline retrieves and synthesizes evidence at inference time, which can produce a correct answer for that query but leaves the underlying plugin library unchanged and unconstrained. Our method instead refuses to admit the conflicting edit at all, so the library never contains the disagreement to be synthesized around. We expect parity on single-source queries but a clear advantage for SAG on multi-source queries that recur across the evolution loop, because the invariant prevents conflict accumulation rather than repairing it per query.

**vs. GEPA-style reflective prompt evolution** — On a case where the step proposer repeatedly proposes edits citing a source that disagrees with an existing plugin, the baseline reflects in natural language and may rewrite the prompt, but without a structural rollback signal it can re-propose the same conflicting edit in a later generation. Our method instead returns a structured conflict report with the offending claim pair and source spans, which the outer proposer uses to revise its citation strategy. We expect fewer repeated conflict proposals across generations and a higher fraction of accepted edits that survive subsequent evolution rounds.

**vs. weighted agreement-plus-accuracy acceptance rule** — On a case where a candidate edit has a high validation-task score but a single high-confidence context-free conflict edge, the weighted baseline can still accept the edit if the accuracy term outweighs the agreement penalty, so the conflict-accumulation trajectory depends on the chosen weight. Our method instead makes the high-confidence context-free conflict a hard rollback condition, so we expect the conflict-accumulation curve to be qualitatively different (flat for SAG, weight-dependent for the weighted baseline) rather than a tuned trade-off, and we expect the weighted baseline's acceptance rate to be sensitive to the weight while SAG's is not.

**vs. SAG without conflict graph (citation check only)** — On a case where a candidate edit cites a valid, entailed span that nonetheless contradicts an existing plugin's verified claim, the ablation verifies the citation and admits the edit, so the library accumulates cross-plugin disagreement. Our method rolls the edit back, so we expect the ablation to match full SAG on citation-fidelity cases but to diverge on the conflict-heavy subset, where full SAG should show a larger held-out outcome advantage.

**vs. SAG with context-dependent conflicts also blocking (no HOLD)** — On a case where two sources legitimately disagree in tuple form because of renal-function or co-medication context, the no-HOLD variant rolls the edit back automatically, so its acceptance rate is depressed by normalization and entailment false positives. Our method routes the edge to adjudication, so we expect the no-HOLD variant to have a lower acceptance rate and a higher false-positive rollback rate on the context-dependent subset, while matching full SAG on the context-free subset.

### What would falsify this idea

If full SAG's gain over the citation-check-only ablation is uniform across all subsets rather than concentrated on cases with cross-plugin claim overlaps, then the conflict graph is not the causal mechanism and the central claim is wrong. Likewise, if the TxAgent-style baseline matches SAG on recurring multi-source queries, the acceptance-invariant framing adds nothing beyond inference-time synthesis. If the calibration diagnostic shows a false-positive conflict rate high enough that the no-HOLD variant's acceptance rate collapses on context-dependent cases, then the conjunctive gate is dominated by normalization and entailment error rather than source disagreement.

## References

1. med-e1: Towards Building Action Infrastructure for Medical Agents by Recursive Self-Improvement
2. GEPA: Reflective Prompt Evolution Can Outperform Reinforcement Learning
3. MedXpertQA: Benchmarking Expert-Level Medical Reasoning and Understanding
4. TxAgent: An AI Agent for Therapeutic Reasoning Across a Universe of Tools
5. Darwin Godel Machine: Open-Ended Evolution of Self-Improving Agents
6. AgentMD: Empowering Language Agents for Risk Prediction with Large-Scale Clinical Tool Learning
7. Alita: Generalist Agent Enabling Scalable Agentic Reasoning with Minimal Predefinition and Maximal Self-Evolution
8. CRAFT: Customizing LLMs by Creating and Retrieving from Specialized Toolsets
