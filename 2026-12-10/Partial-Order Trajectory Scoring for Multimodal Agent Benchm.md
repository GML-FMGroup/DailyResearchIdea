# Partial-Order Trajectory Scoring for Multimodal Agent Benchmarks

## Motivation

Process-level evaluation in multimodal agent benchmarks still scores each trajectory against a single canonical reference order, inherited from trajectory-synthesis paradigms such as VisualAgentBench and carried into TWMI-Bench's process metrics. This structurally forces any two tool-use trajectories that are equivalent under the task's true dependency structure to receive different normalized scores whenever they differ from the reference linearization, even though TWMI-Bench explicitly tolerates 'equivalent operations and valid execution orders.' The root cause is representational: a trajectory is compared to a sequence, not to the partial order (DAG) of sub-goals and admissible operations that actually defines task validity, so order-invariant credit cannot be assigned.

## Key Insight

A task's valid executions form a partial order whose equivalence classes are its topological linearizations, so scoring a trajectory by its maximum-weight alignment to any linearization of that DAG—rather than to one reference sequence—is the unique normalized score that is invariant across all orderings the task itself declares equivalent.

## Method

**A. What it is.** POSTS (Partial-Order Trajectory Scorer) takes a task's human-authored sub-goal DAG G=(V,E) with labeled nodes (required sub-goals and admissible tool operations, each carrying an equivalence-class tag such as `crop+resize` ≈ `resize+crop`) and an agent trajectory τ=(a_1,…,a_T) of tool calls with arguments, and returns a scalar s(τ) ∈ [0,1] plus per-node credit. It replaces the single-reference-sequence scorer used in TWMI-Bench/VisualAgentBench. **Load-bearing assumption (stated explicitly):** POSTS assumes the human-authored DAG's precedence edges and the curated tag-equivalence table encode exactly the task's true validity structure — that any trajectory admitted by the partial order is genuinely valid and any trajectory rejected is genuinely invalid. This assumption is not treated as ground truth; it is calibrated and verified against held-out human trajectories that the benchmark's own verifier marks correct (see step 0 below).

**B. How it works.**
```pseudocode
Input: DAG G (nodes v with tag tag(v), edges = precedence), trajectory τ
Hyperparams: w_goal=0.6, w_step=0.3, w_eff=0.1, τ_match=0.8 (tag-similarity threshold)
Calibration set: 200 held-out human trajectories per benchmark, each marked correct by the benchmark verifier

0. DAG CALIBRATION (run once per task, before scoring):
   For each edge e=(u,v) in G, compute the fraction f_e of calibration trajectories that execute v before u
   while still being marked correct by the verifier. If f_e ≥ 0.5, mark e as 'merely conventional' and
   remove it from G, yielding G_cal. Report the number of removed edges per task as a calibration diagnostic.
   For each tag pair (tag_i, tag_j) in the curated table, compute the fraction f_ij of calibration trajectories
   that use tag_i and tag_j interchangeably (same sub-goal reached, verifier-correct) and set the effective
   similarity sim_cal(tag_i,tag_j) = max(sim_table(tag_i,tag_j), f_ij). Tags with f_ij ≥ τ_match are merged
   into one equivalence class. Report the number of merged classes per task.
   All subsequent scoring uses G_cal and sim_cal.

1. TAG-MATCH: for each action a_t, find candidate nodes C(a_t) = {v : sim_cal(tag(a_t), tag(v)) ≥ τ_match}
   where sim_cal is the calibrated similarity from step 0 and sim_table is the curated table similarity
   (1.0 for documented aliases, 0.0 otherwise, with partial credit 0.5 for same-tool-family matches).

2. BUILD ALIGNMENT LATTICE: a partial injective map M: {1..T} → V is admissible iff
     (i)  M(t) ∈ C(a_t) for all t in domain(M)
     (ii) for t1<t2 in domain(M): no edge M(t2) ⇝ M(t1) in G_cal  (respects precedence)
     (iii) tag(M(t1)) ≠ tag(M(t2)) unless G_cal permits repetition of that tag

3. MAX-WEIGHT ALIGNMENT: solve max over admissible M of
     Σ_{t∈dom(M)} w_goal·1[goal node] + w_step·1[step node] − w_eff·(T − |dom(M)|)/T
   via dynamic programming over the DAG's topological layers (|V|≤30 per task, exact).
   DP recurrence: let layers L_1,…,L_K be a topological layering of G_cal (each node assigned to the
   earliest layer consistent with all incoming edges). Define D[t][v] = max weight of an admissible
   alignment of the prefix a_1..a_t that maps a_t to node v. Then
     D[t][v] = max( D[t-1][v] ,  max_{u ∈ V, u not reachable from v in G_cal, tag(u)≠tag(v) or repetition allowed}
                              D[t-1][u] + w(v) )
   with base case D[0][v]=0 and D[t][v]=−∞ if v ∉ C(a_t). The precedence constraint (ii) is enforced by
   the reachability test 'u not reachable from v', which covers edges across non-adjacent layers because
   reachability is transitive over G_cal. The final max-weight alignment value is max_v D[T][v], and the
   argmax M is recovered by backpointers. Complexity O(T·|V|^2) per trajectory, |V|≤30, T≤50.

4. CREDIT: credit(v) = 1 if v covered by the argmax M, else 0; final score
     s(τ) = (Σ credit(v)·w(v)) / (Σ_v w(v))  with w from step 3 weights.

5. FINAL: s_final(τ) = s(τ) · 1[final answer correct], reported separately as s(τ) and accuracy.
Output: s(τ), s_final(τ), credit vector over V, calibration diagnostics (removed edges, merged classes).
```

**C. Why this design.** We chose an exact DP over the DAG's topological layers rather than an LLM-judge or a sequence-alignment heuristic because the task DAG has ≤30 nodes and exactness is what guarantees the score is identical for every topological linearization; the cost is that POSTS cannot score tasks whose valid-execution structure is not expressible as a finite DAG. We chose tag-equivalence classes with a fixed similarity threshold τ_match=0.8 over learned operation embeddings because the benchmark's tools are a closed 61-tool inventory with documented aliases, so a curated tag table is auditable and reproducible; the cost is that genuinely novel but valid tool compositions outside the tag table are under-credited. We chose max-weight alignment over averaging over linearizations because averaging would penalize agents that pick one valid order over another, reintroducing the reference-sequence bias in expectation; the cost is that max-alignment can reward a lucky single path and thus needs the final-answer gate in step 5 to stay honest. A domain expert would not describe POSTS as a variant of TWMI-Bench's process scorer, because TWMI-Bench scores against a fixed reference trajectory while POSTS never materializes a reference sequence at all—it scores against the equivalence class itself. The calibration step 0 is what makes the DAG a latent variable rather than an asserted ground truth: edges and tag classes that the benchmark's own verifier contradicts on held-out human trajectories are removed or merged before scoring, so the contribution survives even if the authored DAG is wrong.

**D. Why this measures what we claim.** The max-weight alignment score s(τ) measures order-invariant task progress because it equals the fraction of DAG weight coverable by any admissible alignment, under the assumption that the human-authored DAG's edges encode exactly the precedence constraints the task designer intends to enforce; this assumption fails when the DAG over-specifies precedence (e.g., an edge that is merely conventional), in which case s(τ) reflects conformity to the annotator's habit rather than task validity — the calibration step 0 detects and removes such edges by checking them against verifier-correct human trajectories. The tag-equivalence match sim_cal(tag(a),tag(v)) ≥ τ_match measures operational equivalence because tags are curated from the benchmark's own tool documentation and calibrated against held-out human trajectories, under the assumption that documented aliases plus verifier-validated interchangeability are the only valid equivalences; this assumption fails when two distinct tools are behaviorally interchangeable but undocumented and unobserved in the calibration set, in which case the metric reflects documentation and calibration coverage rather than agent capability. The final-answer multiplier measures task completion because it is the benchmark's own verifier, under the assumption that the verifier is correct; this fails on verifier bugs, in which case s_final inherits the verifier's error rather than the agent's.

## Contribution

["POSTS, a partial-order trajectory scorer that represents each task's valid executions as a DAG over sub-goals and admissible operations and scores trajectories by exact max-weight alignment to any topological linearization, guaranteeing identical normalized scores for order-equivalent trajectories.", "A design principle for multimodal agent benchmarks: process-level metrics should be defined on the task's equivalence class of valid executions rather than on a single reference sequence, and we operationalize this via tag-equivalence classes over a closed tool inventory.", "An open scorer implementation and per-task DAG annotation protocol compatible with TWMI-Bench's 1,349 tasks and the 61-tool inventory, enabling re-scoring of existing agent trajectories without re-running agents."]

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | TWMI-Bench (1,349 multi-image tasks) | Human-verified DAG-expressible tasks with 61-tool inventory |
| Calibration set | 200 held-out human trajectories per benchmark, verifier-correct | Used in step 0 to remove merely-conventional edges and merge tag classes; disjoint from test trajectories |
| Primary metric | Order-invariant DAG coverage s(τ) | Directly measures precedence-respecting progress |
| Baseline | TWMI-Bench reference-sequence process scorer | Tests claim against fixed-reference scoring |
| Baseline | VisualAgentBench trajectory scorer | Tests claim against single-linearization scoring |
| Baseline | LLM-judge process scorer | Tests claim against unconstrained holistic judging |
| Ablation-of-ours | POSTS with τ_match=1.0 (exact tag match only) | Isolates contribution of tag-equivalence classes |
| Ablation-of-ours | POSTS without step 0 calibration (authored DAG as-is) | Isolates contribution of DAG calibration |
| Diagnostic | Number of edges removed and tag classes merged per task in step 0 | Quantifies how far the authored DAG is from the calibrated DAG |
| Cost line item | Annotator-hours per task for DAG authoring, measured on a 100-task pilot before full 1,349 | Budgets the annotation cost of extending POSTS |

### Why this setup validates the claim

The central claim is that scoring a trajectory against an equivalence class of valid partial orders—rather than a single reference sequence—removes order bias while still crediting genuine progress. TWMI-Bench is the right dataset because its tasks are human-verified and its 61-tool inventory has documented aliases, so a curated tag table is auditable; it also already contains the reference-sequence scorer we argue against, making the comparison direct. The reference-sequence baseline tests the order-bias sub-claim: if fixed-sequence scoring is biased, POSTS should diverge from it precisely on trajectories that reach the same sub-goals in a different valid order. The VisualAgentBench scorer tests the single-linearization sub-claim, and the LLM-judge baseline tests whether exactness matters at all versus unconstrained judging. The τ_match=1.0 ablation is the load-bearing control: it keeps the DAG machinery but removes equivalence-class matching, so any gain that survives only with τ_match=0.8 is attributable to the tag-equivalence mechanism rather than to DAG scoring in general. The no-calibration ablation is the second load-bearing control: it keeps the full tag table and DAG machinery but skips step 0, so any gain that survives only with calibration is attributable to the DAG being empirically corrected rather than asserted. The primary metric s(τ) is the right detector because it is defined as order-invariant by construction; if our mechanism works, the predicted effect is a score gap concentrated on reordered-but-valid trajectories and near-parity elsewhere, which a single accuracy number could not isolate. The 100-task pilot measures annotator-hours per task so the significance claim covers scalability rather than a single curated dataset.

### Expected outcome and causal chain

**vs. TWMI-Bench reference-sequence scorer** — On a case where the agent reaches every required sub-goal but performs two independent crops in the reverse of the reference order, the baseline produces a depressed process score because its alignment is anchored to one fixed sequence and penalizes the swap. Our method instead finds the max-weight admissible alignment across the DAG's topological layers because both orderings are admitted by the partial order, so we expect a noticeable gap on the reordered-valid subset and near-parity on trajectories that happen to follow the reference order. The calibration step 0 should remove any merely-conventional edge that would otherwise penalize the swap, so the gap should be largest on tasks where step 0 removed at least one edge.

**vs. VisualAgentBench trajectory scorer** — On a case where the agent interleaves a tool-search step between two visual operations, the baseline produces a fragmented or misaligned score because its single-linearization alignment cannot absorb the inserted step without breaking contiguity. Our method instead treats the tool-search action as an admissible node with its own tag and aligns it independently, because the lattice allows partial injective maps that skip unmatched actions while charging only an efficiency term. We expect the gap to concentrate on trajectories with legitimate interleaving and to shrink toward zero on short, strictly sequential tasks.

**vs. LLM-judge process scorer** — On a case where the agent uses `resize` then `crop` instead of the documented `crop` then `resize` alias, the baseline produces a variable verdict because the judge has no curated equivalence table and must infer interchangeability from prose, yielding run-to-run inconsistency. Our method instead credits both operations identically because their tags share an equivalence class in the audited table (and step 0 merges any additional class validated by the calibration set), so we expect lower score variance across repeated evaluations of the same trajectory and a gap on alias-heavy tasks rather than on tasks with no aliases.

**vs. POSTS without step 0 calibration** — On a task where the authored DAG contains a merely-conventional edge that the calibration set contradicts, the no-calibration variant penalizes a verifier-correct reordered trajectory while the full method removes the edge and credits it. We expect the full method to score higher on the subset of tasks where step 0 removed at least one edge, and near-parity on tasks where step 0 removed none, isolating the calibration contribution.

### What would falsify this idea

If POSTS's gain over the reference-sequence baseline is uniform across all subsets rather than concentrated on reordered-valid and alias-heavy trajectories, the order-bias and equivalence-class mechanisms are not doing the work claimed. Likewise, if the τ_match=1.0 ablation matches the full method everywhere, the tag-equivalence contribution is refuted; and if the no-calibration ablation matches the full method everywhere, the DAG-calibration contribution is refuted.

## References

1. TWMI-Bench: Benchmarking Active Visual Agents across Multiple Images
