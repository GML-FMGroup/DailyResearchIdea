# Per-Plugin Counterfactual Credit for Recursive Medical Agent Tool Evolution

## Motivation

med-e1's evolution engine keeps or rolls back an entire edited plugin library using a single validation scalar, so a multi-plugin edit that improves one clinical skill while degrading another is judged only in aggregate and the reflective step proposer cannot tell which plugin caused the outcome. This is the same structural gap visible in GEPA's trajectory-level natural-language reflection: credit is attached to a whole candidate rather than to the individual components that produced the validation outcome, which makes multi-component evolution unreliable when components interact in a medical agent's tool-use trajectory. The root cause is that the keep/rollback signal is computed on the composed library, not on identifiable per-plugin interventions.

## Key Insight

Attributing validation change to individual plugins requires intervening on the plugin library one plugin at a time and comparing each ablated library against the parent library on the same validation tasks, because only a revert-one intervention isolates a plugin's marginal contribution from the composed edit's aggregate score.

## Method

**What it is.** PC-credit (Per-plugin Counterfactual Credit) is an evolution-engine operator that takes a parent plugin library L, a proposed multi-plugin edit E = {e_1, ..., e_k} (each e_i replacing or adding one plugin), and a validation task set V, and returns a per-plugin credit vector c = (c_1, ..., c_k) plus a conditioned reflective mutation instruction for the next step proposer. It replaces med-e1's single keep/rollback scalar with plugin-level marginal validation effects. **Load-bearing assumption (stated explicitly):** c_i = s_full - s_minus_i is treated as a stable, noise-separable, locally attributable signal, which requires that plugin effects on the composed medical agent's validation score are approximately additive and that the score drop under ablation is caused by the ablated plugin's own behavior rather than by cascading re-routing of the remaining tool-use policy. Both parts of this assumption are measured rather than assumed: the additivity residual r_i (step 5b) and the paired-bootstrap confidence interval (step 6) are reported alongside c_i, and the reflective prompt is gated on the interval, not on a fixed threshold.

**How it works.**
```pseudocode
INPUT: parent library L, proposed edit E={e_1..e_k}, validation tasks V (|V|>=200),
       task agent A, scorer S, bootstrap draws B=1000, CI level 0.95
1. Compose L_full = apply(L, E)
2. Score baseline: s_parent = mean_{v in V} S(A(L, v))
3. Score composed: s_full = mean_{v in V} S(A(L_full, v))
4. Aggregate gate (now a diagnostic, not a hard reject):
     delta_agg = s_full - s_parent
     if delta_agg <= 0: mark edit as aggregate-negative but STILL run steps 5-8
     (mixed-sign edits are the cases PC-credit exists to diagnose; they are
      partially accepted in step 9 rather than discarded wholesale)
5. For each plugin i in 1..k:
     L_minus_i = apply(L, E \ {e_i})        # revert-one counterfactual
     s_minus_i = mean_{v in V} S(A(L_minus_i, v))
     c_i = s_full - s_minus_i               # marginal contribution of e_i
5b. Interaction residual (additivity check, no new mechanism):
     for each pair (i,j), i<j:
       L_minus_ij = apply(L, E \ {e_i, e_j})
       s_minus_ij = mean_{v in V} S(A(L_minus_ij, v))
       r_ij = (s_full - s_minus_i - s_minus_j + s_minus_ij)
     r_i = mean_{j != i} r_ij                # per-plugin interaction residual
     (k + k(k-1)/2 validation passes total; for k<=4 this is <=10 passes)
6. Noise calibration: for each i, paired bootstrap over V (B=1000 resamples of
   the per-task score differences d_i(v) = S(A(L_full,v)) - S(A(L_minus_i,v)))
   -> 95% CI [lo_i, hi_i] on c_i. A plugin is marked neutral iff 0 in [lo_i, hi_i]
   (replaces the fixed tau=0.01 threshold; tau is retained only as a tie-break
   when the CI is degenerate, i.e. zero variance across V).
7. Normalize: c_i <- c_i / (sum_j |c_j| + eps)   # eps=1e-8
8. For each plugin i with 0 not in [lo_i, hi_i], sample up to m=3 failing
   validation trajectories from A(L_minus_i, v) where S drops most vs s_full;
   attach them to c_i together with r_i and the CI.
9. Build reflective mutation prompt: for each i, include c_i, [lo_i, hi_i], r_i,
   the plugin diff e_i, and its attributed failing trajectories; instruct the
   step proposer to revise only plugins with c_i < 0 (CI excludes 0) or to
   strengthen plugins with c_i > 0 (CI excludes 0); plugins with |r_i| > |c_i|
   are flagged as interaction-dominated and the prompt asks the proposer to
   revise the pair jointly rather than either plugin alone.
10. Partial acceptance: keep e_i in the library iff c_i > 0 and 0 not in
    [lo_i, hi_i]; revert e_i otherwise. This is the only change to the
    keep/rollback decision, and it is applied per plugin instead of per library.
11. Return c, CI, r, attributed trajectories, and the conditioned mutation prompt
```
The engine runs this once per proposed multi-plugin edit during the periodic validation phase, with the revert-one plus pairwise loop costing k + k(k-1)/2 additional validation passes over V (bounded at 10 passes for k<=4). Plugins whose bootstrap CI contains 0 are marked neutral and excluded from the reflective prompt to avoid noise amplification.

**Why this design.** We chose revert-one-at-a-time counterfactual ablation over a learned credit-assignment head because the plugin library is a discrete, editable artifact whose interventions are exact and reproducible, whereas a learned head would require training data of plugin-outcome pairs that the evolution loop does not have; the cost is k + k(k-1)/2 extra validation passes per edit, which we accept because validation sets in med-e1 are periodic and small. We chose to condition the reflective mutation prompt on per-plugin credit and attributed failing trajectories rather than on the aggregate scalar because GEPA-style natural-language reflection can only diagnose what its context exposes, and exposing plugin-specific failures turns a library-level keep/rollback decision into a targeted edit instruction; the cost is a longer prompt and the risk that the step proposer over-focuses on one plugin. We chose to run the credit computation before the aggregate gate rather than after it because a multi-plugin edit with one strongly positive and one strongly negative plugin is exactly the case the method is motivated by, and rejecting it wholesale would discard the signal before it is computed; the cost is that aggregate-negative edits now consume validation budget, which we bound by capping k at 4 per edit. A domain expert would not describe this as GEPA or med-e1 with extra logging: GEPA reflects over sampled trajectories of a single candidate, and med-e1 keeps or rolls back a whole library, whereas PC-credit intervenes on the library itself to produce a plugin-indexed causal signal that neither method computes.

**Why it measures what we claim.** The quantity c_i = s_full - s_minus_i measures the marginal validation contribution of plugin e_i because the revert-one intervention holds all other plugins and the validation task set fixed, so under the assumption that plugin effects on the composed library are additive on the validation score, the difference in scores equals e_i's contribution; this assumption fails when plugins interact strongly (e.g., a tool-selection plugin and a dosing-reasoning plugin whose gains only appear together), in which case c_i reflects e_i's contribution conditional on the other edited plugins rather than its standalone value, and the pairwise residual r_i = mean_j (s_full - s_minus_i - s_minus_j + s_minus_ij) is the explicit measure of how far that assumption is violated on this edit. The attributed failing trajectories measure the failure mode caused by e_i because they are sampled from the ablated library L_minus_i where e_i is absent and the score drops most; this assumption fails when the drop is caused by a downstream plugin reacting to e_i's absence rather than by e_i's own behavior, in which case the trajectories reflect a cascade rather than a local defect, which is why trajectories are only attached to plugins whose CI excludes 0 and whose |r_i| <= |c_i|. The bootstrap CI over V measures whether a plugin's effect is distinguishable from validation noise because it resamples the per-task score differences d_i(v) rather than the mean alone; this assumption fails when V is small and high-variance, in which case the CI is wide and the plugin is marked neutral, which is the intended conservative behavior rather than a mislabeling.

## Contribution

(1) PC-credit, a per-plugin counterfactual credit-attribution operator for recursive evolution of medical agent plugin libraries that replaces med-e1's aggregate keep/rollback signal with revert-one-at-a-time marginal validation effects and attributed failing trajectories. (2) A design principle for reflective mutation in multi-component agent evolution: conditioning natural-language reflection on plugin-indexed causal credit rather than a single scalar, with a neutral-effect threshold to suppress validation noise. (3) An attribution-conditioned evolution loop integrated into the med-e1 engine that produces plugin-level credit vectors and targeted mutation prompts for the step proposer.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | MedXpertQA (primary); HealthBench Professional (secondary) | Expert-level medical reasoning, matches plugin-use claims |
| Primary metric | Validation score improvement across periodic validation passes, with per-plugin credit accuracy on a controlled synthetic plugin-interaction set | Directly measures plugin marginal contribution and its bias |
| Baseline | med-e1 | Tests plugin-level credit against scalar keep/rollback |
| Baseline | GEPA | Tests trajectory reflection without library intervention |
| Baseline | TxAgent | Tests fixed tool-use agent without evolution |
| Ablation-of-ours | PC-credit without reflective prompt | Isolates credit conditioning from prompt exposure |
| Ablation-of-ours | PC-credit with revert-one only (no pairwise residual, fixed tau=0.01) | Isolates the interaction-residual and CI calibration |
| Ablation-of-ours | PC-credit with aggregate gate before credit (original step 4) | Isolates the partial-acceptance change |

Validation budget is fixed across all methods: equal total validation passes per evolution round (PC-credit's k + k(k-1)/2 passes are charged against the same budget as baselines' single pass, with baselines given the same number of rounds). Pre-registered: 20 evolution rounds, plugin library size 8-16, k<=4 plugins edited per proposal, |V|=200 validation tasks, B=1000 bootstrap draws, CI level 0.95, m=3 attributed trajectories per plugin.

### Why this setup validates the claim

MedXpertQA supplies expert-level medical cases whose difficulty makes plugin-level failures visible rather than saturated by easy items, and HealthBench Professional provides a second, independently constructed validation set so that the credit signal is not an artifact of one benchmark's item distribution. The primary metric, validation score improvement across periodic validation passes, directly operationalizes the claim that PC-credit turns whole-library keep/rollback into plugin-indexed causal signal: if per-plugin credit is real, edits informed by it should produce larger and more targeted validation gains than edits informed only by aggregate scalars. The controlled synthetic plugin-interaction set, in which ground-truth per-plugin contributions are known by construction (including pairs whose gains only appear together), lets us measure the bias of c_i = s_full - s_minus_i against the true marginal effect and the correlation between attributed failing trajectories and injected plugin defects; this is the direct test of the load-bearing additivity and local-attribution assumptions. med-e1 tests the sub-claim that scalar gating discards useful plugin-level information; GEPA tests whether trajectory reflection alone can substitute for counterfactual library intervention; TxAgent tests whether a strong static tool-use agent already captures the gains. The no-reflection ablation isolates whether the benefit comes from the credit computation itself or merely from exposing plugin diffs and failing trajectories in the prompt; the revert-one-only ablation isolates the pairwise residual and CI calibration; the aggregate-gate ablation isolates partial acceptance. Together these comparisons form a falsifiable test: the method must beat scalar gating on plugin-specific failure cases, not merely match a well-tuned static agent.

### Expected outcome and causal chain

**vs. med-e1** — On a case where a multi-plugin edit adds a strong risk-calculation plugin alongside a weak guideline-retrieval plugin, med-e1 sees only the aggregate validation scalar and rolls back the whole library because the net gain is small or negative. Our method reverts each plugin, computes c_i with its bootstrap CI, finds the risk plugin positive and the retrieval plugin negative, and partially accepts the edit by keeping only the risk plugin, so the reflective prompt revises only the retrieval plugin. We expect a noticeable gap on multi-plugin edits with mixed plugin quality, with parity on single-plugin edits where scalar gating already suffices.

**vs. GEPA** — On a case where a tool-selection plugin fails only when paired with a dosing-reasoning plugin, GEPA reflects over sampled trajectories of the single candidate and attributes the failure to the prompt or reasoning trace rather than to the library composition. Our method conditions the reflection on the ablated library L_minus_i and its attributed failing trajectories, and the pairwise residual r_i flags the pair as interaction-dominated so the proposer revises them jointly. We expect GEPA to improve generic reasoning but lag on cases requiring plugin-indexed diagnosis, with the gap concentrated on multi-plugin interaction cases.

**vs. TxAgent** — On a case requiring cross-source therapeutic validation, TxAgent selects and applies its fixed tool set but cannot restructure the plugin library when a tool is systematically misapplied. Our method evolves the library and uses per-plugin credit to strengthen the relevant tool-use plugin while suppressing harmful ones. We expect TxAgent to be competitive on standard tool-use cases but our method to show gains on cases where the tool inventory itself must be edited, with the gap emerging only after several evolution rounds.

**vs. revert-one-only ablation** — On the synthetic interaction set, revert-one-only credit is expected to show measurable bias against ground-truth marginal effects on interacting plugin pairs (sign flips or near-zero c_i for plugins whose gain only appears jointly), while the pairwise residual r_i identifies those pairs. We expect the full method to recover the correct sign on interacting pairs and to show higher correlation between attributed failing trajectories and injected defects.

**vs. aggregate-gate ablation** — On mixed-sign multi-plugin edits, the aggregate-gate variant rejects the edit before credit is computed, so it never produces a partial acceptance; we expect the full method to show higher validation score after the same number of rounds on exactly those edits, and parity on edits where all plugins have the same sign.

### What would falsify this idea

If PC-credit's gains are uniform across all subsets rather than concentrated on multi-plugin edits and plugin-interaction failure cases, then the per-plugin credit signal is not doing the causal work claimed. Likewise, if the no-reflection ablation matches full PC-credit, then the benefit comes from extra validation passes rather than from plugin-indexed credit conditioning; and if the pairwise residual r_i is near zero on the synthetic interaction set while revert-one credit is still biased, then the additivity assumption is not the source of the error and the calibration story is wrong.

## References

1. med-e1: Towards Building Action Infrastructure for Medical Agents by Recursive Self-Improvement
2. GEPA: Reflective Prompt Evolution Can Outperform Reinforcement Learning
3. MedXpertQA: Benchmarking Expert-Level Medical Reasoning and Understanding
4. TxAgent: An AI Agent for Therapeutic Reasoning Across a Universe of Tools
5. Darwin Godel Machine: Open-Ended Evolution of Self-Improving Agents
6. AgentMD: Empowering Language Agents for Risk Prediction with Large-Scale Clinical Tool Learning
7. Alita: Generalist Agent Enabling Scalable Agentic Reasoning with Minimal Predefinition and Maximal Self-Evolution
8. CRAFT: Customizing LLMs by Creating and Retrieving from Specialized Toolsets
