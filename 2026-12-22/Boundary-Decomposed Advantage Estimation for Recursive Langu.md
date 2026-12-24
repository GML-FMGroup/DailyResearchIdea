# Boundary-Decomposed Advantage Estimation for Recursive Language-Model Agent Rollouts

## Motivation

In recursive language-model agents that write code, call tools, compact context, and delegate to sub-agents, a single trajectory-level scalar reward cannot tell the policy which of its many internal decisions—a sub-task decomposition, a tool call, or a context compaction—actually caused the final verifier outcome. Intellect-4's asynchronous RL stack trains on environment-verified multi-turn rollouts at scale, but the reward decomposition structure is unchanged from trajectory-level policy-gradient training, so the credit-assignment bottleneck persists regardless of how many concurrent rollouts are run. The same scalar-reward limitation appears in Training Language Models to Reason Efficiently, where a single reward coefficient is applied to the whole chain-of-thought rather than to its constituent reasoning boundaries.

## Key Insight

A recursive rollout induces a deterministic parent-child boundary tree whose verifier reward is a leaf signal, and propagating that signal upward with boundary-specific value estimates yields per-boundary advantages that are consistent with the trajectory-level policy gradient while remaining invariant to how the rollout was segmented.

## Method

## BDA-RLM: Boundary-Decomposed Advantage Estimation for Recursive Language-Model Rollouts

**(A) What it is.** BDA-RLM takes a recursive agent rollout—a tree of sub-task, tool-call, and context-compaction boundaries produced by a language model inside a verifier environment—and returns per-boundary advantage estimates that are aggregated into a single trajectory-level policy-gradient update. Inputs are the rollout tree, boundary metadata (type, parent, depth, token span), the verifier reward, and a learned boundary value head; outputs are boundary-weighted advantages and the resulting policy-gradient loss.

**Explicit load-bearing assumption (stated in plain language).** BDA-RLM assumes that the parent-child boundary tree emitted by the deterministic parser is a *sufficient statistic* for the rollout's decision structure: every policy decision that can affect the verifier reward is attributable to exactly one boundary node, so the verifier reward can be propagated upward by a depth-consistent backward GAE recursion over that tree. This assumption is load-bearing and is not guaranteed by construction: in recursive language-model harnesses the policy also acts inside token spans that the parser never emits as boundaries (mid-subtask self-corrections, variable bindings, in-kernel edits). When such a decision is reward-relevant, the enclosing boundary's advantage reflects the average credit of the span rather than the specific decision. Section (D) states the failure mode and the calibration diagnostic that measures it.

**(B) How it works.**

```pseudocode
# Given: rollout tree T with root r, verifier reward R in [0,1],
# boundary types B = {SUBTASK, TOOL_CALL, COMPACTION}
# value head V_phi(boundary_state) -> scalar, gamma = 0.99,
# lambda_b = 0.95 per boundary type, alpha_b = {SUBTASK: 0.5,
# TOOL_CALL: 0.3, COMPACTION: 0.2}, clip_eps = 0.2
# V_phi: 2-layer MLP, hidden=256, GeLU, input = 768-d mean-pooled
#   hidden state of the last 256 tokens of the boundary prefix,
#   concatenated with one-hot boundary type (3), depth (1),
#   remaining context budget (1); ~0.4M parameters.
# Parser: deterministic regex/grammar over the transcript; emits a
#   boundary at each sub-task delegation call, each tool-call
#   invocation, and each context-compaction event; unit-tested on
#   200 hand-labelled transcripts (target >=0.95 boundary F1).

1. PARSE(T):
     walk the rollout transcript; emit boundary nodes b_1..b_n
     with parent(b_i), type(b_i), token_span(b_i), and
     boundary_state s_i = (prefix tokens up to b_i, boundary type,
                          depth, remaining context budget)

2. LEAF VALUE:
     for each leaf boundary l:  V_l = R   # verifier reward

3. BACKWARD GAE OVER THE BOUNDARY TREE:
     for b in reverse topological order:
         children = {c : parent(c) = b}
         if children nonempty:
             V_b = V_phi(s_b)
             delta_b = (mean_{c in children} V_c) - V_b
             A_b = delta_b + gamma * lambda_{type(b)} * mean_{c} A_c
         else:
             A_b = R - V_phi(s_b)

4. BOUNDARY-WEIGHTED AGGREGATION:
     for each token t in token_span(b):
         w_t = alpha_{type(b)} / |token_span(b)|
     A_traj = sum_b sum_{t in span(b)} w_t * A_b
     # normalize so sum_t w_t = 1 over the trajectory

5. POLICY-GRADIENT UPDATE (PPO-style, one scalar per token):
     ratio_t = pi_theta(a_t | s_t) / pi_old(a_t | s_t)
     L = -mean_t [ min(ratio_t * A_traj, clip(ratio_t, 1-clip_eps,
                       1+clip_eps) * A_traj) ]
     + c_v * mean_b (V_phi(s_b) - V_target_b)^2
     where V_target_b is the GAE return at boundary b

6. ASYNC LOOP (preserves Intellect-4 stack):
     enqueue rollout trees from verifier workers; batch by depth;
     update V_phi every 16 gradient steps; push A_traj back to
     the prime-rl advantage buffer keyed by rollout id.

7. CALIBRATION DIAGNOSTIC (run on a fixed 512-rollout calibration
   set drawn from the same verifier suite, before and after training):
     (a) For 512 sampled boundaries b, compute the counterfactual
         re-rollout return R_b^cf by re-running the environment from
         s_b with the current policy (k=4 samples, mean return).
     (b) Report Spearman rank correlation between A_b and
         (R_b^cf - V_phi(s_b)); report mean absolute error of A_b
         against that counterfactual advantage.
     (c) Estimate the fraction f_nonboundary of reward-relevant
         decisions that fall inside non-boundary token spans, by
         masking each non-boundary token span in 128 sampled
         rollouts and recording the change in verifier reward;
         report the fraction of spans whose masking changes R by
         more than 0.05.
     (d) Report the correlation between f_nonboundary (per task
         family) and the advantage-estimation error from (b).
```

**(C) Why this design.** We chose a boundary tree with backward GAE over a flat token-level GAE because recursive rollouts have variable-depth, non-linear structure that a flat sequence model would smear across unrelated sub-tasks, accepting the cost that boundary parsing must be deterministic and cheap. We chose per-boundary-type lambda and alpha coefficients over a single global coefficient because tool calls and context compactions have different temporal horizons and reward relevance than sub-task decompositions, accepting the cost of three extra hyperparameters that must be tuned per environment family. We chose a learned value head V_phi conditioned on boundary state over Monte-Carlo prefix rewards (as in VinePPO or SCST) because MC prefix rewards require re-running the environment from every boundary, which is infeasible under Intellect-4's 20,000-concurrent-rollout budget, accepting the cost that V_phi introduces approximation bias. We chose to aggregate boundary advantages into a single token-level scalar rather than emit separate per-boundary policy losses because the existing prime-rl advantage buffer and PPO clipping expect one scalar per token, accepting the cost that per-boundary gradient magnitudes are coupled. A domain expert would not describe this as a VinePPO or process-reward-model variant: those methods assign rewards to steps of a linear chain, whereas BDA-RLM's load-bearing object is the parent-child boundary tree and its depth-consistent backward recursion, which no linear-chain step-reward method produces. We accept that the deterministic parser is a lossy projection of the decision process and therefore include the calibration diagnostic in step 7 so that the sufficiency assumption is measured rather than asserted.

**(D) Why it measures what we claim.** The per-boundary advantage A_b measures the causal credit of boundary b for the verifier outcome because the backward GAE recursion assumes that the boundary tree is a sufficient statistic for the rollout's decision structure—every policy decision that can affect the verifier reward is attributable to exactly one boundary node; this assumption fails when the policy makes reward-relevant decisions inside a token span that is not itself a boundary (e.g., a mid-subtask self-correction), in which case A_b reflects the average credit of the enclosing boundary rather than the specific decision. The boundary-type coefficient alpha_{type(b)} measures the relative reward relevance of that boundary class because we assume the three boundary types are exchangeable within a class across tasks in the verifier suite; this assumption fails when a single task family is dominated by one boundary type, in which case alpha reflects task-mixture composition rather than intrinsic boundary importance. The learned value V_phi(s_b) measures the expected verifier reward from boundary state s_b because we assume boundary state is Markov-sufficient for the remaining rollout; this assumption fails under partial observability of tool outputs, in which case V_phi reflects the marginal distribution of observed tool responses rather than true continuation value. The aggregation weight w_t measures how much of the trajectory-level gradient should be attributed to token t because we assume uniform credit within a boundary span; this assumption fails for long spans containing heterogeneous decisions, in which case w_t dilutes the credit of the decisive token. The calibration diagnostic in step 7 operationalizes the first of these assumptions: the Spearman correlation between A_b and the counterfactual re-rollout advantage measures whether A_b tracks causal credit, and the non-boundary masking fraction f_nonboundary measures how much of the decision process the parser misses; a low correlation together with a high f_nonboundary would show that A_b is a heuristic credit-shaping signal rather than a boundary-level advantage.

## Contribution

(1) BDA-RLM, a boundary-decomposed advantage estimation procedure that parses recursive language-model rollouts into a parent-child boundary tree and computes depth-consistent backward GAE advantages at sub-task, tool-call, and context-compaction boundaries, aggregated into a single token-level policy-gradient signal compatible with existing asynchronous RL advantage buffers. (2) A design principle for recursive agent RL: credit assignment should be defined on the boundary tree induced by the agent's own recursive structure rather than on the flat token sequence, with boundary-type-specific discount and aggregation coefficients. (3) An open boundary-parsing and advantage-aggregation module that plugs into a verifier-based asynchronous RL stack without changing the reward function or the rollout infrastructure.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | 3 benchmarks from the Intellect-4 verifier suite: one single-turn, one multi-turn tool-use (TauBench-style), one deep recursive (Prime Agent-style) | Feasible scope covering the boundary-tree depth range |
| Dataset (secondary) | Self-Challenging Agent (M³ToolEval) and Jericho text-game rollouts | Tests boundary-tree advantage across harnesses |
| Primary metric | Verifier success rate | Directly measures reward the advantage estimates target |
| Secondary metric | Spearman correlation of A_b with counterfactual re-rollout advantage (512-rollout calibration set, k=4 re-rollouts per boundary) | Measures whether A_b tracks causal credit |
| Secondary metric | Non-boundary reward-relevant span fraction f_nonboundary (token-span masking on 128 rollouts, threshold ΔR > 0.05) | Measures parser sufficiency assumption |
| Baseline | Flat token-level GAE | Tests boundary-tree credit assignment claim |
| Baseline | VinePPO-style MC prefix returns | Tests learned value head versus re-rollout credit |
| Baseline | Uniform trajectory advantage | Tests boundary-type weighting and aggregation claim |
| Baseline | Hierarchical RL: same boundary tree, standard per-node GAE with no type-specific lambda/alpha | Isolates tree structure from type-specific weighting |
| Ablation-of-ours | BDA-RLM with alpha fixed equal | Isolates benefit of per-boundary-type weighting |
| Ablation-of-ours | BDA-RLM with lambda fixed equal across types | Isolates benefit of per-type lambda |
| Ablation-of-ours | BDA-RLM with parser boundaries only at top-level delegations (coarser tree) | Tests sensitivity to boundary granularity |

### Why this setup validates the claim

The central claim is that recursive rollouts contain a boundary tree whose parent-child structure should govern credit assignment, and that a learned boundary value head can exploit it without re-running the environment. Flat token-level GAE directly tests whether ignoring that tree smears credit across unrelated sub-tasks; VinePPO-style Monte-Carlo prefix returns test whether a learned boundary value head is an adequate substitute for re-rollout credit under the concurrent-rollout budget; uniform trajectory advantage tests whether boundary-type weighting and tree recursion add anything beyond a single scalar. The hierarchical-RL baseline uses the identical boundary tree with standard per-node GAE and no type-specific lambda/alpha, so the gap between it and BDA-RLM isolates the type-specific coefficients from the tree structure itself. The equal-alpha and equal-lambda ablations separate the two coefficient families. The calibration diagnostic is the direct test of the load-bearing sufficiency assumption: if A_b correlates with counterfactual re-rollout advantage and f_nonboundary is small, the boundary tree is a good proxy for the decision structure; if f_nonboundary is large and the correlation is weak, the gains must be attributed to heuristic credit shaping rather than to boundary-level advantage estimation. Verifier success rate is the right primary metric because it is the exact reward the backward recursion is estimating, so any credit-assignment improvement must surface as higher success on tasks where credit is misallocated, not merely as smoother value loss. Scoping to three benchmarks and providing a unit-tested reference parser and tree-GAE keeps the study reproducible on a single 8-GPU node.

### Expected outcome and causal chain

**vs. Flat token-level GAE** — On a recursive rollout where a sub-agent delegates a subtask, receives a tool response, and later compacts context before the verifier reward arrives, flat token-level GAE spreads the reward signal uniformly along the token sequence, so tokens inside the compaction span receive credit comparable to the decisive subtask choice and the policy update is diluted. Our method instead parses the parent-child boundary tree and backpropagates advantage depth-consistently, concentrating credit on the subtask boundary whose children determine the outcome. We expect a noticeable success-rate gap concentrated on tasks requiring multi-level delegation and context compaction, with near parity on single-turn tasks that have no boundary tree.

**vs. VinePPO-style MC prefix returns** — On a long recursive rollout with many tool calls and sub-agent handoffs, VinePPO-style prefix returns require re-running the environment from every boundary to estimate continuation value, which is infeasible at the concurrent-rollout budget and forces truncated or sparse re-rollouts; the resulting credit is noisy on deep trees and misses boundaries late in the episode. Our method instead uses a learned boundary value head conditioned on boundary state, so every boundary receives a value estimate without re-execution and deep boundaries are covered. We expect higher success on deep, many-boundary rollouts and a smaller gap on shallow rollouts where prefix returns are cheap and accurate.

**vs. Uniform trajectory advantage** — On a rollout mixing a high-stakes tool call with routine context compactions, a uniform trajectory-level advantage assigns the same scalar to every token, so routine compaction tokens receive gradient weight equal to the tool-call tokens that actually determined the verifier outcome, and the policy drifts on low-relevance actions. Our method instead weights tokens by boundary type and span-normalized aggregation, upweighting subtask and tool-call boundaries relative to compactions. We expect a success-rate gain concentrated on mixed-boundary tasks, and the equal-alpha ablation should recover only part of that gain, confirming the per-type coefficients carry the effect.

**vs. Hierarchical RL (same tree, standard per-node GAE, no type-specific lambda/alpha)** — This baseline shares BDA-RLM's boundary tree and backward recursion but uses a single lambda and no alpha weighting. If BDA-RLM outperforms it, the gain is attributable to the per-type lambda and alpha coefficients rather than to tree structure alone; if the two match, the type-specific coefficients are not load-bearing and the contribution reduces to tree-structured GAE. We expect a modest but consistent gap on mixed-boundary tasks and near parity on homogeneous task families.

**Calibration diagnostic (sufficiency assumption)** — We expect Spearman correlation between A_b and counterfactual re-rollout advantage to be positive and substantially above zero on shallow trees, and to degrade as tree depth and f_nonboundary increase. If f_nonboundary is high (e.g., >0.3 of reward-relevant spans are non-boundary) and the correlation is weak, the boundary tree is not a sufficient statistic and BDA-RLM's gains are heuristic credit shaping; we will report this explicitly rather than claim boundary-level advantage estimation.

### What would falsify this idea

If BDA-RLM's gain over flat token-level GAE is uniform across single-turn and deep-tree tasks rather than concentrated on multi-boundary rollouts, the boundary tree is not the causal mechanism. If the equal-alpha ablation matches full BDA-RLM, the per-boundary-type weighting claim is unsupported and the method reduces to tree-structured GAE. If the calibration diagnostic shows low Spearman correlation between A_b and counterfactual re-rollout advantage together with a high non-boundary reward-relevant span fraction, the sufficiency assumption is falsified and the method must be reported as a heuristic credit-shaping scheme.

## References

1. Intellect-4
