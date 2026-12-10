# Refinement-Consistent Hierarchical Behavior Distributions for Embodied Agent Pretraining

## Motivation

Pretraining paradigms for embodied agents increasingly organize supervision along multiple temporal granularities, yet they treat the resulting hierarchy as a purely supervisory labeling structure rather than a constrained abstraction. Kairos3.2 (E2, E6) aligns behaviors with hierarchical instruction trees spanning atomic motions, subtasks, and long-horizon goals, but provides no invariant ensuring that the coarser-granularity behavior distribution is a coherent refinement of the finer ones, so the tree can admit mutually inconsistent behavior predictions at different levels. This structural gap recurs across hierarchical-pretraining approaches and is not addressed by adding more data or unifying objectives (as in UP-VLA, E1/E5), because the missing ingredient is a constraint linking granularities, not additional capacity.

## Key Insight

Enforcing that every parent-node behavior distribution equals the instruction-conditioned marginal of its children's distributions turns the instruction tree into a refinement hierarchy in which granularity is a genuine abstraction operator, so a single shared policy cannot satisfy the constraint while producing mutually inconsistent behaviors across levels.

## Method

**What it is.** We introduce **RCH** (Refinement-Consistent Hierarchy), a pretraining loss and inference rule for hierarchical world-action models. RCH takes as input a batch of hierarchical instruction trees (each node labeled atomic motion, subtask, or long-horizon goal) with the associated trajectory segments, and outputs a policy that predicts, at every node, a behavior distribution over a shared 256-dim OmniUAS action space, with the property that each parent distribution is the instruction-conditioned marginal of its children's distributions.

**Load-bearing assumption (stated explicitly).** RCH's refinement constraint is only the correct coarse-granularity abstraction when the child instructions partition the parent's goal space — i.e., every behavior admissible at the parent node is covered by the support of the child mixture under the given child partition, and the 256-dim OmniUAS action vector has the same semantics at every granularity. When a parent goal admits a behavior not covered by any child instruction (e.g., an emergent long-horizon strategy), the KL target `m_p` reflects coverage mismatch rather than genuine inconsistency; when OmniUAS is not granularity-agnostic, the KL compares incommensurable quantities. We therefore treat the refinement term as a soft regularizer with a learned per-parent slack variable (see below) rather than an algebraic equality, and we report a diagnostic inconsistency rate on the corpus to quantify how often the partition assumption holds.

**How it works.**

```pseudocode
Input: hierarchical tree T; for each node n: instruction text i_n, trajectory segment tau_n
       shared policy pi_theta over OmniUAS actions (256-dim), conditioned on (instruction, observation)
       temperature lambda = 0.5, refinement weight beta = 1.0, marginal estimator M = 64 samples
       proposal q = uniform over children(p) times child policy pi_theta(. | i_c, o_c)
       per-parent slack variable s_p >= 0 (learned, initialized 0.0, parameterized as softplus(r_p))

for each training step:
  for each leaf node l in T:                       # atomic motions
      a_l ~ pi_theta(. | i_l, o_l)                  # sample OmniUAS action
      L_task += -log pi_theta(a_l | i_l, o_l)       # imitation loss
  for each internal node p in T (subtask / long-horizon goal):
      # children c_1..c_k of p, each with its own instruction i_c
      # parent instruction i_p is the coarser goal
      a_p ~ pi_theta(. | i_p, o_p)                  # sample at parent granularity
      # estimate the instruction-conditioned marginal of children:
      for j in 1..M:
          c_j ~ Uniform(children(p))                # pick a child
          a_cj ~ pi_theta(. | i_cj, o_cj)           # sample child behavior
          w_j = pi_theta(a_p | i_cj, o_cj) / q(a_p | c_j)   # importance weight, q = uniform over children times child policy
      m_p(a_p) = (1/M) * sum_j w_j                  # self-normalized marginal estimate
      L_refine += beta * max(0, KL( pi_theta(. | i_p, o_p) || m_p(.) ) - s_p)   # one-sided slack-regularized refinement consistency
  L = L_task + L_refine
  update theta and {r_p} by gradient descent on L

At inference: given a long-horizon goal, sample from pi_theta(. | i_goal, o);
              given a subtask update, re-sample from the corresponding node's distribution;
              the refinement constraint bounds the goal-level distribution's divergence from the
              subtask-level marginal by the learned slack s_p, so switching granularity is consistent
              up to that bound.
```

Hyperparameters: temperature lambda=0.5 for the marginal estimator's proposal, M=64 Monte-Carlo samples per parent, beta=1.0 refinement weight (tuned on a held-out validation split of the 200K-hour egocentric corpus), shared 256-dim OmniUAS action space, policy backbone is the nested MoT-in-MoT architecture from Kairos3.2. The proposal `q` is specified as uniform over children times the child policy: `q(a_p | c_j) = (1/k) * pi_theta(a_p | i_cj, o_cj)`, so the importance weight reduces to `w_j = k * pi_theta(a_p | i_cj, o_cj) / pi_theta(a_p | i_cj, o_cj) = k`, and the self-normalized estimate `m_p(a_p)` is the uniform average of child policy densities at `a_p`; this choice guarantees support over all child behaviors and makes the estimator's bias and variance depend only on M and child-policy entropy, which we report empirically as a function of M in {16, 64, 256} on a held-out split. The slack variable `s_p` is a per-parent scalar parameterized as `softplus(r_p)` with `r_p` initialized to 0.0, so `s_p ≈ 0.69` at initialization and the refinement term is inactive until the KL exceeds the slack; this turns the constraint into a soft regularizer that tolerates parent behaviors not covered by any child instruction.

**Why this design.** We chose a *marginal* consistency constraint (parent = instruction-conditioned marginal of children) over a *pointwise* consistency constraint (parent action equals a specific child action) because the parent granularity genuinely abstracts over which child executes next, so pointwise equality would be unsatisfiable whenever a long-horizon goal admits multiple valid subtask orderings; the cost is that the marginal must be estimated by Monte-Carlo sampling, introducing variance that we control with M=64 and a self-normalized importance weight. We chose a KL divergence from parent to marginal (rather than reverse KL) because it penalizes the parent for assigning mass to behaviors no child can produce, which is the failure mode that breaks steerability under instruction updates; the cost is mode-seeking behavior that can under-cover rare but valid child behaviors. We chose to share the policy across all granularities (rather than separate per-level heads) because the refinement constraint is only meaningful if the same distribution family is compared across levels; the cost is that coarse and fine instructions must be embedded into a common conditioning space, which we handle by prefixing the granularity label to the instruction text. We chose a one-sided slack-regularized KL (rather than a hard equality) because the partition assumption can fail when a parent goal admits an emergent behavior outside child coverage; the slack variable `s_p` absorbs that mismatch, and the cost is that the constraint is no longer an exact algebraic equality but a bound. A domain expert would not describe RCH as a variant of Kairos3.2's hierarchical instruction trees: Kairos3.2 uses the tree only to *label* supervision, whereas RCH adds a constraint that the tree must satisfy as an algebraic refinement, and this constraint is what makes the abstraction operator well-defined.

**Why it measures what we claim.** The KL term `KL(pi_theta(.|i_p,o_p) || m_p(.))` measures *refinement consistency* between granularities because the assumption that the instruction-conditioned marginal of child distributions is the correct coarse-granularity abstraction holds when the child instructions partition the parent's goal space; this assumption fails when a parent goal admits a behavior not covered by any child instruction (e.g., an emergent long-horizon strategy), in which case the KL term reflects coverage mismatch rather than genuine inconsistency, and the slack variable `s_p` absorbs that mismatch so the term does not penalize the parent for producing valid uncovered behaviors. The Monte-Carlo marginal estimate `m_p` measures the *aggregate child behavior distribution* because the assumption that uniform child sampling followed by importance weighting yields an unbiased estimate of the instruction-conditioned marginal holds when the proposal `q` has support over all child behaviors; this assumption fails when some child behaviors have near-zero proposal probability, in which case `m_p` under-represents those modes and the KL term becomes a biased signal that penalizes the parent for producing them, and we report the estimator's bias and variance as a function of M in {16, 64, 256} to bound this effect. The shared OmniUAS action space measures *cross-granularity comparability* because the assumption that a 256-dim action vector has the same semantics at every granularity holds when the OmniUAS encoding is granularity-agnostic; this assumption fails when atomic motions and long-horizon goals require different action abstractions, in which case the KL term compares incommensurable quantities, and we report a diagnostic inconsistency rate on the corpus to quantify how often this occurs.

## Contribution

["A refinement-consistency loss (RCH) that constrains hierarchical instruction-tree pretraining so that every parent-node behavior distribution is the instruction-conditioned marginal of its children's distributions, turning the tree from a supervisory labeling into an algebraic refinement hierarchy.", 'A self-normalized Monte-Carlo marginal estimator over a shared OmniUAS action space that makes the refinement constraint tractable at pretraining scale without requiring explicit marginalization over combinatorially many child sequences.', 'A design principle for hierarchical embodied-agent pretraining: granularity consistency should be enforced as a distributional constraint rather than learned implicitly from multi-granularity labels, with the constraint acting as a regularizer that improves steerability under instruction updates.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | 200K-hour egocentric corpus with hierarchical instruction trees | Matches pretraining regime and supplies multi-granularity labels. |
| Primary metric | Steerability success rate under mid-episode instruction updates | Directly probes cross-granularity consistency claim. |
| Baseline | Kairos3.2 (flat hierarchical supervision, no refinement) | Tests whether the algebraic refinement constraint adds value. |
| Baseline | Per-level separate policy heads | Tests whether shared distribution family is necessary. |
| Baseline | Pointwise parent=child consistency constraint | Tests marginal vs pointwise design choice. |
| Ablation-of-ours | RCH with refinement weight beta=0 | Isolates the KL refinement term's contribution. |
| Diagnostic | Inconsistency rate: fraction of parent nodes where KL(pi(.|i_p,o_p) || m_p) > s_p on held-out data | Quantifies how often the partition assumption fails. |
| Feasibility | CALVIN ABC-D with synthetic instruction tree, small VLA backbone | Demonstrates runnability before scaling. |

### Why this setup validates the claim

The central claim is that enforcing parent distributions to be instruction-conditioned marginals of child distributions yields consistent behavior switching across granularities. Steerability success rate under mid-episode instruction updates is the right metric because it is precisely the observable that the refinement constraint is supposed to protect: if the goal-level distribution is truly the marginal of subtask-level distributions, then re-sampling at a new granularity after an instruction update should stay within the support the goal admits. Kairos3.2 tests the sub-claim that the refinement constraint is more than the tree-labeled supervision it already provides; the per-level-heads baseline tests whether a shared distribution family is required for the constraint to be meaningful; the pointwise baseline tests whether marginal (rather than pointwise) consistency is the correct abstraction. The beta=0 ablation isolates the KL term from the imitation loss, so any gain can be attributed to refinement consistency rather than to hierarchical supervision alone. The diagnostic inconsistency rate grounds the significance claim in an observed failure frequency rather than a hypothesized one, and the CALVIN ABC-D feasibility protocol with a small VLA backbone shows the method is runnable before scaling. Together these form a falsifiable test: if the mechanism is right, gains should concentrate on update-triggered episodes, not on static single-instruction episodes.

### Expected outcome and causal chain

**vs. Kairos3.2** — On a case where a long-horizon goal is interrupted mid-execution by a subtask-level instruction update, Kairos3.2 produces behavior that drifts outside the goal's admissible support because its tree only labels supervision and imposes no algebraic relation between granularities. Our method instead constrains the goal-level distribution to be the marginal of subtask distributions up to the learned slack `s_p`, so re-sampling at the new granularity stays within the goal's support, and we expect a noticeable steerability gap on update-triggered episodes but near-parity on single-instruction episodes.

**vs. Per-level separate policy heads** — On a case where the same instruction text is issued at subtask and goal granularity, separate heads produce incommensurable distributions because the refinement constraint compares quantities from different distribution families. Our method shares one policy across granularities, so the KL term compares like with like, and we expect higher consistency under granularity switching with the gap concentrated on episodes that alternate between levels.

**vs. Pointwise parent=child consistency** — On a case where a long-horizon goal admits multiple valid subtask orderings, the pointwise baseline produces an unsatisfiable objective and either collapses to one ordering or oscillates because it demands parent action equal a specific child action. Our marginal constraint instead averages over children, so we expect the pointwise baseline to fail specifically on multi-ordering goals while our method retains success there, with parity on goals with a unique ordering.

### What would falsify this idea

If the gain over Kairos3.2 were uniform across static and update-triggered episodes rather than concentrated on update-triggered episodes, or if the beta=0 ablation matched full RCH, the refinement-consistency mechanism would not be doing the causal work claimed and the central idea would be wrong. Additionally, if the diagnostic inconsistency rate on the 200K-hour corpus were near zero, the partition assumption would hold trivially and the refinement constraint would add no measurable value over flat hierarchical supervision.

## References

1. Kairos3.2: Steerability-Centric Scaling of World-Action Pretraining for Reliable Embodied Agents
