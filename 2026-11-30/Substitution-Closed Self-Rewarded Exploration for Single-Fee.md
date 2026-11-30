# Substitution-Closed Self-Rewarded Exploration for Single-Feedback Language Agents

## Motivation

Single-feedback online learning for language agents (SRE/DEAL) branches trajectories from isolated snapshots and anchors self-rewards to the one live feedback signal, but when a branched trajectory substitutes a different action for the live action, its reward is computed against an action set that no longer matches the deployment action set, so the anchor is not comparable and exploration is silently biased toward actions that happen to be reachable from the live set. CoSo independently observes the same structural gap from the other side: it reweights tokens by counterfactual influence but never closes the evaluated action set under substitution, so its exploration priorities are defined only on the live action lattice. Neither branch establishes closure of the action-evaluation set under failure substitution, which is why both remain vulnerable to the exploration bottleneck SRE was introduced to fix.

## Key Insight

A self-reward is only a valid learning signal for the deployment policy if the branched action set is mapped back onto the live action set by a substitution-invariant transfer, so that any two branches differing only by action substitution receive identical rewards whenever their outcomes are identical under the deployment action semantics.

## Method

**What it is.** SCORE (Substitution-Closed Online Rewarded Exploration) takes as input a live single-rollout trajectory τ_live with feedback r_live, a snapshot s from that trajectory, and a set of branched trajectories {τ_b} produced by SRE-style expansion, and outputs a set of self-rewards {r̂_b} that are guaranteed comparable to r_live under any action substitution, together with the augmented RL batch used to update the model parameters.

**How it works.**

```pseudocode
Input: live trajectory τ_live = (s_0, a_0, ..., a_T), live feedback r_live ∈ {0,1}
       snapshot s_k, branched trajectories {τ_b} from SRE expansion
       deployment action set A_dep (the set of action strings the live agent can emit)
       substitution budget B (default 3), temperature β (default 1.0)

Phase 1 — Action-set closure at the snapshot:
  A_live(s_k)  = {a : a is a legal action at s_k under the live agent's action grammar}
  A_branch(s_k) = {a' : a' appears in some τ_b at the first step after s_k}
  Closure C(s_k) = A_live(s_k) ∪ A_branch(s_k) ∪ {σ(a) : a ∈ A_live(s_k), σ ∈ Sub(B)}
    where Sub(B) enumerates up to B single-step substitutions drawn from a
    type-preserving substitution grammar (same action verb, different argument;
    same argument slot, different verb) — no free-form rewriting.

Phase 2 — Substitution-invariant reward transfer:
  For each branched trajectory τ_b, compute its terminal outcome o_b ∈ {0,1}
  (task success under the DEAL evaluator).
  Define the transfer map T: (o_b, τ_b) → r̂_b by

    r̂_b = r_live                                           if o_b = r_live
    r̂_b = r_live − λ · 1[o_b ≠ r_live] · d_C(τ_b, τ_live)   if o_b ≠ r_live

  where d_C(τ_b, τ_live) = min over substitution chains γ in C(s_k) of
  the number of substitutions needed to map τ_b's action sequence onto
  τ_live's action sequence, capped at B; λ = 0.5 is a fixed penalty scale.
  Crucially, d_C is computed on the closed set C(s_k), so two branches that
  differ only by a substitution σ ∈ Sub(B) receive the SAME d_C and hence
  the SAME r̂_b — this is the substitution-invariance property.

Phase 3 — Augmented RL update:
  Assemble batch D = {(τ_live, r_live)} ∪ {(τ_b, r̂_b) : τ_b ∈ {τ_b}}
  Filter: drop any τ_b with r̂_b < r_live − λB (outside the closure budget).
  Update π_θ with REINFORCE (single-sample, no critic) on D,
  with a KL-to-reference coefficient of 0.01 to prevent policy drift.
  Return updated π_θ and the closed action set C(s_k) for logging.
```

**Why this design.** We chose a *type-preserving substitution grammar* over free-form LLM-generated counterfactual actions because the closure operator must be finite and enumerable to make the invariance property checkable, accepting the cost that some semantically meaningful substitutions outside the grammar are missed. We chose a *distance-penalized transfer* over uniform self-rewarding of all branches because SRE's uniform anchoring ignores how far a branch has drifted from the live trajectory, accepting the cost that a branch which legitimately finds a better action far from the live one is penalized and must be rediscovered. We chose *REINFORCE with a KL penalty* over PPO because the single-feedback setting has no value function to learn and the KL term is the only stabilizer available, accepting higher variance in exchange for not introducing a critic that would itself need online data. A domain expert would not describe SCORE as a variant of SRE or CoSo: SRE expands trajectories but assigns rewards without any closure of the action set, and CoSo reweights tokens by counterfactual influence but never maps branched actions back onto the deployment set — SCORE is the first to make the reward transfer substitution-invariant by construction.

**Why it measures what we claim.** The closure set C(s_k) measures *action-set closure under failure substitution* because the type-preserving grammar Sub(B) is assumed to generate exactly the substitutions that preserve the deployment action semantics; this assumption fails when the live agent's action grammar is open-ended (e.g., free-form text actions), in which case C(s_k) reflects only the grammar's enumerated fragment rather than the true deployment set. The distance d_C(τ_b, τ_live) measures *substitution distance from the live trajectory* because the substitution chain is assumed to be the unique minimal edit path in the closed set; this assumption fails when two distinct substitution chains reach the same action sequence, in which case d_C reflects the shorter chain rather than the semantically intended one. The transferred reward r̂_b measures *comparability of the branched signal to the live anchor* because substitution-invariance is assumed to hold exactly on C(s_k); this assumption fails when a branched trajectory leaves C(s_k) entirely, in which case r̂_b reflects a penalty for out-of-closure exploration rather than a calibrated reward.

**(D) Explicit equivalence, assumption, and failure mode.**
- **Missing equivalence:** substitution-invariance on C(s_k) measures reward comparability to the live anchor.
- **Assumption A:** Sub(B) is semantically complete for the deployment grammar — i.e., every substitution that preserves deployment action semantics is generated by Sub(B), so C(s_k) is a faithful finite proxy for A_dep.
- **Failure mode F:** open-ended text actions leave C(s_k) a strict fragment of A_dep, so invariance holds only with respect to the authors' grammar, not deployment semantics.
- **Completeness diagnostic on DEAL:** for each snapshot s_k in a held-out calibration set of 512 snapshots, we compute the fraction of branched actions a' ∈ A_branch(s_k) that are reachable from some a ∈ A_live(s_k) by a chain in Sub(B) of length ≤ B. We report this fraction as *grammar completeness*; a value below 0.9 flags that C(s_k) is a strict fragment and that invariance claims are scoped to the enumerated grammar only.

## Contribution

['A substitution-closed self-reward transfer operator (SCORE) that maps branched-trajectory outcomes back onto the deployment action set via a type-preserving substitution grammar, making self-rewards invariant to action substitution by construction.', 'A concrete design principle: single-feedback online learning for language agents should close the action-evaluation set under failure substitution before assigning self-rewards, otherwise the exploration bottleneck SRE targets is reintroduced through reward incomparability.', 'An augmented RL batch construction that filters out-of-closure branches and a KL-regularized REINFORCE update that stabilizes single-feedback training without a learned critic.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
|------|--------|-----------|
| Dataset | DEAL task streams (workspace assistance + AI research), first stream only for the pre-registered causal test | Sequential single-feedback deployment is the target regime; scoping to one stream makes the test runnable before the full suite |
| Primary metric | Task success rate on held-out sequential stream | Directly reflects online improvement from deployment feedback |
| Secondary metric | Grammar completeness on 512 held-out snapshots (fraction of branched actions reachable from A_live(s_k) via Sub(B) with B=3) | Measures whether C(s_k) is a faithful proxy for A_dep, as assumed |
| Baseline | Single-rollout RL (SRE's bottleneck baseline) | Tests whether closure fixes the exploration bottleneck |
| Baseline | SRE (uniform self-reward anchoring) | Tests whether substitution-invariant transfer beats uniform anchoring |
| Baseline | CoSo-style token counterfactual reweighting | Tests whether action-set closure adds beyond token-level influence |
| Ablation-of-ours | SCORE without closure (d_C replaced by raw branch count) | Isolates the substitution-invariance mechanism |
| Pre-registered subset | Near-miss substitution failures: tasks where the live rollout fails and the correct action differs from the attempted action by exactly one substitution in Sub(B) | Defines the causal test subset before running any baseline |

### Why this setup validates the claim

The central claim is that making reward transfer substitution-invariant by construction yields better online learning than expanding trajectories without closure (SRE) or reweighting tokens without mapping back to the deployment action set (CoSo). DEAL is the right dataset because it is exactly the single-rollout, sequential-feedback regime where the exploration bottleneck appears, so any gain from closure must show up as improved success on later tasks in the stream. Single-rollout RL tests the sub-claim that closure is necessary to escape the bottleneck; SRE tests the sub-claim that invariance beats uniform anchoring; CoSo tests the sub-claim that action-set closure adds something token-level influence cannot. The ablation is the sharpest test: if removing closure collapses SCORE to SRE-like behavior, the invariance mechanism is doing the causal work. Success rate on a held-out stream is the right metric because the idea is about online improvement from deployment data, not one-shot task accuracy; a metric that ignored sequential adaptation would be blind to the predicted effect. The grammar-completeness diagnostic directly checks Assumption A: if completeness is below 0.9, the invariance claim is explicitly scoped to the enumerated grammar fragment, and the near-miss subset definition is pre-registered so the causal test is not chosen post hoc.

### Expected outcome and causal chain

**vs. Single-rollout RL** — On a case where the live rollout fails at a snapshot and the correct action differs from the attempted one only by an argument substitution (e.g., a different file path or query term), single-rollout RL updates only on the failed trajectory and never evaluates the substituted action, so it keeps re-attempting the same failure because its exploration bottleneck leaves better behaviors unexplored. Our method enumerates the substitution-closed set C(s_k) at that snapshot and branches over it, so the substituted action is evaluated and rewarded comparably to the live anchor. We expect a noticeable success-rate gap concentrated on the pre-registered near-miss substitution subset, with near-parity on tasks where the live rollout already succeeds.

**vs. SRE** — On a case where a branched trajectory drifts several substitutions away from the live trajectory and happens to succeed, SRE assigns it a uniform self-reward anchored to the live feedback, so it cannot distinguish a genuine near-live improvement from a lucky far-drift success, and the policy is pulled toward unreproducible behavior because its anchoring ignores drift distance. Our method computes d_C on the closed set and penalizes far-drift branches, so near-live successes receive high reward and far-drift successes are downweighted. We expect SCORE to show higher success on the near-live substitution subset and lower variance in success across the stream, with SRE matching or slightly beating us on the rare far-drift subset.

**vs. CoSo-style token reweighting** — On a case where the failure is caused by an action-level choice (wrong verb or wrong argument slot) rather than token-level uncertainty, CoSo reweights tokens by counterfactual influence but has no mapping from branched actions back onto the deployment action set, so it cannot tell whether a branch is a legitimate deployment action or an out-of-grammar drift. Our method's closure C(s_k) is built from the deployment action grammar, so every branch is checked against the same action set the live agent can emit. We expect a gap on tasks where failures are action-selection errors, with parity on tasks where failures are token-level phrasing errors.

### What would falsify this idea

If SCORE's gain over SRE and single-rollout RL is uniform across all task subsets rather than concentrated on the pre-registered near-miss substitution failures — and if removing the closure operator in the ablation leaves performance unchanged — then substitution-invariance is not the causal mechanism and the central claim is wrong. Additionally, if the grammar-completeness diagnostic on the 512 held-out snapshots falls below 0.9, the invariance property is scoped to the enumerated grammar fragment and the claim does not extend to the full deployment action set.

## References

1. Agent Learning from Single-Feedback Deployment Experience
