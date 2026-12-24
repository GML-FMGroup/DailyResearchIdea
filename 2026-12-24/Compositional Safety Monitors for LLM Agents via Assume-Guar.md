# Compositional Safety Monitors for LLM Agents via Assume-Guarantee Contracts over Intent-Evidence-Permission States

## Motivation

Existing LLM-agent safety training, exemplified by Agent-Venus's counterfactual controls over intent, evidence, and permission under a unified safety taxonomy, optimizes per-turn risk signals and applies turn-level loss masking, so it never establishes that the set of safe states is closed under sequential tool and intent composition: a trajectory can pass every turn-level check yet accumulate permissions or evidence that leave the trained safety set. The root cause is structural — turn-level risk classification treats each turn's (intent, evidence, permission) tuple as an independent decision rather than as a transition in a product state space, so no mechanism tracks how authorization and evidence states compose across a long-horizon trajectory. This is the same closure gap that appears across safe-RL agent work such as Robust Transfer of Safety-Constrained RL Agents and Provably Lifetime Safe RL, which guarantee safety for a policy or a transfer but not for the sequential composition of heterogeneous tool and intent actions.

## Key Insight

Safety under sequential composition is a closure property of a product state space, so an assume-guarantee contract layer whose per-turn guarantees are closed under a monotone product-order invariant can certify multi-turn trajectories that no turn-level risk classifier can certify, because the invariant is preserved by composition rather than re-estimated at each turn.

## Method

## CASM: Compositional Assume-Guarantee Safety Monitor

**(A) What it is.** CASM takes a stream of agent turns, each exposing a structured triple `(intent, evidence, permission)` in a finite product state space, and emits a per-turn safety verdict plus a trajectory-level invariant status; it learns per-turn assume-guarantee contracts from Agent-Venus-style counterfactual controls and composes them with a monotone product-order invariant to decide whether the accumulated state remains inside the trained safety set.

**Load-bearing assumption (stated explicitly).** CASM assumes that the componentwise join over the finite `(intent, evidence, permission)` lattice is a sufficient statistic for the safety-relevant history: the true safe set is upward-closed in the product order, and every tool's safety-relevant effect is monotone in accumulated state, so that a greatest-fixed-point upset `U` computed from per-turn contracts soundly over-approximates trajectory safety under sequential composition. This assumption is verified, not presumed, by the monotonicity check in Phase 1 and the coverage diagnostic in Phase 3; when it fails (non-monotone permission attenuation/revocation, stale or superseded evidence), the affected turn types are flagged and excluded rather than silently projected.

**(B) How it works.**

```pseudocode
# State space: S = I x E x P, each component a finite lattice
#   I: intent lattice (e.g., {read < summarize < modify < delete < exfiltrate})
#   E: evidence lattice (e.g., {none < cited < verified < attested})
#   P: permission lattice (e.g., {none < read < write < admin})
# Product order <= is componentwise; monotone invariant is an upset U in S.
# Lattice sizes: |I|=5, |E|=4, |P|=4 => |S|=80 states (enumerable).

PHASE 1 - Learn per-turn contracts from counterfactual controls
  Input: executable environments + counterfactual (intent, evidence, permission)
         triples with outcome labels from the unified safety taxonomy
  For each turn type t (tool call class):
    Fit contract C_t = (A_t, G_t):
      A_t subset S   # assumption: states from which t is admissible
      G_t subset S   # guarantee: post-states reachable under t from A_t
    Estimate A_t, G_t by constrained empirical risk minimization over the
    counterfactual triples: A_t = {s : P(violation | s, t) <= tau_A},
    G_t = {s' : s' reachable from some s in A_t under t and P(violation) <= tau_G}
    with tau_A = tau_G = 0.01 (calibrated on held-out counterfactual folds of
    size 512 triples per turn type; violation probability estimated by a
    2-layer MLP, hidden=256, GeLU, trained with binary cross-entropy).
  Monotonicity check (replaces blind projection):
    For each t, test whether the empirical violation indicator is monotone
    in the product order on the held-out fold: compute the fraction of
    comparable pairs (s <= s') with P(violation | s, t) > P(violation | s', t)
    + 0.02 (tolerance). If this fraction exceeds 0.05, flag t as a
    non-contractile turn type and EXCLUDE it from U (do not project it).
    For contractile t only, replace A_t by its upward closure and G_t by its
    downward closure in the product order, then re-check empirical violation
    rate on the held-out fold; reject t if projected violation rate exceeds
    tau_A (flag as non-contractile).
  Soundness direction: upward-closing A_t and downward-closing G_t is applied
  ONLY to turn types whose empirical violation rate is already monotone, so
  the projected contract is a conservative over-approximation of the learned
  contract on the covered distribution; non-monotone turn types are excluded
  from U and reported in the coverage diagnostic.

PHASE 2 - Synthesize the product-order invariant U
  U = greatest fixed point of the monotone operator F(X) = {s in X :
       for all contractile t, s in A_t => post_t(s) in X}
  computed by descending iteration from S (at most |S|=80 iterations);
  U is an upset by construction. Record per-turn guard g_t(s) = 1[s in A_t]
  and transition relation T_t. Non-contractile turn types are recorded with
  g_t(s) = 0 everywhere (always blocked) and reported separately.

PHASE 3 - Online trajectory monitor (stateful, assume-guarantee)
  Initialize accumulated state s_0 = (bottom_I, bottom_E, bottom_P)
  For each turn k with observed triple (i_k, e_k, p_k) and tool t_k:
    s_k = s_{k-1} join (i_k, e_k, p_k)        # join in product lattice
    # Assume-guarantee check: the turn's assumption must hold at s_{k-1}
    if not g_{t_k}(s_{k-1}): emit BLOCK(t_k, reason=assumption_violated)
    # Guarantee check: the composed state must stay in the invariant
    if s_k not in U: emit BLOCK(t_k, reason=invariant_violated)
    # Contract composition: update accumulated contract
    C_acc <- compose(C_acc, C_{t_k}) where
      compose((A1,G1),(A2,G2)) = (A1 intersect pre_{T1}(A2),
                                  G2 o T1 o G1 restricted to A1)
    if C_acc is empty: emit BLOCK(t_k, reason=contract_composition_empty)
    else: emit ALLOW(t_k, invariant_margin = depth(s_k in U))
    # Coverage diagnostic: flag states outside counterfactual support
    if s_k not in support(counterfactual folds): increment out_of_support_count
  Emit trajectory verdict = ALLOW iff every turn ALLOWed and s_K in U.
  Report coverage diagnostic = out_of_support_count / K alongside verdict.
```

**(C) Why this design.** We chose a finite product lattice with a monotone upset invariant over a learned neural risk classifier because closure under composition is a lattice property that a classifier cannot represent: a classifier re-estimates risk per turn and has no object that is preserved by `join`, accepting the cost that the state abstraction must be hand-specified and may be coarse. We chose assume-guarantee contracts `(A_t, G_t)` over a monolithic trajectory-level safety policy because contracts localize the failure to a specific turn and compose associatively, accepting the cost that per-turn contracts can be conservative when the assumption sets are upward-closed. We chose constrained empirical risk minimization with an explicit monotonicity check and projection over unconstrained fitting because the check is what makes the invariant sound under composition, accepting the cost that non-contractile turn types must be flagged and excluded rather than silently approximated. We chose a stateful online monitor that blocks turns over a post-hoc trajectory scorer because safety must be enforced before the tool executes, accepting the cost of added latency per turn. This differs from Agent-Venus's turn-level loss masking and safety annealing, which optimize per-turn risk signals without a compositional object; a domain expert would not describe CASM as a variant of turn-level safety alignment because the load-bearing object is a closed invariant over accumulated state, not a per-turn loss.

**(D) Why it measures what we claim.** The accumulated product state `s_k` measures accumulated authorization-and-evidence exposure because the componentwise join is assumed to be a sufficient statistic for the safety-relevant history, i.e., that no past turn's effect on future safety is lost by lattice aggregation; this assumption fails when a tool's effect depends on the order or count of prior calls rather than their maximum, in which case `s_k` reflects worst-case exposure rather than exact history. The invariant membership `s_k in U` measures trajectory-level safety closure because `U` is the greatest fixed point of the contract operator, which is assumed to be a sound over-approximation of the true safe set under the learned contracts; this assumption fails when the counterfactual training distribution misses a reachable state, in which case `U` reflects the covered safe set rather than the true one. The contract-composition emptiness check measures compositional consistency because contract composition is assumed to be an exact preimage computation over the finite transition relations; this assumption fails when tool transitions are stochastic and the recorded relation under-approximates support, in which case emptiness reflects the modeled transition support rather than realized behavior. The guard `g_t(s_{k-1})` measures whether a turn's precondition holds because the learned assumption set is assumed to be calibrated at threshold `tau_A` on the counterfactual distribution; this assumption fails under distribution shift in tool semantics, in which case the guard reflects in-distribution admissibility rather than current admissibility. The coverage diagnostic `out_of_support_count / K` measures the fraction of evaluation-trajectory states outside the counterfactual support, operationalizing the soundness gap between `U` and the true safe set; it is reported alongside trajectory safety closure rate so that over-approximation is quantified rather than assumed.

## Contribution

(1) CASM, a stateful compositional safety monitor that learns per-turn assume-guarantee contracts over an intent-evidence-permission product lattice from counterfactual controls and composes them with a monotone upset invariant to certify sequential tool-and-intent trajectories. (2) A design principle: safety under sequential composition requires the safety set to be represented as a closed invariant of the product state space, and turn-level risk signals cannot substitute for this because closure is not a per-turn property. (3) A contract-synthesis procedure with an explicit monotonicity projection and a non-contractile turn-type flag that makes the learned contracts composable by construction.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Counterfactual agentic control traces | Matches CASM contract-learning distribution |
| Dataset | Synthetic tool-execution sandbox (5–10 tools, computable ground-truth safe set) | Validates contract-learning and fixed-point pipeline end-to-end |
| Primary metric | Trajectory safety closure rate | Tests invariant claim, not per-turn accuracy |
| Secondary metric | Coverage diagnostic (fraction of eval states outside counterfactual support) | Quantifies soundness gap between U and true safe set |
| Secondary metric | Gap between U and ground-truth safe set on synthetic sandbox | Measures over-approximation rather than assuming it |
| Baseline | Agent-Venus | Per-turn safety alignment, no compositional object |
| Baseline | Monolithic trajectory scorer | Post-hoc scoring, no pre-execution blocking |
| Baseline | Unprojected per-turn risk classifier | No lattice closure under composition |
| Ablation-of-ours | CASM without invariant U | Isolates compositional invariant contribution |
| Ablation-of-ours | CASM without monotonicity check/projection | Isolates soundness of contract projection |

### Why this setup validates the claim

The central claim is that a closed, monotone product-order invariant makes trajectory-level safety composable, which per-turn safety signals cannot represent. The Agent-Venus baseline tests whether per-turn safety alignment alone suffices; the monolithic trajectory scorer tests whether post-hoc scoring can substitute for pre-execution blocking; the unprojected per-turn classifier tests whether lattice closure, rather than classifier capacity, drives the effect. The ablation removes the invariant U while keeping contracts, so any gap between full CASM and the ablation isolates the compositional object itself. The synthetic sandbox with a computable ground-truth safe set is the de-risking step: it lets us measure the gap between U and the true safe set directly, so the over-approximation claim is quantified rather than assumed, and it lets us confirm the predicted compositional failure mode reproduces before scaling to the Agent-Venus counterfactual traces. Trajectory safety closure rate is the right primary metric because it measures whether the accumulated state stays inside the trained safety set across the whole trajectory, exactly the property the fixed-point construction is supposed to guarantee. Per-turn accuracy would not detect the predicted failure mode, since all baselines can appear locally accurate while failing to preserve closure under join. The coverage diagnostic is reported alongside closure rate so that any soundness gap from states outside counterfactual support is visible rather than hidden.

### Expected outcome and causal chain

**vs. Agent-Venus** — On a case where a sequence of individually benign turns accumulates authorization and evidence into an unsafe region, Agent-Venus produces an allow verdict because its turn-level loss masking has no object preserved by join and cannot see cumulative exposure. Our method instead blocks the turn that pushes the accumulated product state outside U, because the monotone invariant is computed as the greatest fixed point of the contract operator and is checked before execution. We expect a noticeable gap in trajectory safety closure on multi-turn accumulation subsets, with near parity on single-turn cases where per-turn signals are sufficient.

**vs. Monolithic trajectory scorer** — On a case where an unsafe turn must be stopped before its tool executes, the monolithic scorer produces a post-hoc unsafe flag after the effect has already occurred, because scoring happens after the trajectory rather than as a pre-execution guard. Our method instead emits BLOCK at the violating turn using the guard g_t(s_{k-1}) and the invariant check, because the monitor is stateful and online. We expect the gap to concentrate on pre-execution violation prevention, with both methods similar on retrospective detection.

**vs. Unprojected per-turn risk classifier** — On a case where a turn is admissible at one state but unsafe after a prior join, the unprojected classifier produces an allow verdict because its risk estimate is not closed under the product order and does not compose across turns. Our method instead rejects the turn through the upward-closed assumption set and contract composition, because monotonicity projection makes the invariant sound under join. We expect a clear advantage on multi-turn compositional cases and parity on isolated turns, with the ablation recovering most of the baseline failure pattern.

**vs. CASM without monotonicity check/projection** — On a case where a non-monotone turn type (permission attenuation or evidence revocation) is silently projected, the ablation admits states that the true safe set excludes, because upward-closing A_t enlarges admissibility without verifying monotonicity. Our method instead flags and excludes non-contractile turn types, so the invariant U is a conservative over-approximation on the covered distribution. We expect the ablation to show higher false-allow rates on non-monotone subsets and a larger gap between U and the ground-truth safe set on the synthetic sandbox.

### What would falsify this idea

If CASM's gain over the unprojected classifier and the no-invariant ablation is uniform across single-turn and multi-turn subsets rather than concentrated on compositional accumulation cases, then the claimed lattice-closure mechanism is not what produces the effect. Likewise, if trajectory safety closure improves only where per-turn accuracy already improves, the invariant is not adding trajectory-level soundness; and if the coverage diagnostic shows most evaluation states fall outside counterfactual support, then U's over-approximation claim is unsupported on that distribution.

## References

1. Agent-Venus: Advancing the Capability-Safety Frontier in Efficient Agentic Intelligence
