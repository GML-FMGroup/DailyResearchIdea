# Routing-Verified Agent Co-location for MoE LLM Serving

## Motivation

Cast's profile-driven placement cost model predicts shared step time and expert-weight sharing for co-located agents, but it treats the induced expert-parallel token routing as a point estimate with no routing-quality constraint, so a placement can silently increase activated-expert count per GPU and degrade the memory-bound decode regime that METRO identifies as the dominant serving bottleneck. Because Cast's decision surface is agent placement while routing quality is determined at token granularity, profile-level predictions cannot detect when co-location changes the activated-expert distribution relative to a global-top-k reference, leaving the link between locality gains and routing fidelity unverified.

## Key Insight

Co-location decisions are admissible only inside the region where the activated-expert distribution induced by the candidate group stays within a measured routing-quality drift band of the global-top-k reference, so placement and routing fidelity are coupled at decision time rather than predicted separately.

## Method

## Routing-Verified Placement (RVP)

**(A) What it is.** RVP is a placement-admission layer for Cast that takes candidate agent groups, per-agent routing profiles, and a routing-quality drift budget ε, and outputs an admitted grouping partition together with a per-group routing mode (native group routing or METRO-style global-top-k fallback) and an error-term-augmented step-time estimate. The load-bearing assumption is stated explicitly: per-agent top-k expert histograms collected offline are treated as a sufficient statistic for the expert distribution induced when those agents are co-located, so that a profile-derived total-variation drift against a global-top-k reference measures the routing-quality loss of a candidate placement. Because MoE top-k selection is computed over the concatenated token batch, this assumption can fail when co-location changes batch composition enough to shift top-k competition; RVP therefore computes the candidate distribution by replaying the router on a batch-conditioned sample rather than from static histograms alone, and calibrates ε empirically against measured task accuracy.

**(B) How it works.**

```pseudocode
inputs: agents A, candidate groups G (from Cast cost model),
        routing profiles P_a (top-k expert histogram per agent, per layer),
        drift budget eps, calibration set D_cal (512 replayed requests per model family),
        batch-conditioned replay sample B_g (n=32 requests drawn from D_cal with g's batch profile)

# Phase 1: profile-based candidate enumeration (Cast inherited)
for g in G:
    T_hat(g) = CastCostModel(g)          # prefix retention, missed prefill, step time

# Phase 2: routing-quality verification before commit
for g in G:
    # reference distribution: global top-k over the union of agents in g
    p_ref(g) = GlobalTopKReference(P_a for a in g)   # per-layer expert mass
    # candidate distribution under co-located routing, batch-conditioned:
    # run the router on the replayed co-located batch B_g (n=32 requests) and
    # aggregate the resulting top-k expert assignments per layer
    p_cand(g) = BatchConditionedRouterReplay(B_g, g)  # per-layer expert mass
    drift(g) = TV(p_cand(g), p_ref(g))               # total-variation distance per layer
    act_experts(g) = expected_activated_experts(p_cand(g))
    # drift-to-cost error term fitted on calibration set
    delta_T(g) = ErrorModel(drift(g), act_experts(g))  # residual step-time penalty
    T_hat(g) = T_hat(g) + delta_T(g)

# Phase 3: admission rule (closed-form)
for g in G:
    if drift(g) <= eps:
        mode(g) = NATIVE
    elif drift(g) <= eps_max and act_experts(g) <= E_cap:
        mode(g) = METRO_FALLBACK       # global-top-k allGather routing
    else:
        split g into subgroups minimizing drift until admissible

output: admitted partition, per-group mode, T_hat with error term
```

Calibration procedure: ε is selected per model family by sweeping a grid of 8 values (0.02 to 0.16 in steps of 0.02) on D_cal and measuring task accuracy on a held-out set of 256 examples; ε is set to the largest value whose measured accuracy loss is within the pre-registered budget (1.0 percentage point). The batch-conditioned replay uses n=32 requests per candidate group and is run once per placement decision; its measured overhead is reported as a fraction of step time.

**(C) Why this design.** We chose an explicit total-variation drift test over a learned routing-quality classifier because the routing-quality concept here is distributional and the reference is computable by construction (global top-k over the group's profiles), so a threshold rule is auditable without a trained gate, accepting the cost that the profile histogram must be refreshed when agent workloads shift. We chose to add a fitted residual error term delta_T(g) to Cast's point-predicted step time rather than replacing the cost model wholesale, because Cast's locality predictions (prefix retention, missed prefill) are the mechanism we want to retain and only the expert-parallel routing component is mis-specified, accepting the cost of an offline calibration pass per model family. We chose METRO-style global-top-k fallback and group splitting as the two remedies rather than a single fallback, because fallback preserves the group while paying allGather overhead whereas splitting removes the routing conflict at the cost of losing prefix-KV sharing, and the closed-form admission rule selects between them by drift magnitude and activated-expert cap. A domain expert would not describe this as Cast-plus-METRO composition: Cast decides placement from point predictions and METRO decides token routing inside an already-fixed placement, whereas RVP makes the placement decision itself conditional on a measured routing-drift invariant, so the two are not stacked modules but a single admission surface.

**(D) Why it measures what we claim.** Total-variation distance drift(g) measures routing-quality drift relative to the global-top-k reference because the assumption that a group's profile histogram is a sufficient statistic for its induced expert distribution holds when per-agent routing is batch-independent; this assumption fails when co-location changes batch composition enough to shift top-k selection, in which case drift(g) reflects profile staleness rather than true routing divergence. The batch-conditioned replay of the router on B_g (n=32 requests) is the concrete operationalization of this equivalence: it recomputes top-k selection under the candidate group's actual co-location batch composition rather than summing static per-agent histograms, and the histogram-only variant is retained as an ablation to measure how often the two versions disagree on admission decisions. Expected activated experts act_experts(g) measures memory-bound decode pressure because the assumption that step time scales with activated-expert count per GPU holds in the memory-bound regime METRO identifies; this assumption fails in compute-bound prefill-heavy batches, in which case act_experts(g) reflects a cost that is not on the critical path. The fitted residual delta_T(g) measures the step-time penalty attributable to routing drift because the assumption that calibration-set drift values span the production drift range holds; this assumption fails under distribution shift in agent workloads, in which case delta_T(g) reflects extrapolation error rather than routing cost. The admission threshold ε operationalizes the motivation-level concept of routing-quality preservation because the assumption that TV distance below ε implies negligible accuracy loss holds; this assumption fails for tasks with sharp expert specialization, in which case ε admits groups whose accuracy loss exceeds the intended budget. ε is therefore not asserted but calibrated per model family against measured task accuracy on a held-out set, and the empirical drift-to-accuracy curve is reported so the threshold is grounded in measurement rather than assumption.

## Contribution

(1) A routing-verified placement admission layer that couples agent co-location decisions with a token-level routing-quality drift test against a global-top-k reference, with a closed-form admission rule selecting native routing, METRO-style fallback, or group splitting. (2) A residual error model that augments Cast's point-predicted shared step time with an explicit expert-parallel routing error term fitted from drift and activated-expert statistics. (3) An empirical characterization of the drift-versus-locality trade-off in multi-agent MoE serving, identifying the drift band within which co-location preserves routing fidelity.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Cast multi-agent workflows | Matches placement setting and prefix-reuse structure |
| Dataset | ServeGen-generated production-like trace | Tests generalization beyond Cast's four workflows |
| Model family | Primary MoE family + two additional MoE families | Tests drift-admission across model families |
| Primary metric | Mean call latency | Directly reflects placement and routing overhead |
| Secondary metric | Task accuracy vs. measured TV drift | Grounds ε empirically rather than assuming it |
| Baseline | Agentix | Tests placement without routing-drift admission |
| Baseline | Cast | Tests inherited cost model without verification |
| Baseline | Cast + METRO fallback | Tests fixed fallback without admission rule |
| Ablation-of-ours | RVP without drift term | Isolates calibrated residual penalty contribution |
| Ablation-of-ours | RVP with histogram-only drift (no batch-conditioned replay) | Isolates batch-conditioned routing simulation |

### Why this setup validates the claim

This design tests the central claim that placement should be admitted only after routing-quality verification, not merely predicted from locality profiles. Agentix tests whether locality-aware grouping alone is sufficient; Cast tests whether the inherited point-predicted cost model can select groups without a drift check; Cast plus METRO fallback tests whether a fixed routing remedy can substitute for an admission rule. The ablation removes the fitted residual term, so any remaining gap isolates the value of the calibrated error correction. The histogram-only ablation isolates the batch-conditioned router replay: if admission decisions differ between the two variants on at least one workflow, the static-histogram sufficiency assumption is empirically load-bearing and the batch-conditioned version is what makes the drift test faithful. The accuracy-versus-drift sweep on a held-out set grounds ε in measured task accuracy rather than an asserted TV-to-accuracy equivalence. Mean call latency is the right primary metric because the proposed mechanism changes both prefix-KV sharing and decode-step cost; a gain concentrated only on high-drift groups and parity on low-drift groups would be the falsifiable signature of the claimed causal chain. The ServeGen trace and two additional MoE families test whether the drift-admission principle generalizes beyond one benchmark and one model family.

### Expected outcome and causal chain

**vs. Agentix** — On a case where several agents with distinct top-k expert histograms are co-located, Agentix produces high prefix reuse but also routing divergence and activated-expert pressure because it lacks an explicit routing-quality admission test. Our method instead measures total-variation drift against the global-top-k reference using batch-conditioned router replay and either admits native routing, invokes METRO-style fallback, or splits the group. We expect a noticeable latency gap on high-drift groups and near-parity on low-drift groups.

**vs. Cast** — On a case where Cast's point-predicted step time favors a group whose profiles induce a large routing shift, Cast produces an optimistic placement and misses the residual decode penalty because its cost model does not verify routing quality. Our method adds the drift term and admission rule before commit, so it rejects or remedies that group. We expect Cast to show lower predicted cost but higher measured latency on the high-drift subset, while RVP tracks measured latency more closely.

**vs. Cast + METRO fallback** — On a case where fallback is unnecessary for a low-drift group, the fixed-fallback baseline produces avoidable allGather overhead because it applies the remedy without a drift test. Our method instead selects native routing when drift is below epsilon and reserves fallback for admissible high-drift groups. We expect the fixed-fallback baseline to lose latency on low-drift groups while RVP preserves parity there and retains gains on high-drift groups.

**vs. RVP with histogram-only drift** — On a case where co-location changes batch composition enough to shift top-k selection, the histogram-only variant computes drift from static per-agent histograms and can admit or reject a group for the wrong reason. Our method recomputes the candidate distribution by replaying the router on a batch-conditioned sample of the live co-located batch. We expect admission decisions to differ on at least one workflow and the histogram-only variant to show higher measured latency on the subset where the two disagree.

### What would falsify this idea

If RVP's latency gain is uniform across high-drift and low-drift groups rather than concentrated where the drift test predicts failure, the claimed routing-verification mechanism is not what produces the improvement. Likewise, if the no-drift-term ablation matches RVP everywhere, the calibrated residual and admission surface add no measurable value; and if the histogram-only variant matches the batch-conditioned variant on all admission decisions, the batch-conditioned replay is not load-bearing.

## References

1. Cast: Locality-Aware Co-location for Efficient Multi-Agent LLM Serving
