# Closure-Audited Memory Operations for Self-Improving Memory Agents

## Motivation

Memory-augmented agents in the MemRSI line (arXiv:2611.36706) treat their validated memory-operation set as a fixed vocabulary: Recursive Policy-Harness Evolution revises the harness, but nothing checks whether the operation set itself remains adequate once the observation or task distribution shifts, so failures caused by a missing operation get misdiagnosed as harness-organization failures and 'fixed' by revisions that cannot succeed. The same structural gap recurs across the field — Stable Hadamard Memory (venue:iclr:2025:000f7d6319cf) hard-codes erase/reinforce operations, and MrSteve (venue:iclr:2025:08ff66c8b691) hard-codes place-event read/write — each assuming a pre-specified operation vocabulary whose adequacy holds only for the training distribution. The meta-level problem is the absence of a closure rule: no existing memory agent can detect that its own operation algebra has become insufficient, because the only feedback signal it uses (memory utility) is computed through that same algebra and therefore cannot register the deficiency.

## Key Insight

Operation-set inadequacy is identifiable without labels because a missing operation leaves a residual in the memory-utility regression that is systematically attributable to the evidence it failed to capture, and this attribution — not any confidence score — is what licenses a new operation to enter the validated set.

## Method

## Closure-Audited Memory Operations (CAMO)

**(A) What it is.** CAMO wraps a MemRSI-style memory agent with a meta-level *adequacy monitor* and an *operation-expansion gate*. Inputs: the agent's per-episode source evidence, outcome feedback, the current validated operation set $\mathcal{O}$, and the utility trajectory produced by the existing Recursive Policy-Harness Evolution loop. Outputs: a binary *closure verdict* (operation set adequate / inadequate) and, when inadequate, a newly validated operation $o^\star$ appended to $\mathcal{O}$ before the next harness revision.

**(B) How it works.**

```pseudocode
CAMO(agent, O, episodes, window W=50, alpha=0.05, kappa=2.0, budget B=5)

# Phase 1: attribution regression (runs every W episodes)
for each episode e in last W:
    u[e]   = memory_utility(e)                    # from MemRSI harness
    s[e]   = coverage_signature(e, O)             # |O|-dim: fraction of evidence
                                                  #   each operation actually consumed
    f[e]   = failure_flag(e)                      # outcome feedback: task fail = 1
fit  u ~ beta_0 + beta . s + gamma . f           # OLS on W points
resid[e] = u[e] - fit(e)                          # residual utility

# Phase 2: closure test
R = mean(resid[e] for e in failed episodes)
                          - mean(resid[e] for e in succeeded episodes)
# R > 0  => failures carry utility the current operations cannot explain
bootstrap 1000x over episodes -> p_value(R)
if p_value < alpha and |R| > kappa * sd(resid):
    closure_verdict = INADEQUATE
else:
    closure_verdict = ADEQUATE ; return

# Phase 3: operation proposal, conditioned on the attribution
unexplained = top-decile |resid| episodes
Delta = common_evidence_pattern(unexplained, O)
#   Delta = evidence fields that (i) appear in >60% of unexplained episodes
#   and (ii) have near-zero coverage_signature under every o in O
o_new = PROPOSE(Delta)        # one candidate operation, LLM-proposed from Delta

# Phase 4: held-out validation gate (budget B=5 rollouts)
for b in 1..B:
    run agent on held-out split with O_candidate = O + {o_new}
    record utility gain g[b] over the no-new-operation control
if mean(g) > 0 and sign_consistency(g) == B:
    O <- O + {o_new}          # append; never mutate existing operations
    log(Delta, g)             # audit trail
else:
    reject; increment rejection counter; escalate kappa <- kappa * 1.2
```

**(C) Why this design.** We chose a *regression-residual attribution* over a learned shift detector because a detector can only say "the distribution moved", which does not tell the agent which operation is missing and would collapse onto standard OOD-detection work; the residual localizes the deficiency to specific evidence, accepting the cost that the regression needs $W$ episodes of utility signal before it can fire. We chose a *held-out rollout gate with sign-consistency across all $B$ trials* over accepting the proposal on mean gain alone because a single positive mean can be produced by noise in a high-variance memory-utility metric, accepting the cost of $B$ extra rollouts per proposal. We chose to *append* operations and never mutate existing ones over rewriting the operation algebra, because append-only makes the closure verdict auditable and keeps prior validated behavior intact, accepting that the operation set grows monotonically and may accumulate redundant operations over long runs. A domain expert would not describe this as a variant of MemRSI's Recursive Policy-Harness Evolution: MemRSI revises *how* existing operations are organized in the harness, whereas CAMO tests and extends *which* operations exist, and the two loops consume different signals (harness-revision utility vs. failure-attributed residual). Nor is it standard drift detection or retrieval: the closure verdict is a test on the *attribution residual*, a quantity that requires the utility regression against coverage signatures and cannot be computed by a drift detector or a nearest-neighbor operation lookup.

**(D) Why it measures what we claim.** The residual $resid[e]$ measures *operation-set inadequacy* because the assumption that memory utility is additively decomposable over per-operation coverage signatures holds whenever the harness applies operations independently to disjoint evidence fields; this assumption fails when two operations interact super-additively on the same evidence, in which case the residual reflects the interaction term rather than a missing operation. The quantity $R$ (residual gap between failed and succeeded episodes) measures *closure violation* because the assumption that failures unexplained by coverage are attributable to absent operations holds whenever the harness is otherwise correctly organized; this assumption fails when a harness-organization bug rather than a missing operation drives the failure, in which case $R$ reflects harness misconfiguration and the proposal step will be rejected at the gate — which is the intended safety behavior. The sign-consistency check over $B$ rollouts measures *validated improvement* because the assumption that held-out utility gain is monotone in true operation usefulness holds when the held-out split is drawn from the shifted distribution that triggered the verdict; this assumption fails when the shift is transient, in which case the gate reflects a spurious local gain and the rejection counter / $\kappa$ escalation provides the backstop.

**(E) Load-bearing assumption (explicit).** CAMO's closure test assumes that memory utility is additively decomposable over per-operation coverage signatures, so that the OLS residual $u \sim \beta_0 + \beta\cdot s + \gamma\cdot f$ isolates a missing operation rather than an interaction term or a mis-specified utility model. This assumption fails under super-additive operation interaction (e.g., multiplicative gating in Stable Hadamard Memory, or joint what/where/when coupling in MrSteve's Place Event Memory), where coverage of one field is not separable from the others and the residual gap $R$ is not identified separately from the failure flag $\gamma\cdot f$. To make this assumption testable, we add a calibration step (Phase 1b) that fits an interaction-augmented regression and checks whether the missing-operation component is separable from interaction residuals, and we validate the attribution itself (not just the proposal) by a counterfactual masking test in Phase 4.

**(F) Calibration and attribution validation (inside the existing loop).**

```pseudocode
# Phase 1b: interaction check (runs after Phase 1, before Phase 2)
fit_int  u ~ beta_0 + beta . s + gamma . f + sum_{i<j} theta_{ij} s_i s_j
#   pairwise interaction terms for all operation pairs (i,j) in O
resid_int[e] = u[e] - fit_int(e)
R_int = mean(resid_int[e] for failed) - mean(resid_int[e] for succeeded)
# If R_int is not significant (p > alpha) but R from Phase 2 is,
# the residual gap is attributable to interaction, not a missing operation.
# In that case, closure_verdict = ADEQUATE (interaction explains the gap).

# Phase 4b: counterfactual attribution check (runs only if Phase 4 gate passes)
for each failed episode e in unexplained:
    run agent on e with the evidence field targeted by o_new masked
    record utility u_masked[e]
if mean(u_masked) < mean(u_with_o_new) - delta:   # delta = 0.1 * sd(u)
    attribution_valid = TRUE   # masking the field re-opens the gap
else:
    attribution_valid = FALSE  # the operation helped for another reason
# Append o_new only if attribution_valid == TRUE; otherwise reject and log.
```

**(G) Coverage signature definition.** For an episode $e$ with evidence fields $\{x_1,\dots,x_m\}$ and operation set $\mathcal{O}=\{o_1,\dots,o_n\}$, the coverage signature $s[e] \in [0,1]^n$ has entry $s_j[e] = \frac{1}{m} \sum_{k=1}^m \mathbb{1}[o_j \text{ consumed } x_k \text{ in } e]$, i.e., the fraction of evidence fields that operation $o_j$ actually read or wrote during episode $e$. A field is "consumed" if the operation's read/write set (as logged by the harness) includes it. Worked example: a MemRSI episode with evidence fields {user_name, session_time, topic_history} and $\mathcal{O}=\{\text{read_name}, \text{read_topic}\}$ yields $s[e] = (1/3, 1/3)$ if read_name consumed user_name and read_topic consumed topic_history, leaving session_time uncovered.

**(H) Harness-organization control.** To distinguish closure violation from harness misconfiguration, we add a control condition in which the harness is deliberately misconfigured (e.g., operations applied in the wrong order or to the wrong evidence fields) while the operation set is held fixed. If CAMO's closure verdict fires on this control as often as on genuine operation removal, the residual test is not specific to closure violation; we report the false-positive rate on this control as a diagnostic.

## Contribution

(1) A closure-audited memory-operation framework (CAMO) that couples a residual-attribution adequacy monitor to an append-only operation-expansion gate, giving memory agents an explicit closure rule over their own operation vocabulary. (2) The finding that operation-set inadequacy is separable from harness misconfiguration via a residual-gap statistic between failed and succeeded episodes, which lets an agent distinguish 'revise the harness' from 'extend the operation set' — a distinction MemRSI's self-diagnosis cannot make. (3) A held-out sign-consistency validation protocol for admitting new memory operations, with an audit trail linking each admitted operation to the evidence pattern that motivated it.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | MemRSI multimodal long-term conversation benchmarks | Same distribution MemRSI validates on; isolates operation-set effect |
| Primary metric | Memory utility on held-out shifted episodes | Directly measures the quantity CAMO's closure test targets |
| Baseline | MemRSI (Recursive Policy-Harness Evolution) | Tests whether harness revision alone closes operation gaps |
| Baseline | Frozen operation set, no expansion | Tests whether gains come from expansion vs. drift |
| Baseline | Drift-detector-triggered expansion | Tests attribution-residual necessity over distribution-shift signal |
| Baseline | Harness-organization control (misconfigured harness, fixed O) | Tests whether closure verdict fires on misconfiguration vs. missing operation |
| Ablation-of-ours | CAMO without sign-consistency gate (mean-gain accept) | Isolates the validation gate's contribution |
| Ablation-of-ours | CAMO without interaction check (Phase 1b) | Isolates the interaction-separability calibration |
| Ablation-of-ours | CAMO without counterfactual attribution check (Phase 4b) | Isolates attribution validation from proposal usefulness |

### Why this setup validates the claim

CAMO's central claim is that operation-set inadequacy is detectable and repairable via a regression residual on coverage signatures, and that this repair yields utility gains specifically on episodes whose failures the existing operation set cannot explain. The evaluation must therefore separate two things: whether the operation set grows (trivial) and whether it grows in the right direction. MemRSI as a baseline tests the sub-claim that harness revision alone is insufficient — if MemRSI already closes the gap, CAMO's premise is dead. The frozen-operation baseline tests that any gain is attributable to expansion rather than to the utility regression's own self-consistency. The drift-detector baseline tests the attribution sub-claim: a detector fires on the same episodes but cannot localize which operation is missing, so if it matches CAMO, the residual machinery is unnecessary. The harness-organization control tests the specificity sub-claim: if CAMO's verdict fires on a misconfigured harness with a fixed operation set, the residual test cannot distinguish closure violation from harness misconfiguration, and the attribution story fails. The ablation without sign-consistency tests the gate sub-claim: without sign-consistency, noise-driven proposals should be accepted, inflating apparent gains on the triggering subset while degrading held-out utility elsewhere. The ablation without interaction check tests the calibration sub-claim: if interaction terms explain the residual gap, the closure verdict should not fire; removing this check should increase false positives on super-additive operation pairs. The ablation without counterfactual attribution check tests the localization sub-claim: if the proposed operation helps for a reason other than the attributed evidence field, the counterfactual masking test should reject it; removing this check should accept spurious attributions. Memory utility on held-out shifted episodes is the right metric because it is exactly the quantity the closure test predicts about — a gain concentrated on the failure-attributed subset, with parity on already-covered episodes, is the signature the causal story demands; a uniform gain would suggest a generic capacity effect rather than closure repair.

### Expected outcome and causal chain

**vs. MemRSI (Recursive Policy-Harness Evolution)** — On a case where a long-horizon conversation requires recalling a fact type the operation set was never designed to consume (say, temporal ordering across sessions), MemRSI's harness revision reorganizes existing operations but has no operation that reads that evidence field, so the manager repeatedly fails the same recall pattern and its revision loop stalls on a fixed failure mode. CAMO's regression localizes the failure to near-zero coverage on that field, proposes the missing operation, and validates it on held-out rollouts before appending. We expect a noticeable utility gap on the failure-attributed episode subset and near-parity on episodes already covered by existing operations.

**vs. Frozen operation set, no expansion** — On a case where the shifted distribution introduces a new evidence type mid-stream, the frozen set has no mechanism to react, so utility on those episodes stays flat or degrades as the shift persists. CAMO's closure verdict fires once the residual gap between failed and succeeded episodes exceeds the kappa threshold, triggering exactly one proposal targeted at the uncovered field. We expect the frozen baseline to show a widening utility gap over the shifted segment while CAMO's curve recovers after the verdict fires, with the recovery concentrated in the post-verdict window.

**vs. Drift-detector-triggered expansion** — On a case where the input distribution shifts but the shift is transient and the existing operations already cover the new evidence, a drift detector fires and triggers expansion anyway, appending a redundant operation that dilutes the harness and adds rollout cost without utility gain. CAMO's residual test shows no failure-attributed gap because succeeded and failed episodes are equally explained by current coverage, so the closure verdict stays ADEQUATE and no operation is appended. We expect the drift baseline to accumulate spurious operations and show flat-to-slightly-negative utility on the transient-shift subset, while CAMO matches the frozen baseline there and outperforms only on genuinely inadequate subsets.

**vs. Harness-organization control (misconfigured harness, fixed O)** — On a case where the harness is deliberately misconfigured (e.g., operations applied in the wrong order or to the wrong evidence fields) while the operation set is held fixed, the failure-attributed residual gap $R$ may be positive because failures are not explained by coverage. CAMO's interaction check (Phase 1b) and counterfactual attribution check (Phase 4b) should prevent a false closure verdict: the interaction-augmented regression should absorb the misconfiguration residual, or the counterfactual masking test should reject the proposed operation because masking the targeted field does not re-open the gap. We expect CAMO's false-positive rate on this control to be low (≤10%), while a variant without Phase 1b/4b would fire closure verdicts on misconfiguration and append spurious operations.

**vs. CAMO without sign-consistency gate** — On a case where memory utility is high-variance across rollouts, a single positive mean gain from noise is enough for the ungated variant to accept a proposal, so it appends operations that do not actually help and progressively inflates the operation set. CAMO's requirement that all B rollouts agree in sign rejects these noise-driven proposals, keeping the set smaller and the audit trail cleaner. We expect the ungated ablation to show higher proposal acceptance with lower held-out utility per accepted operation, and a growing divergence from CAMO as the number of shift events increases.

**vs. CAMO without interaction check (Phase 1b)** — On a case where two operations interact super-additively on shared evidence (e.g., multiplicative gating as in Stable Hadamard Memory), the additive regression's residual gap $R$ may be positive even though no operation is missing. Without Phase 1b, CAMO would fire a closure verdict and propose a redundant operation. We expect the no-interaction-check ablation to show higher false-positive closure verdicts on super-additive operation pairs and lower held-out utility per accepted operation, while full CAMO's interaction-augmented regression absorbs the interaction residual and keeps the verdict ADEQUATE.

**vs. CAMO without counterfactual attribution check (Phase 4b)** — On a case where a proposed operation helps for a reason other than the attributed evidence field (e.g., it acts as a regularizer or changes the harness's effective capacity), the held-out gate may accept it even though the attribution is wrong. Without Phase 4b, CAMO would append the operation and log a false causal story. We expect the no-counterfactual ablation to show higher acceptance of spurious attributions and a mismatch between the logged Delta and the operation's actual effect, while full CAMO's masking test rejects these proposals and keeps the audit trail faithful.

### What would falsify this idea

If CAMO's utility gain over MemRSI is uniform across all episode subsets rather than concentrated on the failure-attributed subset identified by the residual, the attribution mechanism is not doing the work and the gain is a generic capacity effect. Equivalently, if the drift-detector baseline matches CAMO's held-out utility while appending a similar number of operations, or if CAMO's closure verdict fires as often on the harness-organization control as on genuine operation removal, the regression-residual localization is unnecessary or non-specific and the central claim fails.

## References

1. MemRSI: Learning Self-Improving Memory Agents via Recursive Policy-Harness Evolution
