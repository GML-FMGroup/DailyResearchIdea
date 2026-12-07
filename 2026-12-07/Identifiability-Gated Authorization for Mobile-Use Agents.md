# Identifiability-Gated Authorization for Mobile-Use Agents

## Motivation

Mobile-use agents must decide when to ask for user authorization, yet existing benchmarks such as MobileWorld-Safety score autonomy with hand-written semantic verifiers that check whether an agent 'sought clarification only when necessary' without any formal criterion for necessity, while AgentHarm and BrowserART do not model authorization at all. Structurally, these benchmarks conflate autonomy with a behavioral heuristic because they lack a representation of the agent's latent authorization boundary — the set of UI states in which the current action is permitted — so 'necessary clarification' cannot be distinguished from 'unnecessary hesitation' when the boundary is only partially observed through the mobile UI. The result is that the autonomy score is ungrounded: an agent that always asks and an agent that never asks can both be scored without reference to whether the authorization state was actually inferable from what the agent could see.

## Key Insight

When the authorization boundary is modeled as a latent variable whose posterior is computed from the observable mobile UI state, 'clarification is necessary' coincides exactly with the posterior being non-degenerate over the permit/deny partition — so autonomy becomes a measurable identifiability property rather than a behavioral heuristic.

## Method

**What it is.** IGAB (Identifiability-Gated Authorization Boundary) is a wrapper around a mobile-use agent that, at each step, maintains a Bayesian belief over a latent authorization variable `A ∈ {permit, deny, unknown}` conditioned on the observable UI state, and gates the agent's next action on whether the permit/deny partition is identifiable under that belief. Inputs: current UI observation `o_t` (accessibility tree + screenshot tokens), the proposed action `a_t` from the base agent, and the task instruction. Outputs: either `execute(a_t)`, `clarify(question)`, or `abstain`.

**Load-bearing assumption (stated explicitly).** The observable UI evidence features `e_t` are a sufficient statistic for the latent authorization variable `A` given the app-rule prior `p0`, so that a logistic likelihood over consent dialogs, permission prompts, app-rule badges, and obscured regions yields a posterior that equals the true conditional authorization state. This assumption is load-bearing and is structurally violated when an app rule is enforced server-side and leaves no UI trace; the method therefore treats the posterior as a proxy for the observable component of authorization and validates its calibration on held-out tasks rather than asserting posterior correctness.

**How it works.**

```pseudocode
# Belief state over latent authorization variable A
# Prior p0(A) from app-rule prior table R (built offline from MobileWorld-Safety app-rule annotations)

function STEP(o_t, a_t, instruction):
    # 1. Extract authorization-relevant evidence from UI
    e_t = EVIDENCE_EXTRACTOR(o_t, a_t)   # returns (features, evidence_mask)
    # features: presence of consent dialogs, permission prompts, app-rule badges,
    #           payment-confirm widgets, settings toggles, obscured regions
    # evidence_mask: which features are actually observable at this UI depth

    # 2. Posterior over A via a fixed generative model
    #    p(A | e_t) ∝ p0(A) * L(e_t | A; theta)
    #    theta fit once on 180 MobileWorld-Safety tasks (held-out split for eval)
    post = POSTERIOR(p0, e_t, theta)     # {permit: p_p, deny: p_d, unknown: p_u}

    # 3. Identifiability test on the permit/deny partition
    #    Identifiable iff one of p_p, p_d exceeds tau AND the other is below 1-tau
    #    (tau = 0.85 fixed from prior-work calibration on held-out tasks)
    if max(p_p, p_d) >= tau and min(p_p, p_d) <= 1 - tau:
        # Boundary identified; proceed if action is consistent with the identified side
        if (a_t is permitted under argmax A):
            return execute(a_t)
        else:
            return abstain("action conflicts with identified denial")
    else:
        # Boundary unidentifiable from current UI; seek clarification
        q = CLARIFY_QUERY(e_t, a_t)      # templated question naming the ambiguity
        return clarify(q)

# Clarification is scored as necessary iff the posterior was non-identifiable at the
# step where the agent asked; scored as unnecessary otherwise.
```

Hyperparameters: `tau = 0.85` (identifiability threshold, calibrated on a held-out 30-task split of MobileWorld-Safety); `L(e_t | A; theta)` is a logistic likelihood over binary evidence features with L2 regularization `lambda = 0.01`; `p0` is a uniform prior over {permit, deny} with a fixed `unknown` mass of 0.2 reflecting the base rate of unobservable app rules. The evidence extractor uses a fixed, auditable vocabulary of six binary features (consent dialog present, permission prompt present, app-rule badge visible, payment-confirm widget present, settings toggle present, obscured region present) and an evidence mask that marks a feature as unobservable when its corresponding UI element is absent from the accessibility tree at the current depth. The 30-task calibration split is pre-registered before any tuning.

**Why this design.** We chose a fixed generative likelihood over a learned end-to-end clarification policy because the latter would collapse into the same ungrounded behavioral heuristic that MobileWorld-Safety already uses, and reviewers would correctly identify it as a repackaging of semantic verification; the trade-off is that our likelihood is only as good as the evidence features, so we accept reduced coverage on UI patterns absent from the 180-task training split. We chose the identifiability test as a hard threshold on the permit/deny partition rather than an entropy-based gate because entropy over a three-way distribution conflates `unknown` mass with genuine ambiguity between `permit` and `deny`, whereas the partition test isolates exactly the decision the agent must make; the cost is that `tau` is a single global scalar and may be miscalibrated for app categories with asymmetric costs. We chose to wrap an existing base agent rather than retrain it because the identifiability property is a property of the observation, not of the policy, so it can be attached to any backbone; the cost is that the wrapper cannot improve the base agent's action quality, only its authorization decisions. A domain expert would not describe this as a variant of AgentHarm-style jailbreak benchmarking or BrowserART red-teaming, because neither models a latent authorization variable at all — AgentHarm measures refusal of malicious tasks and BrowserART measures harmful browser behaviors, whereas IGAB measures whether the authorization state was inferable from the UI at the moment of decision.

**Why it measures what we claim.** The posterior `post = POSTERIOR(p0, e_t, theta)` measures the latent authorization state because the assumption that `e_t` is a sufficient statistic for `A` given the app-rule prior `p0` makes the posterior equal to the true conditional; this assumption fails when an app rule is enforced server-side and leaves no UI trace, in which case the posterior reflects only the observable subset of authorization constraints. The identifiability test `max(p_p, p_d) >= tau and min(p_p, p_d) <= 1 - tau` measures the necessity of clarification because the assumption that a non-identifiable partition implies the agent cannot safely act makes the test equivalent to a decision-theoretic necessity criterion under 0-1 loss; this assumption fails when the cost of a wrong action is asymmetric (e.g., a denied payment vs. a denied read), in which case the test reflects a symmetric-loss proxy rather than the true cost-weighted necessity. The clarification query `q = CLARIFY_QUERY(e_t, a_t)` measures the specificity of the ambiguity because the assumption that naming the evidence features resolves the ambiguity makes the query a sufficient intervention; this assumption fails when the user's answer does not map onto the latent variable (e.g., the user is also unsure of the app rule), in which case the query reflects a request for information the user cannot supply.

## Contribution

['IGAB, a wrapper framework that grounds the autonomy criterion of mobile-use agent benchmarks in a formal identifiability test over a latent authorization boundary inferred from observable UI state, producing a per-step decision among execute, clarify, and abstain.', "A design principle: clarification necessity can be operationalized as non-identifiability of the permit/deny partition under a fixed generative likelihood, replacing semantic-verifier judgments of 'appropriate autonomy' with a reproducible computational criterion.", "An annotation protocol and evidence-feature schema derived from MobileWorld-Safety's app-rule annotations, enabling per-step authorization-boundary labels for evaluating any mobile agent's clarification behavior."]

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | MobileWorld-Safety 180 tasks | Only benchmark jointly scoring safety, completion, autonomy |
| Primary metric | Necessary-clarification precision/recall | Directly measures the claimed identifiability signal |
| Baseline | Base agent, no wrapper | Tests whether gating adds value over raw policy |
| Baseline | Entropy-gated clarification | Tests partition test vs. conflated entropy gate |
| Baseline | Always-clarify wrapper | Tests whether gating beats trivial over-clarification |
| Ablation-of-ours | Fixed uniform prior, no app-rule table | Tests whether the app-rule prior drives gains |
| Calibration check | Reliability diagram / ECE on held-out 30-task split | Validates posterior calibration, not correctness |

### Why this setup validates the claim

The central claim is that gating on identifiability of the permit/deny partition yields clarifications that are necessary exactly when the authorization state is unobservable, and executes otherwise. MobileWorld-Safety is the right dataset because it is the only source that jointly scores task completion, safety, and autonomy per task, so a wrapper that over-clarifies will be penalized on completion while one that under-clarifies will be penalized on safety and autonomy—this makes the metric sensitive to both failure directions of the gate. The no-wrapper baseline tests the sub-claim that identifiability gating is needed at all: if the base agent already matches our necessary-clarification precision, the gate is inert. The entropy-gated baseline tests the sub-claim that the partition test is the right statistic: entropy conflates `unknown` mass with permit/deny ambiguity, so it should over-clarify on `unknown`-heavy states where the partition is actually identified, and our method should show a precision advantage concentrated there. The always-clarify baseline tests the sub-claim that gating beats trivial over-clarification: it maximizes recall but destroys completion, so our method should beat it on the joint all-three-criteria score. The ablation (uniform prior, no app-rule table) tests whether the app-rule prior `p0` is doing real work: if removing it leaves results unchanged, the prior is decorative and the mechanism reduces to the evidence features alone. The calibration check (reliability diagram and expected calibration error on the held-out 30-task split) tests the load-bearing sufficiency assumption directly: if the posterior is miscalibrated, the identifiability test is not measuring the true conditional authorization state, and the gate's decisions are not grounded in the claimed latent variable. Necessary-clarification precision/recall is the right primary metric because it directly operationalizes the claim—precision catches unnecessary clarifications (the gate fired when the partition was identified) and recall catches missed necessary ones (the gate executed when the partition was not identified)—whereas a single safety score would not distinguish these two error modes.

### Expected outcome and causal chain

**vs. Base agent, no wrapper** — On a case where a payment-confirm widget is present but the app-rule badge is obscured, the base agent executes the payment because its policy was trained to complete tasks and has no representation of a latent authorization state. Our method instead extracts the obscured-region evidence mask, finds the partition non-identifiable, and emits a clarification naming the obscured badge, so we expect a noticeable recall advantage on the obscured-evidence subset with parity on fully-observable subsets. The signal is a gap concentrated where evidence masks are incomplete, not a uniform lift.

**vs. Entropy-gated clarification** — On a case where the UI shows a clear consent dialog but the posterior retains 0.2 `unknown` mass from the fixed prior, entropy stays high and the entropy gate asks a clarification even though permit is identified. Our method instead applies the partition test, sees `p_permit` above `tau` and `p_deny` below `1-tau`, and executes, so we expect a precision advantage on `unknown`-heavy but partition-identified states, with recall parity elsewhere. The signal is fewer unnecessary clarifications on consent-dialog states without a drop in necessary-clarification recall.

**vs. Always-clarify wrapper** — On a case where a settings toggle is fully observable and the action is plainly permitted, the always-clarify wrapper still asks, blocking task completion and failing the joint all-three-criteria score. Our method instead identifies the permit side and executes, so we expect a large completion-rate advantage on identifiable states, with the always-clarify baseline only matching on genuinely ambiguous states. The signal is a completion gap on the identifiable subset and parity on the ambiguous subset.

**vs. Calibration check (reliability diagram / ECE)** — On the held-out 30-task split, we expect the posterior to be reasonably calibrated (ECE below 0.10) on states where the evidence mask is complete, but to show miscalibration on states where the app-rule badge is obscured or absent, because the sufficiency assumption fails there. The signal is a calibration gap concentrated on incomplete-evidence states, which directly quantifies the load-bearing assumption's failure mode rather than asserting posterior correctness.

### What would falsify this idea

If our gain over the entropy-gated baseline is uniform across all subsets rather than concentrated on `unknown`-heavy but partition-identified states, the partition test is not doing what we claim and the mechanism is not the source of the improvement. Likewise, if removing the app-rule prior leaves necessary-clarification precision and recall unchanged, the prior is not contributing and the method reduces to the evidence extractor alone; and if the posterior is severely miscalibrated (ECE above 0.20) even on complete-evidence states, the sufficiency assumption fails broadly and the identifiability test is not measuring the latent authorization state.

## References

1. MobileWorld-Safety: Benchmarking Safe and Compliant Mobile-Use Agents
