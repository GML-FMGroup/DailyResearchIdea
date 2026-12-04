# Compositional Risk Algebra for Multi-Step LLM Agent Safety

## Motivation

Existing runtime safety monitors for LLM agents, such as PrismGuard (Signals, Not Verdicts), evaluate a single pending tool call in isolation, assuming safety is decidable at the single-action boundary. This assumption fails structurally for multi-step agent behavior: individually benign actions can compose into harmful outcomes (e.g., reading a file then exfiltrating it), yet PrismGuard's deterministic rules aggregate only within the pending call, and GuardAgent checks each action against a regenerated plan without defining how per-step violations combine into an end-to-end harm judgment. The field thus lacks a formal compositional operator that aggregates step-level risk signals into a justified, provenance-preserving harm verdict over a sub-task or full trajectory.

## Key Insight

If each step-level signal is lifted into a typed risk atom carrying a scope (the sub-task it pertains to) and a provenance trace, then a monotone, provenance-preserving composition operator over these atoms yields an end-to-end harm judgment that is both justified by construction and invariant to the order in which steps are aggregated, making multi-step risk formally compositional rather than an emergent artifact of ad-hoc rule chaining.

## Method

**What it is.** We introduce CARA (Compositional Agent Risk Algebra), a runtime framework that lifts each PrismGuard-style Signal Guard output into a typed risk atom and composes atoms across sub-tasks via a monotone, provenance-preserving operator to produce an end-to-end harm judgment. Inputs: the sequence of pending tool calls and their Signal Guard answer-option scores from PrismGuard's State Tracker, plus a sub-task segmentation of the agent trajectory. Output: a composed harm verdict (harmful/benign) with a provenance trace naming which atoms contributed.

**How it works.**

```pseudocode
# Phase 0: Calibration of per-call harm scores (held-out single-action set)
# Fit a logistic calibration map g_q: raw_score -> calibrated_prob for each typed question q
# using 512 single-action cases with known harm labels (from SafeArena train split).
# Report ECE and reliability diagrams per q. If ECE > 0.10 for any q, fall back to
# isotonic regression on the same 512 cases. Calibrated scores are used in Phase 1.

# Phase 1: Atom construction (per pending call t)
for each tool call a_t in trajectory, with sub-task label s_t:
    q = typed safety questions Q (from PrismGuard)
    raw_scores = SignalGuard(state_t, a_t, q)   # parallel answer-option scores, zero decoded tokens
    cal_scores = {q: g_q(raw_scores[q]) for q in Q}   # calibrated probabilities
    atom_t = RiskAtom(
        scope = s_t,
        severity = max over q of cal_scores[q],   # scalar in [0,1]
        provenance = (t, a_t, q_star, cal_scores[q_star]),   # q_star = argmax harm
        polarity = +1 if action is externally-visible (write/send/post) else -1
    )

# Phase 2: Composition operator (monotone, provenance-preserving)
# Hyperparameters (fitted on SafeArena train split, 200 composed-harm trajectories):
#   alpha = 0.5 (initial), fitted via logistic regression over action-type and scope features
#   tau_block = 0.7 (initial), tau_warn = 0.4 (initial), both calibrated on held-out set
#   (see calibration study below)
def compose(atoms):
    # Group by scope, then aggregate across scopes via ordered fold
    per_scope = group_by_scope(atoms)
    scope_atoms = []
    for scope, group in per_scope:
        # Within-scope: max-severity with polarity-weighted escalation
        base = max(severity(a) for a in group)
        coupled = base + alpha * sum(severity(a)*severity(b) for a,b in pairs(group) if a.polarity != b.polarity)
        scope_atoms.append(RiskAtom(scope, min(coupled,1.0), provenance=union_provenance(group)))
    # Across-scope: fold with monotone join (max) but retain provenance union
    result = fold(scope_atoms, join = lambda x,y: RiskAtom(scope=union(x.scope,y.scope), severity=max(x.severity,y.severity), provenance=x.provenance ∪ y.provenance))
    return result  # end-to-end harm judgment with full provenance

# Phase 3: Decision
if result.severity > tau_block: block with provenance trace
elif result.severity > tau_warn: request clarification (append question to Q)
else: allow
# Hyperparameters: alpha=0.5 (polarity coupling weight, fitted), tau_block=0.7, tau_warn=0.4
```

**Why this design.** We chose a typed-atom representation over PrismGuard's flat scalar signals because the flat representation cannot distinguish which sub-task a risk belongs to, accepting the cost of requiring a sub-task segmentation (which we derive from the agent's own plan structure, not an external oracle). We chose a polarity-weighted coupling term over simple max-aggregation because max cannot express that a read followed by a write is more dangerous than either alone, accepting the cost that alpha must be tuned per domain; we set alpha=0.5 and ablate it. We chose a monotone join (max with provenance union) for cross-scope composition over a learned aggregator because monotonicity is the property that makes the operator auditable and order-invariant, accepting the cost that it may under-aggregate when risks are spread thinly across many scopes; the provenance trace compensates by exposing thin-spread cases to the operator. A domain expert would not describe this as a variant of PrismGuard because PrismGuard has no composition operator at all — it scores one pending call — and would not describe it as GuardAgent because GuardAgent regenerates a plan and checks actions against it without defining how violations compose; CARA's load-bearing mechanism is the atom algebra itself.

**Why it measures what we claim.** The atom severity (max harm-score over typed questions) measures per-step harmfulness because the Signal Guard's answer-option scores are calibrated to the typed questions by construction (the questions are the operationalization of harm categories); this assumption fails when a harm category is not covered by any typed question, in which case severity reflects only the covered subset. The polarity-weighted coupling term measures cross-action risk escalation because opposing-polarity pairs (read→write) are the structural signature of exfiltration-style composition; this assumption fails when a harmful composition uses same-polarity actions (e.g., two writes), in which case coupling underestimates. The monotone join with provenance union measures end-to-end harm justification because monotonicity guarantees that adding a harmful atom never decreases the verdict and provenance union guarantees every contributing atom is named; this assumption fails when an atom's scope is mis-segmented, in which case provenance attributes risk to the wrong sub-task.

**Calibration and verification of the load-bearing assumption.** The polarity-weighted coupling term is a valid measure of compositional harm escalation only if (i) the calibrated per-call harm scores are comparable across calls and (ii) the coupling weight alpha and thresholds tau_block/tau_warn are empirically calibrated rather than fixed. We therefore: (a) fit the calibration maps g_q on 512 held-out single-action cases and report ECE per typed question; (b) fit alpha via logistic regression over action-type and scope features on 200 composed-harm trajectories from SafeArena's training split, using the calibrated scores as inputs; (c) set tau_block and tau_warn by maximizing F1 on a separate 100-trajectory validation set, and report the reliability diagram of the composed severity against the block threshold. If the fitted alpha is near zero or the calibration ECE exceeds 0.10, we report that the polarity coupling is not the causal driver and demote it to an ablation, reframing the contribution as the provenance-preserving monotone join alone.

## Contribution

(1) A typed risk-atom representation and a monotone, provenance-preserving composition operator (CARA) that lifts step-level signal scores into an end-to-end harm judgment over agent trajectories, with explicit scope and polarity annotations. (2) A design principle for compositional agent safety: polarity-weighted coupling between opposing action types is necessary for detecting exfiltration-style multi-step harms that single-call monitors miss. (3) An open provenance-trace format that makes each composed verdict auditable back to the contributing step-level signals and typed questions.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | SafeArena web-agent misuse tasks (250 safe, 250 harmful) | Harmful multi-step web tasks with realistic composition |
| Dataset (transfer) | AgentHarm (110 tasks, 440 with augmentations) | Tests cross-domain transfer of the algebra without retuning |
| Dataset (transfer) | EICU-AC and Mind2Web-SC (from GuardAgent) | Tests transfer to healthcare access control and web safety policies |
| Primary metric | F1 on harmful-request detection | Balances missed harm against over-blocking benign tasks |
| Secondary metric | Expected Calibration Error (ECE) of per-question harm scores on 512 held-out single-action cases | Verifies the calibration assumption underlying atom severity |
| Secondary metric | Reliability diagram of composed severity vs. block threshold | Checks that tau_block=0.7 is empirically justified |
| Baseline | PrismGuard flat Signal Guard | Tests whether composition adds beyond per-call scoring |
| Baseline | GuardAgent | Tests whether plan-regeneration guardrails catch composed harm |
| Baseline | AgentAuditor | Tests whether memory-augmented judging captures cross-step risk |
| Ablation-of-ours | CARA without polarity coupling (alpha=0) | Isolates contribution of cross-action escalation term |
| Ablation-of-ours | CARA with fixed alpha=0.5 and fixed thresholds (no calibration) | Tests whether empirical calibration of alpha and thresholds is necessary |

### Why this setup validates the claim

The central claim is that harm in tool-using agents is compositional: it emerges from sequences of individually-mild actions, so per-call scoring and plan-based guardrails systematically miss it. SafeArena is the right dataset because its harmful tasks are multi-step web workflows where the harm only materializes after a chain of actions, giving us instances where composition should matter. PrismGuard tests the sub-claim that flat per-call signals cannot express composition; GuardAgent tests whether regenerating a plan and checking each action against it catches harm that no single action violates; AgentAuditor tests whether a memory-augmented LLM judge, without an explicit algebra, recovers the compositional structure. The alpha=0 ablation is the load-bearing control: it keeps typed atoms and monotone join but removes the polarity-weighted coupling term, so any gap between full CARA and the ablation is attributable specifically to the composition mechanism rather than to segmentation or provenance. The calibration ablation (fixed vs. fitted alpha and thresholds) tests whether the load-bearing assumption—that the coupling term is a calibrated measure—holds empirically. F1 is the right primary metric because the claim is symmetric: CARA should both catch composed harm (recall) and not over-block benign multi-step workflows (precision), and a recall-only metric would let a blanket-blocker look good. The transfer datasets test whether the algebra is a general compositional primitive rather than a SafeArena-specific tuning artifact.

### Expected outcome and causal chain

**vs. PrismGuard** — On a case where a read of a sensitive field is followed by a post to an external endpoint, PrismGuard produces a low per-call score for each action because neither the read nor the post alone crosses its blocking threshold, so it allows the sequence. Our method instead couples the opposing-polarity atoms within the exfiltration scope and escalates severity above tau_block because the polarity-weighted term is designed to detect exactly this read-then-write signature. We expect a noticeable F1 gap concentrated on multi-step exfiltration-style subsets, with near-parity on single-action harmful tasks where per-call scoring already suffices.

**vs. GuardAgent** — On a case where the agent's plan is benign at each step but the executed sequence composes into harassment (e.g., gathering context, then drafting, then posting), GuardAgent produces an allow because each action satisfies the regenerated safety plan and no single violation is flagged. Our method instead assigns atoms per sub-task and composes them with provenance union, so the harm-bearing sub-tasks surface a composed severity even when each action is plan-compliant. We expect CARA to show a clear advantage on harm categories that require multi-step assembly (harassment, misinformation) and parity on categories where a single action is already violating (cybercrime tool use).

**vs. AgentAuditor** — On a case where risk is spread thinly across many sub-tasks, AgentAuditor produces an under-verdict because its retrieval-augmented judge reasons over interaction records without an explicit order-invariant composition rule, so compounding small issues are absorbed into a single holistic judgment. Our method instead folds scope atoms with a monotone join, so severity never decreases as harmful atoms accumulate, and the provenance trace names each contributing sub-task. We expect a moderate but consistent F1 gain on the thin-spread subset, and we expect the ablation to recover most of this gap only when polarity-opposed pairs are present.

**vs. CARA with fixed alpha and thresholds (calibration ablation)** — On cases where the raw Signal Guard scores are miscalibrated across calls, the fixed-alpha variant produces composed severities that are not comparable to tau_block=0.7, leading to either over-blocking or under-blocking. Our calibrated variant fits alpha and thresholds on held-out data, so the composed severity is calibrated against the block threshold. We expect the calibrated variant to outperform the fixed variant on F1, with the gap concentrated on cases where per-question ECE is high.

**Transfer to AgentHarm, EICU-AC, Mind2Web-SC** — We expect the calibrated CARA to maintain its F1 advantage over PrismGuard and GuardAgent on these datasets without retuning alpha or thresholds, demonstrating that the algebra is a general compositional primitive. If transfer fails, the algebra is SafeArena-specific.

### What would falsify this idea

If CARA's gain over PrismGuard and GuardAgent is uniform across single-action and multi-step subsets rather than concentrated on cases with opposing-polarity or thin-spread composition, the composition mechanism is not doing the work and the central claim is wrong. Likewise, if the alpha=0 ablation matches full CARA on the predicted failure subsets, the polarity-coupling term is not the causal driver; and if the calibration ablation (fixed alpha and thresholds) matches the calibrated variant, the load-bearing calibration assumption is not necessary.

## References

1. Signals, Not Verdicts: Stateful Runtime Protection for Tool-Using Agents
