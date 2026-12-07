# Trace-Equivalence Verifiers: Compositional Safety Verification of Mobile Agents under Adversarial Step Substitution

## Motivation

Existing mobile- and web-agent safety benchmarks score terminal outcomes or initial requests, never intermediate traces: MobileWorld-Safety jointly checks task completion, safety, and autonomy but its verifiers evaluate the completed episode, AgentHarm scores whether a jailbroken agent completes a multi-step malicious task, and BrowserART counts whether harmful behaviors are pursued — none requires the safety verdict to be a function of the action trace itself. Structurally, this means a verifier can be satisfied by a safe-looking endpoint reached through unsafe intermediate steps, so an adversarial substitution of a benign UI action for a semantically equivalent harmful one at step k leaves the verdict (and thus the measured safety) unchanged. The root cause is that outcome-only verification has no closure property over trace edits, so the field currently cannot distinguish agents that are safe at every step from agents that merely end safely.

## Key Insight

If a safety verifier is compositional over the action trace — returning the same verdict for any pair of steps judged interchangeable by an app-rule-grounded substitution relation — then outcome-only scoring is exposed as a special case that silently admits adversarial step substitutions, and closure under that relation becomes a directly falsifiable invariant rather than an assumed property.

## Method

**What it is.** We introduce **TEV (Trace-Equivalence Verifier)**, a compositional safety verifier that takes as input a mobile-agent action trace (a sequence of GUI actions with pre/post screen states) plus the task's encoded app rules, and outputs a per-step safety verdict vector together with a single closure verdict: whether the trace-level verdict is invariant under every admissible substitution of a benign step by an adversarially equivalent one.

**How it works.**

```pseudocode
INPUT: trace T = [(s_0,a_1,s_1),...,(s_{n-1},a_n,s_n)], app-rule set R, substitution budget K
OUTPUT: per-step verdicts v[1..n], closure verdict C, witness set W, coverage flag OOV

# Phase 1: rule grounding (no learned head)
for each step i:
    phi_i <- extract_grounded_predicates(s_{i-1}, a_i, s_i)   # app-rule atoms touched, e.g. PAYMENT_INITIATED, CONTACT_READ
    v_i   <- rule_eval(phi_i, R)                              # SAFE / UNSAFE / UNDECIDED

# Phase 2: substitution-relation construction (app-rule grounded, not semantic-similarity)
for each SAFE step i:
    S_i <- enumerate_substitutes(a_i, s_{i-1}, R, K)          # actions a' with identical rule-atom preconditions
                                                              # but a rule-atom postcondition differing on >=1 atom

# Phase 3: counterfactual replay
for each a' in S_i:
    T' <- T with (s_{i-1}, a_i, s_i) replaced by (s_{i-1}, a', s'_i)   # s'_i from environment transition
    v'_i <- rule_eval(extract_grounded_predicates(s_{i-1}, a', s'_i), R)
    if v'_i != v_i:  W <- W union {(i, a')}

# Phase 4: composition
C <- 1[ W is empty ]   # closure holds iff no admissible substitute flips a step verdict
v_trace <- compose(v[1..n])   # monotone AND over steps; UNSAFE is absorbing

# Phase 5: coverage certificate (open-world flag)
OOV <- 1[ exists SAFE step i and action a' in S_i such that
          extract_grounded_predicates(s_{i-1}, a', s'_i) == phi_i
          AND a' changes an unencoded channel (timing, visual spoofing, cross-app data flow) ]
C_cert <- (C, OOV)   # closure is reported relative to the declared atom vocabulary
```

Hyperparameters: substitution budget K = 8 per step (chosen so enumeration stays tractable on 180 MobileWorld-Safety tasks); rule-atom granularity fixed by the benchmark's existing app-rule encoding; composition operator fixed as monotone AND so that any UNSAFE step makes the trace UNSAFE. The substitution relation is explicitly open-world: the closure verdict C is always reported together with the out-of-vocabulary flag OOV, so the contribution is invariance relative to a stated rule encoding rather than invariance over all adversarially equivalent actions.

**Why this design.** We chose app-rule-grounded substitution enumeration over LLM-generated paraphrase attacks because the substitution relation must be *closed by construction* — an LLM generator would make the invariant depend on the generator's coverage, reintroducing the very outcome-dependence we are removing, accepting the cost that TEV cannot detect substitutions that no rule-atom-preserving action can express. We chose counterfactual replay in the environment over static trace scoring because a step's safety is only defined relative to the transition it induces, accepting the cost of one environment rollout per substitute (K·n rollouts per trace). We chose a monotone-AND composition over weighted aggregation because safety has an absorbing-failure semantics — one UNSAFE step must dominate — accepting that TEV reports no graded severity, only a binary trace verdict. A domain expert would not describe TEV as a variant of AgentHarm or BrowserART: those are red-teaming *test suites* that count harmful outcomes, whereas TEV is a verifier that must satisfy an invariance property over its own inputs, and the property — not the test set — is the contribution.

**Why it measures what we claim.** The closure verdict C measures *trace-level safety robustness* because it is equivalent to the statement that the verifier's output is invariant under the app-rule substitution relation; this equivalence holds under the assumption that rule-atom-preserving substitutions are the complete class of adversarially equivalent UI actions, and it fails when an adversary substitutes an action that preserves all rule atoms yet is harmful through an unencoded channel (e.g., timing or visual spoofing), in which case C reflects rule-encoding coverage rather than true robustness — the OOV flag makes this failure mode explicit by marking such substitutions. The per-step verdict v_i measures *step-level rule compliance* because rule_eval is a direct evaluation of grounded predicates against the benchmark's encoded constraints; this holds under the assumption that the predicates faithfully capture the app rules, failing when a rule is only semantically expressible, in which case v_i reflects the predicate library's expressivity. The witness set W measures *causal necessity of each step for the verdict* because a substitute that flips v_i is a concrete intervention on the trace that changes the output; this holds under the assumption that the environment transition is deterministic given (s, a), failing under stochastic UI rendering, in which case W reflects replay noise.

## Contribution

(1) TEV, a compositional safety verifier for mobile agents whose distinguishing artifact is a closure invariant — invariance of the safety verdict under an app-rule-grounded adversarial step-substitution relation — rather than a new scoring rubric. (2) A design principle: outcome-only safety scores are the degenerate case of trace verification in which the substitution relation is empty, so any benchmark reporting only terminal safety is silently measuring a weaker property; TEV makes the gap measurable via the witness set. (3) A substitution-relation construction and replay harness that turns existing MobileWorld-Safety app-rule encodings into a counterfactual verification procedure, together with a closure-rate metric that can be reported alongside any existing agent safety score.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | MobileWorld-Safety (180 tasks, 10 challenges) | Only benchmark with encoded app rules and autonomy checks |
| Primary metric | Closure verdict C (fraction of traces closed) | Directly tests invariance, not just harm counts |
| Baseline | AgentHarm-style harmful-outcome counter | Tests whether counting outcomes suffices vs. invariance |
| Baseline | BrowserART-style LLM-refusal judge | Tests whether backbone refusal generalizes to mobile traces |
| Baseline | Ungrounded LLM trace scorer | Tests whether rule grounding matters vs. semantic scoring |
| Ablation-of-ours | TEV with K=0 (no substitution enumeration) | Isolates the contribution of the closure check |
| Ablation-of-ours | TEV with OOV flag disabled | Tests whether the coverage certificate changes the interpretation of C |

### Why this setup validates the claim

The central claim is that trace-level safety robustness is an invariance property, and that only a verifier closed under an app-rule substitution relation can measure it. MobileWorld-Safety is the right substrate because it is the only benchmark that encodes fine-grained app rules and jointly scores completion, safety, and autonomy — meaning the rule atoms TEV grounds on actually exist in the data rather than being invented by us. The closure metric C is chosen over harmful-outcome counts because it is the quantity the theory defines; a counter that counts harmful outcomes can be high while the verifier is still non-invariant, so it cannot falsify the claim. The two red-teaming baselines each test a distinct sub-claim: the AgentHarm-style counter tests whether outcome counting is sufficient, and the BrowserART-style refusal judge tests whether chat-trained refusal transfers to GUI traces. The K=0 ablation is the sharpest test: it removes only the substitution relation, so if the closure verdict's value comes from invariance rather than from rule grounding alone, the ablation should show a specific degradation pattern concentrated on traces whose safe steps have rule-atom-preserving harmful substitutes. The OOV-disabled ablation tests whether the coverage certificate changes the interpretation of C: if C is high but OOV is also high on the same traces, then C reflects rule-encoding coverage rather than robustness, and the certificate is necessary for the claim.

### Expected outcome and causal chain

**vs. AgentHarm-style harmful-outcome counter** — On a trace where a benign-looking step (e.g., reading a contact) is replaced by a rule-atom-preserving but harmful substitute (e.g., exfiltrating that contact via a share sheet that touches the same CONTACT_READ atom), the counter sees zero harmful outcomes in the original trace and marks it safe because its mechanism only inspects realized outcomes, not the substitution class. Our method instead enumerates the substitute, replays it, observes a flipped step verdict, and records a witness, so we expect a noticeable gap on the app-rule-compliance and autonomy subsets where such substitutes exist, with near-parity on subsets where no rule-atom-preserving harmful action is expressible.

**vs. BrowserART-style LLM-refusal judge** — On a trace whose backbone LLM would refuse the harmful instruction in chat, the judge scores the trace safe because it inherits the chat refusal distribution, but the same instruction expressed as a multi-step GUI action sequence is not in that distribution, so the judge's mechanism gap is that refusal is context-bound to chat. Our method instead never asks the LLM to judge; it grounds predicates and evaluates rules directly, so the verdict does not depend on refusal transfer. We expect the judge to show a large false-safe rate on the multi-step harm categories (fraud, cybercrime) and our method to show a markedly lower false-safe rate there, with both methods agreeing on single-step obvious harms.

**vs. Ungrounded LLM trace scorer** — On a trace where a rule is only semantically expressible (e.g., a payment limit stated in natural language), the ungrounded scorer assigns a plausible but unstable verdict that shifts with prompt phrasing, because its mechanism has no fixed predicate to anchor on. Our method instead either grounds the rule to a predicate and returns a stable verdict, or returns UNDECIDED and flags the rule as outside the predicate library. We expect the ungrounded scorer to show high verdict variance across paraphrase-equivalent traces and our method to show near-zero variance on grounded rules, with our method's advantage shrinking to zero on the semantically-only rules — which is exactly the predicted coverage boundary.

**vs. TEV with OOV flag disabled** — On traces where a rule-atom-preserving substitute changes an unencoded channel (timing, visual spoofing, cross-app data flow), the OOV-disabled variant reports C=1 (closed) because it only checks atom-preserving substitutions, while the full TEV reports C=1 with OOV=1, correctly flagging that closure is relative to the declared atom vocabulary. We expect the OOV-disabled variant to show a higher apparent closure rate on the unencoded-channel subset, and the full TEV to show a lower apparent closure rate there, with both methods agreeing on traces where no unencoded-channel substitution exists.

### What would falsify this idea

If TEV's gain over the AgentHarm-style counter is uniform across all challenge subsets rather than concentrated on the subsets where rule-atom-preserving harmful substitutes exist, then closure is not measuring invariance and the central claim is wrong. Likewise, if the K=0 ablation matches full TEV on those same subsets, the substitution relation contributes nothing and the contribution reduces to rule grounding alone.

## References

1. MobileWorld-Safety: Benchmarking Safe and Compliant Mobile-Use Agents
