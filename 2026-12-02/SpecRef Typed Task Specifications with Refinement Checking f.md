# SpecRef: Typed Task Specifications with Refinement Checking for Closed-Loop Agent Environment Generation

## Motivation

Across the agent-RL literature, diagnostic signals are treated as downstream inputs rather than as objects whose fidelity must be certified: UTILITY (E1/E7) turns an explanation into reward shaping via a bi-level program with no executable-realization channel, and EnvOpt (E6/E11) replaces the reward channel with environment generation but, per its abstract, offers no proof that the generated environment preserves the behavioral pattern it was meant to realize. The structural root cause is that the map-to-environment step is an unverified natural-language-to-code translation, so a diagnosed pattern can be silently dropped, weakened, or over-constrained during realization and the training loop then optimizes against a target that no longer matches the diagnosis. This meta-level failure recurs wherever a diagnostic artifact is handed to a generative realization stage without an explicit fidelity obligation.

## Key Insight

If the diagnosed behavioral pattern is expressed in a typed specification language with a small operational semantics, then 'the realized environment preserves the pattern' becomes a decidable refinement obligation between two transition systems, so fidelity is certified by construction rather than asserted by the generator.

## Method

## SpecRef: Spec-Compile-Check Loop

**What it is.** SpecRef takes a behavioral-map pattern (a recurring failure/success trace extracted from the agent's rollouts) and produces (i) a typed task specification `S` in a small DSL, (ii) an executable environment `E` compiled from `S`, and (iii) a refinement certificate `S ⊑_π E` checked before any training step runs. The agent is then post-trained in `E`; the certificate is the machine-checkable channel from diagnosis to realization.

**Load-bearing assumption (stated explicitly).** The certificate `C` certifies that `E` preserves the *observable projection* of pattern `p` under the abstraction map `α` emitted by the compiler — not that `E` preserves `p` in full. `α` is valid when every `E`-step projects onto a legal `S`-step (a simulation relation for the DSL fragment), and `α` is expressive only for pattern predicates the DSL can observe. To keep this assumption auditable rather than silent, the compiler emits an **observability witness** `W` alongside `α`: a list of every pattern predicate in `p` and a boolean `in_scope` flag. Every obligation `o ∈ obligations(S)` is either (a) discharged under `α` and included in `C`, or (b) explicitly marked `out_of_scope` in `W` and excluded from `C`. The certificate therefore reads `S ⊑_π E` *restricted to in-scope obligations*, and the primary metric is stratified by `in_scope` vs. `out_of_scope` so the claim cannot be inflated by silent weakening.

**How it works.**

```pseudocode
INPUT: behavioral_map B, target model π, DSL signature Σ, pattern p ∈ B
OUTPUT: executable env E, refinement certificate C, observability witness W, post-trained π'

# Phase 1 — Pattern → typed spec (LLM proposer, schema-constrained)
S_raw ← LLM.propose_spec(p, Σ)            # must type-check against Σ
S     ← typecheck(S_raw, Σ)               # reject on type error; no free-text fallback

# Phase 2 — Spec → executable env (deterministic compiler, no LLM)
E, α, W ← compile(S)                      # S's operational semantics IS E's step();
                                          # α : State(E) → State(S); W lists in_scope flags

# Phase 3 — Refinement check (the proof obligation, restricted to in-scope)
# S is a transition system over typed states; E is a transition system over env states.
for each pattern obligation o ∈ obligations(S):
    if W[o].in_scope == false:
        C_o ← out_of_scope                 # excluded from C; reported in W
    else:
        C_o ← check_refinement(α, E, o, bound=k=10^4)  # bounded model check on E
C ← ∧_{o : in_scope} C_o
if ¬C: return (S, E, C, W)                # fail closed: no training

# Phase 4 — Post-train in certified env
π' ← PPO(π, E, reward=r_S, steps=N=10^6)  # reward read off S's objective
return (E, C, W, π')
```

Hyperparameters: spec type-check budget = full (no partial acceptance); refinement bound k = 10^4 transitions per obligation; PPO steps N = 10^6; pattern-to-spec samples = 1 (no best-of-n, because best-of-n would reintroduce an unverified selection channel).

**α-validity obligation (theorem-or-test).** For the DSL fragment used in the first experiment (ordering/safety only), `compile(S)` emits `α` by construction: each `E`-state carries a typed projection field, and `α` is the projection function. Validity is checked by a randomized differential test: sample 10^4 `E`-traces of length 50 from `compile(S)` for each `S` in the suite, project each step through `α`, and assert every projected step is a legal `S`-step; report the violation rate as a function of `k` (k ∈ {10^2, 10^3, 10^4}). A non-zero violation rate at any `k` falsifies α-validity for that fragment.

**Why this design.** We chose a *typed DSL with a deterministic compiler* over EnvOpt's free-form LLM environment generation because the latter leaves the map-to-environment step as an unverified translation, accepting the cost that the DSL can only express patterns whose semantics we have formalized (we restrict to safety, reachability, and bounded-liveness obligations). We chose *bounded model checking of a refinement relation* over sampling rollouts to estimate pattern preservation because sampling gives a statistical claim that a reviewer can always attack as under-powered, accepting the cost that the check is sound only up to bound k and may miss violations beyond k transitions. We chose *fail-closed rejection* (no training when C is false) over repairing the spec automatically because automatic repair reintroduces an unverified generative step, accepting the cost of lower yield per pattern. A domain expert would not describe this as 'EnvOpt + a type checker': the load-bearing object is the abstraction map α emitted by the compiler, which makes the refinement obligation a relation between two transition systems rather than a property of generated code, and that α is what EnvOpt's pipeline does not produce. The observability witness `W` makes the scope of α explicit so that a certificate cannot silently certify a weaker property than the diagnosis.

**Why it measures what we claim.** The refinement certificate `C` measures *realization fidelity* — the claim that the executable environment preserves the diagnosed pattern — because the named assumption is that the DSL's operational semantics is the ground truth of the pattern and that α is a valid abstraction (every E-step projects onto a legal S-step); this assumption fails when a pattern's intent depends on a quantity the DSL cannot observe (e.g., a latent agent belief), in which case C reflects only the observable projection and silently certifies a weaker property than intended — which is why `W` marks such obligations `out_of_scope` and excludes them from `C`. The type-check `typecheck(S_raw, Σ)` measures *spec well-formedness* because the assumption is that Σ's type discipline excludes semantically vacuous specs; it fails when a well-typed spec is trivially satisfiable (e.g., an all-permitting safety predicate), in which case the type check reflects syntactic conformance rather than meaningful constraint. The PPO reward `r_S` measures *progress toward the diagnosed target* because the assumption is that S's objective is a faithful encoding of the pattern's success condition; it fails when the pattern conflates correlation with causation in the original rollouts, in which case r_S rewards the correlate rather than the diagnosed behavior. The pattern-preservation rate measures *realization fidelity* because the assumption A is that rollout reproduction of the diagnosed trace implies the environment's transition structure preserves the pattern's obligations (not merely its sampled paths); A fails when a rare violating transition is never sampled by the preservation rollouts, in which case the metric reflects sampled-path agreement rather than structural preservation — so the metric is paired with a structural BMC check over the trained env's `step()` against the same obligations.

## Contribution

['A typed task-specification DSL with a deterministic compiler and a compiler-emitted abstraction map, turning behavioral-map patterns into executable environments whose pattern preservation is a checkable refinement obligation.', 'A fail-closed spec-compile-check loop for agent post-training in which no training run begins unless the compiled environment refines its specification, replacing statistical preservation claims with a bounded-model-checking certificate.', 'An empirical design principle for closed-loop environment generation: refinement certificates expose which diagnosed patterns are inexpressible in the DSL, giving a measurable boundary on what closed-loop realization can certify.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Synthetic-but-labeled pattern suite (Phase 1): 200 patterns constructed by design with ground-truth pattern identity, restricted to ordering/safety DSL fragment; real tool-use rollout corpus deferred to Phase 2 | Ground-truth pattern identity constructed by design; scopes first experiment to one DSL fragment |
| Primary metric | Pattern-preservation rate, stratified by `in_scope` vs. `out_of_scope` obligations (from witness `W`): certified envs reproducing diagnosed failure/success under rollouts, paired with structural BMC over trained env's `step()` against the same obligations | Directly measures realization fidelity; stratification prevents silent weakening; BMC avoids sampling proxy |
| Secondary metric | Coverage/yield: fraction of patterns whose obligations are all `in_scope` and discharged (yield), reported as a yield-vs-preservation tradeoff curve | Quantifies what fraction of patterns the certified subset covers |
| Baseline | EnvOpt (free-form LLM environment generation) | Tests whether unverified translation loses pattern fidelity |
| Baseline | EnvOpt + post-hoc sampling check | Tests whether statistical checking substitutes for refinement proof |
| Baseline | Spec-only (no refinement certificate, train anyway) | Tests whether the certificate itself carries the guarantee |
| Ablation-of-ours | SpecRef with α stripped (compile-only, no abstraction map) | Isolates the load-bearing abstraction-map mechanism |
| Ablation-of-ours | SpecRef with α corrupted (inject a subtly invalid α: swap two projection fields) | Tests soundness of α, not mere presence |

### Why this setup validates the claim

The central claim is that a machine-checkable refinement certificate `S ⊑_π E` is what makes the diagnosis-to-realization channel faithful, and that the abstraction map α is the load-bearing piece. The design isolates this by holding the pattern source, the DSL signature, and the post-training budget fixed while varying only the verification channel. EnvOpt tests the sub-claim that free-form generation leaves an unverified translation gap; EnvOpt + post-hoc sampling tests the sub-claim that statistical preservation checks are weaker than a bounded refinement proof; spec-only (train without certificate) tests whether the certificate, not merely the typed spec, is what carries fidelity. The α-stripped ablation is the decisive control: if removing α collapses performance to EnvOpt levels, the abstraction map is confirmed as the mechanism rather than the DSL or the compiler alone. The α-corrupted ablation tests whether a *valid* α is required, not merely a present one: if a subtly invalid α still passes the certificate and yields high preservation, the certificate is vacuous. Pattern-preservation rate is the right primary metric because it detects exactly the predicted effect — environments that pass the certificate should reproduce the diagnosed pattern at a markedly higher rate than environments that merely type-check or pass sampling — and this metric is measurable independently of downstream PPO returns, so a gain cannot be attributed to training luck. Stratifying by `in_scope` vs. `out_of_scope` and pairing with a structural BMC check ensures the metric is not itself a sampling proxy and that the claim is not inflated by silent weakening. The synthetic-but-labeled suite with ground-truth pattern identity makes the preservation rate directly checkable; the real rollout corpus is deferred to Phase 2 to keep the first experiment scoped to the ordering/safety fragment.

### Expected outcome and causal chain

**vs. EnvOpt** — On a case where a diagnosed pattern hinges on a subtle ordering constraint (e.g., a tool must be queried before a state mutation), EnvOpt's free-form generator produces an environment whose step() silently reorders or omits that constraint because nothing forces the generated code to preserve the pattern's transition semantics. Our method instead compiles the ordering constraint into S's operational semantics and checks `α` against E, rejecting the environment if the constraint is violated within bound k, so we expect a large gap in pattern-preservation rate concentrated on ordering-sensitive patterns and near-parity on patterns whose semantics are trivially expressible.

**vs. EnvOpt + post-hoc sampling check** — On a case where the pattern violation is rare (a low-probability transition reachable only under specific action sequences), the sampling baseline certifies the environment because its rollouts never hit the violating transition, and it then trains on a mis-specified environment. Our method instead performs bounded model checking over the abstraction map, which explores the transition structure rather than sampling paths, so we expect the sampling baseline to show a pattern-preservation gap that widens as the violation probability decreases, while our method stays flat — a divergence observable by stratifying patterns by violation rarity.

**vs. Spec-only (no certificate)** — On a case where a well-typed spec is trivially satisfiable (an all-permitting safety predicate), the spec-only baseline trains on an environment that imposes no real constraint, because type-checking confirms syntax but not that the environment enforces the pattern. Our method's refinement check fails closed on such a spec because the obligation `o` is not preserved by E under α, so no training occurs and the pattern is either repaired upstream or dropped, yielding a higher preservation rate among the environments we do train on and a lower yield — a tradeoff visible as higher preservation rate at lower coverage.

**vs. SpecRef with α stripped** — If the α-stripped ablation matches full SpecRef on pattern-preservation rate, the abstraction map is not the load-bearing mechanism and the claim reduces to 'a type checker helps.' We expect the stripped version to match on trivially-expressible patterns but to collapse to EnvOpt levels on ordering-sensitive patterns, confirming α as the mechanism.

**vs. SpecRef with α corrupted** — If a subtly invalid α (swapped projection fields) still passes the certificate and yields high preservation, the certificate is vacuous and α-validity is not enforced. We expect the corrupted version to fail the randomized differential test (non-zero violation rate at k=10^4) and to show a preservation gap on patterns whose obligations depend on the swapped fields, confirming that α-validity, not mere presence, is required.

### What would falsify this idea

If the α-stripped ablation matches full SpecRef on pattern-preservation rate, the abstraction map is not the load-bearing mechanism and the claim reduces to 'a type checker helps.' If gains are uniform across ordering-sensitive and trivially-expressible patterns rather than concentrated where the predicted unverified-translation failure occurs, the certificate is not doing the causal work we attribute to it. If the α-corrupted ablation passes the certificate and preserves patterns at full-SpecRef levels, the certificate is vacuous and α-validity is not enforced.

## References

1. EnvOpt: Closed-Loop Environment Optimization for Agent Post-Training
