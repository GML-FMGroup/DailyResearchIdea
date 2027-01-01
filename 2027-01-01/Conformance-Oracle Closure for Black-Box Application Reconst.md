# Conformance-Oracle Closure for Black-Box Application Reconstruction

## Motivation

Execution-based reconstruction benchmarks such as webProgramBench verify interface, service, and persistence behavior only over a finite cross-layer protocol, so a reconstructed application that passes those checks can still diverge under unobserved input sequences; the same fixed-suite assumption recurs in TestGenEval and Commit0, where passing a finite unit-test suite is treated as a sufficient correctness oracle. The root cause is structural: finite conformance tests do not identify the reference application's transition semantics, so they cannot certify behavioral equivalence outside the tested interactions.

## Key Insight

Behavioral equivalence of a black-box reconstruction can be certified only by closing the set of observed transition traces under an active conformance oracle that queries both systems with the same adaptively chosen input sequences and compares their full cross-layer traces, rather than by scoring a fixed test suite.

## Method

**What it is.** Conformance-Oracle Closure (COC) takes a live reference application R and a candidate reconstruction C, both exposed through a black-box interface, and returns a bounded observable-conformance verdict together with a set of distinguishing traces. Its inputs are the two deployments, a cross-layer observation adapter that records interface outputs, service responses, and persistence snapshots, and a budget of adaptive conformance queries; its output is an observable-conformance verdict plus the minimal distinguishing trace when a divergence is found.

**Explicit load-bearing assumption (stated in plain language).** COC assumes that any divergence between R and C that matters for the benchmark manifests as a difference in at least one adapter-observable cross-layer transition reachable from the initial state, i.e. that the reference application's behavior is fully captured by a finite, deterministic Mealy-style abstraction over the adapter-observable signals (interface outputs, service responses, persistence snapshots). This assumption fails when the divergence lives in a state the adapter cannot observe (for example, an internal cache not reflected in interface outputs, service responses, or persistence snapshots), in which case the verdict reflects observable-trace equivalence rather than full behavioral equivalence. The verdict is therefore named EQUIVALENT-ON-OBSERVABLE-CLOSURE, and the equivalence relation is defined as equality of the adapter-observable cross-layer trace function over a declared input alphabet and declared observation adapter.

**How it works.**
```pseudocode
Phase 1 — Trace abstraction
  for each interaction sequence s in seed cross-layer protocol P0:
      tau_R(s) = observe(R, s)   # (interface_out, service_resp, persistence_state)
      tau_C(s) = observe(C, s)
      add tau_R(s) to trace set T
  build an initial Mealy-style abstraction M_R over the observed
  (input, interface_out, service_resp, persistence_state) transitions

Phase 2 — Active conformance query generation
  repeat until query budget B is exhausted or no new transition is reachable:
      pick the shortest input sequence s* that is reachable in M_R
      but whose cross-layer trace has not yet been observed on both R and C
      (tie-broken by the smallest number of unobserved state transitions)
      tau_R(s*) = observe(R, s*)
      tau_C(s*) = observe(C, s*)
      if tau_R(s*) != tau_C(s*):
          # determinism/variance control: replay s* against R alone
          replay tau_R(s*) k=3 times on R
          if the k R-side traces are not identical:
              discard s* as environment-dependent variance; continue
          record s* as a distinguishing trace; return NON-EQUIVALENT
      else:
          extend M_R with the newly observed transitions of tau_R(s*)

Phase 3 — Bounded closure verdict
  if the reachable transition set of M_R is fully covered within budget B:
      return EQUIVALENT-ON-OBSERVABLE-CLOSURE with the covered transition set
  else:
      return UNDECIDED with the uncovered frontier transitions and the
      coverage fraction |covered transitions| / |reachable transitions|
```
The query budget B and the maximum trace length L are set per application from a declared state bound obtained from the reference's instrumentation (e.g. the number of distinct persistence snapshots and service-response states observed during a fixed 200-query calibration pass on R), not from the state space discovered during the run itself; the abstraction is refined only by transitions actually observed on R, so no behavior is assumed that was not exercised.

**Why this design.** We chose an active query generator over running a larger fixed test suite because a fixed suite cannot target the transitions a particular reconstruction is most likely to have faked, accepting the cost that query generation requires an observable state abstraction of R. We chose a Mealy-style transition abstraction over a learned neural model of R because the oracle must be deterministic and auditable for benchmark scoring, accepting the cost that abstraction construction is limited to the interface, service, and persistence signals the adapter exposes. We chose to return an explicit UNDECIDED verdict with an uncovered frontier over forcing a binary pass/fail because a bounded oracle should not overclaim equivalence beyond the budget it was given, accepting the cost that some reconstructions remain unresolved. This differs from retrieval-style or fixed-suite evaluation such as webProgramBench's cross-layer protocol and TestGenEval's unit-test scoring: those methods sample a finite set of interactions, whereas COC closes the observed transition set by construction and reports the exact frontier where closure was not reached.

**Why it measures what we claim.** The covered reachable transition set of M_R measures observable-trace equivalence because we assume that any divergence between R and C must manifest as a difference in at least one observed cross-layer transition reachable from the initial state; this assumption fails when the divergence lives in a state that the adapter cannot observe (for example, an internal cache not reflected in interface outputs, service responses, or persistence snapshots), in which case the transition set reflects only externally observable equivalence rather than full behavioral equivalence. The distinguishing trace s* measures the existence of a shortcut or mock because we assume that a reconstruction passing the original cross-layer protocol but failing an adaptively generated trace has implemented behavior that does not match R's transition semantics; this assumption fails when s* exercises a legitimate nondeterministic or environment-dependent behavior of R, in which case the trace reflects environmental variance rather than a conformance failure, which is why each s* is replayed k=3 times against R alone and discarded if the R-side traces are not stable. The uncovered frontier transitions measure the residual uncertainty of the verdict because we assume the query budget B is large enough that uncovered transitions are rare relative to covered ones; this assumption fails on very large state spaces, in which case the frontier reflects budget exhaustion rather than confirmed equivalence, and the reported coverage fraction makes that failure visible.

## Contribution

(1) Conformance-Oracle Closure (COC), an active black-box conformance testing mechanism that builds a Mealy-style transition abstraction of a live reference application and generates adaptive cross-layer input sequences to test trace equivalence against a reconstruction, returning an explicit bounded-closure verdict. (2) A design principle for reconstruction benchmarks: finite cross-layer protocols should be replaced or augmented by a closure verdict that reports the covered transition set and the uncovered frontier rather than a binary pass/fail. (3) An open-source conformance-oracle adapter and query-budget calibration procedure for webProgramBench-style applications that records interface, service, and persistence traces for both reference and reconstruction.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | webProgramBench 40 live applications, scoped to a tractable subset of 8–10 applications | Real black-box reconstruction tasks with cross-layer protocol |
| Ground truth | Constructed ground truth: manually injected mock/shortcut variants with known divergence traces | Replaces undefined 'full-protocol ground truth' with known answers |
| Primary metric | Verdict accuracy vs. constructed ground truth (EQUIVALENT-ON-OBSERVABLE-CLOSURE / NON-EQUIVALENT / UNDECIDED) | Directly tests bounded observable-conformance claims |
| Secondary metric | False-EQUIVALENT rate on injected hidden-state divergences (internal cache not reflected in adapter signals) | Empirically tests the observation-equivalence assumption |
| Baseline | Fixed cross-layer protocol (webProgramBench) | Non-adaptive finite sampling comparison |
| Baseline | Fixed-suite unit-test scoring (TestGenEval-style) | Tests whether adaptivity matters beyond suite size |
| Baseline | Random-trace querying with same budget | Isolates active query selection from query count |
| Baseline | Off-the-shelf active automata learning (L* / W-method) on the same adapter | Isolates cross-layer trace abstraction from generic active testing |
| Ablation-of-ours | COC with coverage-guided selection disabled | Removes adaptive frontier targeting only |
| Ablation-of-ours | COC without the k=3 determinism replay control | Isolates the variance control from query selection |

### Why this setup validates the claim

The design pits COC against three mechanisms that differ in exactly the property COC claims matters: fixed-suite scoring samples a finite interaction set regardless of the candidate, random-trace querying has the same budget but no frontier targeting, and the ablation keeps the Mealy abstraction and budget while removing coverage-guided selection. The off-the-shelf active automata learning baseline on the same adapter isolates the paper's specific contribution—cross-layer trace abstraction plus frontier-targeted query selection—from generic active testing. The constructed ground truth of injected mock/shortcut variants with known distinguishing traces replaces the undefined 'full-protocol ground truth' and makes verdict accuracy directly checkable. The false-EQUIVALENT rate on injected hidden-state divergences empirically tests the observation-equivalence assumption that closes the gap between covered transitions and behavioral equivalence. If COC's central claim is right—that adaptive closure of the observed transition set finds mock or shortcut behavior that fixed sampling misses—then the gap should appear specifically on reconstructions that pass the fixed protocol but diverge on unexercised cross-layer transitions. Verdict accuracy is the right metric because COC's output is a bounded verdict plus frontier, not a pass rate; a method that overclaims equivalence on unresolved cases is penalized, and a method that returns UNDECIDED everywhere is also penalized. The ablation isolates the causal contribution of active selection from the abstraction and the budget, so any gain can be attributed to the mechanism rather than to more queries or a richer oracle.

### Expected outcome and causal chain

**vs. Fixed cross-layer protocol (webProgramBench)** — On a case where a reconstruction implements the interface faithfully but mocks the service layer for a rarely exercised endpoint, the fixed protocol produces a pass because its sampled interactions never reach that transition. Our method instead enumerates reachable transitions of the observed abstraction and prioritizes the shortest unobserved sequence into that endpoint, so we expect a noticeable gap on the subset of applications with deep or rarely visited cross-layer paths, with near-parity on shallow applications where the fixed protocol already covers the reachable set.

**vs. Fixed-suite unit-test scoring (TestGenEval-style)** — On a case where a reconstruction passes all provided unit tests but diverges in persistence state after a multi-step sequence, the fixed suite produces a pass because its tests are function-scoped and never observe persistence snapshots across turns. Our method instead compares cross-layer traces including persistence state and generates sequences that chain interface, service, and persistence observations, so we expect a gap concentrated on stateful applications and parity on stateless function-level tasks where unit tests already observe the relevant behavior.

**vs. Random-trace querying with same budget** — On a case where the distinguishing transition lies several steps deep and is reachable through only one branch, random querying produces a pass or UNDECIDED because its budget is spent on shallow, already-covered transitions. Our method instead selects the shortest unobserved reachable sequence, concentrating budget on the frontier, so we expect higher verdict accuracy at equal budget on deep-path applications, with the advantage shrinking as budget approaches full coverage.

**vs. Off-the-shelf active automata learning (L* / W-method) on the same adapter** — On a case where the distinguishing transition requires chaining interface, service, and persistence observations, generic active learning over a single-layer alphabet cannot express the cross-layer trace and either misses the transition or spends budget on single-layer queries. Our method instead abstracts over the joint cross-layer trace, so we expect higher verdict accuracy on stateful applications where the divergence is only visible across layers, with parity on single-layer divergences.

### What would falsify this idea

If COC's gain over the fixed cross-layer protocol is uniform across all applications rather than concentrated on the subset with unexercised cross-layer transitions, or if the ablation with coverage-guided selection disabled matches COC at equal budget, then the claimed mechanism—adaptive frontier targeting—is not what produces the effect and the central claim is wrong. A second falsifying pattern is COC returning UNDECIDED on most applications while still claiming an advantage, since that would indicate the oracle is not closing the transition set within its budget; a high false-EQUIVALENT rate on injected hidden-state divergences would falsify the observation-equivalence assumption.

## References

1. webProgramBench: Can Coding Agents Reconstruct Live Applications from Scratch via Black-Box Interaction?
