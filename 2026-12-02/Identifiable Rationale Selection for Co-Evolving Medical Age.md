# Identifiable Rationale Selection for Co-Evolving Medical Agent Harnesses

## Motivation

Both Sage-Med-Harness and DoctorRAG refine an agent's clinical reasoning using feedback signals — evaluator trial-run reviews and multi-agent textual gradients, respectively — but neither models which latent rationales are actually distinguishable from the observed refinement trajectory. Sage-Med-Harness's composer accepts any configuration whose trial runs pass evaluator review, and DoctorRAG's Med-TextGrad pushes outputs toward retrieved knowledge and patient query without checking whether the gradient uniquely pins the reasoning it claims to have corrected, so two clinically divergent rationales can produce identical refinement histories and both get certified. The structural root cause is that the feedback signal is treated as a scalar pass/fail rather than as an observation channel whose resolving power over the hidden rationale can be measured and strengthened.

## Key Insight

A refinement trajectory is an observation channel over the latent clinical rationale, and requiring the harness to select only configurations whose rationale is isolated by that channel (no observationally equivalent alternative survives) converts pass/fail evaluator review into a rationale-identifying experiment rather than a plausibility check.

## Method

**What it is.** IDRA (IDentifiable Rationale Assembly) wraps Sage-Med-Harness's composer–evaluator loop with an identifiability filter. Inputs: a medical task query `q`, the component relation graph `G`, and a candidate configuration `c` assembled by the composer. Output: either a certified configuration `c*` or a set of *discriminating probes* `P` that the composer must run before certification. The certified object is the pair `(c*, P*)` where `P*` is the minimal probe set that separates `c*`'s rationale from all observationally equivalent alternatives.

**Load-bearing assumption (stated explicitly).** IDRA certifies a configuration only when the observed refinement trajectory — the ordered component-invocation vector plus tool-output deltas — is a faithful, sufficient proxy for the latent clinical rationale: two rationales whose signature distance falls below `tau` are treated as observationally equivalent, and two above `tau` as distinguishable. This is an assumption, not a theorem; it fails when two clinically divergent rationales invoke the same components in the same order and produce the same tool outputs while differing in the interpretation of intermediate outputs. The calibration and verification story below (steps 5b and 6b) is designed to test this assumption on held-out annotated rationales rather than assert it.

**How it works.**

```pseudocode
IDRA(q, G, composer, evaluator, K=8, tau=0.15, m=3, n_rep=5, margin=1.0):
  1. c0 = composer.assemble(q, G)                    # inherited from Sage-Med-Harness
  2. R  = enumerate_rationales(c0, K)                # K candidate clinical rationales
                                                     #   consistent with c0's components
  3. T0 = evaluator.trial_trace(c0, q, n_rep=n_rep)  # n_rep=5 repeated stochastic runs
  4. for each r in R:
       Tr[r] = simulate_trace(c0, q, rationale=r, n_rep=n_rep)
                                                     # counterfactual trajectory, n_rep runs
  5. Sig = signature(T0, Tr[1..K])                   # per-step component-invocation
                                                     #   + tool-output deltas, vectorized
  5b. calibrate_tau(Sig, held_out_annotated_rationales)
                                                     # set tau to the value maximizing
                                                     #   separation of annotated-distinct
                                                     #   vs. paraphrase pairs (see below)
  6. equiv = { r in R : ||Sig[r] - Sig[0]||_1 < tau }
  6b. likelihood_ratio_check(equiv, T0, Tr, margin)
                                                     # estimate P(trace | rationale) from
                                                     #   n_rep runs; certify only if
                                                     #   LR(best, second-best) > margin
  7. if |equiv| <= 1 and LR > margin: return (c0, empty)
  8. P = greedy_probe_select(equiv, G, budget=m)     # choose m components whose
                                                     #   invocation maximally separates
                                                     #   equiv under the relation graph
  9. T' = evaluator.trial_trace(c0 with probes P, q, n_rep=n_rep)
 10. equiv' = { r in equiv : ||Sig'[r] - Sig'[0]||_1 < tau }
 11. if |equiv'| <= 1 and LR' > margin: return (c0 with P, P)
 12. else: c0 = composer.revise(c0, P, G); goto 2    # feedback to composer, max 3 rounds
```

`simulate_trace` re-runs the configuration with the rationale's component-selection prior substituted; `signature` records the ordered component-invocation vector and tool-output deltas. `tau=0.15` is the L1 equivalence threshold on normalized signature distance, `K=8` the rationale enumeration width, `m=3` the probe budget per round, `n_rep=5` the number of repeated stochastic trial runs used to estimate `P(trace | rationale)`, and `margin=1.0` the minimum likelihood ratio required for certification.

**Why this design.** We chose to *enumerate and simulate* K alternative rationales rather than fit a learned identifiability head, because a learned head would assert separability the data may not contain (the exact failure the anti-pattern warns about) whereas simulation produces the counterfactual trajectories that define separability, accepting the cost that K is finite and the enumeration is heuristic. We chose a *greedy probe selection over the relation graph* rather than random additional trial runs, because the graph encodes which components' invocation actually changes the signature, accepting the cost that graph links may be stale and probes may be suboptimal. We chose to *feed non-identifiability back to the composer as a revision signal* rather than reject outright, because rejection would discard configurations whose rationale is recoverable with one more probe, accepting the cost of up to 3 revision rounds. We chose to *estimate the observation channel from repeated stochastic runs* (`n_rep=5`) and to gate certification on a likelihood ratio rather than on the L1 distance alone, because the L1 distance is an uncalibrated scalar and the likelihood ratio is an empirically estimated discriminability measure; this accepts the cost of 5× trial-run compute per configuration. This is not a variant of DoctorRAG's Med-TextGrad: Med-TextGrad optimizes output adherence to retrieved knowledge and patient query via textual gradients, whereas IDRA optimizes the *resolving power of the observation channel* over the rationale and never touches output text — an expert would not describe one as a variant of the other because the optimization target and the object being certified differ.

**Why it measures what we claim.** The signature distance `||Sig[r]-Sig[0]||_1` measures *rationale distinguishability* because the assumption is that a rationale is behaviorally identified exactly when its component-invocation and tool-output signature differs from alternatives under the same query; this assumption fails when two rationales invoke the same components in the same order but differ in the clinical interpretation of intermediate tool outputs, in which case the metric reflects invocation-pattern equivalence rather than interpretive equivalence. The likelihood ratio `LR(best, second-best)` measures *empirical discriminability of the observation channel* because the assumption is that `P(trace | rationale)` estimated from `n_rep=5` stochastic runs is a consistent estimator of the rationale-conditioned trace distribution; this fails when the trace variance across runs is dominated by tool stochasticity rather than rationale, in which case the LR reflects run-to-run noise rather than rationale separation. The probe set `P` measures *identifiability gain* because the assumption is that invoking a component whose signature contribution is rationale-dependent is a valid intervention that separates the equivalence class; this fails when the component's output is rationale-invariant (e.g., a deterministic lab-value parser), in which case `P` reflects a redundant trial rather than a discriminating one. The certification `|equiv'|<=1 and LR'>margin` measures *rationale pinned down* because the assumption is that the enumerated K rationales cover the clinically plausible alternatives; this fails when the true rationale lies outside the enumeration, in which case certification reflects coverage of a bounded hypothesis class rather than global identifiability. The `tau` calibration (step 5b) measures *whether the L1 threshold tracks clinical distinguishability* because the assumption is that annotated-distinct rationale pairs have larger signature distance than paraphrase pairs of the same rationale; this fails when the two distributions overlap, in which case `tau` reflects an arbitrary cut rather than a calibrated boundary.

**(D) sub-block: coverage assumption and failure mode.** Rationale-identification rate measures true rationale identifiability under assumption A: the K=8 enumerated rationales cover the clinically plausible alternative set for the case. Failure mode F: the true rationale lies outside the enumeration, so certification reflects bounded-hypothesis coverage rather than global identifiability. We bound this gap with an oracle-enumeration upper bound: on a held-out subset of cases, a clinician-curated rationale set (K large, e.g., 20–30 per case) is used in place of the K=8 enumeration, and the difference between oracle-enumeration identification rate and K=8 identification rate is reported as the coverage gap.

## Contribution

(1) IDRA, an identifiability filter over a co-evolving medical agent harness that certifies configurations only when the evaluator's refinement trajectory separates the selected clinical rationale from enumerated observationally equivalent alternatives, with a greedy relation-graph probe selector that supplies the discriminating experiments. (2) A design principle: pass/fail evaluator review in agent-harness revision loops is an under-powered observation channel, and augmenting it with counterfactual rationale simulation plus targeted probes yields certified rationales at bounded probe cost. (3) An identifiability certificate attached to each certified configuration returned to the component ecosystem, enabling downstream reuse to carry the probe set that justifies the rationale.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Sage-Med-Harness clinical diagnosis + digital pathology case studies | Matches our mechanism's target domain and component graph |
| Dataset (secondary) | MedRAX ChestAgentBench (2,500 queries, 7 categories) | Tests the certification primitive on an independent medical agent framework |
| Primary metric | Rationale-identification rate (fraction of configs certified with a single surviving rationale and LR > margin) | Directly measures the claim: rationale pinned down, not output quality |
| Secondary metric | Tau-calibration separation (AUC of signature distance separating annotated-distinct rationale pairs from paraphrase pairs) | Tests whether tau=0.15 tracks clinical distinguishability |
| Secondary metric | Coverage gap (oracle-enumeration identification rate minus K=8 identification rate) | Bounds the bounded-hypothesis-class failure mode |
| Baseline | Sage-Med-Harness composer–evaluator (unfiltered) | Tests whether identifiability filter adds resolving power |
| Baseline | DoctorRAG-style Med-TextGrad adherence loop | Tests whether output-adherence optimization substitutes for identifiability |
| Baseline | Random-probe augmentation (m extra trial runs) | Tests whether graph-guided probe selection beats undirected probing |
| Baseline | MedRAX tool-orchestration loop (unfiltered) | Tests the primitive on an independent framework |
| Ablation-of-ours | IDRA with probe budget m=0 (enumerate-and-simulate only, no probes) | Isolates the contribution of discriminating probes |
| Ablation-of-ours | IDRA with L1-only certification (no likelihood-ratio gate) | Isolates the contribution of the empirical discriminability check |
| Ablation-of-ours | IDRA with fixed tau=0.15 (no calibration) | Isolates the contribution of tau calibration |

**Data-construction plan.** Held-out rationale annotation is obtained by having two clinicians independently label, for a fixed subset of 200 clinical-diagnosis cases and 200 digital-pathology cases, the set of clinically plausible rationales consistent with each case's component set (target 3–8 rationales per case, inter-annotator agreement reported as Cohen's kappa). Paraphrase pairs are generated by having the same clinicians re-express each annotated rationale in two surface forms; these pairs define the negative class for tau calibration. `simulate_trace` substitutes a rationale prior into the composer by replacing the composer's component-selection prior with a rationale-conditioned prior derived from the annotated rationale's component set, holding all other composer parameters fixed. Pilot timing: K=8 simulations × n_rep=5 runs per case on the clinical-diagnosis subset (200 cases) is estimated at 8 × 5 × 200 = 8,000 trial runs; at an estimated 30 s per trial run on a single A100, this is ~67 GPU-hours, well within a 3–6 month budget.

### Why this setup validates the claim

The central claim is that wrapping the composer–evaluator loop with an identifiability filter yields configurations whose clinical rationale is behaviorally pinned down, and that this is achieved by probing the observation channel rather than by optimizing output text. The dataset choice matters because Sage-Med-Harness's clinical diagnosis and digital pathology studies supply real component relation graphs and multi-component configurations, so rationale equivalence classes are non-trivial rather than degenerate; the MedRAX ChestAgentBench secondary dataset tests whether the certification primitive generalizes beyond one harness. The primary metric — rationale-identification rate — is the right one because it directly counts the event the method claims to produce (a certified configuration with |equiv'|≤1 and LR > margin), and it is computed against a held-out clinician-labeled rationale annotation, so it cannot be inflated by output fluency. The tau-calibration separation metric directly tests the load-bearing assumption that L1 signature distance tracks clinical distinguishability: if annotated-distinct rationale pairs and paraphrase pairs are not separable by signature distance, tau=0.15 is an arbitrary cut and the primary metric is not measuring what it claims. The coverage-gap metric bounds the bounded-hypothesis-class failure mode by comparing K=8 identification rate against a clinician-curated oracle enumeration. The unfiltered composer–evaluator baseline tests the sub-claim that the filter adds resolving power beyond what the inherited loop already achieves; the DoctorRAG-style adherence baseline tests the sub-claim that output-adherence optimization is not a substitute for observation-channel design; the random-probe baseline tests the sub-claim that graph-guided probe selection is doing the work rather than merely spending more trial runs; the MedRAX unfiltered baseline tests the sub-claim that the primitive is not specific to one harness. The m=0 ablation is the decisive control: it removes the discriminating probes while keeping enumeration and simulation, so any gain attributable to probes collapses. The L1-only and fixed-tau ablations isolate the contributions of the likelihood-ratio gate and tau calibration respectively. Together these form a falsifiable test: the claim predicts a specific ordering — IDRA > random-probe > unfiltered ≈ adherence baseline ≈ m=0 ablation — and any other ordering, especially parity between IDRA and random-probe, would undercut the mechanism.

### Expected outcome and causal chain

**vs. Sage-Med-Harness composer–evaluator (unfiltered)** — On a case where two candidate rationales invoke the same component set in different orders but the evaluator's trial trace only records final tool outputs, the unfiltered loop certifies the configuration after its trial run because it has no representation of alternative rationales and no notion of equivalence. Our method instead enumerates K rationales, simulates their counterfactual traces, and finds the signature distance below tau, so it triggers probe selection and adds a component whose invocation is rationale-dependent. We expect the unfiltered baseline to show a low identification rate concentrated on multi-component diagnostic cases, while IDRA shows a noticeable gap on exactly those cases and parity on single-component cases where the rationale is already identifiable at step 7.

**vs. DoctorRAG-style Med-TextGrad adherence loop** — On a case where the retrieved knowledge and patient query are both satisfied by two clinically distinct rationales (e.g., a pathology slide consistent with either reactive or neoplastic etiology under the retrieved evidence), the adherence loop produces fluent, knowledge-grounded output and terminates because its textual-gradient objective is already minimized, leaving the rationale ambiguous. Our method instead never inspects output text and instead asks whether the component-invocation signature separates the two rationales, adding a discriminating probe (e.g., an immunohistochemistry component) that the adherence objective would not have requested. We expect the adherence baseline to match IDRA on output-adherence scores but to fall well below it on rationale-identification rate, with the gap concentrated on the ambiguous-etiology subset.

**vs. Random-probe augmentation (m extra trial runs)** — On a case where the equivalence class contains three rationales distinguished only by one component deep in the relation graph, random probing spends its m=3 budget on components with rationale-invariant outputs (deterministic parsers, fixed-threshold classifiers) and leaves the class intact. Our method instead uses the relation graph to select the component whose invocation maximally separates the equivalence class, so its single probe collapses the class. We expect random probing to improve over the unfiltered baseline only marginally and to show high variance across cases, while IDRA shows a consistent identification gain with the advantage largest on cases whose discriminating component is graph-distant from the composer's default selection.

**vs. MedRAX tool-orchestration loop (unfiltered)** — On ChestAgentBench queries where multiple tool-orchestration rationales are consistent with the query, the unfiltered MedRAX loop certifies the first orchestration that passes its internal check. Our method applies the same identifiability filter to MedRAX's tool set and relation graph, enumerating K rationales and probing. We expect IDRA-wrapped MedRAX to show a higher rationale-identification rate than unfiltered MedRAX on multi-tool queries, with parity on single-tool queries, demonstrating the primitive is not specific to Sage-Med-Harness.

**vs. IDRA with m=0 (no probes)** — The m=0 ablation keeps enumeration and simulation but never runs discriminating probes. We expect it to match full IDRA on cases where the rationale is already identifiable at step 7 (single-rationale cases) and to fall below full IDRA on multi-rationale cases, isolating the contribution of probes.

**vs. IDRA with L1-only certification (no likelihood-ratio gate)** — The L1-only ablation certifies whenever |equiv'|≤1 without checking LR > margin. We expect it to over-certify on cases where the signature distance is below tau but the likelihood ratio is near 1 (rationale-invariant tool outputs), showing lower precision and a higher false-certification rate than full IDRA.

**vs. IDRA with fixed tau=0.15 (no calibration)** — The fixed-tau ablation uses the default threshold without calibration. We expect it to underperform calibrated IDRA on datasets where the annotated-distinct vs. paraphrase separation is not centered at 0.15, with the gap largest on the digital-pathology subset where tool-output variance is higher.

### What would falsify this idea

If IDRA's gain in rationale-identification rate over the unfiltered composer–evaluator is uniform across all case subsets rather than concentrated on multi-rationale, graph-distant cases where the predicted equivalence classes occur, then the filter is not doing identifiability work and the central claim is wrong. Equivalently, if the m=0 ablation matches full IDRA, the discriminating probes — the mechanism's core — are not contributing; and if the tau-calibration separation AUC is near 0.5, the L1 signature distance does not track clinical distinguishability and the primary metric is not measuring what it claims.

## References

1. Sage-Med-Harness: Scaling Medical Agents with a Co-Evolving Component Ecosystem
