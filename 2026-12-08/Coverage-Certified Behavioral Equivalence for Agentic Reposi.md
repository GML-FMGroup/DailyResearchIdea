# Coverage-Certified Behavioral Equivalence for Agentic Repository Rewrites

## Motivation

Agentic rewrite pipelines such as Nanolize Code with Agents certify a rewrite by freezing the original repository's tests and baseline outputs and requiring the rewrite to pass them, but the abstract-level description of that pipeline makes the oracle's coverage boundary invisible: equivalence is claimed for exactly the behaviors the original suite happened to exercise, and the pipeline offers no mechanism to distinguish 'the rewrite preserves this behavior' from 'this behavior was never checked.' Prior code-repair work inherits the same structural gap from the other direction — AuPair (E1, E3) improves self-repair by sampling more candidate fixes and selecting the highest-scoring one, which scales the search budget but leaves the scoring oracle's coverage boundary fixed, so additional inference-time compute cannot convert unexercised behavior into certified behavior. The root cause is that observed behavior on a fixed test set is treated as a sufficient statistic for behavioral equivalence, when in fact it is a censored sample whose censoring boundary is never reported.

## Key Insight

Behavioral equivalence under a frozen oracle is a coverage-relative claim, so the only honest certificate is a pair (certified behavior set, explicit residual-gap set) produced by an executor that actively drives the rewrite into input regions the frozen suite never visits and treats every such divergence as evidence of a specification gap rather than as a test failure to be suppressed.

## Method

**What it is.** SPECCERT is a post-rewrite certification layer for the Nanolize pipeline. Its inputs are the original repository O, the agent-produced rewrite R, the frozen behavior checks F (tests + baseline outputs), and the original repository's public API surface A (exported functions/classes/methods with type signatures). Its outputs are a three-valued certificate per API entry point: CERTIFIED (behavior exercised and matched), GAP (behavior exercised, diverged, and contract-reachable), and RESIDUAL (behavior not exercisable by the layer), plus a residual-gap report enumerating unexercised input regions and a separate IMPLEMENTATION-DETAIL DIVERGENCE class for divergences on non-contract-reachable branches.

**How it works.**

```pseudocode
SPECCERT(O, R, F, A):
  1. baseline_floor = run_frozen_checks(O, R, F)          # strictness floor; abort if any fail
  2. surface = enumerate_public_api(O, A)                 # signatures, type hints, docstring examples
  3. for each entry point e in surface:
       seeds_e = harvest_seeds(e)                        # docstring examples + F's call sites + type-default values
       cov_e   = coverage_map(e, F)                      # line/branch regions of e already hit by F
       contract_e = contract_reachable_branches(e)       # branches reachable from docstring/type-signature preconditions
       for trial in 1..B_e:                              # B_e = 64 * (1 - cov_e) + 8, budget grows with uncovered fraction
           x = synthesize_input(e, seeds_e, cov_e, trial)  # coverage-guided mutation toward uncovered branches (AFL-style queue)
           y_O = execute(O, e, x); y_R = execute(R, e, x)
           if y_O is undefined and y_R is undefined: mark x EXERCISED-MATCH
           elif y_O != y_R (value, exception type, or side-effect trace):
               if branch_hit(O, e, x) in contract_e: record (e, x, y_O, y_R) as GAP
               else: record (e, x, y_O, y_R) as IMPLEMENTATION-DETAIL DIVERGENCE
           else: mark x EXERCISED-MATCH
       residual_e = uncovered_regions(e) minus regions reached by any synthesized x
  4. emit certificate {CERTIFIED: exercised-and-matched, GAP: contract-reachable divergences, IMPLEMENTATION-DETAIL: non-contract divergences, RESIDUAL: residual_e}
  5. if GAP nonempty: return FAIL with divergence witnesses; else return PASS-WITH-RESIDUAL
```

Hyperparameters are inline: per-entry-point budget B_e scales with the fraction of e's branches not covered by F; mutation operators are drawn from a fixed set (type-aware value mutation, boundary injection, exception-path forcing) and selected by whether the mutated input increases branch coverage of e in O. The contract-reachability filter is computed by static analysis of docstring preconditions and type signatures to identify branches whose guards are implied by the public contract; branches reachable only via internal/defensive paths are excluded from GAP classification.

**Why this design.** We chose a coverage-guided fuzzer over a random-input differential tester because the frozen suite F already covers the easy regions, so uniform random sampling would spend most of its budget re-exercising behaviors F already certifies, accepting the cost that fuzzing requires a coverage instrumentation hook in O that some languages make awkward. We chose to report a three-valued certificate (CERTIFIED / GAP / RESIDUAL) over the binary pass/fail of Nanolize's frozen-oracle check because a binary oracle silently conflates 'matched' with 'never exercised', accepting the cost that the residual set is a partial and instrumentation-dependent description of the true unexercised behavior. We chose to keep F as a hard strictness floor that aborts before fuzzing rather than folding frozen checks into the fuzzer's score, because a rewrite that fails a known check should never be certified on the strength of fuzzer luck, accepting the cost that SPECCERT cannot rescue a rewrite that F rejects. We chose to classify every divergence as a specification gap rather than as a rewrite bug, accepting the cost that human triage is required to decide whether the original or the rewrite is the correct behavior — but this is precisely the information the frozen oracle was hiding. A domain expert would not describe this as AuPair-style self-repair (E1, E3): AuPair spends additional inference compute generating more candidate fixes and selecting among them with a fixed scorer, whereas SPECCERT spends compute expanding the scorer's coverage boundary and reporting where that boundary still lies; the two compose but neither subsumes the other.

**Why it measures what we claim.** The fraction of entry-point branches exercised by synthesized inputs measures *specification coverage* because branch coverage of the original implementation is assumed to be a sound over-approximation of the behavioral distinctions the specification makes — an assumption that fails when the original implementation contains dead branches or branches that encode implementation detail rather than specified behavior, in which case the metric reflects implementation-shape coverage rather than specification coverage. The count of divergences on unexercised inputs measures *specification gaps* because a divergence between O and R on an input not in F is assumed to indicate that the specification is silent or ambiguous on that input rather than that R is simply buggy — an assumption that fails when R has an ordinary defect in an underspecified region, in which case the metric reflects a rewrite defect mislabeled as a gap and requires human triage. The residual set size measures *honesty of the equivalence claim* because the set of branches unreachable by both F and the fuzzer is assumed to bound the behaviors on which equivalence is unverified — an assumption that fails when the fuzzer's mutation operators cannot construct the input class that would reach a branch (e.g., structured inputs requiring a valid multi-field record), in which case the residual set overstates the true uncertainty and the certificate is conservative rather than wrong. The contract-reachability filter measures *contract-relative specification gaps* because a branch reachable from docstring/type-signature preconditions is assumed to encode specified behavior, an assumption that fails when the contract is incomplete or ambiguous, in which case the filter may exclude legitimate specification gaps or include implementation-detail divergences; this is calibrated via expert triage as described in the experiment.

## Contribution

["SPECCERT, a coverage-certified behavioral-equivalence layer that augments a frozen-oracle rewrite pipeline with a coverage-guided differential executor over the original repository's public API surface and emits a three-valued certificate (CERTIFIED / GAP / RESIDUAL) instead of a binary pass.", 'The design principle that equivalence claims under a frozen oracle must be reported as coverage-relative, with an explicit residual-gap set, and that divergences on unexercised inputs are evidence of specification gaps rather than test failures to be suppressed.', 'A reusable residual-gap report format that enumerates unexercised API entry points and input regions, enabling downstream triage and targeted test augmentation.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Nanolize repo corpus (Detectron2 + 14 repos) | Same rewrites Nanolize already validated; real agent-produced changes. |
| Primary metric | Fraction of API entry-point branches exercised beyond frozen checks | Directly measures specification-coverage expansion, the central claim. |
| Baseline | Nanolize frozen-oracle check (binary pass/fail) | Tests whether binary oracle hides unexercised behavior. |
| Baseline | Uniform random differential tester | Tests whether coverage guidance beats random budget allocation. |
| Baseline | AuPair-style best-of-N self-repair | Tests whether scorer-coverage expansion differs from fix-generation scaling. |
| Ablation-of-ours | SPECCERT with uniform (non-coverage-guided) input budget | Isolates guidance mechanism from budget alone. |
| Calibration | Expert triage of 100 stratified GAP witnesses | Measures false-positive rate of GAP label under contract-reachability filter. |

### Why this setup validates the claim

The central claim is that SPECCERT converts a binary frozen-oracle verdict into a coverage-grounded three-valued certificate, and that the added coverage is what surfaces specification gaps a binary oracle hides. The dataset matters because these are the same agent rewrites Nanolize already certified against frozen checks, so any GAP or RESIDUAL SPECCERT reports is directly attributable to the coverage boundary, not to a different rewrite population. The frozen-oracle baseline tests sub-claim one: that PASS under binary checking conflates matched with never-exercised behavior. The uniform random differential tester tests sub-claim two: that coverage-guided mutation reaches branches uniform sampling wastes budget on. The AuPair-style baseline tests sub-claim three: that expanding the scorer's coverage boundary is mechanistically distinct from generating more candidate fixes under a fixed scorer. The ablation isolates whether gains come from the coverage-guidance signal or merely from spending more execution budget, which is the exact confound that would make the coverage claim vacuous. The primary metric — fraction of entry-point branches exercised beyond F — is the right detector because it is the quantity the causal story predicts should rise, and it is measured on the original implementation's instrumentation, independent of whether the rewrite diverges. The calibration study directly tests the load-bearing assumption that branch coverage is a sound proxy for specification coverage and that divergences on contract-reachable branches are specification gaps: we sample 100 GAP witnesses stratified by entry-point coverage level (low/medium/high) and by branch type (contract-reachable vs. implementation-detail), have two domain experts independently label each as 'specification gap', 'rewrite defect', or 'ambiguous', and report the false-positive rate of the GAP label (fraction labeled 'rewrite defect') with a target of ≤10%, along with Cohen's kappa for inter-rater agreement (target ≥0.6). We also compute the correlation (Spearman) between branch-coverage expansion and human-judged specification-coverage expansion across entry points.

### Expected outcome and causal chain

**vs. Nanolize frozen-oracle check** — On a rewrite that passes F but whose agent edits touched a rarely-called API branch (e.g., an error-handling path in Detectron2's config loader), the frozen oracle returns PASS because F never calls that branch, silently conflating matched with never-exercised. SPECCERT instead harvests seeds from docstrings and F call sites, mutates toward the uncovered branch, and either confirms a match or records a GAP witness (if the branch is contract-reachable) or an IMPLEMENTATION-DETAIL DIVERGENCE (if not). We expect a noticeable GAP count on entry points with low F coverage and near-zero GAPs where F coverage is already high — a gap concentrated exactly where the binary oracle is blind. The contract-reachability filter should reduce false GAPs from implementation-detail branches, as verified by the calibration study.

**vs. Uniform random differential tester** — On an entry point whose uncovered branches require boundary or type-specific inputs (e.g., a numeric argument that must hit an overflow or a sentinel value), uniform random sampling spends most trials re-exercising regions F already certifies and rarely constructs the triggering value, so it reports few divergences and a small exercised fraction. SPECCERT instead allocates B_e proportional to uncovered fraction and selects mutations by branch-coverage gain, driving trials into the uncovered region. We expect SPECCERT to exercise a visibly larger fraction of entry-point branches and report more GAPs at equal or lower execution budget than random testing, with the advantage shrinking on entry points F already nearly covers.

**vs. AuPair-style best-of-N self-repair** — On a problem where the rewrite is behaviorally divergent only in an underspecified input region, AuPair generates N candidate fixes and selects with a fixed scorer that never probes that region, so all N candidates score identically and the divergence survives unselected. SPECCERT instead spends its budget expanding the scorer's coverage boundary and emits a RESIDUAL/GAP certificate naming the region. We expect AuPair to show flat scaling with N on these underspecified-region cases while SPECCERT's exercised-fraction rises with B_e, and parity on cases where divergence lies inside F's coverage.

### What would falsify this idea

If SPECCERT's exercised-fraction gain over the uniform random tester is uniform across entry points rather than concentrated on low-F-coverage entry points, the coverage-guidance mechanism is not doing the work and the claim collapses to a budget effect. Equally, if the calibration study finds that GAPs reported by SPECCERT are dominated by ordinary rewrite defects (false-positive rate >10% under expert triage) rather than underspecified-region divergences, the three-valued certificate is mislabeling bugs as specification gaps and the contract-reachability filter fails to correct the load-bearing assumption.

## References

1. Nanolize Code with Agents
