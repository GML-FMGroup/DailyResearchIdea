# Trace-Necessity Scoring for Web Agent Benchmarks

## Motivation

WebsiteBench scores terminal reconstruction artifacts with 46,916 hidden tests, so a passing interactive workflow is credited even when it could have been produced by a memorized or lucky single path rather than the agent's own browser exploration; the same terminal-outcome scoring convention recurs across the CVE-Bench and WebDancer/AgentOccam lineages, where success is measured only on final exploits or final task outcomes. Structurally, the benchmark never intervenes on the exploratory evidence that produced the pass, so it cannot distinguish a workflow whose success depends on observed behavior from one that would pass under a replay-without-exploration or observation-perturbation condition.

## Key Insight

A passing workflow's dependence on the agent's own exploratory evidence is identifiable only if the same hidden-test suite is replayed under matched counterfactual conditions that remove or perturb exactly the evidence the workflow claims to use, because a pass that survives evidence ablation is by construction not attributable to exploration.

## Method

```pseudocode
# Trace-Necessity Scoring (TNS) for WebsiteBench hidden tests
#
# Load-bearing assumption (stated explicitly): the counterfactual conditions C1/C2
# are valid interventions on the causal pathway from exploration to artifact
# behavior. Concretely, this means the intervention acts on the artifact's
# CONSTRUCTION, not on the frozen artifact: we re-run the agent's build process
# from scratch under an ablated or perturbed observation stream, so that the
# artifact produced under C1/C2 is a different artifact A_cf, and necessity is
# read as the drop in hidden-test pass rate between A and A_cf. A pass that
# survives evidence ablation is by construction not attributable to exploration.

Inputs:
  W            # one WebsiteBench task: reference site R, agent artifact A, agent trajectory T
  H            # hidden test suite for W (page responses, visual fidelity, multi-step interactions, state persistence)
  WF subset H  # interactive workflow tests (multi-step + stateful)
  k = 3        # perturbation replicates per workflow
  delta = 0.15 # visual-perturbation strength (CSS/DOM style jitter), calibrated per site family
  tau = 0.05   # minimum necessity margin to count as exploration-dependent
  B = 16 h     # per-condition build budget (matches WebsiteBench's 16-hour task budget)

Phase 1 - Baseline pass set
  P0 = { h in WF : run_hidden_test(h, A) == PASS }

Phase 2 - Evidence extraction from trajectory T
  for each h in P0:
    E_h = extract_evidence(T, h)
    # E_h = (observed DOM snapshots, visited URLs, triggering actions,
    #        state transitions) that the workflow h exercises
    # Evidence-extraction schema (pre-registered): DOM snapshot IDs, URL list,
    # action trace; inter-annotator agreement checked on 50 workflows.

Phase 3 - Counterfactual replay conditions (same hidden tests, modified evidence)
  # The intervention is on the build: A_cf is regenerated from the agent's
  # build process under the modified observation stream, then the SAME hidden
  # tests are run against A_cf.
  for each h in P0:
    # C1: replay-without-exploration: strip E_h from the agent's evidence log,
    #     re-run the agent's build process from scratch with only the artifact's
    #     default/initial state, producing A_noexplore; then run h against A_noexplore.
    A_noexplore = build_artifact(W, evidence=E_h removed, budget=B)
    pass_noexplore[h] = run_hidden_test(h, A_noexplore)

    # C2: observation-perturbation: re-run the build process while perturbing the
    #     reference observations in E_h (delta jitter on DOM/CSS; shuffle
    #     non-semantic attributes), producing A_perturb_j; then run h against it.
    #     Perturbation calibration: delta is accepted for a site family only if
    #     the perturbed reference site demonstrably changes its observable state
    #     transitions (verified by re-running the reference site's own state-
    #     transition checks under the perturbation).
    pass_perturb[h] = mean_{j=1..k} run_hidden_test(h, build_artifact(W, obs=E_h perturbed_j, budget=B))

Phase 4 - Attribution score
  for each h in P0:
    necessity[h] = 1[pass_noexplore[h] == FAIL]
                 * (1 - pass_perturb[h])
  TNS(W) = mean_{h in P0} necessity[h]        # in [0,1]
  TNS_pass(W) = TNS(W) >= tau

  # Diagnostic for the load-bearing assumption: flag workflows where the
  # artifact has redundant routes (a hardcoded fallback that coincidentally
  # matches the observed behavior), and report TNS both with and without
  # those flagged workflows.

Outputs:
  TNS(W), per-workflow necessity[h], TNS_pass(W)
  alongside the original 46,916-test pass rate
```

**Why this design.** We chose to replay the *same* hidden tests under modified evidence rather than train a separate attribution classifier, because the hidden tests already encode the benchmark's ground-truth notion of a correct workflow, so reusing them keeps the attribution signal on the same surface as the pass signal and avoids a learned head that could correlate with pass rate rather than with exploration. We chose a binary replay-without-exploration condition over a graded evidence-removal schedule because it gives a clean necessity indicator (a pass that survives complete evidence removal is definitionally not exploration-dependent), accepting the cost that partial dependence is not quantified. We chose observation perturbation at a fixed delta over adversarial search because it targets the specific failure mode of memorized single paths without turning the benchmark into an attack suite, accepting that delta must be tuned per site family. This is not a variant of trajectory-level process reward models (PRMs) or VinePPO-style per-step Monte-Carlo value estimation: those methods score intermediate steps against a learned value function, whereas TNS intervenes on the evidence surface and reads necessity directly off the benchmark's own hidden tests, so no value model or step-level label is involved.

**Why this measures what we claim.** The quantity `necessity[h] = 1[pass_noexplore==FAIL] * (1 - pass_perturb[h])` measures exploration-dependence of workflow h because the assumption is that re-running the agent's build process under the ablated or perturbed observation stream is a valid intervention on the causal pathway from exploration to artifact behavior; this assumption fails when the artifact has redundantly encoded the same behavior through a different route (e.g., a hardcoded fallback that coincidentally matches), in which case necessity reflects route redundancy rather than absence of exploration. The quantity `pass_perturb[h]` measures robustness to observation noise because the assumption is that a workflow that genuinely used observed behavior will break when those observations are jittered while a memorized path will not; this assumption fails when the perturbation is too weak to change any decision-relevant observation, in which case pass_perturb reflects perturbation insensitivity rather than memorization. The aggregate `TNS(W)` measures the fraction of passing interactive workflows attributable to the agent's own exploratory evidence because the assumption is that the hidden-test suite is a faithful oracle for workflow correctness under both conditions; this assumption fails when a hidden test is under-specified, in which case TNS reflects test ambiguity rather than attribution.

## Contribution

(1) Trace-Necessity Scoring (TNS), a counterfactual replay kernel that extends WebsiteBench's hidden-test evaluator with replay-without-exploration and observation-perturbation conditions and emits a per-workflow necessity score as a first-class metric. (2) A design principle that benchmark attribution should be computed by intervening on the evidence surface and reusing the benchmark's own hidden tests as the oracle, rather than by adding a learned attribution head. (3) A per-workflow necessity diagnostic that separates exploration-dependent passes from memorized or lucky single-path passes across the interactive workflow subset.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | WebsiteBench 70 sites, 46,916 hidden tests; first experiment scoped to interactive-workflow subset WF on a stratified sample of 10–15 sites across 3 models | Native exploration benchmark with workflow and stateful tests |
| Primary metric | TNS(W) over passing workflow tests | Separates exploration-attributable passes from coincidental passes |
| Baseline | Raw hidden-test pass rate | Tests whether TNS adds signal beyond aggregate success |
| Baseline | Human-trace Grok 4.6 condition | Tests whether higher exploration yields higher necessity |
| Baseline | Trajectory length / visit-count proxy | Tests whether TNS is just a cheap effort correlate |
| Baseline | VinePPO-style per-step Monte-Carlo value estimation and a trajectory-level PRM on the same WebsiteBench workflows | Tests whether TNS detects memorized-path passes those methods score as high-value |
| Ablation-of-ours | TNS without perturbation term | Isolates the memorized-path detection component |
| Validation | Hand-audited set of 20–30 workflows with human labels of exploration-dependence; report TNS agreement | Grounds the construct empirically |
| Portability | Apply TNS to at least one additional terminal-outcome benchmark (WebArena or WebVoyager) and report whether exploration-attributable pass rate changes model rankings | Establishes TNS as a general reporting convention |

### Why this setup validates the claim

The design is falsifiable because each baseline probes a different sub-claim. The raw pass rate tests whether TNS is merely a re-description of existing success: if TNS tracks pass rate tightly across the eight frontier models, the metric adds nothing. The human-trace Grok 4.6 condition tests the causal direction the idea asserts, namely that more genuine exploration should raise necessity scores; if human traces boost pass rate while leaving TNS flat, the attribution claim is wrong. The trajectory-length proxy tests whether TNS is just effort measured differently; if visit counts predict necessity as well as TNS does, the counterfactual replay is unnecessary machinery. The VinePPO-style and PRM baselines test whether TNS's counterfactual replay detects memorized-path passes that learned value functions score as high-value, rather than only arguing the distinction in prose. The ablation without the perturbation term tests whether the memorized-path detection component contributes anything beyond the replay-without-exploration condition. The hand-audited 20–30 workflow set tests whether TNS agrees with human labels of exploration-dependence, grounding the construct before scaling to all 46,916 tests. The portability check tests whether TNS changes model rankings on a second terminal-outcome benchmark, establishing it as a general reporting convention. TNS is the right primary metric because it is defined on exactly the passing workflow tests where attribution is ambiguous, and it reads necessity off the benchmark's own hidden tests rather than a learned value function, so any gap between conditions is directly interpretable as exploration-dependence.

### Expected outcome and causal chain

**vs. Raw hidden-test pass rate** — On a case where an agent's replica passes a stateful workflow test through a hardcoded default path that happens to match, the baseline counts it as success because it only reads the binary hidden-test result. Our method instead re-runs the agent's build process with the workflow's evidence stripped and replays the hidden test against the counterfactually built artifact, observing the pass survive removal, so necessity drops to zero. We expect a noticeable gap between raw pass rate and TNS on interactive workflows specifically, with near-parity on simple page-response tests where little exploration is needed.

**vs. Human-trace Grok 4.6 condition** — On a case where human exploration traces expose a multi-step state transition the agent would otherwise miss, the baseline's higher pass rate could still come from copying trace steps rather than from the agent's own exploratory evidence. Our method instead re-runs the build under perturbed recorded observations and requires the resulting artifact to still pass the hidden test, separating genuine use of observed behavior from trace-following. We expect the human-trace condition to show higher TNS than the no-trace condition, with the gap concentrated on stateful workflows rather than single-page responses.

**vs. Trajectory length / visit-count proxy** — On a case where an agent spends many steps revisiting the same pages without encoding what it saw, the baseline proxy scores it as highly exploratory because visit counts are high. Our method instead finds that rebuilding without the evidence leaves the workflow passing, so necessity is low despite the long trajectory. We expect TNS to diverge from visit-count rankings on underexploring agents, with the divergence largest on the stateful-workflow subset where trajectory analysis already reports the highest failure rates.

**vs. VinePPO-style per-step Monte-Carlo value estimation and trajectory-level PRM** — On a case where an agent's replica passes a stateful workflow through a memorized single path, the learned value-function baselines score the intermediate steps as high-value because they correlate with the terminal pass. Our method instead rebuilds the artifact under evidence ablation and observes the pass survive, so necessity drops to zero. We expect TNS to flag memorized-path passes that the value-function baselines score as high-value, with the gap concentrated on workflows where the artifact has redundant routes.

### What would falsify this idea

If TNS ranks models identically to raw pass rate across all eight frontier models, or if human-trace augmentation raises pass rate but leaves TNS unchanged, then the metric is not measuring exploration-dependence but is a restatement of success. Likewise, if the ablation without perturbation matches full TNS everywhere, the memorized-path detection component is doing no work and the central claim collapses to the replay condition alone; and if TNS disagrees with human labels on the 20–30 workflow audit set, the construct is not grounded.

## References

1. WebsiteBench: Can AI Agents Rebuild Websites Through Browser Exploration?
