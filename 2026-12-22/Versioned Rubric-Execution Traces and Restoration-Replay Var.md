# Versioned Rubric-Execution Traces and Restoration-Replay Variance Audits for Sealed-Artifact Code Generation Benchmarks

## Motivation

Across code-generation benchmarks, scores are treated as if they were a property of the artifact alone, yet they are produced by an evaluation protocol whose internal state — rubric wording, tool availability, runtime configuration, and the reward agent's per-item evidence path — is not versioned or replayed. MiaodaBench restores sealed application artifacts into fresh per-category runtimes and scores them with an interactive dual-axis reward agent against a structured PRD acceptance rubric, but the excerpt never binds a judgment to an immutable rubric version or a logged evidence path, so the same artifact can receive different usability/aesthetics scores across restorations and there is no way to attribute the difference to the artifact versus the protocol; the same structural gap recurs in correctness-lineage suites such as TestGenEval, where a single execution trace stands in for re-execution stability. The root cause is that the evaluation protocol is a mutable, unlogged state machine rather than a versioned, replayable object.

## Key Insight

If every reward-agent judgment is emitted only as a function of an immutable (artifact hash, runtime image digest, rubric version, evidence-path log) tuple, then the residual score variance across fresh-runtime restorations is by construction attributable to the artifact and runtime rather than to unlogged protocol drift, making cross-run score stability a measurable property instead of an assumption.

## Method

**(A) What it is.** VERSA (Versioned Rubric-execution and Restoration-replay Stability Audit) wraps MiaodaBench's sealed-artifact harness: it takes a sealed application artifact plus a task's PRD acceptance rubric, restores the artifact into K fresh per-category runtimes, executes the dual-axis reward agent under a frozen rubric version while recording every per-item evidence path, and outputs a per-artifact judgment record together with a replay-variance report (mean usability/aesthetics score, ICC, per-rubric-item agreement, and a drift attribution).

**Load-bearing assumption (stated explicitly).** VERSA assumes that the reward agent's judgment is a deterministic function of the frozen tuple (artifact hash hA, runtime image digest dI, rubric hash hR, evidence-path log), so that residual score variance across the K fresh restorations is attributable to artifact/runtime state rather than to the agent's own sampling and tool-use nondeterminism. This assumption is not taken on faith: the judge is pinned to a fixed decoding policy (temperature=0.0, top_p=1.0, fixed system prompt hash hP, fixed tool-set manifest hash hT, fixed tool-call ordering policy, and an explicitly logged seed s_k for any residual sampling), and a two-way (runtime x agent) random-effects decomposition is computed so that agent-resampling variance is partitioned out before any variance is attributed to restoration. Any item whose agent-resample variance exceeds a pre-registered threshold is marked protocol-unstable rather than attributed to restoration.

**(B) How it works.**
```pseudocode
# Inputs: sealed artifact A (hash hA), task T with PRD rubric R0,
#         category runtime image I (digest dI), reward agent M,
#         replays K=5 fresh runtimes, agent resamples K_agent=3 per runtime
# Output: judgment record J, variance report V

0. PIN_JUDGE  M.policy = {temperature: 0.0, top_p: 1.0,
                          system_prompt_hash: hP, tool_manifest_hash: hT,
                          tool_order: fixed, seed: s_k logged per call}
              # any residual sampling is logged, never hidden

1. FREEZE  R = freeze_rubric(R0)            # canonical item IDs, weights, wording hash hR
           R.anchor_checks = executable predicates for every rubric item
           # each anchor check is a deterministic script (DOM/API/CLI probe) -> pass/fail/NA
           # construction procedure: (i) item text -> observable property;
           # (ii) property -> probe (DOM selector / API endpoint / CLI exit code);
           # (iii) probe -> pass/fail/NA predicate with fixed thresholds;
           # (iv) validate probe against 20 human labels per item, keep if
           #      agreement >= 0.80, else mark item non-executable and flag by default
2. FOR k in 1..K:
     a. RUNTIME  C_k = fresh_container(image=I, digest=dI, seed=k, network=whitelist)
     b. RESTORE  C_k <- A                  # sealed-artifact restoration; log restore hash hR_k
     c. ANCHORS  for each item r in R: a_k[r] = run_anchor_check(C_k, r)
     d. AGENT    for each axis x in {usability, aesthetics}:
                   for each item r in R_x:
                     for j in 1..K_agent:   # within-runtime agent resample
                       e_kj[x,r] = M.judge(C_k, r, anchor=a_k[r], rubric_hash=hR,
                                           policy=M.policy, seed=s_kj)
                       # e_kj is an evidence path: ordered list of
                       # (action, selector/endpoint, screenshot_hash, stdout_hash)
                       assert e_kj[x,r] references only C_k artifacts
                       s_kj[x,r] = score(e_kj[x,r]) in {0,1,2}
     e. RECORD   J_k = (hA, dI, hR, hP, hT, k, {a_k}, {e_kj}, {s_kj})
3. AGGREGATE  mu[x] = mean_k mean_j mean_r s_kj[x,r]
              # two-way random-effects (runtime x agent) variance decomposition:
              #   sigma2_runtime, sigma2_agent, sigma2_residual
              ICC[x] = ICC(2,1) on the runtime factor, with agent-resampling
                       variance partitioned out
              agree[r] = pairwise Cohen's kappa of s_kj[x,r] across k
              drift_attr = fraction of score changes across k whose evidence paths
                           differ only in non-artifact fields (runtime nondeterminism)
4. GATE       if any e_kj[x,r] is unreplayable (anchor check disagrees with agent
              verdict on the same item) OR agent-resample variance for item r
              exceeds threshold tau (pre-registered, e.g. tau = 0.10 on the 0-2 scale),
              mark item as protocol-unstable and report it separately rather than
              averaging it into mu[x]
5. RETURN     J = {J_k}, V = (mu, ICC, agree, drift_attr, protocol_unstable_items,
                              sigma2_runtime, sigma2_agent)
```

**(C) Why this design.** We chose an immutable rubric hash plus executable anchor checks over free-form LLM rubric interpretation because the reward agent's judgment is only comparable across restorations if the acceptance predicate is fixed before any runtime is launched, accepting the cost that rubric items which cannot be written as deterministic predicates must be flagged rather than scored. We chose K=5 fresh restorations of the same artifact over a single restoration plus within-run resampling because the failure mode we target is restoration-induced state, not sampling noise, accepting the cost of five-fold runtime and agent-call budget per artifact; we additionally run K_agent=3 agent resamples inside each runtime so that agent sampling variance is measured rather than assumed away, accepting the cost of a 15x agent-call budget per artifact. We chose to log the full per-item evidence path and to gate unreplayable items out of the mean over reporting a single scalar score because a score without its evidence path cannot distinguish an artifact defect from a protocol defect, accepting the cost that the benchmark now stores substantially more per-judgment data. We chose ICC(2,1) and per-item kappa over a simple standard deviation because they separate absolute agreement from rank consistency, accepting the cost of requiring a minimum number of replays to be meaningful. This is not a variant of MiaodaBench's original dual-axis reward agent, nor of TestGenEval's single execution-trace evaluation: neither binds a judgment to a versioned rubric and a replayable evidence path, so neither can attribute variance to the artifact rather than to the protocol.

**(D) Why it measures what we claim.** The cross-restoration ICC of per-item scores measures cross-run score stability under sealed-artifact restoration because it assumes that the only state varying across replays k is the runtime instance and not the rubric or the agent's evidence-collection policy; this assumption fails when the reward agent's own prompt or tool set drifts between replays, in which case ICC reflects agent nondeterminism rather than restoration instability — which is why the judge policy is pinned (temperature 0.0, fixed prompt/tool hashes, logged seeds) and agent-resampling variance is partitioned out in the two-way decomposition. The per-item kappa measures rubric-level agreement because it assumes the frozen rubric item is the same decision for every replay; this assumption fails when an item's wording is ambiguous enough that the agent resolves it differently despite the fixed hash, in which case kappa reflects rubric ambiguity rather than runtime variance. The drift-attribution fraction measures protocol-versus-artifact attribution because it assumes that two evidence paths differing only in non-artifact fields indicate runtime nondeterminism; this assumption fails when a legitimate artifact behavior (e.g., a time-dependent UI) produces different non-artifact fields, in which case the fraction overstates protocol drift. The anchor-check-versus-agent disagreement rate measures the validity of the rubric as an executable acceptance condition because it assumes the anchor predicate operationalizes the rubric item; this assumption fails when the predicate is a proxy for a subjective aesthetic item, in which case disagreement reflects predicate mis-specification rather than agent error.

## Contribution

(1) VERSA, a versioned rubric-execution trace and restoration-replay variance audit that binds every dual-axis reward-agent judgment to an immutable rubric hash, a runtime image digest, and a logged per-item evidence path, and reports ICC, per-item agreement, and drift attribution alongside the mean score. (2) A design principle for sealed-artifact code-generation benchmarks: score stability must be reported as a replay-variance quantity with protocol-drift attribution, because a mean score without a rubric-versioned evidence trace cannot distinguish artifact quality from evaluation-protocol variance. (3) A protocol-stability gate that marks rubric items whose executable anchor check disagrees with the agent verdict as protocol-unstable and excludes them from the mean, yielding an auditable per-item breakdown of which acceptance criteria are reliably measurable under restoration.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | MiaodaBench stratified subset: 36 tasks (7-8 per category across web apps, tools, games, mini programs, mobile apps), sealed artifacts | Real production-derived apps with PRD rubrics; scoped for feasibility |
| Dataset (secondary) | TestGenEval subset: 40 code/test file pairs from 11 Python repos | Structurally different correctness-lineage suite |
| Primary metric | Cross-restoration ICC(2,1) of item scores, runtime factor with agent-resampling variance partitioned out | Separates absolute agreement from rank consistency |
| Secondary metrics | Per-item Cohen's kappa; drift_attr; protocol-unstable item count; sigma2_runtime vs sigma2_agent | Localizes variance to runtime vs agent |
| Baseline | MiaodaBench single-restoration reward agent | Tests whether restoration variance is ignored |
| Baseline | Free-form rubric interpretation, no anchor checks | Tests value of frozen executable predicates |
| Baseline | Single runtime, K=5 agent resamples only | Tests restoration-induced state vs sampling noise |
| Ablation-of-ours | VERSA minus anchor-check gating | Isolates protocol-unstable item exclusion |
| Ablation-of-ours | VERSA minus judge pinning (unseeded, temperature 1.0) | Isolates the load-bearing determinism assumption |
| Controlled injection | Known runtime nondeterminism (randomized port/clock) and known artifact time-dependence injected separately | Validates drift_attr sensitivity and specificity |

Cost model: 36 tasks x K=5 runtimes x K_agent=3 agent resamples x ~12 rubric items x 2 axes ≈ 12,960 judge calls; 180 container launches; ~2-4 GB evidence-path storage per judgment batch. Fallback mode: rubric items without a validated anchor predicate (human agreement < 0.80) are flagged protocol-unstable by default rather than requiring full predicate coverage; pre-registered anchor-predicate coverage target is 70% of rubric items.

### Why this setup validates the claim

The design pits VERSA against three mechanisms that each remove one component of the claimed causal chain, so the central claim—that binding a judgment to a versioned rubric plus a replayable evidence path attributes variance to the artifact rather than the protocol—is testable rather than assumed. The MiaodaBench single-restoration baseline establishes the status quo: it yields one scalar per artifact and therefore cannot reveal cross-restoration variance at all, so any gap in ICC or in drift attribution is attributable to the replay mechanism rather than to task difficulty. The free-form-rubric baseline tests the sub-claim that freezing rubric wording and executable anchors is what makes per-item kappa interpretable; if kappa is equally high without anchors, the anchor machinery is not doing the work we claim. The single-runtime resample baseline tests the sub-claim that the target failure mode is restoration-induced state rather than agent sampling noise, since it varies only the agent. The ablation, VERSA minus anchor gating, tests whether the protocol-unstable-item gate is what prevents unreplayable items from contaminating the mean. The ablation minus judge pinning directly tests the load-bearing determinism assumption: if ICC and drift_attr degrade when the judge is unseeded, the pinning and two-way variance decomposition are doing the work. The controlled injection experiment labels ground-truth runtime nondeterminism and artifact time-dependence separately, so drift_attr's sensitivity and specificity can be measured rather than asserted. ICC(2,1) is the right primary metric because it penalizes both disagreement in level and disagreement in ordering across the K restorations, which is exactly the pattern a restoration-sensitive protocol would produce; a simple standard deviation would conflate between-artifact spread with between-replay spread. Together these choices make the predicted effect falsifiable: the method should show a specific, localized advantage on items where restoration state matters, not a uniform lift.

### Expected outcome and causal chain

**vs. MiaodaBench single-restoration reward agent** — On a case where an artifact's initial state depends on a first-run migration or a lazily initialized data store, the baseline produces a single usability and aesthetics score from one restoration because its harness never observes the artifact twice, so a restoration-dependent defect is invisible and the score is reported as if stable. Our method instead restores the same sealed artifact into K fresh per-category runtimes and records per-item evidence paths, so the same defect surfaces as a low per-item kappa and a drift attribution concentrated on the affected rubric items. We expect a noticeable gap in drift attribution and per-item agreement on state-sensitive task subsets, with near-parity on stateless static web tasks.

**vs. Free-form rubric interpretation without anchor checks** — On a case where a rubric item such as "the landing page is visually clean" is scored by the agent from free-form interpretation, the baseline produces scores that shift across replays because the agent re-resolves the ambiguous wording each time, and that shift is misattributed to runtime nondeterminism. Our method instead freezes canonical item IDs, wording hash, and executable anchor predicates, so the anchor verdict is fixed before any runtime launches and disagreement between anchor and agent is flagged as protocol-unstable rather than averaged in. We expect higher per-item kappa on subjective-axis items and a visible protocol-unstable item list that the baseline cannot produce at all.

**vs. Single runtime with agent-only resampling** — On a case where the artifact restores cleanly but the reward agent's tool ordering varies, the baseline produces variance that it labels as instability even though the runtime state never changed, because it resamples the agent inside one container. Our method instead varies the runtime instance across K fresh restorations while holding the rubric and agent policy fixed, so agent-side noise is separated from restoration-induced state. We expect the baseline's variance to be dominated by non-artifact evidence-path differences across all task types, whereas our drift attribution should concentrate on the state-sensitive subset and stay low on stateless tasks.

**Ablation (VERSA minus anchor-check gating)** — On items whose anchor predicate is a proxy for a subjective aesthetic judgment, the ungated ablation produces anchor-versus-agent disagreements that are averaged into the mean, inflating apparent instability. Our method instead gates those items into a separately reported protocol-unstable set, so the mean reflects only items whose acceptance condition is executable. We expect the ablation's mean scores to shift on the subjective axis while its ICC on the usability axis stays close to ours, localizing the gate's contribution.

**Ablation (VERSA minus judge pinning)** — On the same tasks, the unpinned-judge ablation produces agent-resample variance that is not partitioned out, so its ICC conflates judge sampling noise with restoration state. We expect its sigma2_agent to be non-negligible and its drift_attr to overstate runtime nondeterminism relative to the pinned VERSA, confirming that the determinism assumption is load-bearing and that pinning plus two-way decomposition is what makes attribution identifiable.

**Controlled injection** — On tasks with injected runtime nondeterminism (randomized port/clock), drift_attr should rise and be labeled as runtime drift; on tasks with injected artifact time-dependence, drift_attr should rise but be labeled as artifact behavior. We expect sensitivity and specificity of drift_attr against these ground-truth labels to be reported, with specificity lower on time-dependent artifacts as predicted by the stated assumption failure.

### What would falsify this idea

If VERSA's advantage in per-item agreement and drift attribution is uniform across all task categories rather than concentrated on the state-sensitive and rubric-ambiguous subsets where the predicted failure modes live, then the mechanism is not doing what we claim and the gain is an artifact of the harness rather than of versioned rubrics and replayable evidence paths. Likewise, if the anchor-gated ablation matches VERSA's mean scores on subjective-axis items, the protocol-unstable gate is not protecting the aggregate and the central attribution claim fails; and if the unpinned-judge ablation matches pinned VERSA on ICC and drift_attr, the determinism assumption is not load-bearing and the variance decomposition is unnecessary.

## References

1. MiaodaBench: Benchmarking End-to-End Application Construction
