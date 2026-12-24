# Calibrated Partial Credit for Black-Box GUI Reconstruction Benchmarks

## Motivation

ProgramBench Pro scores each episode with a conjunctive all-checkpoints-pass gate, so any episode with one failed checkpoint collapses to zero regardless of how much of the frontend behavior, backend state, or cross-layer workflow was reconstructed. This is a structural defect of the scoring primitive rather than a data limitation: because the gate is the benchmark's only credit signal, the benchmark cannot diagnose which sub-capability caused a failure, and the reported gap between 69.1 and 35 (E1) conflates partial progress with total failure. The same collapse appears in repository-level SWE benchmarks such as SWE-Bench Lite, where resolve rate treats any incomplete fix identically (E6, E9), so the field lacks a credit function that is both compositional and calibrated against human judgments of partial quality.

## Key Insight

Episode checkpoints are not exchangeable observations: they form a partial order induced by the workflow they verify, so a calibrated credit function must be monotone with respect to that order and fit to pairwise human/verifier rankings rather than to checkpoint counts, which is what makes partial credit identifiable and resistant to checkpoint-count gaming.

## Method

**What it is.** C3 (Calibrated Compositional Credit) takes a ProgramBench Pro episode's checkpoint outcomes — agentic-verifier frontend judgments, deterministic backend-state checks, and cross-layer workflow-integration checks — plus the episode's dependency DAG, and outputs a scalar partial-credit score in [0,1] together with per-family credit attribution. It replaces the conjunctive gate while leaving the black-box reconstruction setting, the episode structure, and the heterogeneous verifier stack unchanged.

**Load-bearing assumption (stated explicitly).** C3 assumes that each episode's declared dependency DAG G_e is complete and that its edges are the true causal determinants of downstream checkpoint success, so that multiplicative attenuation a(c)=prod_{p in parents(c)} r(p) yields credit attributable to the agent rather than an artifact of an incomplete or misspecified graph. This assumption is not taken on faith: Phase 0 audits it on the calibration split, and Phase 1 uses the declared DAG only when the audit passes; otherwise it falls back to a monotone-but-not-multiplicative credit function over observed dominance pairs.

**How it works.**

```pseudocode
INPUT: episode e with checkpoint set C_e, dependency DAG G_e = (C_e, A_e),
       raw verifier outcomes r: C_e -> [0,1] (agentic verifier scores for
       frontend checkpoints, 0/1 script outcomes for backend checkpoints),
       family map f: C_e -> {FE, BE, INT}

PHASE 0 — DAG-completeness audit (no learned parameters)
  On the calibration split (N_cal episodes), for every edge (p -> c) in A_e
  count the violation event V(p,c) = 1[r(p) < 1 and r(c) = 1].
  Report v = (# violating edges) / (# edges) and the per-episode violation
  rate v_e = (# violating edges in e) / |A_e|.
  Audit passes if v <= 0.05 and the 95% bootstrap CI upper bound on v is
  <= 0.10 (1,000 resamples over episodes).
  If the audit passes: use multiplicative attenuation (Phase 1A).
  If the audit fails: use the monotone fallback (Phase 1B).

PHASE 1A — Respect the partial order (no learned parameters)
  For each checkpoint c in C_e in topological order of G_e:
      a(c) = prod_{p in parents(c)} r(p)        # attenuation by prerequisites
  This enforces: if a prerequisite checkpoint fails, downstream checkpoints
  cannot earn independent credit, because their success is not attributable
  to the agent under a broken prerequisite.

PHASE 1B — Monotone fallback (used only when the audit fails)
  Define the observed dominance relation D_e on C_e: c dominates c' if
  r(c) >= r(c') for all checkpoints and r(c) > r(c') for at least one.
  Fit an isotonic regression a: C_e -> [0,1] minimizing sum_c (a(c) - r(c))^2
  subject to a(c) >= a(c') whenever c dominates c' (pool-adjacent-violators
  over the dominance poset; no DAG edges used).
  This keeps credit monotone in observed checkpoint outcomes without
  asserting unverified causal edges.

PHASE 2 — Family-structured credit
  For family k in {FE, BE, INT}:
      S_k(e) = sum_{c in C_e, f(c)=k} w_k * a(c)  /  sum_{c in C_e, f(c)=k} w_k
  with one shared weight per family (w_FE, w_BE, w_INT), NOT per checkpoint,
  so the model has 3 free weights and cannot memorize checkpoint identity.
  Initialize w_k = 1/3 (uniform) and report this as the uncalibrated baseline.

PHASE 3 — Calibration from rankings (not from absolute labels)
  Collect pairwise comparisons from M=5 independent human raters and the
  benchmark's own agentic verifier on a held-out calibration split of
  N_cal = 40 episodes: each comparison states which of two partial
  reconstructions is better. Rater protocol: each rater judges 120 pairs
  drawn without replacement from the 40 episodes (all 780 unordered pairs
  are covered by at least 3 raters), after a 10-pair qualification screen
  requiring >= 80% agreement with a pre-labeled gold set; target
  inter-rater agreement Krippendorff's alpha >= 0.6, and pairs with alpha
  below 0.6 are dropped from the fit. If human recruitment is delayed, the
  fallback calibration source is the benchmark's own agentic verifier
  rankings over the same 780 pairs, reported separately.
  Fit w by minimizing the Plackett-Luce / Bradley-Terry negative
  log-likelihood over the ranking pairs:
      L(w) = - sum_{(i,j) in Pairs} log sigmoid( beta * (S(e_i; w) - S(e_j; w)) )
  with beta fixed at 1.0, L2 penalty lambda=0.01 toward uniform, and the
  simplex constraint sum_k w_k = 1, w_k >= 0. Optimize with projected gradient
  descent (200 steps, lr=0.05); no neural scorer is trained.
  Report bootstrap 95% CIs for w (1,000 resamples over episodes) and a
  synthetic-recovery check: generate rankings from known w* in
  {(1/3,1/3,1/3), (0.2,0.5,0.3), (0.5,0.2,0.3)} on the same 40-episode split
  and report whether the fit recovers w* within the bootstrap CI.

PHASE 4 — Attribution and reporting
  Output per-episode: S(e; w) = sum_k (|C_e,k| / |C_e|) * S_k(e; w)
  and the vector (S_FE, S_BE, S_INT) as the diagnostic attribution.
  Also report the conjunctive gate score g(e) = 1[all r(c)=1] alongside
  S(e; w) so the original benchmark numbers remain comparable, and report
  the Phase 0 audit statistic v and which Phase 1 branch was used.
```

**Why this design.** We chose a dependency-DAG attenuation (Phase 1A) over simply summing checkpoint outcomes because ProgramBench Pro's episodes are complete usage scenarios whose checkpoints are causally ordered, and an unattenuated sum would let an agent that breaks a prerequisite still collect downstream credit — the attenuation is the invariant that keeps credit attributable. We chose a shared per-family weight vector (3 parameters) over a per-checkpoint or neural scorer because the calibration split is small (40 episodes) and a high-capacity scorer would fit rater noise rather than partial-quality structure, accepting that within-family checkpoint heterogeneity is not captured. We chose pairwise ranking loss over direct absolute-score regression because raters are far more reliable at judging which of two partial reconstructions is better than at assigning a number, accepting the need for a Plackett-Luce link and a fixed beta. We chose to keep the conjunctive gate reported alongside the new score rather than replace it, because the research target is diagnosis of partial progress, not redefinition of pass/fail, accepting the cost of reporting two numbers. We added the Phase 0 audit and Phase 1B fallback because the attenuation is only attributable if the declared DAG is complete; the audit makes that assumption testable on the calibration split rather than assumed, and the fallback preserves a monotone credit function when the audit fails. A domain expert would not describe this as a variant of a process reward model (Lightman et al.) or of Monte-Carlo prefix credit (VinePPO): those learn step-level values from agent rollouts, whereas C3 fits a three-parameter credit function to human rankings under a partial-order constraint and never uses agent rollouts or log-probabilities as a signal.

**Why it measures what we claim.** The attenuated checkpoint score a(c) measures attributable reconstruction progress because the assumption is that a checkpoint's success is only creditable when its declared prerequisites in G_e succeeded; this assumption fails when the dependency DAG is incomplete (a real prerequisite is omitted), in which case a(c) reflects unearned downstream success rather than attributable progress — the Phase 0 audit reports the fraction v of edges where a failed prerequisite is followed by a passing dependent, and a non-trivial v triggers the Phase 1B isotonic fallback. The family weight w_k measures the relative importance of frontend, backend, and integration capability because the assumption is that pairwise human/verifier rankings on the calibration split are generated by a Bradley-Terry model over a linear family-weighted score; this assumption fails when raters disagree systematically across application categories, in which case w_k reflects the dominant rater group's preference rather than a category-invariant notion of partial quality — the Krippendorff's alpha >= 0.6 screen and the synthetic-recovery check bound how far w can be trusted. The aggregate S(e; w) measures the motivation-level concept of partial reconstruction quality because the assumption is that human rankings of partial reconstructions are monotone in the family-weighted attenuated score; this assumption fails when an agent produces a superficially complete but non-functional reconstruction that raters rank highly, in which case S(e; w) reflects surface completeness rather than functional reconstruction.

## Contribution

['C3, a calibrated compositional credit function for episode-structured black-box reconstruction benchmarks that combines dependency-DAG attenuation of checkpoint outcomes with a three-parameter family-weight vector fitted to pairwise human/verifier rankings.', 'A design principle for episode-based agent benchmarks: partial credit must be monotone with respect to the workflow partial order and calibrated from rankings rather than checkpoint counts, so that credit is attributable and resistant to checkpoint-count inflation.', 'A per-family credit attribution vector (frontend behavior, backend state, cross-layer integration) that converts a single episode score into a failure-cause diagnostic for coding agents.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | ProgramBench Pro episodes, held-out calibration split (N_cal = 40 episodes, 780 unordered pairs) | Matches target benchmark; 40 episodes suits 3 weights |
| Primary metric | Agreement with human pairwise rankings (Kendall tau) | Tests monotonicity to partial-quality judgments |
| Baseline | Conjunctive gate | Original ProgramBench Pro scoring |
| Baseline | Uniform-family attenuated score (w=1/3) | Isolates calibration from DAG attenuation |
| Baseline | Unattenuated family-weighted sum | Isolates prerequisite attenuation |
| Baseline | Phase 1B isotonic fallback (no DAG edges) | Tests whether declared DAG edges add signal beyond monotonicity |
| Ablation-of-ours | C3 with shuffled dependency DAG | Tests whether DAG order carries the signal |
| Audit | DAG-completeness audit: fraction v of edges with failed prerequisite and passing dependent, 95% bootstrap CI over 1,000 resamples | Makes the load-bearing DAG assumption testable |
| Identifiability | Synthetic weight recovery from known w* in {(1/3,1/3,1/3), (0.2,0.5,0.3), (0.5,0.2,0.3)} on the same 40-episode split | Demonstrates 3-parameter identifiability at split size |
| Uncertainty | Bootstrap 95% CIs for w and for Kendall tau (1,000 resamples over episodes) | Reports calibration uncertainty rather than point estimates |
| Rater protocol | M=5 raters, 120 pairs each, 10-pair qualification screen (>=80% gold agreement), Krippendorff's alpha >= 0.6; agentic-verifier rankings as fallback calibration source | Makes calibration runnable and screens rater noise |

### Why this setup validates the claim

The central claim is that a dependency-respecting, family-weighted partial-credit score tracks human judgments of partial reconstruction quality better than the benchmark's conjunctive gate. ProgramBench Pro's own episodes are the right dataset because the claim is about that benchmark's checkpoint structure, and the conjunctive gate is the exact baseline the method replaces. The uniform-family baseline tests whether the three learned weights add anything beyond attenuation, while the unattenuated baseline tests whether the DAG constraint is doing the work rather than the family weighting. The Phase 1B isotonic fallback is the sharpest test of the load-bearing assumption: it is monotone in observed checkpoint outcomes but uses no declared DAG edges, so any agreement gap between Phase 1A and Phase 1B is attributable to the declared edges rather than to monotonicity alone. The DAG-completeness audit reports the fraction v of edges where a failed prerequisite is followed by a passing dependent; if v is non-trivial, the multiplicative attenuation is not creditable and the fallback is the reported method. The synthetic-recovery check shows whether the three weights are identifiable at N_cal = 40 before any agreement gain is interpreted. Pairwise ranking agreement is the right primary metric because the calibration signal itself is ordinal; a score that improves only absolute calibration but not ranking would not support the claim that C3 measures partial reconstruction quality.

### Expected outcome and causal chain

**vs. Conjunctive gate** — On an episode where the agent implements the backend correctly but fails one frontend checkpoint, the conjunctive gate returns zero because a single failed checkpoint zeroes the episode. Our method instead credits the backend checkpoints whose prerequisites passed and attenuates only the dependent integration checkpoints, because the DAG restricts credit to attributable progress. We expect the gate to tie C3 on fully passing or fully failing episodes but to show a clear agreement gap on partially successful episodes, where human raters rank reconstructions with substantial working backend above near-empty attempts.

**vs. Uniform-family attenuated score** — On an episode where raters consistently prefer a reconstruction with strong integration over one with strong frontend but broken cross-layer behavior, the uniform score weights all families equally and misorders the pair. Our method instead fits family weights from held-out pairwise rankings, so integration receives the weight the raters imply. We expect a modest but consistent agreement gain concentrated on episodes where family profiles diverge, with near-parity where all three families succeed or fail together.

**vs. Unattenuated family-weighted sum** — On an episode where a prerequisite backend checkpoint fails but downstream integration checkpoints still pass by coincidence, the unattenuated sum awards full downstream credit and ranks the broken reconstruction too highly. Our method attenuates downstream credit by the failed prerequisite, so the score reflects that the integration success is not attributable. We expect the unattenuated baseline to over-rank broken-prerequisite episodes and C3 to close that gap specifically on episodes with failed prerequisites and passing dependents.

**vs. Phase 1B isotonic fallback** — On an episode where the declared DAG omits a real prerequisite, the fallback assigns credit by observed dominance only and cannot penalize a downstream pass that followed a failed prerequisite. Our method uses the declared edges and does penalize it. We expect Phase 1A to beat Phase 1B only on episodes where the audit shows v_e > 0 and the declared edge is the true causal determinant; if Phase 1A and Phase 1B tie, the declared DAG edges are not carrying signal and the fallback is the reported method.

### What would falsify this idea

If C3's agreement gain over the conjunctive gate is uniform across episodes rather than concentrated on partially successful and broken-prerequisite episodes, the attenuation mechanism is not the cause. If the DAG-completeness audit yields v > 0.05 with a 95% CI upper bound above 0.10, the multiplicative attenuation is not creditable and the Phase 1B fallback must be reported instead; if the synthetic-recovery check fails to recover known w* within the bootstrap CI at N_cal = 40, the three-parameter calibration is not identifiable at this split size.

## References

1. ProgramBench Pro: Can Coding Agents Rebuild Real-World GUI Applications?
