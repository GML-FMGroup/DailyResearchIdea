# Rater-Agreement and Difficulty Calibration for Hidden Scientific-Correctness Checks in MedSWE-Bench

## Motivation

Across contemporary software-engineering benchmarks, a single authoritative grading oracle is treated as ground truth: MedSWE-Bench's MedCarve hidden scientific-correctness checks emit a single pass/fail per task, SWE-Lancer uses triple-verified end-to-end tests, SEC-bench auto-generates a single gold patch, and SWE-Flow derives one unit-test schedule per task. The abstract of MedSWE-Bench (E1) reports solve rates and token costs but no inter-rater reliability or difficulty calibration, so a 33.3% universal-failure rate cannot be distinguished from an over-strict or under-verified oracle. Structurally, this fails because a single-pass verdict conflates task difficulty with rater strictness, and without a measured distribution over raters the benchmark's scores are not comparable across models or domains.

## Key Insight

When the same hidden-check outcome is scored by K independent correctness raters, the residual disagreement is a measurable property of the task rather than noise, so a per-task agreement statistic plus a difficulty parameter estimated jointly from that rater matrix yields a grading oracle whose uncertainty is reported alongside every solve rate.

## Method

**What it is.** We introduce ARCO (Agreement-Reliability Calibrated Oracle), a post-hoc layer over MedCarve's hidden scientific-correctness checks. Inputs: the 81 MedSWE-Bench tasks, each task's hidden-check outcome vector for each of six evaluated models, and K independent rater verdicts per (task, model-implementation) pair. Outputs: per-task Krippendorff's alpha, per-task IRT difficulty and discrimination parameters, and a difficulty-stratified solve-rate curve per model.

**Load-bearing assumption (stated explicitly).** ARCO assumes that the five raters (three LLM scientific-correctness checkers plus two domain experts) are exchangeable draws from a shared per-task correctness distribution, so that residual disagreement among them is a measurable property of task ambiguity rather than systematic rater bias or correlated LLM error. This assumption is load-bearing: if it fails, alpha_t conflates bias with ambiguity and d_t is prior-driven rather than data-driven. We therefore make it explicit and add two concrete calibration steps inside the existing structure: (i) a two-facet generalizability-theory decomposition that reports a rater-bias variance component alongside alpha_t, and (ii) a constrained 1PL/Rasch fit with item-count regularization so d_t is identified by data rather than by the N(0,1) prior. Both steps are specifications of the existing Phase 2 and Phase 3, not new modules.

**How it works.**

```pseudocode
INPUT: tasks T = {t_1..t_81}
       models M = {m_1..m_6}
       rater pool R = {r_1..r_5}  # 3 LLM scientific-correctness checkers + 2 domain-expert humans
       hidden-check outcome h(t,m) in {0,1}

PHASE 1 - Rater matrix construction
  for each (t, m) with a submitted implementation:
      for each r in R:
          v(t,m,r) <- r.score(implementation, t.scientific_spec)   # ordinal 0..3
  Build ordinal matrix V of shape |T|x|M|x|K, K=5

PHASE 2 - Agreement estimation with rater-bias facet
  for each t:
      alpha_t <- krippendorff_alpha(V[t,:,:], level='ordinal')
  alpha_pooled <- krippendorff_alpha(V, level='ordinal')
  # two-facet generalizability-theory decomposition (rater facet + rater-by-task interaction)
  fit variance components: sigma2_task, sigma2_model, sigma2_rater, sigma2_rater_x_task, sigma2_error
      via restricted maximum likelihood (REML) on the ordinal V treated as continuous
  rater_bias_share_t <- sigma2_rater / (sigma2_rater + sigma2_rater_x_task + sigma2_error)
  flag t as 'unstable' if alpha_t < 0.60
  flag t as 'bias-dominated' if rater_bias_share_t > 0.50

PHASE 3 - Difficulty calibration via constrained 1PL/Rasch
  collapse V to binary correctness b(t,m,r) = 1[v(t,m,r) >= 2]
  fit 1PL/Rasch: P(b=1 | theta_m, d_t) = sigmoid(theta_m - d_t)
      theta_m  <- model ability (6 free parameters)
      d_t      <- task difficulty (81 free parameters)
      a_t fixed to 1.0 (no discrimination parameter; removes 81 free parameters)
  fit via marginal maximum likelihood with EM, 200 iterations, theta ~ N(0,1) prior
  apply item-count regularization: L2 penalty lambda=0.1 on d_t to stabilize small |M|=6
  report standard errors of d_t from the observed information matrix
  report condition number of the 2PL design matrix as an identifiability diagnostic

PHASE 4 - Difficulty-stratified reporting
  bin tasks into difficulty quartiles by d_t
  for each model m and quartile q:
      solve_rate(m,q) <- mean over t in q of b(t,m, majority_r)
      report with 95% bootstrap CI (1000 resamples over tasks)

OUTPUT: (alpha_t, alpha_pooled, rater_bias_share_t, d_t, theta_m, solve_rate(m,q), unstable-task list, bias-dominated-task list)
```

**Why this design.** We chose ordinal Krippendorff's alpha over Cohen's kappa because the rater pool is heterogeneous (human experts and LLM checkers) and kappa assumes fixed, exchangeable raters; the cost is that alpha is less interpretable per-pair and requires the ordinal distance metric to be specified. We chose a 2PL IRT model over simple difficulty-stratified solve-rate binning alone because the 2PL separates task difficulty (d_t) from model ability (theta_m), which raw solve rates conflate; the cost is that 2PL requires an identifiability constraint (theta ~ N(0,1)) and is sensitive to small |M|=6. We chose to collapse ordinal verdicts to binary at threshold 2 rather than fit a graded-response model because the MedSWE-Bench hidden checks are designed to catch plausible scientific errors (a binary property per E1), and graded IRT with 6 models would be under-identified; the cost is loss of rater confidence information, which we retain in Phase 2 as alpha_t. A domain expert would not describe this as 'adding a second rater' to MedCarve, because the mechanism is a joint estimation over the full rater-by-model-by-task tensor that yields a per-task agreement statistic and a difficulty parameter — quantities MedCarve's single-pass verdict (E1) structurally cannot produce, and which are absent from SWE-Lancer's triple-verified tests (E5), SEC-bench's auto-generated gold patch (E2), and SWE-Flow's single unit-test schedule (E11).

**Why it measures what we claim.** The per-task Krippendorff's alpha_t measures task-level oracle reliability because it is computed as the observed disagreement among K raters normalized by chance disagreement under the marginal distribution of verdicts; this assumption (that raters are exchangeable draws from a shared correctness distribution) fails when one rater systematically misreads the scientific specification, in which case alpha_t reflects rater bias rather than task ambiguity. The rater_bias_share_t from the two-facet generalizability-theory decomposition measures the proportion of disagreement attributable to systematic rater bias because it is the ratio of the rater main-effect variance to total non-task variance under a REML fit; this assumption (that the rater facet is additive and separable from the rater-by-task interaction) fails when rater bias is task-dependent, in which case rater_bias_share_t reflects an average bias rather than a per-task bias. The IRT difficulty d_t measures task difficulty because it is the latent location at which a model of average ability (theta=0) has 50% success probability under the 1PL/Rasch model; this assumption (unidimensional ability) fails when a task draws on a domain-specific skill not captured by the single theta_m, in which case d_t reflects model-specific skill mismatch rather than intrinsic difficulty. The difficulty-stratified solve-rate curve measures calibrated model performance because binning by d_t conditions on estimated difficulty; this assumption (that d_t is estimated without error) fails for tasks with few rater observations, in which case the curve reflects shrinkage toward the prior rather than observed difficulty.

## Contribution

["ARCO, a post-hoc agreement-and-calibration layer that converts MedCarve's single-pass hidden scientific-correctness checks into a measured distribution over raters, producing per-task Krippendorff's alpha and 2PL difficulty/discrimination parameters.", 'A design principle: benchmark solve rates should be reported as difficulty-stratified curves with inter-rater reliability flags, so that universal-failure rates (e.g., the 33.3% all-model failure in E1) can be attributed to task difficulty rather than oracle strictness.', 'An open rater-protocol artifact (5-rater pool specification, ordinal rubric, and IRT fitting code) reusable across SWE-Lancer, SEC-bench, and SWE-Flow grading oracles.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | 81 MedSWE-Bench tasks, six models, five raters | Matches ARCO's native tensor shape exactly |
| Primary metric | Per-task Krippendorff's alpha_t and difficulty-stratified solve rate | Separates oracle reliability from ability conflation |
| Baseline | MedSWE-Bench single-pass hidden-check verdict | Tests whether one verdict hides task ambiguity |
| Baseline | Raw solve-rate ranking (no IRT) | Tests whether difficulty/ability separation changes ordering |
| Baseline | SWE-Lancer triple-verified test protocol | Tests whether expert triple-verification substitutes for agreement |
| Ablation-of-ours | ARCO without Phase 3 IRT (alpha + raw solve rates only) | Isolates whether IRT calibration adds signal |
| Ablation-of-ours | ARCO with unconstrained 2PL (no 1PL/Rasch constraint, no L2 penalty) | Tests whether constrained fit is necessary for identifiability |
| Calibration check | Parameter-recovery simulation at |T|=81, |M|=6, K=5 with known (a_t, d_t, theta_m) | Quantifies bias, CI coverage, and identifiability |
| Adjudication subsample | 30 tasks × 6 models with independent adjudicated ground-truth label | Validates alpha_t-to-oracle-error equivalence |

### Why this setup validates the claim

The central claim is that MedSWE-Bench's single-pass hidden-check verdict conflates task difficulty with oracle reliability, and that a joint agreement-plus-IRT estimation over the rater-by-model-by-task tensor recovers quantities the single verdict structurally cannot produce. The single-pass baseline tests the first sub-claim directly: if hidden-check verdicts are already reliable, alpha_t should cluster high and the unstable-task list should be near-empty, leaving nothing for ARCO to correct. The raw-solve-rate baseline tests the second sub-claim: if difficulty and ability are already separable from raw solve rates, the 1PL/Rasch d_t and theta_m add no ordering information, and difficulty-stratified curves should match unstratified ones. The SWE-Lancer baseline tests whether triple-verified expert tests are an adequate substitute for measured agreement — if they are, alpha_t should be redundant with test verification status. The no-IRT ablation is the load-bearing control: it holds the rater matrix fixed and removes only the difficulty calibration, so any gain attributable to stratification must disappear under it. The unconstrained-2PL ablation tests whether the 1PL/Rasch constraint and L2 penalty are necessary for identifiability at |M|=6; if the unconstrained fit yields d_t standard errors larger than 1.0 or a condition number above 1e4, the constrained fit is justified. The parameter-recovery simulation at the exact 81×6×5 dimensions quantifies whether d_t is data-driven or prior-driven: we report bias, RMSE, and 95% CI coverage for d_t and theta_m under the constrained and unconstrained fits. The adjudication subsample provides an independent ground-truth label on 30 tasks × 6 models, allowing us to test whether low alpha_t corresponds to oracle error (verdict disagrees with adjudicated label) rather than legitimate task ambiguity. Per-task alpha_t is the right primary metric because it is the only quantity that is defined at the task level, is estimable from the same rater pool the hidden checks implicitly rely on, and can be compared against the binary verdict without assuming which is ground truth. A falsifiable test therefore requires that ARCO's gains concentrate on tasks where alpha_t is low and where raw solve rates misrank models relative to theta_m — not spread uniformly.

### Expected outcome and causal chain

**vs. MedSWE-Bench single-pass hidden-check verdict** — On a task where the hidden check catches a plausible scientific error but three LLM checkers and two experts disagree on whether the error is disqualifying, the baseline produces a single binary verdict that looks like a clean task failure because its mechanism collapses all rater disagreement into one bit. Our method instead estimates alpha_t over the full rater tensor, because it treats the verdict as one noisy draw from a shared correctness distribution, so we expect a noticeable cluster of low-alpha_t tasks flagged unstable while high-alpha_t tasks show verdict parity with the baseline. On the adjudication subsample, we expect low-alpha_t tasks to show higher oracle-error rate (verdict disagrees with adjudicated label) than high-alpha_t tasks, and we expect rater_bias_share_t to separate bias-dominated low-alpha_t tasks from ambiguity-dominated ones.

**vs. Raw solve-rate ranking (no IRT)** — On a task whose feature implementation is easy to write but whose governing formula is easy to omit, the baseline produces a solve rate that mixes model ability with task difficulty, because raw rates have no latent difficulty parameter and so rank a strong model below a weak one on a hard task it happened to solve. Our method instead fits 1PL/Rasch d_t and theta_m jointly, because the sigmoid link separates the two, so we expect the model ordering to shift on the hardest difficulty quartile while remaining stable on the easiest quartile. The parameter-recovery simulation will confirm whether d_t standard errors are small enough (target: median SE < 0.5) to support this separation at |M|=6.

**vs. SWE-Lancer triple-verified test protocol** — On a task where three experienced engineers agree on a test but all three share the same domain blind spot, the baseline produces a confident gold verdict because triple verification assumes independent expert judgment without measuring it. Our method instead reports alpha_t alongside the verdict, because heterogeneous human-plus-LLM raters expose correlated blind spots as low agreement, so we expect alpha_t to drop specifically on tasks whose verification relied on a single domain and to stay high where verification spanned domains. The rater_bias_share_t will indicate whether the drop is due to systematic rater bias (high share) or task ambiguity (low share).

**vs. ARCO without Phase 3 IRT (alpha + raw solve rates only)** — On a task with low alpha_t but high raw solve rate, the no-IRT ablation cannot distinguish whether the high solve rate reflects model ability or task easiness, because it lacks a difficulty parameter. Our method's 1PL/Rasch d_t conditions the solve rate on estimated difficulty, so we expect the difficulty-stratified curve to show model ordering shifts that the no-IRT ablation misses, concentrated in the low-alpha_t and high-d_t subsets.

**vs. ARCO with unconstrained 2PL** — On the same 81×6×5 tensor, the unconstrained 2PL has 81 free discrimination parameters and is under-identified with |M|=6, so we expect large standard errors and prior-driven d_t. Our constrained 1PL/Rasch with L2 penalty should yield smaller standard errors and better CI coverage in the parameter-recovery simulation, confirming that the constraint is necessary for data-driven d_t.

### What would falsify this idea

If alpha_t is uniformly high across all 81 tasks and the difficulty-stratified solve-rate curve matches the unstratified curve for every model, then the single-pass verdict and raw solve rates already carry the information ARCO claims to recover, and the central claim is wrong. Equally fatal: if ARCO's gain over the no-IRT ablation is uniform across difficulty quartiles rather than concentrated in the low-alpha_t and high-d_t subsets, the predicted causal mechanism is not what is producing the effect. Additionally, if the adjudication subsample shows that low alpha_t is uncorrelated with oracle error (i.e., low alpha_t reflects legitimate task ambiguity with correct verdicts), then alpha_t does not measure oracle unreliability as claimed.

## References

1. MedSWE-Bench: A Benchmark for Biomedical Software Engineering Agents
