# Pareto-Stable Post-Training for Spoken Dialogue Systems under Distribution Shift

## Motivation

Existing spoken dialogue training objectives optimize a single dialogue dimension in isolation: Freeze-Omni's frozen-LLM speech-to-speech training targets latency and intelligence retention, NTPP's next-token-pair prediction targets turn-taking and coherence, and preference-alignment methods target factual safety and contextual alignment, but none establishes that improving one dimension leaves the others non-degraded when the input distribution shifts. Chronicle's multi-stage SFT/online-RL pipeline provides the integration substrate and WavAgentBench evaluation harness, yet it lacks a mechanism that tracks joint stability across turn-taking latency, factual safety, and response coherence; structurally, independent per-objective updates can trade one dimension for another under shift because no constraint couples their gradients to a shared non-degradation criterion.

## Key Insight

A spoken dialogue model's post-training update is Pareto-stable across turn-taking latency, factual safety, and response coherence under distribution shift if and only if the update direction lies in the intersection of the per-dimension non-degradation half-spaces evaluated on shift-stratified validation slices, which can be enforced exactly by projecting the composite gradient onto that intersection before each optimizer step.

## Method

# Pareto-Stable Post-Training (PSPT) for Spoken Dialogue Systems
# Inputs: base spoken dialogue model M (e.g., Freeze-Omni or NTPP backbone),
#         Chronicle mixed-SFT + online-RL pipeline P,
#         WavAgentBench slices D = {D_source, D_shift_1..D_shift_K}
# Outputs: post-trained model M* with per-dimension stability certificate

PHASE 1: Dimension-specific evaluation heads (fixed, frozen)
  H_turn  <- supervised turn-taking event judge (Talking Turns protocol)
  H_safe  <- factual-safety scorer calibrated on held-out human-annotated pairs
  H_coh   <- response-coherence scorer (human preference model from Aligning SDM data)
  # Judge-calibration audit: on a held-out human-annotated subset of 512
  # WavAgentBench shift-slice responses (stratified across the K slices),
  # compute per-slice calibration error e_j[d] = |mean H_j - mean human score|
  # and pairwise judge correlation rho(H_safe, H_coh) on the same responses.
  # Propagate calibration error into the per-slice slack tolerance:
  #   eps_j[d] = 0.01 * baseline_j[d] + e_j[d]
  For each slice d in D and dimension j in {turn, safe, coh}:
      baseline_j[d] <- mean H_j(M, d)   # pre-update reference

PHASE 2: Shift-stratified stability buffer
  Construct D_shift by Chronicle's live-execution closed-loop simulator
  with distribution perturbations: (a) accent/noise/rate shifts,
  (b) task-domain holdout (code <-> generalist), (c) turn-overlap stress.
  Freeze D_shift as a validation-only set; never used for gradient ascent.
  # Shift-coverage diagnostic: compare the simulator perturbation family
  # against a held-out real shift set (e.g., real noisy/accented recordings
  # from Switchboard) by reporting per-slice feature-distribution distance;
  # flag slices whose distance exceeds the in-family range.

PHASE 3: Constrained online-RL step (Chronicle substrate)
  # Explicit load-bearing assumption: the per-dimension, per-slice gradients
  # g_j[d] = grad_theta mean_{d in D_shift} H_j(M_theta, d) computed on frozen
  # validation slices are assumed to be accurate first-order surrogates for the
  # true post-update change in each dimension, so that enforcing
  # <g_j[d], delta> >= -eps_j[d] at every step is assumed to guarantee
  # non-degradation of turn-taking, safety, and coherence on those slices.
  # This assumption is verified (not merely assumed) by the backtracking
  # acceptance test below.
  for each RL iteration t:
      sample batch B ~ P (mixed SFT + online RL rollouts)
      g_task  <- grad_theta L_task(M_theta, B)          # Chronicle task loss
      # Per-dimension stability gradients on shift slices (validation-only)
      for j in {turn, safe, coh}:
          for d in D_shift:
              g_j[d] <- grad_theta mean_{x in d} H_j(M_theta, x)
      # Non-degradation half-spaces: <g_j[d], delta> >= -eps_j[d]
      # Solve min ||delta - (-g_task)||^2 s.t. A delta >= b
      # where rows of A are g_j[d]^T, b_j[d] = -eps_j[d]
      delta* <- QP_project(-g_task, A, b)   # exact projection via active-set QP
      # Trust-region / backtracking acceptance test (measured, not Taylor-predicted):
      # re-evaluate H_j(M_{theta + lr*delta*}, d) on D_shift and accept the step
      # only if measured Delta_j[d] = H_j(M_new, d) - H_j(M_theta, d) >= 0 for all
      # j, d; otherwise shrink lr <- lr/2 and retry (up to 5 halvings).
      # Curvature diagnostic: record second-order residual
      #   r_j[d] = |H_j(M_new, d) - H_j(M_theta, d) - <g_j[d], lr*delta*>|
      # and flag steps where r_j[d] exceeds a threshold (e.g., 0.05 * baseline_j[d]).
      theta  <- theta + lr * delta*
      # Pareto-stability certificate: log slack s_j[d] = <g_j[d], delta*> + eps_j[d]
      # and measured slack m_j[d] = Delta_j[d] + eps_j[d]; report both with
      # confidence intervals derived from the calibration error e_j[d].
      if min_j s_j < 0: rollback to previous checkpoint and halve lr
  return M* = M_theta

PHASE 4: Pareto-stability check on held-out shift suite
  For each dimension j and slice d:
      Delta_j[d] = H_j(M*, d) - baseline_j[d]
  Report Pareto vector {Delta_j[d]} and flag any negative component.
  # Report judge-calibration audit (e_j[d], rho(H_safe, H_coh)) and curvature
  # residuals alongside the Pareto vector so the certificate is not defined
  # purely by the judge's own gradient.

**What it is.** Pareto-Stable Post-Training (PSPT) is a constrained post-training procedure that takes a spoken dialogue model and Chronicle's multi-stage SFT/online-RL pipeline as inputs and outputs a model whose per-dimension performance on shift-stratified validation slices is constrained to be non-degraded relative to a pre-update baseline, together with a per-slice Pareto certificate.

**Why this design.** We chose an exact active-set QP projection onto the intersection of per-dimension non-degradation half-spaces over a learned scalarization or reward-weighted loss because the half-space intersection is a convex set whose projection is unique and computable at every step, accepting the cost that the QP scales linearly in the number of dimensions and slices (here 3 dimensions x K slices, tractable) and requires frozen evaluation heads. We chose shift-stratified validation slices constructed by Chronicle's live-execution simulator over a single pooled validation set because distribution shift is the binding condition in the motivation and pooled validation would average away the degradation that only appears on shifted slices, accepting the cost that slice construction is simulator-dependent. We chose dimension-specific frozen judges (turn-taking event judge, calibrated safety scorer, coherence preference model) over a single scalar reward because scalarization hides trade-offs and cannot express per-dimension non-degradation, accepting the cost of judge calibration error. Unlike standard constrained RL (e.g., CPO) or multi-objective RLHF, which constrain expected cost on the training distribution, PSPT constrains the directional derivative of each dimension on shift-stratified slices and verifies the resulting Pareto vector on held-out shift suites; a domain expert would not describe PSPT as a variant of CPO because the constraint set is defined by shift-conditioned per-dimension gradients rather than a single expected-cost constraint, and the certificate is a per-slice Pareto vector rather than a scalar return.

**Why it measures what we claim.** The QP slack s_j = <g_j, delta*> + eps_j measures non-degradation of dimension j under shift because the first-order Taylor expansion H_j(M + delta) ≈ H_j(M) + <g_j, delta> is assumed accurate for small lr; this assumption fails when the shift slice induces a large curvature or when the judge H_j is miscalibrated, in which case s_j reflects local linearization error or judge bias rather than true non-degradation. The shift-stratified slice mean Delta_j[d] measures distribution-shift robustness because the simulator's perturbations are assumed to span the deployment shift manifold; this assumption fails when deployment shift lies outside the simulator's perturbation family, in which case Delta_j[d] reflects in-family robustness only. The Pareto vector {Delta_j[d]} measures joint stability across dimensions because each component is computed on the same held-out slice with frozen judges, assuming judge independence across dimensions; this assumption fails when safety and coherence judges correlate on the same responses, in which case the vector overstates the number of independent constraints satisfied. The backtracking acceptance test and curvature residual r_j[d] measure whether the linearization assumption holds on each step because they compare the measured post-update change to the Taylor-predicted change; this assumption fails when r_j[d] exceeds threshold, in which case the accepted step reflects a curvature-induced deviation rather than the constrained direction. The judge-calibration error e_j[d] and correlation rho(H_safe, H_coh) measure whether the certificate is defined by the judges' own gradients because they compare judges to human annotations and to each other; this assumption fails when e_j[d] is large or rho is high, in which case the reported slack reflects judge bias or shared judge error rather than independent dimension quality.

## Contribution

(1) Pareto-Stable Post-Training (PSPT), a constrained post-training procedure that projects each update onto the intersection of shift-stratified per-dimension non-degradation half-spaces and emits a per-slice Pareto certificate. (2) A design principle that spoken dialogue post-training should be evaluated by per-slice Pareto vectors rather than scalar aggregate gains, because scalarization hides cross-dimension degradation under shift. (3) A shift-stratified stability buffer construction protocol built on Chronicle's live-execution simulator for turn-taking, factual-safety, and coherence slices.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | WavAgentBench shift slices | Matches Chronicle's live sandbox evaluation substrate |
| Primary metric | Worst-slice Pareto slack | Detects degradation hidden by pooled averages |
| Baseline | Chronicle mixed-SFT + online-RL | Tests whether unconstrained post-training degrades shifts |
| Baseline | CPO-style expected-cost constraint | Tests whether training-distribution constraints suffice |
| Baseline | Single scalar reward-weighted RLHF | Tests whether scalarization hides per-dimension trade-offs |
| Ablation-of-ours | PSPT with pooled validation slices | Isolates the shift-stratified buffer's contribution |
| Diagnostic | Judge-calibration audit (e_j[d], rho(H_safe, H_coh)) | Tests whether certificate is defined by judges' own gradients |
| Diagnostic | Curvature residual r_j[d] | Tests whether first-order linearization assumption holds |

### Why this setup validates the claim

The design tests a single central claim: constraining directional derivatives on shift-stratified slices prevents per-dimension degradation that unconstrained or training-distribution-constrained post-training permits. WavAgentBench provides live sandbox instances across code and generalist domains, so the same held-out shift suite can expose turn-taking, safety, and coherence failures that pooled validation would average away. The Chronicle baseline tests whether the unconstrained mixed-SFT/online-RL pipeline already preserves these dimensions; the CPO-style baseline tests whether a standard expected-cost constraint on the training distribution is sufficient; the scalar-reward baseline tests whether collapsing dimensions into one reward hides trade-offs. The pooled-slice ablation is the decisive control: if it matches PSPT, the shift-stratified construction is doing no work. Worst-slice Pareto slack is the right primary metric because it directly reports whether any dimension on any shifted slice fell below its pre-update baseline, which is exactly the claim under test. The judge-calibration audit and curvature residual are diagnostics that test the load-bearing assumption: if e_j[d] is large or rho(H_safe, H_coh) is high, the certificate reflects judge bias or shared judge error; if r_j[d] exceeds threshold, the accepted step reflects curvature-induced deviation rather than the constrained direction.

### Expected outcome and causal chain

**vs. Chronicle mixed-SFT + online-RL** — On a case where online RL pushes the model toward faster, more aggressive turn-taking on code-domain rollouts, the baseline produces improved task reward but degraded backchannel and interruption behavior on overlap-stressed slices because nothing in its objective penalizes per-dimension shift degradation. Our method instead projects each update away from directions with negative slack on the turn-taking judge over those same shift slices, so we expect the baseline to show a clear negative turn-taking component on overlap slices while PSPT holds that component near zero, with task-reward parity or a small cost.

**vs. CPO-style expected-cost constraint** — On a case where safety violations are rare in the training mixture but concentrated in an accent/noise shift slice, the baseline produces acceptable expected cost on the training distribution yet a visible safety drop on that slice because its single expected-cost constraint averages over the mixture. Our method instead constrains the safety judge's directional derivative separately on each shift slice, so we expect the CPO-style baseline to pass pooled safety while failing the worst shift slice, whereas PSPT's worst-slice safety slack stays non-negative at a modest cost in average task reward.

**vs. Single scalar reward-weighted RLHF** — On a case where coherence and safety judges correlate on the same responses, the baseline produces a scalar reward that masks a coherence drop behind a safety gain because scalarization cannot express per-dimension non-degradation. Our method instead maintains separate half-spaces per dimension and slice, so we expect the scalar baseline to show a negative coherence component on a slice where its scalar reward rises, while PSPT's Pareto vector shows all components non-negative, with the gap concentrated on the correlated-judge slices.

### What would falsify this idea

If PSPT's worst-slice Pareto slack is statistically indistinguishable from the pooled-slice ablation, or if its gains over the unconstrained Chronicle baseline are uniform across slices rather than concentrated on the shift slices where the predicted failure modes occur, then the shift-stratified constraint is not doing the claimed work and the central claim is wrong. Additionally, if the judge-calibration audit shows e_j[d] large or rho(H_safe, H_coh) high, or if curvature residuals r_j[d] exceed threshold on most accepted steps, then the certificate is not measuring true non-degradation and the claim is unsupported.

## References

1. Chronicle: A Unified Data, Post-Training, and Evaluation Framework for Real-Time Dual-Brain Voice Agents
