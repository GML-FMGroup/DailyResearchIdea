# Detailed-Balance-Consistent Memory Diffusion for Biomolecular Dynamics

## Motivation

LQ-Molecule and its lineage (FlashMD, UniSim, JAMUN) learn transition operators that fit finite-horizon trajectory statistics but never enforce that the learned kernel preserves the target ensemble, so long rollouts can drift from the stationary distribution and fail under temperature, pressure, or solvent-model shifts. The root cause is structural: a multiscale memory-conditioned diffusion kernel optimized only on trajectory likelihood has no mechanism tying its forward and reverse transitions to a common invariant measure, and reweighting explicit-solvent training data does not by itself make the learned operator reversible. This gap recurs across the whole lineage and is the highest-leverage target for molecular dynamics generation.

## Key Insight

A memory-conditioned transition operator is stationary for a target ensemble exactly when its time-reversed kernel satisfies the detailed-balance ratio with respect to that ensemble, so training the reverse kernel against the forward kernel under a temperature-conditioned reweighted reference makes stationarity a property of the learned operator rather than an emergent fit to trajectory statistics.

## Method

**What it is.** DB-MemDiff takes explicit-solvent solute trajectories, a temperature/pressure/solvent condition vector, and a single structure or multi-lag conformation set, and outputs long-horizon all-atom trajectories whose transition kernel is trained to satisfy detailed balance with respect to a temperature-conditioned reweighted target ensemble. It augments LQ-Molecule's dual-track spatiotemporal diffusion with a learned reverse-kernel consistency loss and an ensemble-reweighting objective.

**Load-bearing assumption (stated explicitly).** The detailed-balance residual is a valid per-transition gradient signal only if the target-ensemble log-ratio `log pi_c(x_t) - log pi_c(x_{t+1})` is estimable from the reweighted explicit-solvent buffer and the reverse kernel is correctly normalized. We make this assumption explicit and test it rather than assuming it: the ratio is supplied by a pre-trained machine-learned force field (MLFF) energy surrogate `E_phi(x; c)` (e.g., a pre-trained equivariant MLFF checkpoint, frozen during Phase 3), and the reverse kernel is parameterized by a separately initialized network `p_theta` (independent weights from `q_theta`, not a shared time-reversed head) so the residual cannot be trivially zeroed by a degenerate shared parameterization. We validate both assumptions with the diagnostics in Phase 3b before trusting the residual.

**How it works.**

```pseudocode
INPUT: explicit-solvent trajectories D = {(x_t, v_t, T_i, P_i, solvent_i)}
       condition c = (T, P, solvent model)
       initial structure x_0 or multi-lag conformations {x_{-k},...,x_0}
       pre-trained MLFF energy surrogate E_phi(x; c)  # frozen in Phase 3

PHASE 1 — Conditioned reweighting of training data
  for each trajectory i in D:
      w_i = exp( (E_target(x_i; c) - E_ref(x_i; c)) / (k_B T) )   # Boltzmann reweight
      normalize w_i over trajectories with matching (T_i, P_i, solvent_i)
      # ESS diagnostic: ESS_i = (sum w)^2 / sum w^2; drop trajectories with ESS_i < 0.1 * N_i
  build weighted replay buffer B_c with weights w_i

PHASE 2 — Forward memory-conditioned diffusion kernel q_theta
  # inherited from LQ-Molecule: dual-track spatiotemporal diffusion
  # with multiscale memory M_t = encoder(x_{t-k:t}), k = 8 lags
  sample (x_t, x_{t+1}, M_t) ~ B_c
  eps_hat = eps_theta(x_{t+1}, t, M_t, c)
  L_fwd = E[ || eps_hat - eps ||^2 ]            # standard diffusion loss

PHASE 3 — Learned reverse-kernel consistency (detailed balance)
  # reverse kernel p_theta(x_t | x_{t+1}, M_t, c) via a SEPARATELY initialized
  # network (independent weights from q_theta), reversed time
  # forward kernel q_theta(x_{t+1} | x_t, M_t, c)
  for each transition (x_t, x_{t+1}) in B_c:
      log_q = log q_theta(x_{t+1} | x_t, M_t, c)
      log_p = log p_theta(x_t | x_{t+1}, M_t, c)
      log_pi_target = (E_phi(x_t; c) - E_phi(x_{t+1}; c)) / (k_B T)   # MLFF surrogate ratio
      L_db = E[ w_i * ( log_q - log_p - log_pi_target )^2 ]

PHASE 3b — Assumption validation (run before trusting L_db)
  # (i) Surrogate check on a small exact-reference set (e.g., 20-30 small
  #     molecules with converged reference free energies): compare
  #     log_pi_target from E_phi against the exact reference ratio; report
  #     correlation and mean absolute error.
  # (ii) Reverse-kernel normalization check: verify sum_{x_t} p_theta(x_t | x_{t+1}, M_t, c) = 1
  #      on a held-out batch (Monte-Carlo estimate over 256 samples per state).
  # (iii) Residual-vs-surrogate-error diagnostic: regress L_db against the
  #      surrogate error from (i); if correlation > 0.5, flag residual as
  #      surrogate-driven and down-weight lambda_db.

PHASE 4 — Ensemble-reweighting / stationarity objective
  # short rollouts from B_c under p_theta, compare empirical marginal to target
  rollout x_0 -> x_1 -> ... -> x_H  (H = 8 steps, stride = 1 ps)
  L_stat = KL( empirical_marginal(x_H) || pi_c )   # via learned density-ratio critic r_phi
  # critic r_phi: 2-layer MLP, hidden=256, GeLU, trained on forward-rollout vs
  # reverse-rollout samples (not on a Boltzmann surrogate); frozen for first
  # 10k steps, then updated every 1k steps
  L_total = L_fwd + lambda_db * L_db + lambda_stat * L_stat
  # lambda_db = 0.5, lambda_stat = 0.1, annealed over training

PHASE 5 — Long-horizon generation
  given x_0 or multi-lag conformations, condition c:
      for t = 0 .. N (N up to 500 ns equivalent):
          M_t = memory_encoder(x_{t-k:t})
          x_{t+1} ~ p_theta( . | x_t, M_t, c )
      return trajectory {x_t}
```

**Why this design.** We chose a squared-log-ratio detailed-balance residual over a discriminator-based adversarial objective because the residual is defined directly on the forward and reverse kernels already instantiated by LQ-Molecule's diffusion network, so it requires no new generative model and yields a per-transition signal; the cost is that it assumes the target ensemble ratio log pi_c(x_t) - log pi_c(x_{t+1}) is estimable from the reweighted buffer, which we accept because explicit-solvent trajectories provide the needed energy surrogate. We chose Boltzmann reweighting of explicit-solvent trajectories by (T, P, solvent) condition over training separate models per condition because it lets one kernel cover temperature and solvent shifts; the cost is higher variance in weights, mitigated by matching-condition normalization and the ESS filter. We chose a short-rollout marginal KL with a learned density-ratio critic over a full long-horizon stationarity test during training because it is tractable and directly targets the failure mode; the cost is that it only constrains H-step marginals, which is why the detailed-balance residual carries the long-horizon guarantee. This is not a variant of JAMUN's walk-jump sampling or FlashMD's long-stride predictor: those methods learn a transition or score without any reverse-kernel consistency term, and a domain expert would not describe DB-MemDiff as walk-jump sampling because the load-bearing component is the detailed-balance residual coupling forward and reverse kernels under a reweighted target, not the noised-space sampling procedure.

**Why it measures what we claim.** The detailed-balance residual `log_q - log_p - log_pi_target` measures thermodynamic-consistency of the learned transition operator because it is zero exactly when the forward and reverse kernels satisfy detailed balance with respect to pi_c; this assumption fails when the target ensemble ratio is misestimated (e.g., poor energy surrogate or insufficient reweighting coverage), in which case the residual reflects surrogate error rather than true non-reversibility — which is why Phase 3b regresses the residual against surrogate error and flags surrogate-driven residuals. The reweighting weights `w_i` measure the target-ensemble importance of each training trajectory because Boltzmann reweighting is exact under the assumption that the reference trajectory distribution is absolutely continuous with respect to the target; this assumption fails under severe temperature or solvent shifts where effective sample size collapses, in which case the weights reflect sampling noise rather than ensemble shift — which is why the ESS filter drops trajectories with ESS_i < 0.1 * N_i. The short-rollout marginal KL `KL(empirical_marginal(x_H) || pi_c)` measures stationarity over rollout length because H-step marginals converge to the stationary distribution when the kernel is reversible; this assumption fails when the density-ratio critic r_phi is poorly calibrated, in which case the KL reflects critic bias rather than distributional drift — which is why the critic is trained on forward- vs reverse-rollout samples rather than a Boltzmann surrogate.

## Contribution

(1) DB-MemDiff, a memory-conditioned diffusion training framework that couples a learned reverse-kernel detailed-balance residual with temperature/pressure/solvent-conditioned Boltzmann reweighting of explicit-solvent trajectories. (2) A design principle showing that detailed-balance consistency on the forward/reverse kernel pair is the structural property needed for long-horizon stationarity in learned biomolecular dynamics generators, beyond trajectory-likelihood fitting. (3) A stationarity evaluation protocol comparing generated equilibrium distributions against reference MD ensembles under temperature, pressure, and solvent-model shifts.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | LQ-Molecule 262-system benchmark | Matched explicit-solvent benchmarks with known ensemble targets |
| Dataset (external) | One fast-folding protein + one ligand-binding complex | Tests generality beyond the training benchmark |
| Primary metric | Ensemble-consistency score | Detects detailed-balance and marginal errors directly |
| Secondary metric | Condition-shift stress test (20 K offset; explicit→implicit solvent) | Probes the regime where reweighting alone fails |
| Baseline | LQ-Molecule | Tests whether DB residual adds thermodynamic consistency |
| Baseline | JAMUN | Tests noised-space sampling without reverse-kernel coupling |
| Baseline | FlashMD | Tests long-stride prediction without ensemble reweighting |
| Baseline | Post-hoc reweighted LQ-Molecule | Isolates architectural novelty from output reweighting |
| Ablation | DB-MemDiff w/o L_db | Isolates detailed-balance residual contribution |
| Ablation | DB-MemDiff w/ shared reverse head | Tests whether separate reverse parameterization matters |
| Calibration diagnostic | ESS of reweighting weights; residual-vs-surrogate-error regression | Validates the load-bearing assumption |

### Why this setup validates the claim

The claim is that coupling a learned reverse kernel to the forward memory-conditioned diffusion through a detailed-balance residual, under a temperature/pressure/solvent-reweighted target, yields more thermodynamically consistent long-horizon trajectories than strong trajectory or sampling baselines. The LQ-Molecule benchmark is the right testbed because it spans small molecules, peptides, proteins, and complexes under matched conditions where target ensemble ratios are estimable, so a detailed-balance residual has a meaningful ground truth. LQ-Molecule tests the base generative architecture without the residual, JAMUN tests noised-space sampling without reverse-kernel coupling, and FlashMD tests long-stride prediction without ensemble reweighting; each removes one load-bearing mechanism. The post-hoc reweighted LQ-Molecule baseline isolates whether the gain comes from the architectural residual or merely from reweighting outputs. The ablation removes only `L_db`, so any gap between full DB-MemDiff and the ablation is attributable to the detailed-balance term rather than to capacity or training budget. The external fast-folding protein and ligand-binding complex test whether the effect generalizes beyond the benchmark, and the condition-shift stress test (20 K offset; explicit→implicit solvent transfer) probes the regime where reweighting alone is known to fail. The ensemble-consistency score is the right primary metric because it jointly reflects marginal accuracy, temporal correlation, and local geometry, which is exactly the failure mode the residual is designed to suppress. The ESS and residual-vs-surrogate-error diagnostics validate the load-bearing assumption that the target-ensemble ratio is estimable.

### Expected outcome and causal chain

**vs. LQ-Molecule** — On a case where a peptide transitions between metastable conformations under a shifted temperature condition, LQ-Molecule produces trajectories whose short-time local geometry is plausible but whose long-horizon marginal drifts because its forward kernel is never constrained against a reverse kernel. Our method instead penalizes the squared log-ratio residual between forward and reverse kernels under the reweighted target, so inconsistent transitions receive per-step gradient signal. We expect a noticeable gap in ensemble-consistency on temperature-shifted and solvent-shifted subsets, with near-parity on in-distribution single-condition subsets.

**vs. JAMUN** — On a case requiring transfer to a longer peptide than those seen in training, JAMUN's walk-jump sampling produces noised-space samples that respect local physical priors but lack any explicit reverse-kernel consistency with the target ensemble, so long-horizon correlations can degrade. Our method instead couples forward and reverse kernels through the detailed-balance residual and anchors the marginal with the short-rollout reweighting objective. We expect DB-MemDiff to show a clear advantage in temporal-correlation and conformational-distribution metrics on out-of-training-length systems, while matching JAMUN on short local-geometry metrics.

**vs. FlashMD** — On a case with a long stride and a condition shift, FlashMD predicts positions and momenta accurately over long strides but has no mechanism tying its transition operator to a stationary target ensemble, so equilibrium properties can drift over hundreds of nanoseconds. Our method instead enforces detailed balance against the reweighted target and constrains H-step marginals via the density-ratio critic. We expect DB-MemDiff to show a measurable gap in equilibrium and time-dependent property reproduction on condition-shifted systems, with parity on short-stride, in-distribution systems.

**vs. Post-hoc reweighted LQ-Molecule** — On the condition-shift stress test, post-hoc reweighting of LQ-Molecule outputs can correct marginal bias only where the reweighting weights have non-collapsed ESS; where ESS collapses, the correction is noisy. Our method instead bakes the consistency into the kernel via `L_db`, so we expect DB-MemDiff to retain its advantage precisely on the low-ESS subsets where post-hoc reweighting degrades.

### What would falsify this idea

If the gain over LQ-Molecule is uniform across all subsets rather than concentrated on temperature-shifted, solvent-shifted, and out-of-training-length systems where the detailed-balance residual should matter most, the central claim is wrong. Likewise, if removing `L_db` leaves ensemble-consistency unchanged, the residual is not the load-bearing mechanism; and if the residual-vs-surrogate-error regression shows correlation > 0.5, the residual is measuring surrogate error rather than true non-reversibility.

## References

1. LQ-Molecule: Modeling all-atom biomolecular dynamics
