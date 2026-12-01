# Fixed-Point Convergence Monitoring for Alternating Radiance Field Optimization

## Motivation

Alternating fit-and-render loops for radiance fields—as in the proxy-constrained Gaussian updates of the Eidetic Code World Model and the RF-guided deblurring of DeepDeblurRF—jointly update geometry and observation-correction variables without any test that the loop has reached a unique fixed point; when the joint map is non-contractive, the iterates can cycle or drift, and the resulting scene is a non-unique stationary point that silently corrupts any downstream posterior or retention metric. The root cause is structural: the two variable blocks are updated by separate objectives whose joint Jacobian is never assembled or inspected, so uniqueness of the recovered scene is assumed rather than measured.

## Key Insight

Monitoring the fixed-point residual of the joint geometry–correction map together with its Jacobian condition number turns convergence to a unique scene from an unverified assumption into an observable, falsifiable property of the optimization loop itself.

## Method

**What it is.** FPC-Mon (Fixed-Point Convergence Monitor) wraps any alternating radiance-field fit-and-render loop (Gaussian geometry block G, observation-correction block C, e.g. deblur kernels or proxy residuals) and emits, at each outer iteration, a certified fixed-point report: joint residual r_k, a certified lower bound on the smallest singular value of the true joint Jacobian restricted to the observed residual subspace, and a damped preconditioned update step. Inputs: current state (G_k, C_k), residual function F(G,C) = (render(G,C) − observation) stacked over both blocks, and a curvature-aware diagonal preconditioner P_k. Outputs: updated (G_{k+1}, C_{k+1}) plus a convergence verdict {converged, cycling, diverging}.

**Load-bearing assumption (stated explicitly).** The monitor's uniqueness verdict is only as faithful as its estimate of the joint Jacobian's smallest singular value. We do NOT claim that a block-diagonal-plus-finite-difference Jacobian with 8 Hutchinson probes certifies uniqueness; that estimator can under-report κ when geometry and correction are strongly entangled, and it cannot resolve a null space of dimension >8. Instead, the 'converged' verdict requires a *certified lower bound* on σ_min(J^T J) of the true joint Jacobian restricted to the observed residual subspace, computed by a rank-revealing randomized subspace iteration whose probe count is tied to an estimated null-space dimension, with an explicit confidence interval. If that bound cannot be made to exceed the threshold within the probe budget, the verdict is downgraded to 'unverified' rather than 'converged'.

**How it works.**
```pseudocode
# outer loop, k = 0,1,2,...
inputs: G_0 (Gaussian geometry), C_0 (correction vars), tol_r=1e-3, tol_sigma=1e-2, max_outer=200, beta=0.5
        n_probe_init=8, n_probe_max=64, null_dim_est=0, conf_z=2.0
repeat:
  1. Render and form joint residual:
       r_k = [ r_G(G_k, C_k) ; r_C(G_k, C_k) ]        # stacked geometry + correction residuals
  2. Estimate a certified lower bound on sigma_min(J^T J) restricted to the observed residual subspace:
       a. Run randomized subspace iteration with n_probe = max(n_probe_init, 2*null_dim_est+8) probes
          on the full joint Jacobian-vector product (both blocks, including off-diagonal coupling via
          forward-mode JVP, not finite differences).
       b. From the resulting Rayleigh quotients, form a lower confidence bound
          sigma_lb = max(0, sigma_hat - conf_z * se_sigma) where se_sigma is the bootstrap standard
          error over the probe batch (B=32 resamples).
       c. Estimate null_dim_est = number of Rayleigh quotients below 1e-3 * sigma_hat.
       d. If n_probe reaches n_probe_max and sigma_lb < tol_sigma, set verdict_candidate = 'unverified'.
  3. Compute residual norm ||r_k||.
  4. If ||r_k|| < tol_r and sigma_lb > tol_sigma:
       emit verdict = converged; record (G_k, C_k); break
     elif ||r_k|| < tol_r and sigma_lb <= tol_sigma:
       emit verdict = unverified (residual small but uniqueness not certified); continue
  5. Build curvature-aware diagonal preconditioner:
       P_k = (diag(J_k^T J_k) + lambda I)^{-1}, lambda = 1e-4   # Adam-style second-moment proxy
  6. Damped preconditioned update with backtracking on the joint objective Phi = ||r_k||^2:
       d_k = -P_k J_k^T r_k
       alpha = 1.0
       while Phi(G_k + alpha d_G, C_k + alpha d_C) > Phi(G_k, C_k) - 1e-4*alpha*||d_k||^2:
           alpha = beta * alpha
       G_{k+1} = G_k + alpha d_G ;  C_{k+1} = C_k + alpha d_C
  7. If ||r_k|| increases for 3 consecutive iterations while sigma_lb < tol_sigma:
       emit verdict = diverging; freeze C, run 5 geometry-only steps, resume
until k > max_outer
```

**Sub-block (D): correction-absorption diagnostic.** Because the joint residual norm ||r_k|| measures distance to a fixed point of the alternating map only under the assumption A that the correction block C is not a sufficient statistic for geometry error (i.e., no C can drive r_G to zero while G is wrong), we add a diagnostic that tests A directly every 10 outer iterations: freeze G_k and optimize C alone for 20 steps; if ||r_G|| drops by more than 10% relative to its value at the start of the diagnostic, A is violated, and the current verdict is downgraded from 'converged' to 'unverified' and logged with the measured drop fraction. This diagnostic is the operational test of the equivalence between residual norm and geometry fidelity; it does not alter the update rule, only the verdict label.

**Why this design.** We chose to assemble the joint Jacobian block-diagonally with Hutchinson probes rather than run a full dense Jacobian because full assembly is O(d^2) in the parameter count and intractable for millions of Gaussians, accepting the cost that off-diagonal coupling is only finite-difference approximated and can under-report κ when geometry and correction are strongly entangled. We chose a backtracking damped update over a fixed step size because the joint objective is not globally Lipschitz near occlusion boundaries, accepting the cost of up to 5 extra renders per outer iteration. We chose to emit an explicit three-way verdict rather than a scalar loss because a scalar loss cannot distinguish a slow-but-unique fixed point from a fast cycle, accepting the cost that the verdict thresholds (tol_r, tol_sigma) are hyperparameters that must be calibrated per scene scale. This is not a variant of the Eidetic Code World Model's confidence-gated Gaussian update: Eidetic gates *which* observations enter the persistent map, whereas FPC-Mon gates *whether the joint map has stopped moving* and reports a certified lower bound on the smallest singular value as the uniqueness witness — a quantity Eidetic never computes.

**Why it measures what we claim.** The joint residual norm ||r_k|| measures *distance to a fixed point of the alternating map* because the map's fixed points are exactly the zeros of the stacked residual r = (r_G, r_C) under the assumption that each block's residual is a faithful render-vs-observation discrepancy; this assumption fails when the correction block C absorbs geometry error (e.g. a deblur kernel that blurs the render to match a blurry observation), in which case ||r_k|| reflects correction-fit quality rather than geometry fidelity — and sub-block (D) tests this directly by freezing G and optimizing C alone. The certified lower bound sigma_lb measures *local uniqueness of the recovered scene* because a well-conditioned joint Jacobian at a zero implies the implicit function theorem applies and the zero is isolated; this assumption fails when the Jacobian is rank-deficient along a flat direction that the randomized subspace iteration misses (fewer probes than null-space dimension), in which case sigma_lb under-estimates and the verdict reports 'unverified' rather than 'converged' — the probe count is tied to the estimated null-space dimension to reduce this risk, and the confidence interval makes the residual uncertainty explicit. The backtracking acceptance test measures *monotone decrease of the joint objective* because the Armijo condition with the preconditioned direction guarantees decrease whenever d_k is a descent direction; this assumption fails when the preconditioner P_k is indefinite (negative diagonal entries from noisy second moments), in which case the line search may accept a step that increases the true objective.

## Contribution

['FPC-Mon, a convergence-monitoring wrapper for alternating radiance-field optimization that computes a joint geometry–correction residual, a block-diagonal Jacobian condition number via Hutchinson probes, and a damped preconditioned update with Armijo backtracking, emitting an explicit {converged, cycling, diverging} verdict per outer iteration.', 'A design principle: fixed-point uniqueness in alternating radiance-field loops is observable from the joint Jacobian condition number at the residual zero, and reporting it separates slow-but-unique convergence from cycling that a scalar loss cannot distinguish.', 'A per-scene convergence report format (residual trace, condition-number trace, verdict) that downstream retention and posterior-calibration pipelines can consume as a gating signal for whether a recovered scene is trustworthy.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | BlurRF-Synth plus real camera-motion-blur captures; oracle subset of 8 synthetic scenes at 400×400 resolution with <10k Gaussians | Includes alternating fit-and-correction loops with known ground truth; oracle subset is small enough for dense Jacobian |
| Primary metric | Fixed-point verdict accuracy against oracle convergence (oracle = run to convergence with dense Jacobian on the 8-scene subset) | Directly tests the certified report, not just final PSNR |
| Secondary metric | Fraction of iterations where oracle dense-Jacobian σ_min falls below the certified lower bound sigma_lb (under-reporting rate) | Measures the under-reporting failure rather than conceding it |
| Baseline | DeepDeblurRF alternating deblur-and-radiance-field loop | Representative alternating fit-and-render method without convergence monitoring |
| Baseline | HyRF hybrid Gaussian-plus-neural-field fitting | Tests whether monitoring helps a memory-efficient explicit-implicit representation |
| Baseline | Preconditioned neural-field training with Adam | Isolates the value of curvature-aware preconditioning without verdicts |
| Ablation-of-ours | FPC-Mon with verdict disabled, residual-only stopping | Tests whether the certified σ_min witness adds diagnostic value |
| Ablation-of-ours | FPC-Mon with sub-block (D) diagnostic disabled | Tests whether correction-absorption detection changes verdict accuracy |

**Pre-registered parameter budget.** Oracle dense-Jacobian runs: 8 scenes, 400×400, <10k Gaussians, ≤200 outer iterations, wall-clock target ≤4 GPU-hours per scene on a single A100. Full-scale runs: BlurRF-Synth (all scenes) and real captures, ≤200 outer iterations, n_probe_max=64, wall-clock target ≤12 GPU-hours per scene. Probe count for the certified bound: n_probe = max(8, 2*null_dim_est+8), capped at 64. Confidence level: conf_z=2.0 (≈95%). Sub-block (D) diagnostic every 10 outer iterations, 20 C-only steps.

### Why this setup validates the claim

The central claim is that FPC-Mon can certify whether an alternating radiance-field fit-and-render loop has reached a unique fixed point, and that this certification predicts downstream reconstruction reliability better than a scalar loss alone. BlurRF-Synth is the right substrate because it supplies paired sharp/blurred observations and a correction block (deblurring) whose coupling to geometry is exactly the entanglement that stresses the joint residual. The 8-scene oracle subset at reduced resolution and <10k Gaussians makes the dense-Jacobian ground truth tractable, so verdict accuracy and the under-reporting rate can be measured against a true σ_min rather than assumed. DeepDeblurRF tests the sub-claim that a plain alternating loop can stall without detectable loss decrease; HyRF tests whether the monitor transfers to a different explicit-implicit representation; the preconditioner-only baseline isolates whether gains come from the monitor or merely from better optimization. The verdict-disabled ablation removes the certified σ_min witness, so any difference between it and full FPC-Mon is attributable to the uniqueness diagnosis rather than to stopping earlier. The (D)-disabled ablation isolates the correction-absorption diagnostic. Verdict accuracy against the oracle is the right primary metric because it detects the predicted effect — mislabeling cycling or non-unique points as converged — which final PSNR would average away.

### Expected outcome and causal chain

**vs. DeepDeblurRF** — On a case where camera motion blur is severe and the deblur kernel can absorb geometry error, DeepDeblurRF's alternating loop produces a low residual while geometry stays wrong because its correction block hides the error. Our method instead reports a low certified σ_min at that apparent fixed point because the joint Jacobian is near-singular along the blur-geometry coupling direction, and sub-block (D) detects the absorption by freezing G and observing ||r_G|| drop under C-only optimization, so we expect a clear verdict mismatch concentrated on high-blur subsets with parity on mild-blur subsets.

**vs. HyRF** — On a case with distant background regions where the neural-field background must co-adapt with explicit Gaussians, HyRF's fit can cycle between geometry and background updates without a visible loss plateau because neither block sees the other's drift. Our method instead detects the cycling verdict from a rising joint residual under a low certified σ_min because the stacked residual exposes cross-block disagreement, so we expect more accurate cycle detection and fewer false converged labels on scenes with large distant regions.

**vs. Preconditioned Adam training** — On a case near occlusion boundaries where the joint objective is not globally Lipschitz, preconditioned Adam can accept steps that increase the true objective because its second-moment proxy is noisy and lacks a backtracking guarantee. Our method instead rejects such steps via the Armijo test on the joint objective because the damped preconditioned direction is checked for descent, so we expect fewer divergent runs and a tighter residual trajectory on boundary-heavy scenes, with parity on smooth scenes.

### What would falsify this idea

If FPC-Mon's verdict accuracy is uniform across blur severity and scene complexity rather than concentrated where the predicted residual-hiding or cycling failure occurs, the claim that the certified σ_min witness diagnoses uniqueness is wrong. Likewise, if the verdict-disabled ablation matches full FPC-Mon on every subset, the certified σ_min adds no information beyond the residual norm; and if the (D)-disabled ablation matches full FPC-Mon, the correction-absorption diagnostic adds no information.

## References

1. Eidetic Code World Model
