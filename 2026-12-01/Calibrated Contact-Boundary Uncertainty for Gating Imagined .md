# Calibrated Contact-Boundary Uncertainty for Gating Imagined Robot Rollouts

## Motivation

Across the current generation of robot world models — DreMa's Gaussian-splatting digital twins, EnerVerse's chunk-wise video diffusion, and Mundo's editable scene programs — the forward model emits a single point-estimate scene state (layout, motion, contact) and the downstream policy head or data generator consumes it unconditionally. Mundo in particular executes a scene program to compute motion and contact under specified actions and forces, then renders proxy frames to guide a video model, but the recovered layout and the coarse geometric proxy carry no calibrated statement of where contact is or is not actually occurring; the same is true of DreMa's imagined object configurations. The root cause is structural: these pipelines treat a point estimate of contact geometry as sufficient for action generation, so hallucinated contact boundaries (a gripper that appears to close on air, a proxy that reports contact one frame early) propagate into imitation data and executed actions with no mechanism to detect them.

## Key Insight

Contact events are physical threshold crossings of a signed distance field, so the probability that a predicted contact boundary is wrong is a deterministic, differentiable function of the predicted clearance at that boundary — a quantity the world model already computes but discards — which makes contact uncertainty estimable from geometry rather than from the model's opaque log-probabilities.

## Method

**A. What it is.** CBU (Contact-Boundary Uncertainty) is a module attached to a world model's forward prediction that consumes the predicted scene state (object poses, coarse proxy geometry, per-step signed clearance between end-effector and object surfaces) and produces a per-contact probability distribution over whether a contact event at each boundary is real, spurious, or missing, plus a scalar calibrated rejection score. Its outputs gate (i) the policy head's action chunk and (ii) whether an imagined rollout is admitted into the imitation-data buffer.

**Load-bearing assumption (stated explicitly).** CBU assumes the signed clearance `d_c` computed against the world model's coarse proxy geometry is a faithful, unbiased indicator of true contact — i.e., the proxy surface is a zero-mean-offset approximation of the true object surface, so that `d_c` crosses zero exactly when the end-effector truly contacts the object. This assumption is load-bearing: if the proxy is systematically offset by ε (e.g., a Gaussian-splatting reconstruction that under-estimates object extent), the zero-crossing shifts by ε and flips the contact label for all clearances in [−ε, ε] — exactly the borderline band the evidence model is asked to classify. The feature vector `x_c` contains no term that distinguishes true clearance from proxy offset, so this label noise is irreducible in the chosen representation. CBU mitigates (does not eliminate) this by (a) feeding proxy curvature as a feature and (b) calibrating and rejecting on a clearance interval rather than a point clearance (Phase 1b below), and by fitting the conformal threshold on imagined rollouts with force-labeled contact using block-wise conformal over temporally contiguous segments (Phase 3b below), so that exchangeability holds between calibration and deployment items.

**B. How it works.**

```pseudocode
INPUT: world-model rollout R = {(s_t, a_t)}_{t=1..T}
       s_t = (poses_t, proxy_mesh_t, clearance_t, contact_flag_t)
       calibration set D_cal of contact-rich episodes with ground-truth
         contact labels (from force/torque or tactile sensing)
       calibration set D_cal^imag of imagined rollouts from the same
         world-model checkpoint, with contact labels from force/torque
         on the real episodes they were generated from

PHASE 1 — Boundary extraction (per step t)
  for each candidate contact c in contact_flag_t:
      d_c(t)  = signed clearance between end-effector point and proxy surface
      n_c(t)  = surface normal at nearest proxy vertex
      v_c(t)  = relative normal velocity (finite difference of d_c)
      x_c(t)  = [d_c, v_c, |d_c|*|v_c|, proxy_curvature, n_c·a_t]  # 5-d feature

PHASE 1b — Proxy-geometry uncertainty interval
  for each candidate contact c:
      sigma_c(t) = per-vertex reconstruction variance at the nearest proxy
                   vertex (from splatting scale or ensemble of K=5 proxy
                   meshes; if unavailable, set sigma_c = 0 and flag)
      d_lo(t) = d_c(t) - 1.96 * sigma_c(t)
      d_hi(t) = d_c(t) + 1.96 * sigma_c(t)
      # contact probability is P(interval straddles zero)
      # operationalized as the fraction of the interval on the negative side
      p_geom_c(t) = clip( (0 - d_lo) / (d_hi - d_lo + 1e-8), 0, 1 )

PHASE 2 — Per-contact evidence model
  p_c = sigma( MLP_theta(x_c(t)) )   # MLP, 2x64 hidden, GeLU, sigmoid
  # p_c = P(contact c is a true physical contact | geometry)
  # combined evidence: p_c^comb = 0.5 * p_c + 0.5 * p_geom_c

PHASE 3 — Calibration (fit on D_cal, once per world-model checkpoint)
  temperature T*  = argmin_T  E_{(c,y)~D_cal}[ BCE( sigma(logit(p_c^comb)/T), y ) ]
  # scalar temperature fit by 1-D grid search over [0.1, 10], 200 points
  # conformal threshold: q = (1-alpha) quantile of |p_c^T* - y| on D_cal,
  #   alpha = 0.1  -> 90% marginal coverage guarantee on contact labels

PHASE 3b — Block-wise conformal on imagined rollouts
  # fit q on D_cal^imag rather than D_cal alone, to restore exchangeability
  # between calibration and deployment items
  partition D_cal^imag into contiguous temporal blocks of length L=8
    (matching the action-chunk horizon)
  for each block b:
      nonconformity_b = max_{c in b} |p_c^T* - y_c|
  q = (1-alpha) quantile of {nonconformity_b} over blocks, alpha = 0.1
  # block-wise quantile respects temporal correlation within a block;
  # report per-block coverage as a diagnostic

PHASE 4 — Rollout gating
  for each step t in R:
      score_t = max_c |p_c^T* - 0.5| * 2      # margin, in [0,1]
      reject_t = (score_t < tau)  where tau = 1 - 2*q   # from conformal q
      if reject_t: mark step t as UNCERTAIN
  if any step in R marked UNCERTAIN:
      rollout R is REJECTED from imitation buffer
  else:
      policy head emits action chunk a_{t:t+8} only for steps with
      p_c^T* > 0.5 for all c  (contact-consistent actions)

OUTPUT: per-contact calibrated probabilities, per-rollout accept/reject,
        gated action chunk
```

**C. Why this design.** We chose to derive contact uncertainty from the signed clearance field rather than from the world model's own predictive log-probability because contact is a threshold event on a geometric quantity, and the clearance is already computed by the proxy (Mundo's scene program, DreMa's splatting geometry), so we get a physically grounded signal at zero extra forward cost — accepting the cost that the module is only as good as the proxy geometry, which we mitigate by feeding proxy curvature as a feature and by propagating per-vertex reconstruction variance into a clearance interval (Phase 1b). We chose temperature scaling plus split-conformal calibration over an end-to-end trained uncertainty head because conformal prediction gives a distribution-free marginal coverage statement on contact labels, which is what the gating decision requires; the cost is that coverage is marginal over the calibration distribution, not per-scene conditional, so we report per-category coverage as a diagnostic. We chose a per-contact binary evidence model over a per-rollout scalar because the failure mode we target is a single hallucinated boundary inside an otherwise plausible rollout — a per-rollout score would average that boundary away. We chose block-wise conformal on imagined rollouts (Phase 3b) over episode-level conformal on real episodes alone because adjacent rollout steps share contact state, so exchangeability between calibration and deployment items requires respecting temporal blocks. A domain expert would not describe this as a variant of Mundo, DreMa, or EnerVerse: those papers generate scene states and consume them; CBU adds a calibration layer whose output is a coverage-guaranteed rejection rule, and the closest named prior method — temperature-scaled confidence gating of LLM log-probs — is structurally different because our signal is a geometric clearance, not a token likelihood.

**D. Why it measures what we claim.** The per-contact probability `p_c = sigma(MLP(x_c))` measures the probability that a predicted contact boundary is physically real because the signed clearance `d_c` crosses zero exactly when the end-effector surface intersects the proxy surface, under the assumption that the proxy mesh is a faithful coarse geometry of the true object (zero-mean offset); this assumption fails when the proxy is systematically offset (e.g., a splatting reconstruction that under-estimates object extent), in which case `p_c` reflects proxy error rather than contact reality — which is why Phase 1b propagates per-vertex reconstruction variance into a clearance interval and Phase 3b calibrates on imagined rollouts. The temperature `T*` measures the calibration of `p_c` because it is fit by minimizing held-out BCE, under the assumption that `D_cal` and the deployment distribution share contact-label statistics; this assumption fails under distribution shift to unseen object categories, in which case `T*` reflects the calibration set's bias. The conformal threshold `q` measures a 90% marginal coverage guarantee on contact labels because split-conformal prediction is valid under exchangeability of calibration and test contact features; this assumption fails when rollout steps are temporally correlated (adjacent frames share contact state), in which case `q` under-covers and the rejection rate is optimistic — which is why Phase 3b uses block-wise conformal over contiguous segments of length L=8. The margin `score_t` measures how far a step's most uncertain contact is from the decision boundary because it is a monotone transform of `|p_c^T* - 0.5|`, under the assumption that calibrated probability margin correlates with contact correctness; this assumption fails when the MLP is overconfident on out-of-distribution geometry, in which case `score_t` reflects MLP extrapolation rather than true uncertainty.

## Contribution

(1) A contact-boundary uncertainty module (CBU) that converts the world model's discarded signed-clearance field into per-contact calibrated probabilities with a split-conformal rejection rule, gating both policy-head actions and imitation-data admission. (2) A design principle: contact uncertainty in robot world models is best estimated from geometric threshold structure rather than from the generative model's predictive likelihood, and this estimation is cheap because the clearance is already computed by proxy-based world models. (3) An evaluation protocol that measures rejection precision/recall against force-torque contact labels and downstream policy success under gated versus ungated imagined rollouts.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | Public Franka contact-rich manipulation dataset with force/torque contact labels (e.g., a subset of RoboSet or BridgeData with F/T channels); 200 real episodes for D_cal, 100 held-out real episodes for test; imagined rollouts generated from one open world-model checkpoint (e.g., EnerVerse-A or DreMa) on the same task suite | Ground-truth contact events enable calibration and coverage checks; single accessible proxy keeps timeline to 3–6 months |
| Calibration/test split | D_cal: 200 real episodes + 2,000 imagined rollouts (block length L=8); test: 100 real episodes + 1,000 imagined rollouts; pre-registered before any tuning | Prevents leakage and makes coverage claim auditable |
| Primary metric | Selective rollout precision at fixed rejection rate (20% rejection) | Directly tests whether gating admits correct rollouts |
| Secondary metric | Downstream policy success rate on 20 real-robot contact-rich trials per task (3 tasks: peg-in-hole, drawer open, thin-object grasp), plus data-efficiency curve (success vs. #admitted rollouts) | Tests closed-loop effect on policy learning, not just gate accuracy |
| Baseline | Uncalibrated MLP contact head (same 2x64 GeLU MLP, no temperature, threshold=0.5) | Tests value of temperature + conformal calibration |
| Baseline | Per-rollout scalar uncertainty gate (mean of p_c over all contacts and steps, threshold tuned on D_cal) | Tests necessity of per-contact boundary resolution |
| Baseline | World-model predictive log-prob gating (mean per-step log-likelihood of predicted frames, threshold tuned on D_cal) | Tests geometric clearance signal vs likelihood signal |
| Ablation-of-ours | CBU without conformal threshold (margin-only, tau=0.5) | Isolates coverage guarantee from margin heuristic |
| Ablation-of-ours | CBU without Phase 1b interval (point clearance only) | Isolates proxy-uncertainty propagation |
| Ablation-of-ours | CBU with episode-level conformal on D_cal only (no Phase 3b) | Isolates block-wise imagined-rollout calibration |

### Why this setup validates the claim

The central claim is that per-contact, coverage-guaranteed rejection of imagined rollouts removes hallucinated contact boundaries that corrupt imitation data, without discarding valid rollouts. The uncalibrated MLP baseline tests the sub-claim that calibration — not just a learned contact classifier — is what produces trustworthy gating: if raw sigmoid scores gate as well as calibrated ones, temperature and conformal steps are doing nothing. The per-rollout scalar baseline tests the sub-claim that per-contact resolution is necessary: if averaging contact evidence over a rollout matches CBU, the targeted failure mode (one bad boundary inside a plausible rollout) is not real. The log-prob baseline tests whether geometric clearance carries information the world model's own likelihood lacks. The no-conformal ablation isolates the coverage guarantee from the margin heuristic; the no-interval ablation isolates the proxy-uncertainty propagation; the no-block-wise ablation isolates the imagined-rollout calibration. Selective rollout precision at a fixed rejection rate is the right metric because it measures exactly the tradeoff CBU claims to improve — how many admitted rollouts are contact-correct — and it is falsifiable: gains must concentrate on rollouts containing a single spurious or missing contact, not appear uniformly. The downstream policy success rate and data-efficiency curve test whether the gate's precision translates into better imitation learning, which is the significance claim.

### Expected outcome and causal chain

**vs. Uncalibrated MLP contact head** — On a case where proxy geometry is slightly offset so raw sigmoid scores cluster near 0.6 for both real and spurious contacts, the baseline admits rollouts with hallucinated boundaries because its scores are uncalibrated and its threshold is arbitrary. Our method instead rescales logits by a temperature fit on held-out contact labels and sets the rejection threshold from a conformal quantile, so the same ambiguous score is pushed below the rejection boundary. We expect a noticeable precision gap on rollouts with borderline clearance, with near-parity on rollouts with unambiguous contact.

**vs. Per-rollout scalar uncertainty gate** — On a case where a long rollout contains one step with a spurious contact boundary but all other steps are clean, the baseline averages the uncertainty across steps and admits the rollout because the single bad boundary is diluted. Our method instead computes a per-contact margin and rejects the rollout if any step falls below threshold, so the isolated hallucination triggers rejection. We expect the gap to concentrate on rollouts with exactly one anomalous contact step, with parity on rollouts whose errors are spread across many steps.

**vs. World-model predictive log-prob gating** — On a case where the world model confidently predicts a plausible-looking but physically impossible contact (e.g., end-effector passing through a thin object), the baseline admits it because the predicted frames have high likelihood under the generative model. Our method instead reads the signed clearance crossing zero and flags the contact as geometrically inconsistent. We expect higher selective precision on thin-geometry and fast-approach subsets, with parity on slow, thick-object contacts where likelihood and geometry agree.

**vs. CBU without Phase 1b interval** — On a case where the proxy under-estimates object extent by ε, the point-clearance variant flips contact labels for all d_c in [−ε, ε] and its calibrated probabilities track proxy error. Our method instead propagates per-vertex reconstruction variance into a clearance interval and defines contact probability as the fraction of the interval on the negative side, so borderline contacts are flagged as uncertain rather than confidently mislabeled. We expect higher selective precision on splatting-reconstructed scenes with known surface bias, with parity on clean meshes.

**vs. CBU without Phase 3b block-wise conformal** — On a case where adjacent rollout steps share contact state, episode-level conformal on real episodes alone under-covers because calibration and deployment items are not exchangeable. Our method instead fits q on imagined rollouts using block-wise nonconformity over contiguous segments of length L=8, restoring exchangeability. We expect the nominal 90% coverage to be closer to empirical coverage on imagined rollouts, and higher selective precision on temporally correlated rollouts, with parity on i.i.d. steps.

### What would falsify this idea

If CBU's precision gain over the uncalibrated and per-rollout baselines is uniform across all rollout categories rather than concentrated on rollouts containing isolated spurious or missing contacts, the claimed per-contact mechanism is not what produces the improvement. Likewise, if the no-conformal ablation matches full CBU, the coverage guarantee contributes nothing and the central calibration claim is wrong; if the no-interval and no-block-wise ablations match full CBU, the proxy-uncertainty and imagined-rollout calibration repairs contribute nothing.

## References

1. Mundo: Towards Customizable World Models
