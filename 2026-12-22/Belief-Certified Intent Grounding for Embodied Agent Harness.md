# Belief-Certified Intent Grounding for Embodied Agent Harnesses

## Motivation

Existing embodied agent harnesses leave the grounding contract implicit: the harness paper 'Where Thought Meets the World' names a grounding gap between foundation-model intent and physical referents but provides only a taxonomic decomposition, while systems such as WorMI (world-model implantation) and GEA (generalist embodied agents) emit task intent or action tokens without any certified function of the current probabilistic belief state, so under partial observability a planner can emit a referent binding or action that is inconsistent with what the estimator actually believes. The root cause is structural: intent grounding, referent binding, and motion refinement are separate stages with no shared invariant, so consistency between the belief estimator and the emitted action is never checked and cannot be certified at emission time.

## Key Insight

If intent grounding is defined as a measurable map from the belief simplex to referent-bound action atoms with a deterministic projection back to the planner's token vocabulary, then belief-action consistency becomes an exact residual that the harness can certify before emission rather than a property hoped for after execution.

## Method

**What it is.** Belief-Certified Intent Grounding (BCIG) is a harness operator that takes the current belief state $b_t$ (particle set over object poses and robot configuration), the foundation-model planner's multimodal intent tokens $u_t$, and the candidate motion library $\mathcal{M}$ refined by a differentiable motion refiner $R_\theta$, and outputs a certified referent-bound action atom $a_t$ together with a certificate $(\rho_t, \sigma_t, \delta_t)$ where $\rho_t$ is the referent-binding residual, $\sigma_t$ the refinement-soundness residual, and $\delta_t$ the belief-consistency residual. It emits $a_t$ only when all three residuals are below thresholds $(\tau_\rho, \tau_\sigma, \tau_\delta)$; otherwise it returns a typed refusal that the planner must re-intent.

**Load-bearing assumption (stated explicitly).** The belief-consistency residual $\delta_t = \mathrm{TV}(p_{\mathrm{emit}}, p_{\mathrm{ref}})$ is a meaningful certificate only if the grounding map and the emission re-projection are *not* the same function: $p_{\mathrm{ref}}$ is computed by a frozen estimator-side referent map $\phi_{\mathrm{est}}$ that is never used in decoding, and $p_{\mathrm{emit}}$ is computed by a separately parameterized emission map $\phi_{\mathrm{emit}}$. If both were computed with the same $\phi$, $\delta_t$ would certify self-consistency of an operator with itself rather than consistency with the estimator's belief. We therefore fix $\phi_{\mathrm{est}}$ (frozen, never updated by the planner or refiner) and parameterize $\phi_{\mathrm{emit}}$ independently; the emitted atom's referent slot must also be in the planner vocabulary, checked before emission rather than absorbed into $\delta_t$.

**How it works.**

```pseudocode
Input: belief b_t = {(w_i, x_i)}_{i=1..N}  # particle weights, poses; N=256, stratified resampling
       planner intent tokens u_t (multimodal)
       motion library M, refiner R_theta
       frozen estimator referent map phi_est (never used in decoding)
       emission referent map phi_emit (separately parameterized)
       thresholds tau_rho, tau_sigma, tau_delta (calibrated, see below); max_reintent = 3

0.  # Vocabulary-coverage check (before any residual is computed)
    for each referent slot k in 1..K:
        if slot_k not in planner_vocabulary: return REFUSE("slot_out_of_vocabulary", k)

1.  # Identifiable referent-binding map (estimator side, frozen phi_est)
    phi = phi_est(u_t)                          # token -> embedding, frozen
    for each referent slot k in 1..K:
        e_k = phi[slot_k]                       # token embedding for slot k
        s_k(i) = <e_k, Psi(x_i)> / (||e_k|| ||Psi(x_i)||)   # Psi: pose featurizer
        p_k(i) = softmax_i( s_k(i) / T )        # T = 0.07
        hat_x_k = sum_i p_k(i) * x_i            # posterior-mean referent
        # identifiability: require top-1 posterior mass >= 0.5 and
        # Jacobian of phi w.r.t. slot tokens has full row rank on the
        # active slots (checked by finite-difference rank probe, tol 1e-4)
    rho_t = max_k ( 1 - max_i p_k(i) )          # referent-binding residual
    if rho_t > tau_rho: return REFUSE("unidentifiable_referent", rho_t)
    p_ref = {p_k}                               # posterior used to ground intent

2.  # Belief-conditioned intent grounding operator
    # intent is a function of belief, not of raw text alone
    g_t = Ground(u_t, {hat_x_k}, b_t)           # grounded intent vector
    a_intent = DecodeIntent(g_t)                # discrete intent atom

3.  # Refinement-soundness check
    m_0 = R_theta(a_intent, b_t)                # nominal motion
    # sample K=8 belief particles; refine each
    for j in 1..K:
        x_j ~ b_t
        m_j = R_theta(a_intent, delta(x_j))
        # soundness: refinement must stay within the belief support
        # and satisfy the task-level constraint predicate C(a_intent, .)
        sigma_j = max( 0, d_H(m_j, m_0) - kappa * d_H(x_j, hat_x) )
    sigma_t = max_j sigma_j                    # refinement-soundness residual
    if sigma_t > tau_sigma: return REFUSE("unsound_refinement", sigma_t)

4.  # Belief-consistency invariant between estimator and emitted action
    # project emitted atom back through the SEPARATE emission map phi_emit
    p_emit = ReferentPosterior(a_t, b_t; phi_emit)
    delta_t = TV( p_emit, p_ref )               # p_ref from step 1 (phi_est)
    if delta_t > tau_delta: return REFUSE("belief_inconsistent", delta_t)

5.  # Certified emission
    return a_t = (a_intent, m_0), certificate (rho_t, sigma_t, delta_t)
```

**Threshold calibration.** $\tau_\rho, \tau_\sigma, \tau_\delta$ are not asserted; they are calibrated on a held-out set of 512 known-correct/known-incorrect emissions drawn from EmbodiedBench failure slices (spatial-awareness, complex-instruction, and low-level manipulation subsets), choosing each threshold at the operating point that minimizes false-positive rate subject to a false-negative rate below 5% on the known-incorrect set. The same held-out set is used to report the false-positive/false-negative rates of the Jacobian rank probe.

**Why this design.** We chose a particle-based belief representation over a Gaussian or learned latent belief because the identifiability check in step 1 requires an explicit posterior over discrete referent hypotheses that can be re-projected after emission; the cost is that particle counts must be large enough for the top-1 mass test to be meaningful, which we accept by capping $N=256$ and using stratified resampling. We chose a finite-difference Jacobian rank probe over a learned identifiability head because a learned head would be trained on the same coupled data that causes the grounding gap and could not certify rank, accepting a small per-step compute overhead. We chose a typed refusal with bounded re-intent ($max=3$) over silent fallback to a default action because silent fallback hides the inconsistency and would make the certificate vacuous, accepting that some episodes terminate without action rather than acting unsafely. We chose a frozen estimator map $\phi_{\mathrm{est}}$ and a separately parameterized emission map $\phi_{\mathrm{emit}}$ over a single shared map because a shared map makes $\delta_t$ self-referential and vacuous; the cost is that $\delta_t$ now reflects genuine disagreement between two maps rather than guaranteed agreement. Unlike WorMI, which composes independently learned world models at test time through retrieval and attention, BCIG does not retrieve or fuse domain models; it certifies a single emitted atom against the current belief via a re-projection residual, so a domain expert would not describe it as a variant of world-model implantation or of retrieval-based grounding.

**Why it measures what we claim.** The referent-binding residual $\rho_t$ measures identifiable grounding because the softmax posterior over particles is assumed to concentrate on the true referent when the token embedding is aligned with the pose featurizer; this assumption fails when two objects share nearly identical pose features (e.g., stacked identical blocks), in which case $\rho_t$ reflects feature ambiguity rather than planner error. The refinement-soundness residual $\sigma_t$ measures feasible motion under partial observability because the Hausdorff deviation between refined and nominal motions is assumed to scale with the sampled belief deviation within the support; this assumption fails when the refiner is discontinuous at contact boundaries, in which case $\sigma_t$ reflects refiner instability rather than infeasibility. The belief-consistency residual $\delta_t$ measures the consistency invariant between estimator and emitted action because re-projecting the emitted atom through the separate emission map $\phi_{\mathrm{emit}}$ is assumed to recover the same posterior $p_{\mathrm{ref}}$ that the frozen estimator map $\phi_{\mathrm{est}}$ used to ground it; this assumption fails when the emitted atom carries a referent slot absent from the planner vocabulary (handled by the step-0 vocabulary check) or when $\phi_{\mathrm{emit}}$ and $\phi_{\mathrm{est}}$ disagree systematically, in which case $\delta_t$ reflects map disagreement rather than belief drift.

## Contribution

(1) A belief-certified intent grounding operator (BCIG) for embodied agent harnesses that emits a referent-bound action atom together with three explicit residuals (referent-binding, refinement-soundness, belief-consistency) and a typed refusal when certification fails. (2) An identifiable referent-binding map construction with an explicit posterior-mass and Jacobian-rank condition that makes the token-to-referent binding checkable at emission time rather than assumed. (3) A harness-level certificate interface that turns the grounding gap named by the harness analysis into a per-step, checkable contract between the belief estimator and the emitted action.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | EmbodiedBench vision-driven subsets | Standardized capability slices for grounding and manipulation failures |
| Dataset | Habitat 2.0 high-fidelity simulator | Tests unsafe-action reduction beyond EmbodiedBench |
| Primary metric | Certified action success rate | Measures safe, valid emissions rather than raw completion |
| Secondary metric | Unsafe-action rate (collisions, wrong-object grasps) | Quantifies practical safety benefit of certification |
| Secondary metric | False-positive / false-negative rate of rank probe | Validates identifiability check on known ground truth |
| Baseline | Generalist Embodied Agent (GEA) | Tests unified policy without harness certification |
| Baseline | WorMI test-time composition | Tests world-model fusion without referent certification |
| Baseline | CoTS collaborative tree search | Tests planning search without belief-certified emission |
| Baseline | Shielded RL / constrained-MDP runtime verifier | Tests whether re-projection residual reduces to a standard constraint |
| Ablation-of-ours | BCIG without refusal gate | Isolates contribution of typed refusals and bounded re-intent |
| Ablation-of-ours | BCIG with shared phi (self-referential delta_t) | Isolates contribution of separate phi_est / phi_emit |
| Ablation-of-ours | BCIG with fixed geometric matcher replacing learned encoder | Tests assumption A (posterior concentration) |

### Why this setup validates the claim

EmbodiedBench is the right testbed because it separates high-level semantic tasks from low-level navigation and manipulation, exactly where referent ambiguity and refinement soundness should matter. Habitat 2.0 adds a high-fidelity simulator where unsafe actions (collisions, wrong-object grasps) can be counted directly, testing whether certification reduces practical harm beyond benchmark completion. GEA tests whether a strong unified policy alone suffices; WorMI tests whether test-time world-model composition substitutes for atom-level certification; CoTS tests whether collaborative search fixes grounding without belief re-projection; the shielded-RL / constrained-MDP verifier tests whether BCIG's re-projection residual is reducible to a standard runtime constraint. The primary metric, certified action success rate, is deliberately stricter than task completion: an episode counts only when the emitted atom passes all three residual gates and completes the intended step. The refusal-gate ablation removes the gate, so any gain from BCIG must come from refusing unidentifiable referents and unsound refinements rather than from the motion refiner alone. The shared-phi ablation makes $\delta_t$ self-referential, isolating the contribution of the separate emission map. The fixed-geometric-matcher ablation replaces the learned referent encoder, testing whether the learned encoder is doing the grounding work. Together these choices make the central claim falsifiable: if BCIG's advantage appears uniformly across all subsets, including ones without referent ambiguity or contact-boundary refinement, the proposed causal mechanism is not supported.

### Expected outcome and causal chain

**vs. Generalist Embodied Agent (GEA)** — On a case where two similar objects are present and the instruction refers to one by spatial relation, GEA emits an action atom directly from its unified policy without checking posterior referent mass, so it can bind the wrong object and fail at manipulation. Our method instead computes the referent posterior, refuses when top-1 mass is below threshold, and forces re-intent, so we expect a noticeable gap on EmbodiedBench's spatial-awareness and complex-instruction subsets but near parity on high-level semantic tasks where referents are unambiguous.

**vs. WorMI test-time composition** — On a case where the agent enters an unseen domain and retrieves a world model, WorMI fuses domain knowledge through attention but does not re-project the emitted atom against the current particle belief, so an inconsistent referent can survive composition. Our method instead checks the belief-consistency residual after emission and refuses mismatches, so we expect BCIG to outperform WorMI specifically on unseen-domain low-level manipulation cases, with the largest gains where retrieved models disagree with the current belief.

**vs. CoTS collaborative tree search** — On a long-horizon collaborative task where the plan is updated frequently, CoTS searches over LLM-driven plans but lacks an atom-level soundness check, so a refined motion can leave the belief support at a contact boundary and still be executed. Our method instead samples belief particles, checks Hausdorff deviation of refined motions, and refuses unsound refinements, so we expect fewer unsafe actions and higher certified success on long-term planning subsets, while CoTS may remain competitive on purely communicative steps.

**vs. Shielded RL / constrained-MDP runtime verifier** — A standard runtime verifier checks a fixed constraint predicate on the emitted action but does not re-project the action through an independent referent map against the estimator's belief. We expect BCIG to match the verifier on constraint violations but to additionally reduce wrong-object grasps on referent-ambiguous subsets, where the verifier has no belief-consistency signal; if the verifier matches BCIG everywhere, the re-projection residual is reducible to a standard constraint and the novelty claim is weakened.

### What would falsify this idea

If BCIG's gain over GEA, WorMI, and CoTS is uniform across all EmbodiedBench subsets rather than concentrated on referent-ambiguous, unseen-domain, and contact-boundary cases, the central claim that certification targets identifiable grounding and refinement soundness is wrong. Likewise, if removing the refusal gate produces no degradation in certified action success, or if the shared-phi ablation shows no drop in $\delta_t$'s discriminative power, the typed-refusal and separate-emission-map mechanisms are not doing the causal work claimed.

## References

1. Where Thought Meets the World: Anatomy of Embodied Agent Harnesses
