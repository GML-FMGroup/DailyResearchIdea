# Envelope-Certified Compositional Interfaces for Layered Dexterous Manipulation

## Motivation

Layered dexterous manipulation systems hand off task descriptions, trajectories, and residual controls as informal empirical signals rather than checkable constraints; the survey in Hierarchical Policy Learning for Dexterous Manipulation: Status and Future names the System 2/System 1/System 0 interface but provides no formal invariant or closure rule that composition preserves feasibility, while methods such as Scaffolding Dexterous Manipulation with Vision-Language Models and DexHandDiff refine coarse trajectories or diffusion plans without certifying contact-force and penetration invariants across layer boundaries. The root cause is structural: each layer optimizes locally and no shared, executable contract binds the upper layer's declared feasibility envelope to the lower layer's executed contact state, so infeasible or contact-inconsistent compositions are only discovered after execution and cannot be attributed or repaired at the interface where they arose.

## Key Insight

Compositional feasibility is preserved exactly when System 1's contact-consistency certificate is a conservative, interval-overapproximated subset of System 2's declared feasibility envelope and System 0's residual policy is projected onto the same certificate set, making the three-layer stack a closed-loop contract whose violations are detectable at the interface rather than only in the environment.

## Method

**What it is.** We introduce Envelope-Certified Composition (ECC), a compositional interface contract for a three-layer dexterous manipulation stack. ECC takes as input a task annotation and visual scene at System 2, produces a feasibility envelope (reachable contact sets, object affordances, goal predicates) and a motion trajectory with a contact-consistency certificate at System 1, and enforces the certificate as runtime constraints in a contact-aware residual policy at System 0, with a feedback-loop closure check that can reject and re-query the upper layer. Its outputs are certified trajectories, executed contact states, and a per-goal compositional closure verdict.

**Load-bearing assumption (stated explicitly).** ECC assumes that System 1's interval-overapproximated contact-consistency certificate is sound and tight enough to be a meaningful runtime constraint: that the interval wrench bounds W_k and penetration bounds P_k computed from a coarse keypoint trajectory tau and an inferred discrete contact-mode sequence actually contain the true contact quantities of the executed dexterous hand, so that projection onto the certificate set preserves feasibility rather than merely enforcing a spurious bound. This assumption is not left implicit; it is calibrated and audited as follows. (i) The contact model used by interval_wrench and interval_penetration is a linearized friction-cone model with interval arithmetic over friction coefficients mu in [0.5, 1.0] and soft-finger compliance stiffness in [1e3, 1e4] N/m; any contact mode not enumerated by the mode sequence (finger-object sliding, rolling, self-collision) is treated as an unmodeled-mode residual. (ii) Per-mode residual bounds delta_W(mode) and delta_P(mode) are fit on a calibration set of 1,000 random simulator states per contact mode by comparing computed intervals against ground-truth simulator contact forces and penetrations, and the intervals are inflated by the 99th-percentile residual: W_k <- W_k + [-delta_W, +delta_W], P_k <- P_k + [-delta_P, +delta_P]. (iii) The certificate is conditional on tactile/force feedback at runtime: if the measured binary tactile signal at step t is inconsistent with the inferred contact mode (e.g., contact reported where the mode sequence predicts none), the mode is re-inferred from the current state and the certificate segment is recomputed before projection, rather than projecting onto a stale bound. (iv) Certificate soundness (fraction of executed states falling outside the computed intervals) is reported as a first-class metric alongside closure rate, so that closure rate cannot be inflated by conservatism.

**How it works.**

```pseudocode
# System 2: task decision-making -> feasibility envelope
INPUT: task_description T, visual_scene S, object_model M
1. keypoints, affordances <- VLM_ground(T, S)            # task-relevant handles/buttons
2. contact_sets <- sample_reachable_contacts(affordances, M, n=256)
   # coverage audit: report measured coverage of the reachable manifold on 1,000
   # random states; if coverage < 0.9, increase n to 512 and re-sample
3. goal_predicates <- parse_goal(T, M)                  # e.g. cabinet_angle > 60 deg
4. envelope E2 <- {
     contact_sets: contact_sets,
     affordances: affordances,
     goal_predicates: goal_predicates,
     wrench_bounds: [w_min, w_max] per contact set,
     penetration_margin: eps_pen = 2 mm,
     reachability_radius: r_reach = 0.15 m }
RETURN E2

# System 1: motion generation -> trajectory + contact-consistency certificate
INPUT: E2, initial_state x0
5. coarse_traj tau <- plan_trajectory(E2, x0)           # hand + object keypoint motion
6. contact_mode_seq <- infer_contact_modes(tau, E2.contact_sets)
7. for each segment k in contact_mode_seq:
       # linearized friction-cone interval arithmetic over mu in [0.5, 1.0],
       # soft-finger stiffness in [1e3, 1e4] N/m
       W_k <- interval_wrench(tau_k, contact_mode_seq_k, M)
       P_k <- interval_penetration(tau_k, contact_mode_seq_k, M)
       # inflate by calibrated unmodeled-mode residual (99th percentile)
       W_k <- W_k + [-delta_W(mode_k), +delta_W(mode_k)]
       P_k <- P_k + [-delta_P(mode_k), +delta_P(mode_k)]
8. certificate C1 <- {
     mode_seq: contact_mode_seq,
     wrench_bounds: [W_k],
     penetration_margin: [P_k],
     feasibility_claim: C1 subset E2 }
9. if not subset_check(C1, E2, eps_pen, r_reach):
       re-query System 2 with violated constraint index
RETURN tau, C1

# System 0: contact execution -> constrained residual policy + closure check
INPUT: tau, C1, E2, simulator/robot state x
10. residual_policy pi_res <- train_RL(tau, C1)          # PPO, reward = track tau
    # PPO: 3-layer MLP (hidden=256, GeLU), lr=3e-4, clip=0.2, 1e7 env steps
11. at each control step t:
       a_res <- pi_res(x_t, tau_t)
       # QP projection: min ||a - a_res||^2 s.t. wrench in W_k, pen <= eps_pen,
       # ||a|| <= r_reach; solved with OSQP, 50 Hz budget
       a <- project_onto_certificate(a_res, C1_t, E2)
       x_{t+1} <- step_physics(x_t, a)
       # tactile/force feedback check: if measured contact inconsistent with mode,
       # re-infer mode and recompute C1_t before projection
       closure <- check_closure(x_{t+1}, C1_t, E2)
         # contact mode matches, |wrench| <= W_k, penetration <= eps_pen,
         # residual norm <= r_reach
       if not closure:
           emit violation(violated_constraint, t)
           REJECT and re-query System 1 (or System 2 if envelope violated)
12. compositional_closure <- all steps closed AND goal_predicates satisfied
RETURN compositional_closure, violation_log, certificate_soundness
```

**Why this design.** We chose an explicit interval-overapproximated certificate over a learned confidence score because contact feasibility must be checkable against declared bounds without trusting a model's calibration, accepting the cost that interval bounds are conservative and may reject some feasible trajectories. We chose to make System 0's residual policy project onto the certificate set rather than optimize an unconstrained tracking reward because projection guarantees the executed contact state stays inside the declared envelope, accepting the cost that the residual policy has reduced authority near envelope boundaries. We chose a reject-and-requery closure check at the interface rather than allowing System 0 to silently absorb violations because attribution of infeasibility to the layer that introduced it is the property the contract exists to provide, accepting the cost of additional upper-layer calls and latency. We chose to calibrate the interval bounds against simulator ground truth and to condition the certificate on tactile feedback because an open-loop interval certificate computed from a coarse trajectory and an inferred mode sequence has no mechanism to bound the discrepancy between planned and actual contact; the calibrated residual inflation and runtime mode re-inference are what make the soundness assumption auditable rather than assumed. This is not a variant of Scaffolding Dexterous Manipulation with Vision-Language Models: that method uses a VLM to produce coarse scaffolds that an unconstrained residual RL policy tracks, whereas ECC makes the scaffold's contact-consistency certificate a load-bearing runtime constraint and adds a closure check that can reject the scaffold, so a domain expert would not describe ECC as residual refinement of a VLM scaffold. It is also not a variant of DexHandDiff: that method diffuses joint state-action plans with learned guidance, whereas ECC's mechanism is an interface contract with interval certificates and projection, independent of the planner's generative model.

**Why it measures what we claim.** Compositional closure rate measures compositional feasibility preservation because the closure check verifies that System 0's executed contact mode, wrench, and penetration remain inside System 1's certificate and System 2's envelope; this assumes that the interval over-approximation is sound (i.e., true contact quantities lie within the computed intervals), and this assumption fails when the contact model omits unmodeled contact modes such as finger-object sliding or self-collision, in which case the metric reflects certificate conservatism rather than true feasibility. Certificate soundness (fraction of executed states falling outside the computed intervals) measures the soundness of the interval over-approximation because it compares executed contact quantities against the computed bounds; this assumes that the simulator's contact forces are a faithful ground truth, and this assumption fails when simulator contact models themselves omit soft-finger compliance, in which case the metric reflects simulator-model mismatch rather than certificate error. The certificate-subset check measures interface consistency because it tests whether System 1's claimed contact modes and wrench bounds are contained in System 2's declared reachable contact sets and wrench bounds; this assumes that System 2's sampled contact sets adequately cover the reachable manifold, and this assumption fails when the VLM grounds an affordance incorrectly (e.g., a handle that is not graspable), in which case the check reflects grounding error rather than compositional consistency. The violation log's attribution index measures layer-level diagnosability because each rejection records which constraint of which layer was violated; this assumes that the first violated constraint is causally responsible for infeasibility, and this assumption fails when multiple constraints are jointly violated, in which case the index reflects the earliest-detected rather than the root-cause violation. The residual-norm bound measures System 0's adherence to System 1's declared authority because it compares executed residual actions against the declared reachability radius; this assumes that the residual norm is a faithful proxy for deviation from the certified trajectory, and this assumption fails when large residuals cancel out, in which case the metric reflects instantaneous rather than cumulative deviation.

## Contribution

(1) A compositional interface contract (ECC) for three-layer dexterous manipulation that binds System 2's feasibility envelope, System 1's contact-consistency certificate, and System 0's projected residual policy through an explicit subset relation and a runtime closure check with reject-and-requery. (2) A design principle that inter-layer handoffs should carry interval-overapproximated contact certificates that are enforced by projection at execution time, enabling layer-attributed rejection of infeasible compositions. (3) A violation-attribution log and compositional closure rate protocol for evaluating layered dexterous manipulation stacks across articulated-object and bimanual tasks.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | VTDexManip benchmark tasks (6 tasks, 182 objects) | Vision-tactile dexterous tasks with contact-rich complexity. |
| Primary metric | Compositional closure rate | Directly tests certified execution and goal satisfaction. |
| Secondary metric | Certificate soundness (fraction of executed states outside intervals) | Audits the load-bearing interval-soundness assumption. |
| Secondary metric | Violation attribution index | Tests layer-level diagnosability of reject-and-requery. |
| Baseline | Scaffolding VLM + residual RL | Tests whether certificate constraints add value over scaffolds. |
| Baseline | DexHandDiff | Tests whether contract mechanism beats generative planning. |
| Baseline | Unconstrained residual policy | Isolates projection and closure-check contribution. |
| Ablation-of-ours | ECC without closure rejection | Tests whether reject-and-requery enables diagnosability. |
| Ablation-of-ours | ECC without calibrated residual inflation (delta_W=delta_P=0) | Tests whether calibration is what makes intervals sound. |
| Ablation-of-ours | ECC without tactile-conditional mode re-inference | Tests whether runtime feedback closes the planned-vs-actual gap. |

### Why this setup validates the claim

The central claim is that making the contact-consistency certificate a load-bearing runtime constraint, together with a closure check that can reject upper-layer outputs, preserves compositional feasibility and attributes infeasibility to the layer that introduced it. VTDexManip is the right testbed because its six complex dexterous tasks involve contact-rich interaction and provide a benchmark where vision-tactile policies are already compared, so closure failures are observable rather than hypothetical. The primary metric, compositional closure rate, is the right detector because it jointly requires that executed contact modes, wrench bounds, and penetration stay inside the certificate and that goal predicates are satisfied; a method that merely tracks a trajectory well without respecting the contract cannot score highly on it. Certificate soundness is reported alongside closure rate because the load-bearing assumption is that the interval bounds actually contain true contact quantities; if closure rate is high while soundness is low, the gain is conservatism rather than feasibility. Scaffolding VLM + residual RL tests the sub-claim that unconstrained residual refinement is insufficient when the scaffold's contact consistency is not enforced. DexHandDiff tests the sub-claim that the contract mechanism, not the planner's generative model, is doing the work. The unconstrained residual policy isolates the contribution of projection and closure checking from the contribution of the scaffold itself. The ablation without closure rejection isolates whether reject-and-requery is what produces layer-level diagnosability rather than mere conservatism. The ablation without calibrated residual inflation isolates whether the 99th-percentile residual inflation is what makes the intervals sound, and the ablation without tactile-conditional mode re-inference isolates whether runtime feedback closes the planned-vs-actual contact gap. Together these form a falsifiable test: if ECC's gain appears only as uniform conservatism, if certificate soundness is low, or if removing rejection changes nothing, the claimed mechanism is not supported.

### Expected outcome and causal chain

**vs. Scaffolding VLM + residual RL** — On a case where the VLM grounds a handle that is visually plausible but not graspable within the hand's reachable contact set, the baseline produces a scaffold whose contact mode is inconsistent with the hand's kinematics, and its unconstrained residual policy tracks the coarse trajectory anyway because nothing checks contact consistency. Our method instead rejects the scaffold at the certificate-subset check and re-queries System 2 with the violated constraint index, so the executed contact mode stays inside the declared envelope. We expect a noticeable gap on tasks with articulated objects and semantic affordances, with near-parity on simple reach-and-grasp tasks where both scaffolds are already consistent.

**vs. DexHandDiff** — On a case requiring sequential contact transitions, such as pen re-orientation followed by relocation, the baseline produces a diffused joint state-action plan whose learned guidance can yield ghost states or mode switches that are not certified against declared wrench and penetration bounds, because its mechanism is generative planning without an explicit interface contract. Our method instead infers contact modes, computes interval wrench and penetration certificates, and projects the residual policy onto those bounds, so each transition is checked for closure before execution proceeds. We expect a clear advantage on contact-rich sequential tasks and on goals outside the training distribution, with smaller differences on single-contact tasks where both approaches can find feasible plans.

**vs. Unconstrained residual policy** — On a case near the envelope boundary, such as a cabinet handle requiring sustained wrench within a narrow range, the baseline produces residual actions that drift outside the declared wrench and penetration bounds because its reward only tracks the trajectory and has no projection step. Our method instead clips residual actions onto the certificate set at each control step and triggers rejection when closure fails, keeping executed contact states inside the envelope. We expect the gap to concentrate on boundary and high-contact-force tasks, with parity on tasks whose trajectories stay well inside the envelope, and we expect the violation log to show violations attributed to System 1 rather than silently absorbed by System 0.

**vs. ECC without calibrated residual inflation** — On a case with unmodeled sliding contact, the uncalibrated variant computes intervals from the linearized friction cone alone, so true contact forces fall outside the computed bounds and certificate soundness drops; our method inflates intervals by the 99th-percentile per-mode residual and reports soundness alongside closure rate. We expect the calibrated variant to show higher certificate soundness and a closure-rate gap concentrated on sliding and self-collision cases.

**vs. ECC without tactile-conditional mode re-inference** — On a case where the inferred mode sequence predicts no contact but the tactile signal reports contact, the variant projects onto a stale bound and closure fails; our method re-infers the mode from the current state and recomputes the certificate segment before projection. We expect the gap to concentrate on tasks where the planned and actual contact modes diverge.

### What would falsify this idea

If ECC's gain over the unconstrained residual policy is uniform across all task subsets rather than concentrated on boundary, contact-rich, and affordance-ambiguous cases where the predicted failure modes occur, then the certificate and projection are not the causal mechanism. If certificate soundness is low (true contact quantities frequently fall outside the computed intervals) or if removing the closure rejection changes compositional closure rate by no measurable amount, then the reject-and-requery contract and the interval certificate are not doing the work the claim assigns to them.

## References

1. Hierarchical Policy Learning for Dexterous Manipulation: Status and Future
