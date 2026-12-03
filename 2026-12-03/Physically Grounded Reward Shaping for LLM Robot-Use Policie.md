# Physically Grounded Reward Shaping for LLM Robot-Use Policies via a Real-Execution Validity Critic

## Motivation

Simulator-only RL for LLM robot-use agents such as Neso optimizes a verifiable task-progress predicate that is defined entirely inside the simulator's contact and sensor model; the reward therefore certifies symbolic task completion, not physical executability of the emitted end-effector commands. Because Neso's only training signal is that simulator predicate (LIBERO-Spatial, single-arm Franka), the policy can be reinforced for command sequences that are logically correct yet infeasible under real contact dynamics, sensor noise, and embodiment mismatch — a residual gap that no complementary branch in that tree closes. The structural problem is that the reward's validity domain is the simulator, while deployment's validity domain is the physical robot, and no quantity in the training loop measures the gap between them.

## Key Insight

A physical-validity critic trained on real rollouts yields a per-command executability margin whose sign is invariant to simulator-to-real contact-model shift, so multiplying it into the verifiable progress reward re-weights the same RL objective toward commands that are executable on the real robot rather than replacing the objective with a new one.

## Method

**What it is.** PROVE-RL (Physical-Realizability-Oracle-Verified Execution RL) augments Neso-RL with a lightweight physical-validity critic `V_phi(eef_cmd_t, s_t, img_t)` that outputs a scalar executability margin in [-1, 1]. Its inputs are the Neso policy's proposed end-effector command, the robot state, and the camera image; its output gates and re-weights the verifiable task-progress reward before the policy update. The policy, tree-structured curriculum, and staged context annealing are unchanged.

**Load-bearing assumption (stated explicitly).** The method assumes that the critic's margin `m_t` is a *calibrated, shift-stationary probability of real-execution success* — i.e., that `sigmoid(m_t)` approximates the probability that the same command, executed on the real Franka under a fresh contact realization, satisfies `delta < tau_pos` and `contact_force < f_max`. This is an assumption, not a derived property: the critic is fit on a finite real-command distribution plus perturbed-simulator replays, and is queried on the evolving RL policy's command distribution, which drifts toward the marginal-feasibility region the gate polices. The method therefore *measures* this assumption via held-out calibration and sign-agreement diagnostics (Stage 1b below) and *mitigates* its violation by making the gate multiplicative only where the critic's predictive uncertainty is low, falling back to the ungated progress reward in the high-uncertainty region.

**How it works.**

```pseudocode
# Stage 0: critic data collection (one-time, ~200 real Franka rollouts)
for rollout in real_franka_policy_rollouts(Neso_27B, n=200):
    for t in rollout.timesteps:
        cmd = rollout.eef_cmd[t]
        executed = robot.execute(cmd)                 # real contact dynamics
        delta = ||executed.eef_pose - cmd.target_pose||
        y_t = 1 if (delta < tau_pos AND executed.contact_force < f_max) else 0
        D_real.append((cmd, rollout.state[t], rollout.img[t], y_t))
    # embodiment-shift augmentation: replay same cmd on 3 perturbed sim Franka
    # models (mass x{0.8,1.2}, friction x{0.7,1.3}, joint-noise sigma in {0.5,1.0}deg)
    for sim_variant in [S1,S2,S3]:
        D_real.append(sim_variant.replay(rollout, label_rule=y_t))

# Stage 1: fit critic ensemble (K=5 MLPs, each 2x256 GeLU, 5 epochs, BCE loss, class-balanced)
V_phi = [train_mlp(D_real, loss=BCE, lr=1e-3) for k in 1..5]

# Stage 1b: calibration and sign-agreement diagnostics on held-out real rollouts
D_cal = collect_real(Neso_27B, n=50)                  # disjoint from D_real
for (cmd, s, img, y) in D_cal:
    m = mean_k V_phi[k](cmd, s, img)
    u = std_k V_phi[k](cmd, s, img)                   # predictive uncertainty
    # reliability diagram: bin sigmoid(m) into 10 bins, compute ECE
    # sign-agreement: fraction of commands where sign(m) == sign(2y-1)
    # sign-flip rate: repeat each cmd R=5 times on real robot, fraction with mixed y
report ECE, sign_agreement_rate, sign_flip_rate
# calibrated veto threshold: smallest m such that empirical P(y=1 | m) < 0.1
tau_veto = calibrate_threshold(D_cal, target_precision=0.9)

# Stage 2: PROVE-RL policy update (drop-in to Neso-RL)
for iteration in 1..N:
    tree = curriculum.expand()                     # inherited from Neso
    for node in tree.nodes:
        ctx = anneal_context(node)                 # inherited staged annealing
        for step in node.rollout(max_len=ctx):
            cmd_t = pi_theta(s_t, img_t, instruction)
            r_prog = verifiable_progress(s_t, cmd_t)          # inherited predicate
            m_t = mean_k V_phi[k](cmd_t, s_t, img_t)          # executability margin
            u_t = std_k V_phi[k](cmd_t, s_t, img_t)           # predictive uncertainty
            # uncertainty-aware gate: multiplicative only when u_t < u_max
            if u_t < u_max:                                    # u_max = 0.15
                r_t = r_prog * sigmoid(alpha * m_t)            # alpha=4.0, gated
            else:
                r_t = r_prog                                   # abstain: ungated
            # calibrated hard veto: margin below tau_veto zeroes reward
            if m_t < tau_veto: r_t = 0.0
            buffer.append((s_t, cmd_t, r_t, m_t, u_t))
        policy_update(pi_theta, buffer, adv_estimator=GRPO)
    # critic refresh every 10 iterations on 50 new real rollouts
    if iteration % 10 == 0:
        V_phi = finetune(V_phi, collect_real(50))
        tau_veto = calibrate_threshold(D_cal, target_precision=0.9)
```

**Why this design.** We chose a *multiplicative gate* on the existing progress reward over an additive penalty term because an additive penalty lets large progress rewards swamp physical infeasibility, whereas multiplication makes the executability margin a necessary condition for any reward to flow — accepting the cost that a mis-calibrated critic can suppress genuinely good commands. We chose a *small MLP critic* over a second LLM judge because the quantity to be predicted (pose-tracking error and contact-force violation) is a low-dimensional physical function of state and command, and an LLM judge would add inference cost and uncalibrated log-probs (the anti-pattern we explicitly avoid) — accepting that the critic cannot reason about long-horizon task semantics, which remain the policy's job. We chose *embodiment-shift augmented simulator replay* to supplement real rollouts over pure real-data training because 200 real rollouts are too few to cover the command distribution, and perturbed-mass/friction replays expand coverage of the contact-model neighborhood — accepting that the augmentation distribution may not match the true real-robot contact distribution, which the periodic critic refresh (every 10 iterations, 50 real rollouts) is designed to correct. We chose an *ensemble of K=5 critics* over a single point-estimate MLP because the ensemble's predictive standard deviation `u_t` provides a direct, low-cost uncertainty signal that lets the gate abstain in the off-support region where the critic's decision boundary is least reliable — accepting that the ensemble multiplies critic training and inference cost by K. This is *not* a variant of VinePPO or a process reward model: those estimate per-step value from simulator rollouts, whereas PROVE-RL's critic is trained on a *different validity domain* (real contact dynamics) and its output is a physical-feasibility margin, not a value estimate; a domain expert would not describe it as Monte-Carlo value estimation because the critic's supervision label is a real-execution outcome, not a return.

**Why it measures what we claim.** The executability margin `m_t` measures *physical realizability of the proposed command* because the label `y_t` is defined by actual pose-tracking error and contact-force violation on the real Franka — the named assumption is that pose-tracking error below `tau_pos` with contact force below `f_max` is equivalent to the command being executable; this assumption fails when a command is executed successfully by luck (e.g., a compliant contact absorbs an infeasible approach angle), in which case `m_t` reflects *observed success under the sampled contact realization* rather than *intrinsic feasibility*. The multiplicative gate `sigmoid(alpha * m_t)` measures *how much progress reward should be credited to a physically valid action* because the assumption is that a command with margin near 0 is on the feasibility boundary and should receive roughly half credit; this fails when the critic is overconfident near the boundary, in which case the gate reflects the critic's calibration error rather than true feasibility. The hard veto at `m_t < tau_veto` measures *categorical infeasibility* because the assumption is that margins below the calibrated threshold correspond to commands the real robot cannot execute at all; this fails when the critic's decision boundary is shifted by distributional drift, in which case the veto reflects the critic's stale training distribution rather than physical impossibility. The uncertainty gate `u_t < u_max` measures *whether the critic's margin is trustworthy* because the assumption is that ensemble disagreement tracks distance from the training distribution; this fails when all ensemble members share the same off-support bias, in which case `u_t` reflects ensemble correlation rather than true uncertainty.

## Contribution

(1) A physically-grounded reward-shaping framework (PROVE-RL) that multiplies a real-execution-trained validity critic into an existing verifiable-progress RL objective, turning a simulator-only success predicate into a sim-to-real-grounded reward without replacing the RL algorithm or curriculum. (2) A labeled dataset of real Franka end-effector command outcomes paired with embodiment-shift-augmented simulator replays, together with a periodic critic-refresh protocol that keeps the validity signal aligned with the deployment contact distribution. (3) A design principle: physical executability should enter RL for LLM robot-use agents as a *multiplicative gate on the progress reward* rather than as an additive penalty or a separate routing module, because the gate makes feasibility a necessary condition for credit assignment.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | LIBERO-Spatial plus perturbed LIBERO-Plus / LIBERO-PRO Spatial | Matches Neso's training and robustness evaluation exactly |
| Primary metric | Success rate on physically demanding task subsets | Directly reflects whether infeasible commands are suppressed |
| Baseline | Neso-27B with Neso-RL (no critic) | Isolates the effect of the executability gate |
| Baseline | Neso-27B with additive infeasibility penalty | Tests multiplicative gate vs additive penalty design choice |
| Baseline | Neso-4B distilled variant | Checks whether gains persist at smaller scale |
| Baseline | Learned reward model trained on same real-execution labels, used additively | Tests whether multiplicative real-domain critic is equivalent to known reward-model approach |
| Baseline | Domain-randomized sim-only critic without real labels | Tests whether real-execution labels are necessary |
| Ablation-of-ours | PROVE-RL with critic gating disabled at inference | Tests whether critic must act during training, not just deployment |
| Ablation-of-ours | PROVE-RL with uncertainty gate removed (always multiplicative) | Tests whether uncertainty-aware abstention matters |
| Ablation-of-ours | PROVE-RL with fixed veto threshold -0.5 instead of calibrated tau_veto | Tests whether calibration of veto threshold matters |

### Why this setup validates the claim

The central claim is that gating verifiable task-progress reward by a real-contact-trained executability margin makes RL policy updates favor commands the Franka can actually execute, improving success where physical realizability is the bottleneck. LIBERO-Spatial is the right arena because Neso-RL already achieves strong progress-reward satisfaction there, so remaining failures should concentrate on commands that look task-progressful but are physically marginal — exactly the regime PROVE-RL targets. The no-critic baseline tests whether the gate adds anything beyond Neso-RL's existing reward; the additive-penalty baseline tests the specific design choice that multiplication, not addition, is what makes feasibility necessary; the learned-reward-model baseline tests whether our multiplicative real-domain critic is equivalent to a standard reward-model approach trained on the same labels; the sim-only critic baseline tests whether real-execution labels are necessary versus domain randomization alone; the 4B baseline tests scale robustness of the mechanism; and the inference-disabled ablation tests whether the critic's value lies in shaping the training signal rather than merely filtering at deployment. The uncertainty-gate and calibrated-veto ablations test whether the specific uncertainty-aware and calibration components are load-bearing. If PROVE-RL's gains are concentrated on the physically demanding subsets and absent on subsets where Neso-RL already succeeds, the causal story holds; if gains are uniform or appear on easy subsets, the mechanism is not doing what we claim.

### Expected outcome and causal chain

**vs. Neso-27B with Neso-RL (no critic)** — On a case where the policy proposes an end-effector approach angle that satisfies the progress predicate but drives contact force above `f_max`, the baseline produces a high-reward update reinforcing that infeasible command because its verifiable reward ignores physical realizability. Our method instead multiplies progress by `sigmoid(alpha * m_t)` with `m_t` near the veto boundary because the critic was trained on real-execution outcomes, so we expect a noticeable success-rate gap on contact-heavy subsets but near-parity on free-space subsets.

**vs. Neso-27B with additive infeasibility penalty** — On a case where a large progress reward co-occurs with a marginally infeasible command, the baseline produces a net-positive reward that still reinforces the infeasible action because the additive penalty is swamped by the progress magnitude. Our method instead makes the margin a multiplicative necessary condition, so the same command receives heavily attenuated credit, and we expect a gap that grows with the progress-reward magnitude of the task.

**vs. Neso-4B distilled variant** — On a case where the smaller model's noisier command distribution drifts toward marginal feasibility, the baseline produces more infeasible rollouts that its RL refinement cannot filter because it inherits the same ungated reward. Our method instead supplies the same critic signal during distillation refinement, so we expect the 4B gap to be at least as large as the 27B gap, indicating the mechanism is scale-robust rather than a large-model artifact.

**vs. Learned reward model trained on same real-execution labels, used additively** — On a case where a large progress reward co-occurs with a marginally infeasible command, the baseline's additive reward model produces a net-positive reward that still reinforces the infeasible action because the reward model's output is added rather than multiplied. Our method instead makes the margin a multiplicative necessary condition, so the same command receives heavily attenuated credit, and we expect a gap that grows with the progress-reward magnitude of the task.

**vs. Domain-randomized sim-only critic without real labels** — On a case where the sim-only critic's decision boundary is shifted by contact-model mismatch, the baseline produces a margin that mislabels real-execution outcomes because it never saw real contact dynamics. Our method instead trains on real-execution labels, so we expect a gap that is largest on commands near the feasibility boundary where sim-to-real contact mismatch is most consequential.

**vs. PROVE-RL with critic gating disabled at inference** — On a case where the critic is only used during training, the baseline produces a policy that has internalized the executability signal but cannot filter at deployment. Our method instead uses the critic during both training and inference, so we expect a gap that is largest on out-of-distribution commands where the policy's internalization is weakest.

**vs. PROVE-RL with uncertainty gate removed (always multiplicative)** — On a case where the critic is queried on off-support commands, the baseline produces a margin with high ensemble disagreement that is still used multiplicatively, suppressing potentially good commands. Our method instead abstains in the high-uncertainty region, so we expect a gap that is largest on commands far from the training distribution.

**vs. PROVE-RL with fixed veto threshold -0.5 instead of calibrated tau_veto** — On a case where the critic's decision boundary is shifted by distributional drift, the baseline's fixed threshold produces a veto that is either too permissive or too strict. Our method instead calibrates the threshold on held-out real rollouts, so we expect a gap that is largest when the critic's calibration drifts.

### What would falsify this idea

If PROVE-RL's gain over Neso-RL is uniform across physically demanding and free-space subsets rather than concentrated where infeasible commands are predicted to occur, the executability gate is not the causal driver. Likewise, if the additive-penalty baseline or the learned-reward-model baseline matches PROVE-RL, the multiplicative-gate design claim is wrong; if the sim-only critic baseline matches PROVE-RL, the real-execution labels are not necessary; and if the uncertainty-gate or calibrated-veto ablations match PROVE-RL, those components are not load-bearing.

## References

1. Neso: Unlocking Robot-Use Capability in LLMs Efficiently via Reinforcement Learning
