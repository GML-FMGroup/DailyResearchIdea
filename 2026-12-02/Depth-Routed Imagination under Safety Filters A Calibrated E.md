# Depth-Routed Imagination under Safety Filters: A Calibrated Evaluation Protocol for World-Action Models on Low-Level Manipulation

## Motivation

World-action models such as LeanWAM (arxiv:2612.02077) reduce training cost by sparsely updating future tokens across backbone depth, but the abstract specifies no task domain, benchmark, or quantitative efficiency accounting, so the field cannot tell whether sparse-depth imagination preserves the low-level behavioral and safety properties that define manipulation competence. Simultaneously, ManiSkill-HAB (venue:iclr:2025:063d30c0ebdf) supplies GPU-accelerated low-level control, RL/IL baselines, and a rule-based demonstration filter that encodes explicit behavior and safety criteria, yet its filtering pipeline is defined only over realized environment rollouts, not over imagined futures. The structural gap is that no protocol exists to route a variable-depth imagination mechanism through a fixed safety-filtered benchmark, so efficiency claims and competence claims are evaluated on disjoint surfaces and cannot be composed.

## Key Insight

Because MS-HAB's rule-based filter is a deterministic predicate over an observable trajectory, it can be applied unchanged to LeanWAM's decoded imagined futures, turning sparse-depth routing into a measurable, monotone trade-off curve between filter-passing imagination and realized safety violations rather than an uncalibrated efficiency claim.

## Method

**What it is.** DRIP (Depth-Routed Imagination Protocol) is an evaluation protocol plus a routing-configuration sweep that trains LeanWAM world-action policies on ManiSkill-HAB tasks and scores them with two coupled surfaces: MS-HAB's rule-based behavior/safety filter applied to *imagined* futures, and MS-HAB's realized success/safety metrics on *executed* rollouts. Inputs: an MS-HAB task suite, a pretrained video backbone, a depth-routing schedule. Outputs: a per-configuration vector of (filter-pass rate on imagination, realized success rate, realized safety violations).

**Load-bearing assumption (stated explicitly).** The protocol assumes that MS-HAB's rule-based filter, a deterministic predicate over simulator ground-truth state variables (object displacement, gripper contact, collision flags), can be applied to decoded imagined frames via an explicit state-extraction operator and still measure behavioral/safety fidelity rather than decoder plausibility. This assumption is load-bearing: if the extraction operator cannot recover the filter's input variables from decoded frames with bounded error, then filter-pass rate reflects decoder plausibility, not behavioral fidelity. We therefore make the operator explicit and calibrate it before interpreting any routing sweep.

**How it works.**

```pseudocode
# Phase 0: state-extraction operator and decoder-fidelity calibration
# Define S_hat: decoded imagined frame -> filter input state variables
S_hat = StateExtractor(
    object_pose   = 6-DoF pose regressor (ResNet-18, pretrained on MS-HAB rendered frames, fine-tuned 10 epochs, lr=1e-4),
    contact_proxy = binary gripper-object contact classifier (ResNet-18, same training),
    collision_proxy = binary collision classifier (ResNet-18, same training)
)
# Calibration: inject known ground-truth trajectories into the decode path
for traj_gt in MS_HAB.ground_truth_trajectories(n=512):
    frames_dec = decode(backbone, traj_gt)          # decoded version of known trajectory
    state_gt   = MS_HAB.state(traj_gt)              # ground-truth filter inputs
    state_hat  = S_hat(frames_dec)                  # estimated filter inputs
    record(pose_error = ||state_hat.pose - state_gt.pose||_2,
           contact_agreement = precision/recall of contact_proxy vs state_gt.contact,
           collision_agreement = precision/recall of collision_proxy vs state_gt.collision)
# Report per-rule state-estimation error; this bounds filter-transfer validity.
# If pose_error > 2 cm or contact/collision recall < 0.8, filter-transfer is flagged invalid.

# Phase 1: routing-configuration grid (3x2 subset selected by pilot)
D = [1, 4, L]                  # future-token update depths (L = full depth)
B = [k in {1, 4}]              # boundary-anchoring stride
# Pilot: 1 task, 1 seed, d in {1,4,L}, k in {1,4}; select configs with finite filter-pass rate
for (d, k) in grid(D, B):
    policy[d,k] = LeanWAM(backbone, future_depth=d, anchor_stride=k,
                          objective=video_prediction_unchanged)

# Phase 2: train on MS-HAB (RL + IL baselines as in MS-HAB)
for task in MS_HAB.tasks_subset(3 tasks):
    train(policy[d,k], task, demos=MS_HAB.IL_demos,
          reward=MS_HAB.RL_reward, steps=N_train=100k)

# Phase 3: imagination-side filtering (the new surface)
for rollout in eval_rollouts(policy[d,k], task, n=K=100):
    obs_t = rollout.observation
    fut   = decode(policy[d,k].imagine(obs_t, horizon=H=16))   # H imagined frames
    state_hat = S_hat(fut)                                    # explicit state extraction
    pass_mask = MS_HAB.rule_filter(state=state_hat,
                                   criteria=MS_HAB.behavior_and_safety)
    record(filter_pass_rate, per_rule_violation_counts,
           state_estimation_error = ||state_hat - MS_HAB.state(rollout)||)

# Phase 4: execution-side metrics (unchanged MS-HAB surface)
    succ = MS_HAB.success(rollout)
    viol = MS_HAB.safety_violations(rollout)
    record(succ, viol)

# Phase 5: closure statistic (computed on estimated-state filter verdicts)
for (d,k):
    rho[d,k] = spearman(filter_pass_rate[d,k], succ[d,k])   # closure
    gap[d,k] = |filter_pass_rate[d,k] - succ[d,k]|          # calibration gap
    gap_corrected[d,k] = gap[d,k] + mean_state_estimation_error[d,k]  # error-propagated gap
report table over (d,k) of {succ, viol, filter_pass_rate, rho, gap, gap_corrected, state_estimation_error}
```

Hyperparameters: future depth d in {1,4,L}; anchor stride k in {1,4}; imagination horizon H = 16 frames; K = 100 rollouts per task; N_train = 100k steps matched across configs so compute is held fixed except for the routing variable; state-extractor trained for 10 epochs on 512 ground-truth trajectories; calibration set of 512 ground-truth trajectories; pilot study on 1 task, 1 seed to select the 3x2 grid subset; task subset = 3 of the MS-HAB tasks (selected by pilot based on filter-pass rate variance).

**Why this design.** We chose to apply MS-HAB's *existing* rule filter to imagined futures via an explicit state-extraction operator rather than to train a learned future-quality scorer, because a deterministic predicate over estimated state is auditable and cannot drift with the policy, accepting the cost that the filter may be overly strict on imagined (noisy) frames and thus under-report imagination quality. We chose a full routing grid over a single sparse setting because LeanWAM's abstract gives no quantitative efficiency–quality curve, so the protocol's job is to *produce* that curve rather than assume one point on it, accepting the cost of a larger sweep; we reduce the grid to a 3x2 subset selected by a pilot study to keep the sweep runnable within one GPU node-month. We chose to hold N_train fixed across routing configs rather than equalize wall-clock, because equalizing compute would confound the routing variable with training budget, accepting the cost that sparse configs appear artificially cheap. We report a closure statistic (Spearman rho between filter-pass rate and realized success) plus a calibration gap that propagates state-estimation error, instead of a single aggregate score because the motivation-level claim is about *evaluation closure* between two surfaces, not about either surface alone. A domain expert would not describe this as 'LeanWAM + MS-HAB in a new domain': the contribution is the filter-transfer operator (with explicit state extraction and calibration) and the closure statistic, neither of which exists in either paper, and MS-HAB's filter was never defined over counterfactual imagined trajectories.

**Why it measures what we claim.** The filter-pass rate on imagined futures measures *imagination fidelity to safety-relevant behavior* because MS-HAB's rule filter is a deterministic predicate over observable trajectory features (object displacement, gripper contact, collision flags) that are estimated from decoded imagined frames via the state-extraction operator S_hat; this assumption fails when the video backbone hallucinates contact events that S_hat cannot distinguish from real ones, in which case the filter-pass rate reflects decoder plausibility rather than behavioral fidelity — which is why we calibrate S_hat on ground-truth trajectories and report per-rule state-estimation error. The closure statistic rho measures *evaluation closure between imagination and execution* because a policy whose imagined futures pass the same rules its executed rollouts satisfy induces a monotone relation between the two surfaces; this assumption fails when the policy's imagination is systematically optimistic (imagined futures cleaner than executed ones), in which case rho stays high while the calibration gap widens, and the gap — not rho alone — is what we report. The calibration gap measures *the cost of sparse routing in safety terms* because holding N_train and task fixed makes the gap attributable to routing depth; this assumption fails if sparse routing changes exploration variance enough to alter the demo distribution, in which case the gap reflects data coverage rather than routing — we therefore report gap_corrected with state-estimation error propagated.

## Contribution

(1) DRIP, an evaluation protocol that transfers a benchmark's rule-based behavior/safety filter onto a world-action model's imagined futures and reports a closure statistic plus calibration gap between imagination and execution surfaces. (2) A routing-configuration sweep over LeanWAM's sparse-depth future-token computation on MS-HAB tasks that yields a safety-aware efficiency curve rather than a single-point efficiency claim. (3) An open protocol artifact: per-rule violation breakdowns for imagined vs. executed trajectories, enabling diagnosis of which safety rules imagination systematically violates.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | MS-HAB task suite (3-task subset selected by pilot) | Fast GPU envs with rule-filtered demos at scale |
| Primary metric | Closure statistic rho + calibration gap (error-propagated) | Tests imagination-execution agreement, not one surface |
| Baseline | Full-depth LeanWAM (d=L, k=1) | Upper-bound cost, no routing sparsity |
| Baseline | Sparse LeanWAM (d=1, k=4) | Cheapest routing, maximal asymmetry |
| Baseline | MS-HAB RL/IL policies | Existing filter applied to executed rollouts only |
| Ablation-of-ours | Filter on executed rollouts, not imagined | Isolates the filter-transfer operator |
| Calibration study | State-extraction operator S_hat on 512 ground-truth trajectories | Bounds filter-transfer validity before routing sweep |

### Why this setup validates the claim

The central claim is that routing depth in LeanWAM produces a measurable, interpretable curve in *evaluation closure* between imagined futures and executed rollouts on MS-HAB, and that MS-HAB's existing rule filter can be transferred to imagined trajectories via an explicit state-extraction operator as an auditable proxy. The calibration study on 512 ground-truth trajectories establishes an upper bound on filter-transfer validity: we report pose error, contact precision/recall, and collision precision/recall, and we flag the transfer invalid if pose error exceeds 2 cm or contact/collision recall falls below 0.8. The full-depth baseline establishes the reference point where imagination should be most faithful, so any closure deficit there is attributable to the decoder rather than to routing. The sparse baseline tests the opposite extreme: if routing sparsity degrades imagination fidelity, we should see the filter-pass rate fall while realized success holds or falls more slowly, widening the calibration gap. The MS-HAB RL/IL policies are the anchor that tells us the filter's behavior on *executed* trajectories, which is the only surface for which the filter was designed. The ablation — applying the filter to executed rollouts instead of imagined ones — isolates whether any closure signal is genuinely a property of imagination transfer or merely a restatement of the execution surface. The primary metric is the closure statistic plus error-propagated gap rather than raw success, because the claim is about the *relation* between the two surfaces; a method that improves success alone would not validate closure, and a method that improves filter-pass rate alone would not either. Together these form a falsifiable test: the predicted pattern is a monotone closure curve over routing depth with a gap that widens under sparsity, and any deviation from that pattern is diagnostic.

### Expected outcome and causal chain

**vs. Full-depth LeanWAM (d=L, k=1)** — On a case where the policy must imagine a contact-rich placement (e.g., book flipping with sustained gripper contact), the full-depth baseline produces imagined futures that are visually plausible but decoupled from the executed trajectory's collision flags, because full-depth future-token processing optimizes video realism rather than behavioral faithfulness. Our method instead routes future tokens through boundary-anchored sparse depths, forcing the imagination to stay anchored to the observation stream that also drives action, and applies the calibrated state-extraction operator to recover filter inputs; we expect the full-depth baseline to show high filter-pass rate but a *wide* calibration gap (optimistic imagination), while our routed configs show a narrower gap despite slightly lower raw pass rate.

**vs. Sparse LeanWAM (d=1, k=4)** — On a case where the policy must track object displacement across a multi-stage rearrangement, the sparse baseline produces imagined futures that drift from the actual object trajectory because future tokens receive almost no updated representation, so the state-extraction operator sees displacement values that are plausible in isolation but inconsistent with the executed rollout. Our method instead uses intermediate routing depths that preserve enough future-token update to keep imagined displacement aligned with executed displacement, so we expect the sparse baseline to show a *low* filter-pass rate and a *low* realized success rate (both surfaces degrade together), while our intermediate configs show the closure statistic staying high even as absolute success rises.

**vs. MS-HAB RL/IL policies** — On a case where the policy must satisfy a safety rule that only manifests in executed contact (e.g., collision flags during belt assembly), the MS-HAB baseline produces executed rollouts whose filter verdict is well-calibrated by construction, because the filter was designed for exactly this surface, but it provides no imagination-side signal at all. Our method instead applies the same filter to imagined futures via the calibrated state-extraction operator and reports the closure between the two, so we expect the MS-HAB baseline to define the calibration-gap floor (near zero by construction) while our routed configs show a gap that shrinks monotonically with routing depth — the diagnostic signal is the *slope*, not the absolute gap.

### What would falsify this idea

If the state-extraction calibration study shows pose error > 2 cm or contact/collision recall < 0.8 on ground-truth trajectories, then the filter-transfer operator is invalid and the protocol measures decoder plausibility rather than behavioral fidelity. Equally fatal: if the closure statistic is uniformly high (or uniformly low) across all routing configurations and the calibration gap does not widen under sparsity, then routing depth does not modulate imagination-execution agreement; or if the ablation applying the filter to executed rollouts reproduces the same closure pattern, the signal is a restatement of the execution surface, not a property of imagination transfer.

## References

1. LeanWAM: Lean Imagination for Efficient World Action Model Training
