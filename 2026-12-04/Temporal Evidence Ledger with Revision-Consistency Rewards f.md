# Temporal Evidence Ledger with Revision-Consistency Rewards for Streaming Embodied Agents

## Motivation

EviPilot and its lineage train evidence-grounded embodied agents over fixed visual inputs, so the verifiable-answer reward certifies only that a single observation set yields a correct answer, not that the evidence-to-action mapping remains sound when observations change over time. This structural gap recurs across the lineage (EviPilot's fixed visual inputs, EmbodiedBench's static benchmark episodes, UP-VLA's single-shot prediction objective), meaning every prior system can be reward-hacked by committing to an early, temporarily-correct evidence trace that later observations contradict. The root cause is that no existing training signal defines what a *correct revision* is under non-stationary observations, leaving the policy free to oscillate or freeze without penalty.

## Key Insight

A revision is sound iff the evidence it discards is not re-derived as necessary by any later observation, so penalizing cross-observation inconsistency of the evidence ledger (not the answer) yields a policy whose revisions are monotone in accumulated evidence rather than in answer correctness alone.

## Method

**What it is.** TERL (Temporal Evidence Revision Ledger) extends EviPilot's persistent Python workspace into a streaming harness: the agent receives RGB-D frames $o_1,\dots,o_T$, and at each step writes evidence entries into a persistent ledger $L_t$ whose entries are `(tool_call, derived_fact, frame_index, confidence_bin)` tuples; the policy outputs both an action and a ledger-commit operation. Training combines cold-start SFT on ledger-annotated trajectories with agentic RL whose reward is the verifiable answer reward plus a temporal revision-consistency term.

**Load-bearing assumption (stated explicitly).** The revision-consistency reward assumes that replaying a tool call on a later frame $o_{t''}$ yields a valid counterfactual test of whether an earlier ledger entry $e'$ was *necessary* evidence: i.e., that tool outputs are deterministic and frame-grounded enough that a re-derivation on $o_{t''}$ reflects policy revision behavior rather than tool noise or viewpoint-dependent perception error. This assumption is false for noisy perception tools (depth estimation, segmentation, object detection), which routinely return different facts for the same physical surface across frames. The method therefore does not use a single replay as the inconsistency test; it uses a variance-controlled, reliability-gated test described below, and the flag is explicitly defined as *policy inconsistency conditional on tool determinism*.

**How it works.**

```pseudocode
# Streaming harness (per episode)
L = []                          # persistent evidence ledger
for t in 1..T:
    o_t = receive_rgbd_frame()
    code = policy(o_t, L)       # policy emits Python that calls tools
    new_entries, action = execute(code)
    # --- ledger commit with variance-controlled revision check ---
    for e in new_entries:
        if e contradicts an entry e' in L (same tool, different fact):
            if e' was re-derived from o_{t'} with t' < t and e is derived from o_t:
                # variance-controlled necessity test (K=5 replays, 2-frame lookahead)
                stable, contradicts = rederive_stable(e', o_{t+1..t+2}, K=5, tol=0.1)
                if stable and contradicts and tool_reliability[e.tool] >= 0.7:
                    mark e' superseded_by e; log revision r=(e', e, t)
                else:
                    # noise-driven or low-reliability: down-weight, do not penalize
                    log noisy_revision(r); L.append(e)
            else:
                flag inconsistent_revision(r); L.append(e)   # penalty later
        else:
            L.append(e)
    if action is terminal: break

# Variance-controlled necessity test
def rederive_stable(e', frames, K=5, tol=0.1):
    # replay e'.tool_call on K perturbed versions of each frame in `frames`
    # (Gaussian pixel noise sigma=0.02, random 5-degree viewpoint jitter)
    facts = [e'.tool_call(perturb(f)) for f in frames for _ in range(K)]
    stable = (std(facts) / (mean(facts)+1e-6)) < tol   # coefficient of variation
    contradicts = (mean(facts) differs from e'.derived_fact by > tol * |e'.derived_fact|)
    return stable, contradicts

# Tool reliability (estimated once from held-out replays, 512 episodes)
# tool_reliability[tool] = fraction of replays where re-derivation agrees with original
#                          within tol on clean frames; tools below 0.7 are gated out.

# Reward (per episode)
R = R_answer + lambda * R_revise
R_revise = -(1/|R_set|) * sum_{r in R_set} 1[r inconsistent and not noisy_revision]
# inconsistent iff the superseded entry e' is re-derived as necessary
# by any later frame t'' > t (checked by the variance-controlled replay above)
# lambda = 0.3
```

Cold-start SFT uses 5k ledger-annotated trajectories from an oracle that replays each episode offline and labels consistent/superseded revisions; RL uses GRPO with the composite reward above, $\lambda=0.3$, 4 rollouts per prompt, and a 2-frame lookahead for the re-derivation check to bound compute. The variance-controlled test uses $K=5$ replays per frame with pixel noise $\sigma=0.02$ and 5-degree viewpoint jitter; the stability threshold is coefficient of variation $<0.1$ and the contradiction tolerance is $0.1\times|\text{derived\_fact}|$. Tool reliability is estimated from 512 held-out episodes and gates the penalty at $\ge0.7$.

**Why this design.** We chose a *ledger of typed evidence entries* over an unstructured scratchpad because the revision-consistency check requires comparing derived facts across time, accepting the cost that the agent must emit structured tool-call metadata rather than free-form code. We chose *variance-controlled re-derivation replay* as the inconsistency test over a learned consistency classifier because a classifier would be exactly the kind of learned independence head that cannot manufacture the temporal coupling we need, and because a single replay is dominated by tool noise; the variance control and reliability gate make the flag measure policy revision conditional on tool determinism, accepting the cost of $K=5$ replays and bounded lookahead (2 frames) that may miss late re-derivations. We chose *GRPO with a composite reward* over PPO because the revision term is episode-level and sparse, matching GRPO's group-relative baseline, accepting the cost that the reward is non-stationary early in training. A domain expert would not describe this as a variant of EviPilot because EviPilot's reward is purely verifiable-answer over fixed inputs; TERL's load-bearing signal is the cross-frame consistency of the evidence ledger, which EviPilot's harness cannot express.

**Why it measures what we claim.** The `inconsistent_revision` flag measures *temporal soundness of the evidence-to-action mapping* because it assumes that a fact re-derivable from a later observation was necessary evidence at the earlier step; this assumption fails when the later observation is itself corrupted or when the tool is non-deterministic, in which case the flag reflects tool noise rather than policy inconsistency. The variance-controlled test and reliability gate reduce this failure by requiring stable re-derivation across $K=5$ perturbed replays and down-weighting tools with reliability $<0.7$, so the flag measures policy inconsistency conditional on tool determinism. The `superseded_by` relation measures *revision correctness* because it assumes that a later, frame-grounded derivation dominates an earlier one; this fails when the earlier derivation used a higher-fidelity tool, in which case it reflects tool-priority rather than temporal precedence. The `R_answer` term measures *task success* because it assumes the terminal action is verifiable against ground truth; this fails on open-ended tasks, in which case it reflects partial-credit heuristics. The composite $R$ measures *closed-loop evidence-revision soundness* because it assumes the two terms are separable in the policy's gradient; this fails when answer correctness and revision consistency are anti-correlated early in training, in which case $R$ reflects a curriculum effect rather than a joint objective.

## Contribution

["A streaming extension of EviPilot's persistent Python workspace that maintains a typed temporal evidence ledger with explicit supersession relations, enabling cross-frame evidence revision to be represented and audited.", 'A temporal revision-consistency reward computed by bounded-lookahead re-derivation replay, which penalizes revisions that later observations contradict, providing a training signal for revision soundness that is orthogonal to answer correctness.', 'A cold-start SFT + GRPO training recipe that produces closed-loop evidence-revision policies transferable to streaming embodied benchmarks without simulator rollouts.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | EmbodiedBench closed-loop tasks | Vision-driven, multi-capability, includes low-level manipulation failures |
| Dataset | VIGIL streaming observations | Temporal frame sequences needed for revision triggers |
| Dataset | Synthetic scripted object-motion episodes (500 episodes, ground-truth revision labels) | Controlled test of flag precision/recall under known revisions |
| Primary metric | Closed-loop task success rate | Directly reflects evidence-to-action soundness |
| Secondary metric | Flag precision/recall vs. ground-truth revision labels (synthetic) | Quantifies flag vs. tool-noise confusion |
| Baseline | EviPilot (base VLM, same harness) | Tests whether ledger revision adds beyond answer-only reward |
| Baseline | EviPilot + unstructured scratchpad | Tests whether typed entries matter vs. free-form memory |
| Baseline | EviPilot + no revision reward | Tests whether the revision term is load-bearing |
| Ablation-of-ours | TERL without variance control (single replay, no reliability gate) | Tests whether noise control drives gains |
| Ablation-of-ours | TERL without re-derivation replay (2-frame lookahead removed) | Tests whether replay-based inconsistency check drives gains |

### Why this setup validates the claim

The central claim is that cross-frame evidence revision consistency is a load-bearing training signal that EviPilot's answer-only reward cannot express. EmbodiedBench and VIGIL are the right testbed because both supply streaming RGB-D observations where earlier derived facts can be contradicted by later frames—the exact condition under which revision matters. The synthetic scripted object-motion episodes provide ground-truth revision labels, allowing us to measure whether the variance-controlled flag tracks policy inconsistency rather than tool noise: we report precision/recall of the flag against these labels under injected tool noise (Gaussian pixel noise $\sigma=0.02$, 5-degree viewpoint jitter) and corrupted frames (10% of frames replaced with random noise). EviPilot with the same harness isolates the contribution of the ledger and revision reward from any harness or base-model advantage; if TERL beats it, the gain must come from the revision mechanism rather than from better tooling. The unstructured-scratchpad baseline tests the sub-claim that typed entries are necessary for comparing facts across time; if it matches TERL, the typing is unnecessary overhead. The no-revision-reward baseline isolates the reward term from the ledger structure. The ablation without variance control tests whether the noise-control mechanism (K=5 replays, reliability gate) is necessary to avoid penalizing tool noise; the ablation without re-derivation replay tests whether the inconsistency test itself, rather than merely having a ledger, produces the effect. Task success rate is the right primary metric because the claim is about closed-loop action quality, not about ledger aesthetics; a revision-consistency metric alone would be circular. Together these conditions make the claim falsifiable: if TERL's gain is uniform across all subsets and matches the scratchpad baseline, the temporal-coupling story is wrong; if the variance-controlled flag has low precision against ground-truth labels, the flag measures tool noise rather than policy inconsistency.

### Expected outcome and causal chain

**vs. EviPilot (base VLM, same harness)** — On a case where an early frame suggests an object is on a shelf but a later frame reveals it has fallen, EviPilot commits the early fact and executes a reach-to-shelf action because its reward only checks the terminal answer and never compares derivations across frames. Our method instead logs the shelf fact, detects that the later frame re-derives a contradictory position with stable variance (coefficient of variation $<0.1$ across $K=5$ replays) and tool reliability $\ge0.7$, marks the earlier entry superseded, and re-plans toward the floor because the revision-consistency term penalizes retaining stale evidence. We expect a noticeable success-rate gap concentrated on EmbodiedBench's spatial-awareness and long-term-planning subsets, with near-parity on static high-level semantic subsets where no contradiction arises.

**vs. EviPilot + unstructured scratchpad** — On a case where the agent must reconcile two tool calls returning different depth estimates for the same surface, the scratchpad baseline overwrites or appends free-form text without a typed key, so it cannot detect that the same tool produced conflicting facts and proceeds with whichever note appears last, producing an unstable grasp because there is no supersession relation. Our method instead matches entries by tool identity and derived-fact type, so the conflict is detected and resolved by frame recency after the variance-controlled test confirms the re-derivation is stable, yielding a stable approach trajectory. We expect a moderate gap on manipulation subsets requiring precise spatial information, and near-parity on coarse navigation tasks where single-frame evidence suffices.

**vs. EviPilot + no revision reward** — On a case where a mid-episode observation invalidates an earlier derived fact, this baseline has the ledger structure but no gradient pressure to commit revisions, so it tends to accumulate contradictory entries and its policy drifts toward whichever entry was seen most often, producing late-episode action oscillation. Our method instead receives a negative revision term when a superseded entry is later shown to be necessary (with the variance-controlled test and reliability gate ensuring the penalty is not driven by tool noise), so the policy learns to commit revisions promptly, producing smoother action sequences. We expect the largest gap in the second half of long-horizon episodes, visible as fewer recoverable failures on EmbodiedBench's long-term-planning subset.

**vs. TERL without variance control (single replay, no reliability gate)** — On a case where a depth tool returns noisy estimates across frames, the single-replay ablation flags many false inconsistencies because it treats any re-derivation difference as a policy error, so the revision penalty is driven by tool noise and the policy learns to freeze rather than revise. Our method instead requires stable re-derivation across $K=5$ perturbed replays and gates on tool reliability $\ge0.7$, so the penalty reflects policy inconsistency conditional on tool determinism. We expect the variance-controlled TERL to have higher flag precision against synthetic ground-truth labels and higher task success on manipulation subsets.

**vs. TERL without re-derivation replay (2-frame lookahead removed)** — On a case where an early entry is later contradicted, this ablation has no mechanism to check whether the earlier entry was necessary, so it cannot distinguish a sound revision from an unsound one and the revision term becomes uninformative. Our method uses the variance-controlled replay to certify necessity, so the revision term carries signal. We expect the full TERL to outperform this ablation on long-term-planning and spatial-awareness subsets, with the gap attributable to the replay check.

### What would falsify this idea

If TERL's gain over EviPilot is uniform across all EmbodiedBench subsets rather than concentrated on the spatial-awareness, manipulation, and long-term-planning subsets where cross-frame contradictions occur, the temporal-revision story is wrong. If the variance-controlled flag has precision below 0.7 against synthetic ground-truth revision labels under injected tool noise, the flag measures tool noise rather than policy inconsistency and the reward is not load-bearing.

## References

1. From Visual Questions to Execution: Learning Embodied Agents via Evidence-Grounded Agentic Post-Training
