# Timing-Certified Program Evolution for Code-Video Agents

## Motivation

Reelvolve enables recursive self-evolution of code-video agents, but its hierarchical program evolution space accepts revisions based on open-ended experimental evidence, so an edit that reduces under-following can silently convert into over-following and pass as improvement; the agent therefore lacks a closed-loop calibration invariant tying code-specified interaction timestamps to the video model's temporal adherence. The same residual gap recurs across the video-generation lineage: LongDiff treats temporal control as a generator-side positional correction (temporal position ambiguity, information dilution) and offers no agent-side certification that a code edit actually improved timing fidelity, while interactive world-model work (Learning World Models for Interactive Video Generation) shows that naive context extension and retrieval do not fix long-horizon temporal coherence. A joint, revision-level calibration oracle is the structural bridge neither branch supplies.

## Key Insight

A revision is admissible only if it lies on the Pareto-improving side of a measured signed timing-error vector, so the under-following/over-following failure-mode shift that Reelvolve's open-ended evidence cannot see becomes a first-class, certifiable constraint on the evolution operator itself.

## Method

## Timing-Certified Program Evolution (TCPE)

**What it is.** TCPE wraps every candidate edit in Reelvolve's hierarchical program evolution space in a measured timing-adherence audit: given a code program $P$ and a candidate revision $P'$, it renders targeted probe clips, extracts a signed timing-error vector $e(P') \in \mathbb{R}^{K}$ against code-specified interaction timestamps, and emits a three-valued certificate $\mathrm{cert}(P' \mid P) \in \{\text{accept}, \text{reject}, \text{unmeasurable}\}$ that gates whether $P'$ enters the evolution population. Inputs: program $P$, revision operator (behavioral-instruction refinement, reusable-tool development, or workflow restructuring), probe suite $\mathcal{Q}$, video model $V_\theta$. Outputs: certified program $P^*$ and its timing-error vector.

**Load-bearing assumption (stated explicitly).** The audit is a two-stage estimator: stage 1 renders probe clips with $V_\theta$, stage 2 applies a learned timestamp extractor to recover the code-specified interaction event. The signed residual $e[k] = \hat t_k - t_k$ is a valid measurement of *timing adherence* only if stage 2 recovers the *same* interaction event the code specifies (negligible event-misidentification). This assumption is not hidden: each probe carries a machine-checkable event-identity witness, the extractor returns a match confidence against that witness, and any probe whose confidence falls below $\gamma$ is marked unmeasurable rather than assigned a zero error. The certificate therefore never silently converts an event-misidentification into a timing improvement.

```pseudocode
TCPE(P0, V_theta, Q, tau=0.05, m=3, K_trials=5, gamma=0.7, R=8):
  e0 = audit(P0, V_theta, Q)                  # baseline signed error vector
  pop = [P0]; best = P0; best_e = e0
  for round in 1..R:
    P = select(pop)                            # Reelvolve hierarchical selection
    for granularity in [instruction, tool, workflow]:
      P' = propose(P, granularity)             # Reelvolve revision operator
      e', conf, meas = audit(P', V_theta, Q)   # measured, not predicted
      cert = certify(e', best_e, conf, meas, tau, m, K_trials, gamma)
      if cert == accept: pop.append(P');
        if dominates(e', best_e): best, best_e = P', e'
      # cert == unmeasurable: candidate is NOT appended and NOT treated as zero error
  return best, best_e

audit(P, V_theta, Q):
  # Q = {(event_k, t_k, clip_spec_k, witness_k)}: code-specified interaction timestamps
  # witness_k = code-rendered proxy clip / 3D program state from the same revision P
  e = zeros(K); conf = zeros(K); meas = ones(K)
  for k in 1..K:
    clips = [V_theta(P, clip_spec_k, seed=s) for s in 1..K_trials]
    (t_hat_s, c_s) = timestamp_extract(clips[s], event_k, witness_k)  # c_s in [0,1]
    conf[k] = median_s(c_s)
    if conf[k] < gamma:
      meas[k] = 0                            # unmeasurable probe
      e[k] = NaN
    else:
      e[k] = median_s(t_hat_s) - t_k         # signed: <0 under-follow, >0 over-follow
  return e, conf, meas

certify(e', e_ref, conf, meas, tau, m, K_trials, gamma):
  # three-valued certificate; unmeasurable probes are non-improving, never zero error
  if any(meas[k] == 0 for k in 1..K):
    return unmeasurable                      # identity confidence below gamma
  improves = (||e'||_1 < ||e_ref||_1 - tau)
  no_shift = all( sign(e'[k]) == sign(e_ref[k]) or |e_ref[k]| < tau
                  for k where |e'[k]| > |e_ref[k]| )   # no failure-mode transfer
  stable = bootstrap_ci(e', conf, K_trials) <= tau   # interval covers render-seed AND extraction noise
  return accept iff improves and no_shift and stable
```

**Why this design.** We chose a *measured* audit over Reelvolve's open-ended experiment evidence because the failure mode we target — under-following silently becoming over-following — is invisible to aggregate reward, and measurement is the only way to expose the sign flip; the cost is extra video-model renders per revision, which we bound by restricting $\mathcal{Q}$ to $K$ targeted probes rather than full clips. We chose a signed per-event error vector over a scalar timing score because a scalar collapses the two failure modes the motivation names, accepting higher-dimensional selection noise in exchange for mode-aware certification. We chose a Pareto/non-shift acceptance rule over a weighted penalty because weights would re-introduce the handcrafted control strategy Reelvolve explicitly moves away from, accepting that some revisions with net-positive but mode-shifting effects are rejected. We chose a bootstrap stability gate over a single render because diffusion sampling variance can fake a timing improvement, accepting extra $K_{\text{trials}}$ cost. We chose a three-valued certificate with an event-identity witness over a binary accept/reject because Reelvolve's own framing (E3) shows the video model can reproduce appearance while violating the code's event semantics, so a binary gate would certify a spurious, well-signed residual; the cost is that some revisions become unmeasurable and are held out of the population rather than scored. This is not a variant of Reelvolve: Reelvolve's evolution operator is driven by open-ended experimental evidence and can accept a mode-shifting edit, whereas TCPE changes the *admissibility relation* of the evolution space itself via a measured code-to-video timing contract; it is likewise not LongDiff, which corrects temporal position inside the generator rather than certifying agent-side code revisions.

**Why it measures what we claim.** The signed error $e[k] = \hat t_k - t_k$ measures *timing adherence* for event $k$ because we assume the timestamp extractor identifies the same interaction event the code specifies; this assumption fails when the video model renders a visually similar but semantically different event, in which case $e[k]$ reflects event-misidentification rather than timing error — which is why the extractor's match confidence against the code-rendered witness is computed and gated at $\gamma$. The non-shift predicate measures *failure-mode preservation* because we assume sign consistency across probes is equivalent to the revision not trading under-following for over-following; this assumption fails when a revision shifts timing on unprobed events, in which case the predicate reflects probe-suite coverage rather than global mode stability. The bootstrap interval measures *improvement reliability* because we assume render-seed variance and extraction-confidence variance are the dominant noise sources; this assumption fails when probe selection variance dominates, in which case the interval reflects sampling stability rather than true timing gain. The Pareto dominance relation measures *certified progress* because we assume the probe suite is representative of the code's interaction contract; this assumption fails under distribution shift in scene complexity, in which case dominance reflects probe-set fit rather than generalizable timing control.

## Contribution

["A timing-certified program evolution framework (TCPE) that replaces Reelvolve's open-ended experimental acceptance with a measured signed timing-error certificate and a Pareto/non-shift admissibility rule inside the hierarchical program evolution space.", 'A design principle: revision-level temporal calibration must be expressed as a signed per-event error vector with a failure-mode non-shift constraint, because scalar timing rewards are structurally blind to under-following/over-following transfer.', 'A probe-suite audit protocol (targeted interaction-timestamp probes with bootstrap stability gating) for code-video agents that produces reproducible accept/reject certificates.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Code-video interaction-timing benchmark | Probes signed under/over-following per event |
| Primary metric | Signed timing-error vector | Separates under-following from over-following |
| Baseline | Reelvolve | Tests whether measured certification beats open-ended evidence |
| Baseline | Scalar timing reward | Tests whether signed vector beats collapsed score |
| Baseline | Single-render audit | Tests whether stability gating suppresses sampling noise |
| Ablation-of-ours | TCPE without non-shift gate | Isolates failure-mode-transfer rejection |
| Ablation-of-ours | TCPE without identity-confidence gate (binary cert, no witness) | Isolates event-misidentification rejection |
| Ablation-of-ours | TCPE with reduced probe coverage (drop 25% of Q events) | Bounds non-shift predicate's scope |
| Calibration study | Timestamp extractor vs. human annotations on Q | Measures event-identification accuracy |

### Why this setup validates the claim

The design turns the central claim into a falsifiable test: a signed per-event timing vector is the only metric that can observe the failure mode the method targets, because a scalar timing score cannot distinguish under-following from over-following. Reelvolve tests the sub-claim that measured certification improves on open-ended experimental evidence; the scalar-reward baseline tests the sub-claim that mode-aware vectors outperform collapsed scores; the single-render baseline tests the sub-claim that bootstrap stability gating suppresses diffusion sampling noise. The non-shift ablation removes the gate, so any gain attributable to rejecting mode-shifting revisions is isolated rather than confounded with the signed representation itself. The identity-confidence ablation removes the witness and the three-valued certificate, so any gain attributable to rejecting event-misidentified probes is isolated rather than confounded with the timing vector. The reduced-coverage ablation removes 25% of probe events, so the non-shift predicate's dependence on probe-suite coverage is empirically bounded rather than assumed. The calibration study reports the extractor's event-identification accuracy against human annotations on Q, so the load-bearing assumption is measured rather than asserted. If TCPE beats all three baselines on signed error but the non-shift ablation matches it, the non-shift mechanism is not doing the claimed work; if the identity-confidence ablation matches TCPE, the witness gate is not doing the claimed work.

### Expected outcome and causal chain

**vs. Reelvolve** — On a case where a behavioral-instruction refinement reduces aggregate timing error but flips one event from late to early, Reelvolve's open-ended evidence accepts the revision because its population criterion does not encode failure-mode identity. Our method instead computes the signed vector, detects the sign flip on the affected event, and rejects the candidate at certification. We expect a noticeable gap on the mode-shift subset, with near-parity on revisions that improve timing without changing sign structure.

**vs. Scalar timing reward** — On a case where two revisions have equal scalar timing error but opposite sign patterns across events, the scalar baseline cannot distinguish them and admits the mode-shifting one. Our method preserves the per-event signs, so the non-shift predicate blocks the revision that trades under-following for over-following. We expect the largest divergence on cases with mixed-sign error profiles and little difference where all events share one failure direction.

**vs. Single-render audit** — On a case where diffusion seed variance makes a revision appear to improve timing by a small margin, the single-render baseline accepts a spurious gain because it has no stability estimate. Our method aggregates across trials and requires the bootstrap interval to sit within tolerance before acceptance, so seed-driven improvements are filtered out. We expect fewer accepted spurious revisions and a cleaner improvement trajectory, with the gap concentrated on low-margin candidates.

**vs. TCPE without identity-confidence gate** — On a case where the video model reproduces the proxy clip's appearance while violating the code's event semantics, the ungated extractor locks onto the wrong event and reports a small, well-signed residual that passes the non-shift and stability predicates. Our method computes match confidence against the code-rendered witness, marks the probe unmeasurable below $\gamma$, and holds the candidate out of the population rather than certifying a spurious gain. We expect the gap concentrated on probes with low witness-match confidence, and near-parity on probes where the extractor's event identity is unambiguous.

**vs. TCPE with reduced probe coverage** — On a case where a revision shifts timing on an event removed from Q, the reduced-coverage variant cannot see the shift and accepts the candidate. Our method, with full coverage, detects the sign flip and rejects it. We expect the gap to scale with the fraction of events dropped and to be largest on revisions whose timing effects are localized to unprobed events, bounding the non-shift predicate's scope empirically.

### What would falsify this idea

If TCPE's gain over Reelvolve is uniform across all subsets rather than concentrated on mode-shifting cases, or if removing the non-shift gate leaves performance unchanged, then the claimed mechanism is not what produces the improvement and the central claim is wrong. Likewise, if the identity-confidence ablation matches TCPE, or if the calibration study shows event-identification accuracy below the level at which the signed residual is meaningful, then the load-bearing assumption is not met and the certificate is not measuring timing adherence.

## References

1. Reelvolve: Recursively Self-Evolving Code-Video Agents
