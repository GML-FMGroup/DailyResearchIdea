# Certified Termination for Active-Perception World Models in Robot Manipulation

## Motivation

Existing world-model manipulation agents leave the active-perception loop without a closure rule: WorldRUA actively moves a camera to resolve a named doubt but provides no criterion for when repeated queries must stop or what the robot should do if the doubt never resolves, and ReViWo shows that view-invariant representations remain stable under novel viewpoints without specifying whether that stability is sufficient to certify a pending action. Structurally, both branches treat additional or better-conditioned visual evidence as monotone progress toward a safe decision, so they cannot distinguish a query that genuinely reduces decision-relevant uncertainty from one that merely produces a new observation. This is the recurring meta-level gap: an open-ended perception-action loop lacks a belief-state update, a query-budgeted termination predicate, and a safe fallback, leaving safety certification dependent on an unexamined assumption that looking again will eventually suffice.

## Key Insight

Because a view-invariant representation is a sufficient statistic for the task-relevant state, the posterior over that representation is the exact object that active queries update, so a query can be certified as useful only when it changes the safety margin of the pending action rather than merely changing the observation.

## Method

**What it is.** CTAP (Certified Termination for Active Perception) wraps WorldRUA's rehearsal-and-query loop with a belief-state update over the task-relevant state and a budgeted termination rule. Its inputs are the current foveated world model, the pending program step, the named doubt region, a query budget B, and an uncertainty threshold τ; its outputs are one of three terminal decisions for the pending step: CERTIFIED (execute), ABSTAIN (safe fallback), or CONTINUE (issue one more camera query), plus a certificate recording the final safety margin, the calibrated interval, and query count.

**Load-bearing assumption (stated explicitly).** CTAP assumes that the ReViWo view-invariant encoder's posterior over the task-relevant state is calibrated under novel viewpoints and camera disturbance, so that the rehearsal safety-margin standard deviation sigma_m computed from it is a valid uncertainty estimate and the 95% one-sided test m_hat - 1.64*sigma_m > 0 genuinely certifies safety. Because this assumption is not guaranteed by an autoencoder reconstruction objective, CTAP does not rely on it directly: it replaces the raw 1.64*sigma_m test with a split-conformal interval on the rehearsal margin, calibrated on held-out viewpoint-disturbed episodes, and gates CERTIFIED on that interval. If the calibration set does not cover the observed viewpoint regime, or the query budget is exhausted, the default is ABSTAIN.

**How it works.**

```pseudocode
# State: belief b over task-relevant state z; pending step a; doubt region D
# WorldRUA supplies: foveated model M, rehearsal safety margin m(a, z)
# ReViWo supplies: view-invariant encoder f_VIR mapping observation -> z
# Calibration set C: N=512 held-out viewpoint-disturbed episodes with (m_hat_i, m_i) pairs

0  q_hat <- conformal_quantile(C, alpha=0.05)   # split-conformal quantile of |m_i - m_hat_i|
1  b <- encode_belief(M, f_VIR, current_observation)      # Gaussian over z
2  for k in 0..B:
3      m_hat, sigma_m <- rehearse_margin(M, a, b)          # mean & std of safety margin
4      if m_hat - q_hat > 0:                              # calibrated one-sided interval
5          return CERTIFIED(m_hat, q_hat, k)
6      if not query_can_help(M, D, b):                   # predicted information gain < epsilon
7          return ABSTAIN(safe_fallback(a), k)
8      u <- select_camera_pose(M, D, b)                  # maximize expected margin-variance reduction
9      o <- execute_camera_query(u)                      # one physical camera move
10     b <- bayes_update(b, f_VIR(o), M)                 # Kalman-style update on z
11     if margin_gain(b_prev, b) < epsilon_gain:         # query produced no decision-relevant change
12         return ABSTAIN(safe_fallback(a), k)
13 return ABSTAIN(safe_fallback(a), B)                   # budget exhausted
```

`query_can_help` computes the expected reduction in `sigma_m` under the candidate query distribution; `safe_fallback` is the WorldRUA rehearsal-certified retreat or hold action for the current step. Hyperparameters: B=4 queries per step, τ encoded as the 95% one-sided calibrated interval test (`alpha=0.05`, `q_hat` from N=512 held-out viewpoint-disturbed episodes), `epsilon_gain=0.05` standardized margin units. The conformal quantile `q_hat` is recomputed once per evaluation split and is fixed during deployment; if the observed viewpoint falls outside the calibration set's viewpoint range, the method returns ABSTAIN by default.

**Why this design.** We chose a Gaussian belief over the view-invariant state rather than a raw observation buffer because ReViWo's VIR is trained to discard view-dependent nuisance, so a low-dimensional belief is the sufficient statistic that makes a query's value computable before moving the camera; the cost is that VIR must be accurate enough that its posterior is not overconfident. We chose a one-sided margin test on the rehearsal safety margin rather than a generic entropy or confidence threshold because WorldRUA's certification is already defined on that margin, so termination lives on the same surface as the decision it gates; the cost is that the margin model must expose a variance estimate. We chose a fixed query budget with an explicit ABSTAIN fallback rather than unbounded querying because a robot cannot stall indefinitely in front of a contact, accepting that some resolvable doubts will be abandoned early. This is not a variant of WorldRUA: WorldRUA's active camera movement is an open-ended response to certification failure, whereas CTAP makes each query a belief update whose value is measured against the pending action's safety margin and whose failure terminates in a rehearsed safe action—a closure rule WorldRUA does not contain, and one that would not be obtained by simply adding ReViWo's encoder to WorldRUA.

**Why it measures what we claim.** The posterior standard deviation `sigma_m` of the rehearsal safety margin measures decision-relevant uncertainty because, under the assumption that the VIR posterior is calibrated for the task-relevant state, the margin distribution is the pushforward of that posterior through the rehearsal model; this assumption fails when the VIR is systematically overconfident under a novel viewpoint, in which case `sigma_m` reflects encoder miscalibration rather than true uncertainty and the CERTIFIED decision becomes unsafe. The calibrated interval `m_hat - q_hat` measures whether the pending action is safe because, under the assumption that the calibration set covers the observed viewpoint regime, split-conformal prediction gives finite-sample coverage of the true margin; this assumption fails when the viewpoint is outside the calibration set, in which case the interval reflects the calibration distribution rather than the current observation and the method defaults to ABSTAIN. The margin gain `margin_gain(b_prev, b)` measures whether a query resolved the named doubt because, under the assumption that the Bayesian update is exact given the VIR likelihood, a query that changes the margin distribution has reduced the doubt that blocked certification; this assumption fails when the camera query is uninformative about the doubt region, in which case the gain reflects noise in the update rather than genuine resolution. The query count at termination measures whether the loop converged within budget because, under the assumption that each query is selected to maximize expected margin-variance reduction, a non-decreasing count without certification indicates irreducible doubt; this assumption fails when the camera is physically occluded, in which case the count reflects an unqueryable doubt rather than a convergence failure.

## Contribution

(1) A certified-termination wrapper for active-perception world models that replaces open-ended camera querying with a belief-state update over a view-invariant task state, a margin-based termination predicate, and a rehearsed safe-abstention fallback. (2) A design principle for active perception in manipulation: a query is worth issuing only when it changes the safety margin of the pending action, which yields a computable pre-query value-of-information test and a budgeted abstention path. (3) An evaluation protocol that separates certified executions, safe abstentions, and unsafe terminations, exposing whether view-invariant stability under novel viewpoints is sufficient to certify actions.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | RoboTwin 2.0 manipulation episodes | Same benchmark WorldRUA reports 90.6% success on |
| Primary metric | Task success rate under viewpoint disturbance | Directly reflects whether certification decisions are safe |
| Secondary metric | Expected calibration error (ECE) of the VIR posterior under held-out view shifts | Directly tests the load-bearing calibration assumption |
| Secondary metric | Unsafe-certification rate (CERTIFIED followed by execution failure) | Isolates the failure mode the method claims to prevent |
| Baseline | WorldRUA | Tests whether added closure rule improves over open-ended querying |
| Baseline | WorldRUA + ReViWo encoder | Isolates contribution of belief update and termination |
| Baseline | Unbounded-query variant of CTAP | Tests whether budgeted termination is the operative mechanism |
| Ablation-of-ours | CTAP without margin-gain termination | Tests whether early ABSTAIN on no-gain queries matters |
| Ablation-of-ours | CTAP with raw 1.64*sigma_m test (no conformal recalibration) | Tests whether calibrated interval is what prevents unsafe certification |

### Why this setup validates the claim

The design isolates the central claim—that wrapping WorldRUA's rehearsal-and-query loop with a belief-state update and a budgeted termination rule yields safer, more decisive step execution under viewpoint disturbance—by comparing against the unmodified loop, against a version that only swaps in ReViWo's view-invariant encoder, and against a version that keeps the belief update but drops the gain-based early ABSTAIN. The encoder-only baseline tests whether VIR alone explains any improvement; the unbounded-query baseline tests whether the termination rule, not merely more camera moves, drives the effect. The raw-1.64*sigma_m ablation directly tests the load-bearing calibration assumption: if the conformal interval does not reduce unsafe certifications relative to the raw test, then the calibration repair is not what produces safety. The ECE audit on held-out view shifts measures whether the VIR posterior is calibrated at all, grounding the assumption in measurement rather than assertion. RoboTwin 2.0 is the right testbed because WorldRUA's reported 90.6% success establishes a strong reference point, and viewpoint disturbances are the exact condition under which VIR is claimed to stabilize the task-relevant state. Success rate is the correct primary metric because the claim is about safe, correct step execution, not about query efficiency in isolation; a method that abstains too often would show up as lost success, while one that certifies unsafely would show up as execution failures.

### Expected outcome and causal chain

**vs. WorldRUA** — On a case where the camera view shifts mid-contact and the named doubt region is ambiguous, WorldRUA keeps issuing open-ended camera moves without a closure rule, so it either stalls or executes on an uncertified margin. Our method instead updates the belief over the view-invariant state, measures the margin distribution, and either certifies, abstains to a rehearsed safe action, or stops after the budget. We expect a noticeable success-rate gap concentrated on viewpoint-disturbed episodes, with parity on undisturbed ones.

**vs. WorldRUA + ReViWo encoder** — On a case where the VIR posterior is overconfident under a novel viewpoint, the encoder-only baseline certifies on a margin that looks tight but is miscalibrated, producing unsafe execution. Our method instead propagates the posterior through the rehearsal margin and applies the calibrated interval plus gain-based ABSTAIN, so miscalibrated confidence triggers more queries or a fallback rather than a false CERTIFIED. We expect fewer unsafe certifications and a modest success gain on novel-view subsets, with the gap largest where the ECE audit shows the VIR posterior is most overconfident.

**vs. Unbounded-query CTAP** — On a case where the doubt is physically unqueryable, such as occlusion, the unbounded variant keeps moving the camera until it exhausts patience or drifts into an unsafe pose. Our method instead detects low margin gain and terminates in the rehearsed safe action within the budget. We expect the unbounded variant to show longer query chains and more timeout or drift failures, while our method holds success with a bounded query count.

**vs. CTAP without margin-gain termination** — On a case where a query is uninformative about the doubt region, the ablation continues querying until budget exhaustion and then abstains late, wasting moves and sometimes losing the contact window. Our method instead exits early on low gain, preserving the safe action. We expect the ablation to show higher query counts and slightly lower success on occluded or static-doubt episodes.

**vs. CTAP with raw 1.64*sigma_m test** — On a case where the VIR posterior is overconfident under a novel viewpoint, the raw test passes on a shrunken sigma_m and certifies an unsafe action. Our method instead gates on the conformal interval calibrated on held-out viewpoint-disturbed episodes, so overconfidence widens the interval relative to the raw test and triggers more queries or ABSTAIN. We expect the raw-test ablation to show higher unsafe-certification rates, with the gap concentrated on episodes where the ECE audit reports the largest miscalibration.

### What would falsify this idea

If CTAP's success gain over WorldRUA is uniform across viewpoint-disturbed and undisturbed episodes rather than concentrated where view disturbance occurs, or if the encoder-only baseline matches CTAP's success while differing only in query count, then the belief-update-and-termination mechanism is not what produces the effect and the central claim is wrong. If the conformal-interval ablation matches the raw-test ablation on unsafe-certification rate, then the calibration repair is not what prevents unsafe certification and the load-bearing assumption remains unaddressed.

## References

1. WorldRUA: Zero-Shot Robot-Use Agents with a Built-in World Model
