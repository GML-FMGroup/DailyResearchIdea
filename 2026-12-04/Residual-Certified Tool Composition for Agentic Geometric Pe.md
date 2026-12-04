# Residual-Certified Tool Composition for Agentic Geometric Perception

## Motivation

Agentic Geometric Perception (E8) lets an off-the-shelf coding agent compose pose estimators, point trackers, and view synthesizers into a per-sample program, but the agent only observes each tool's input/output contract, so cross-tool geometric invariants are never represented, checked, or repaired — the agent can emit a program whose camera poses, tracked trajectories, and synthesized views are mutually inconsistent while every individual tool call looks locally valid. This is a structural blind spot of the tool-orchestration paradigm: the search space is over programs, not over geometric states, so no objective in the loop is a function of the joint geometric estimate. The same representational gap recurs across the field's trajectory, where 3D scene understanding systems such as Inst3D-LMM (E1) and Video-3D LLM (E5) likewise fuse 2D and 3D evidence without an explicit invariant tying the fused quantities together.

## Key Insight

Re-projecting the agent's recovered camera poses through its tracked point trajectories and synthesized views yields a residual that is identically zero for any geometrically self-consistent scene, so non-zero residuals form a complete, tool-agnostic certificate of cross-tool inconsistency that the agent can minimize by revising its program.

## Method

**What it is.** RECOMP (Residual-Certified Composition) wraps an off-the-shelf coding agent with a differentiable invariant checker. Inputs: images/video, a natural-language task description, a tool library (pose estimators, point trackers, view synthesizers), and the agent's synthesized per-sample program. Outputs: a certified program plus a residual vector that localizes which tool calls are mutually inconsistent, and a revised program when residuals exceed tolerance.

**Load-bearing assumption (stated explicitly).** The certificate is meaningful only modulo the unobservable gauge of the joint geometric state. Concretely, we assume: (A1) the residual is computed after normalizing the similarity gauge — global scale is fixed by setting the median recovered depth to 1 and the pose translation norm to 1 before residual evaluation, so a state that is correct up to a similarity transform is not penalized; (A2) the local Jacobian of the residual with respect to each tool call's output is full-rank on the observable subspace, so finite-difference sensitivity localizes the dominant contributor; (A3) the scene is static and Lambertian so the photometric residual is dominated by geometry rather than appearance. When A2 fails (rank-deficient configurations such as pure rotation, planar scenes, or pose–depth scale ambiguity), the blame vector is replaced by an explicit degeneracy flag rather than a point estimate. When A3 fails (specularities, dynamic objects), the view residual is gated by a static/Lambertian validity check and the geometric (re-projection) residual is used as the primary view term.

**How it works.**

```pseudocode
def RECOMP(images, task, tools, agent, tau=1e-3, K=5, gauge_eps=1e-6):
    P = agent.synthesize(images, task, tools)          # program: sequence of tool calls
    for k in range(K):
        # 1. execute program, capture ALL intermediate geometric outputs
        state = execute(P, images)                      # {poses R_i,t_i; tracks x_j^t; views V_m; depths d}
        # 1b. gauge normalization: quotient out similarity freedom before residuals
        state = normalize_gauge(state, eps=gauge_eps)   # scale poses+depth so median depth=1, ||t||=1
        # 2. build invariant residuals (differentiable in state)
        r_pose  = reproject_tracks(state.tracks, state.poses)      # 2D track vs projected 3D point
        r_view  = photometric_residual(state.views, state.poses, state.depths)  # gated by static/Lambertian check
        r_cycle = cycle_consistency(state.tracks)                  # forward-backward track error
        R = [r_pose, r_view, r_cycle]
        # 3. localize: attribute each residual to the tool call that produced the offending quantity
        blame, degeneracy = attribute(R, P.call_graph, state)  # per-call residual contribution + rank/condition flag
        if max_norm(R) < tau: break
        # 4. feed structured residual + blame + degeneracy flag back to agent for program revision
        P = agent.revise(P, feedback=serialize(R, blame, degeneracy), tools=tools)
    return P, R, blame, degeneracy
```

Residuals are computed with a fixed robust loss (Huber, delta=1e-2) and normalized per task so that the three residual types are comparable. The blame attribution uses the call-graph: a residual on a track is charged to the tracker call and to the pose call whose frame it lives in, split by finite-difference sensitivity. The degeneracy flag is computed as the condition number of the local Jacobian of R with respect to the concatenated tool outputs; if condition number > 1e4, the blame vector is replaced by a set of unidentifiable call pairs (e.g., "pose–depth scale") and the agent is instructed to revise the program to break the degeneracy (e.g., add a metric-scale tool or a different pose estimator) rather than to trust the split. The photometric residual is gated: if the static/Lambertian check (per-pixel temporal variance > 0.1 or specular highlight detection) fires, r_view is down-weighted by 0.1 and the geometric re-projection residual is used as the primary view term.

**Why this design.** We chose a *differentiable* invariant checker over a binary pass/fail verifier because the agent needs a gradient-like signal (residual magnitude and per-call blame) to revise a program, accepting the cost that the checker must be written against each tool's output schema. We chose *re-projection residuals* over learned consistency scores because re-projection is an exact algebraic identity for a correct geometric state, accepting that it requires the program to expose intermediate poses and tracks rather than only final outputs. We chose *call-graph blame attribution* over end-to-end program resampling because resampling discards the information about which call is wrong, accepting that blame is approximate when two calls are jointly degenerate. A domain expert would not describe this as a variant of Agentic Geometric Perception (E8): E8 searches over inference *procedures* with no objective on the geometric state, whereas RECOMP adds an objective that is a function of the joint geometric estimate and is identically zero only when the composition is self-consistent — the search is now over programs *and* their certified geometric states. The gauge normalization and degeneracy flag are not new mechanisms; they are the concrete implementation of the "identically zero for any geometrically self-consistent scene" claim, which holds only on the quotient manifold of states modulo the similarity gauge.

**Why it measures what we claim.** The re-projection residual `r_pose` measures cross-tool geometric consistency because, under the assumption that the tracker's 2D correspondences are noise-free and the pose estimator's intrinsics are correct, the projected 3D point coincides exactly with the tracked 2D point for any self-consistent state; this assumption fails when tracks contain outliers, in which case `r_pose` reflects tracker noise rather than pose error, which is why the Huber loss and cycle-consistency residual are included to down-weight outlier tracks. The photometric residual `r_view` measures view-synthesis fidelity to the recovered geometry because, under the assumption that the scene is Lambertian and static, a correct pose-depth pair reproduces the observed image; this assumption fails under specularities or dynamic objects, in which case `r_view` reflects appearance change rather than geometric error, which is why the static/Lambertian gate down-weights it and the geometric residual takes over. The blame vector measures which tool call is responsible for inconsistency because, under the assumption that residuals are locally linear in each call's output and the Jacobian is full-rank on the observable subspace, finite-difference sensitivity localizes the dominant contributor; this assumption fails when two calls are jointly degenerate (e.g., scale ambiguity between pose and depth), in which case the degeneracy flag replaces the split blame with an explicit unidentifiable-pair report, and the agent receives a signal to break the degeneracy rather than a misleading point estimate.

## Contribution

['A residual-certified tool-composition layer (RECOMP) that exposes a differentiable cross-tool geometric invariant — re-projection, photometric, and cycle-consistency residuals — as the objective the coding agent revises against, turning black-box tool orchestration into a certified composition.', 'A call-graph blame-attribution mechanism that localizes cross-tool inconsistency to specific tool calls via finite-difference sensitivity, giving the agent a structured repair signal rather than a scalar failure flag.', 'An empirical design principle: geometric self-consistency is a tool-agnostic certificate that holds regardless of which specific pose estimator, tracker, or synthesizer the agent selects, so certification composes across heterogeneous tool libraries.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | 12-task geometric perception suite (Agentic Geometric Perception) | Spans pose, tracking, view synthesis; stresses composition. |
| Primary metric | Per-task success rate vs. strongest baseline | Directly tests whether certification improves outcomes. |
| Baseline 1 | Agentic Geometric Perception (E8) | Same agent, no residual certification. |
| Baseline 2 | Strongest fixed feed-forward method per task | Tests whether agentic search alone suffices. |
| Baseline 3 | Agent with binary pass/fail verifier | Isolates value of differentiable residuals vs. pass/fail. |
| Baseline 4 | Plain bundle-adjustment baseline on same tool library | Tests whether the certificate adds value beyond BA. |
| Ablation-of-ours | RECOMP without blame attribution (residual only) | Tests whether localization drives revision quality. |
| Ablation-of-ours | RECOMP without gauge normalization | Tests whether gauge invariance is necessary. |
| Ablation-of-ours | RECOMP with degeneracy flag disabled | Tests whether explicit ambiguity reporting helps. |

### Why this setup validates the claim

The central claim is that adding a differentiable, call-graph-localized geometric invariant objective to an agentic program search improves 3D scene understanding outcomes beyond procedure search alone. The dataset matters because it spans tasks whose programs compose multiple tools (pose, tracking, synthesis), so cross-tool inconsistency is actually possible; on single-tool tasks the residual would be trivially near zero and the test would be vacuous. Baseline 1 isolates the contribution of certification by holding the agent and tool library fixed, so any gain is attributable to the residual loop rather than to agentic search. Baseline 2 tests whether the agentic composition itself is the source of gains, guarding against the interpretation that RECOMP merely re-derives a strong fixed method. Baseline 3 is the sharpest control: it distinguishes differentiable residual magnitude and blame from a mere accept/reject signal, which is exactly the design choice we argue for. Baseline 4 (plain bundle adjustment on the same tool outputs) tests whether the certificate's value is simply that it runs BA; if RECOMP matches BA, the blame and degeneracy machinery is not doing the work. The ablation removing blame attribution while keeping residuals tests whether localization—not just detection—is what enables effective revision. The gauge-normalization ablation tests whether the residual is trivially satisfiable by rescaling, which is the load-bearing assumption. The degeneracy-flag ablation tests whether explicit ambiguity reporting improves revision over a misleading split. Success rate is the right metric because the claim is about whether programs become self-consistent enough to solve the task, not about residual magnitude per se; a method could drive residuals down without improving task success, and success rate would expose that. Together these form a falsifiable test: if certification helps, gains should concentrate on composed, multi-tool tasks and vanish where the agent already produces consistent programs.

### Expected outcome and causal chain

**vs. Agentic Geometric Perception (E8)** — On a case where a pose estimator and a point tracker disagree by a scale factor, the baseline produces a program that passes its own internal checks because it has no objective on the geometric state, so it returns an inconsistent composition. Our method instead computes the re-projection residual after gauge normalization, attributes it to the pose and tracker calls via finite-difference sensitivity, and feeds that structured blame back for revision. We expect a noticeable gap concentrated on multi-tool tasks with scale-sensitive composition, with near-parity on single-tool tasks where no cross-tool inconsistency can arise.

**vs. Strongest fixed feed-forward method per task** — On a case where the input video has unusual motion or occlusion that the fixed inference procedure was not designed for, the baseline produces a plausible but geometrically wrong output because its procedure is fixed in advance. Our method instead lets the agent resynthesize the procedure and certifies the resulting state, so it can route around the unexpected input. We expect RECOMP to match or slightly exceed the fixed baseline on in-distribution tasks and to show its largest gains on the out-of-distribution subset where the fixed procedure's assumptions break.

**vs. Agent with binary pass/fail verifier** — On a case where two tool calls are jointly wrong in a compensating way, the binary verifier passes the program because the inconsistency does not surface as a hard failure, so no revision is triggered. Our method instead sees a nonzero residual magnitude and a blame vector pointing at the offending calls, giving the agent a direction to revise. We expect the differentiable-residual variant to outperform the binary verifier specifically on tasks requiring multi-step revision, with the gap shrinking when a single revision suffices.

**vs. Plain bundle-adjustment baseline** — On a case where the tool outputs are already close to consistent, BA will drive residuals to zero without improving the program structure, so it cannot repair a wrong tool choice. Our method instead uses the residual and blame to revise the program itself, so it can replace a degenerate tool call. We expect RECOMP to match BA on tasks where the only error is numerical noise, and to outperform BA on tasks where the error is structural (wrong tool or wrong composition), with the gap concentrated on the degeneracy-flag ablation cases.

### What would falsify this idea

If RECOMP's gain over Agentic Geometric Perception is uniform across single-tool and multi-tool tasks rather than concentrated on composed tasks where cross-tool inconsistency is possible, the residual mechanism is not doing the work we claim. Likewise, if removing blame attribution (the ablation) leaves performance unchanged, then localization—not differentiable residual magnitude—is not the causal driver, and the design rationale collapses. If removing gauge normalization leaves performance unchanged, then the residual is not trivially satisfiable by rescaling and the load-bearing assumption is not load-bearing; if removing the degeneracy flag leaves performance unchanged, then explicit ambiguity reporting is not necessary.

## References

1. Agentic Geometric Perception
