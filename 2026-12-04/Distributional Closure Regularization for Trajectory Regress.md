# Distributional Closure Regularization for Trajectory Regression in Video Diffusion Distillation

## Motivation

AnyFlow 2.0's distributional trajectory regression applies trajectory and distribution supervision only to the same on-policy states within a single large transition, so nothing constrains where the student's state marginal lands at the transition endpoint; repeated on-policy rollouts can therefore compound a drift that the per-transition fake score cannot detect, which is the structural reason diversity loss persists across joint trajectory-distribution distillation methods (AnyFlow 2.0 reports this gap explicitly). The same closure gap recurs in other video distillation trees — OSV (E1) reaches strong one-step FVD but trains a single transition with no endpoint-marginal constraint, and FADA (E4) reports robustness and audio-video correlation degradation relative to the teacher under distillation — indicating the missing property is distributional closure across repeated transitions, not a defect of one paper.

## Key Insight

Anchoring every transition endpoint to the teacher's marginal at the matching noise level turns repeated on-policy distillation into a contraction of the state-marginal discrepancy, because the closure residual at each endpoint is both the correction signal and the quantity that bounds the next step's drift.

## Method

**What it is.** We introduce CLOSURE-DTR, a single-stage distillation objective for large-scale video diffusion that augments AnyFlow 2.0's distributional trajectory regression (DTR) with an endpoint distributional-closure regularizer. Inputs: pretrained teacher velocity field, on-policy student rollouts over large transitions, and a parameterized fake score network. Outputs: a distilled few-step student whose state marginal at every transition endpoint tracks the teacher's marginal at the corresponding noise level.

**Load-bearing assumption (stated explicitly).** The method assumes that matching the student's endpoint marginal to the teacher's marginal at each transition endpoint, via a Sinkhorn W2^2 term on on-policy endpoints, makes repeated on-policy distillation a contraction of state-marginal discrepancy, so that per-endpoint closure bounds and corrects the drift that compounds across chained transitions. This is a composition assumption: it requires the per-endpoint closure residual to act as a Lyapunov function for the multi-transition rollout map. Marginal matching at each noise level is a static, per-level constraint; two marginals can match at every s_k while the coupling between consecutive levels (the transport plan) is arbitrary, so the composed map can still expand perturbations. The method therefore does not claim path-space (joint) closure; it claims per-endpoint marginal closure and tests whether that composes into a K-step contraction empirically (see experiment).

**How it works.**

```pseudocode
# per training iteration, one large transition from noise level s_k to s_{k+1}
# teacher v_T, student v_S(theta), fake score f_phi (parameterized, trained online)

1.  x_k ~ student_marginal(s_k)            # on-policy state at transition start
2.  Roll out student trajectory inside the transition:
        for t in Linspace(s_k, s_{k+1}, N=8):
            x_t = x_t + (s_{k+1}-s_k)/N * v_S(x_t, t)
    -> parameterized trajectory {x_t}, endpoint x_{k+1}
3.  DTR loss L_DTR:
        trajectory term: || v_S(x_t,t) - v_T(x_t,t) ||^2 on the same on-policy states
        distribution term: fake-score f_phi separates student vs teacher samples at x_t
4.  Closure term (new):
        draw teacher endpoint sample y_{k+1} ~ teacher_marginal(s_{k+1})
        L_close = W2^2( x_{k+1}, y_{k+1} )  approximated by
                  E[ || x_{k+1} - y_{k+1} ||^2 ] under a mini-batch Sinkhorn coupling
                  with entropic reg eps=0.05 and 20 Sinkhorn iterations
        # debiased estimator: subtract the self-coupling term W2^2(x_{k+1}, x_{k+1}') and
        # W2^2(y_{k+1}, y_{k+1}') using independent splits of the same batch, so the
        # reported L_close is a Sinkhorn divergence with entropic bias removed;
        # batch size B=64 per GPU, latent dimension d reported in experiment.
5.  Contractive drift penalty across repeated rollouts (new):
        run the transition twice from x_k and from x_k + delta, delta ~ N(0, sigma^2 I)
        L_drift = max(0, ||D(x_k+delta) - D(x_k)|| - rho * ||delta||)^2
        with D = student transition map, rho=0.9 (contraction factor), sigma=0.01
6.  Fake score update: train f_phi to discriminate student endpoint x_{k+1}
        from teacher endpoint y_{k+1} at noise level s_{k+1} (closure certificate).
7.  Total loss: L = L_DTR + lambda_close * L_close + lambda_drift * L_drift,
        lambda_close=0.5, lambda_drift=0.1, fake score updated every step with lr 1e-4.
```

**Why this design.** We chose an explicit endpoint Wasserstein-style closure term over relying on the fake score alone because the fake score in AnyFlow 2.0 supervises intermediate states within one transition, not the marginal at the endpoint where drift accumulates; the cost is that a Sinkhorn coupling adds per-batch compute and introduces a batch-size sensitivity that we accept because the endpoint is the only state where the next transition's error is seeded. We chose a contractive drift penalty with a fixed contraction factor rho=0.9 over an unconstrained multi-step rollout loss because an unconstrained rollout loss is dominated by the teacher signal and does not penalize expansion of perturbations, accepting that rho must be tuned to the transition length. We chose to keep DTR's joint trajectory-distribution supervision intact rather than replace it with pure endpoint matching because AnyFlow 2.0's own ablation attributes its stability gain to same-state joint supervision, accepting the cost of a three-term loss with two extra hyperparameters. A domain expert would not describe this as 'DTR plus a Wasserstein loss': the closure term and drift penalty are coupled through the same on-policy endpoint, so the fake score serves as a closure certificate rather than an independent discriminator — a role the original AnyFlow 2.0 fake score does not play.

**Why it measures what we claim.** The Sinkhorn endpoint discrepancy L_close measures distributional closure of the student marginal at noise level s_{k+1} because we assume the teacher endpoint batch is an unbiased sample of the teacher marginal and the debiased entropic coupling is tight enough that W2^2 is recovered to within eps; this assumption fails when the batch is small relative to the video latent dimension, in which case L_close reflects sampling noise rather than true marginal mismatch. The contractive drift penalty L_drift measures bounded drift under repeated on-policy transitions because we assume the student transition map D is Lipschitz with constant bounded by rho over the perturbation scale sigma; this assumption fails when sigma exceeds the local curvature scale of D, in which case L_drift reflects local linearization error rather than global drift. The fake score closure certificate measures whether the endpoint marginal has closed because we assume a well-trained discriminator has vanishing optimal value iff the two marginals coincide; this assumption fails under mode collapse where the discriminator saturates, in which case the certificate reads as closed while diversity is lost.

## Contribution

(1) A distillation objective, CLOSURE-DTR, that augments distributional trajectory regression with an endpoint Wasserstein-style closure regularizer and a contractive drift penalty, with the fake score repurposed as a closure certificate. (2) A design principle: endpoint marginal closure, not intermediate-state matching, is the quantity that governs drift accumulation across repeated on-policy transitions in few-step video distillation. (3) An on-policy multi-transition training procedure with a two-sample contraction test that reports the empirical contraction factor of the student transition map.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | OpenVid-1M / VBench-Long long-clip subset | Standard video-distillation benchmarks with long-horizon drift |
| Primary metric | FVD at fixed low NFE, plus VBench-Long consistency | Detects endpoint marginal drift and diversity loss |
| Baseline | AnyFlow 2.0 (DTR only) | Isolates the contribution of endpoint closure |
| Baseline | Pure velocity regression distillation | Tests whether distribution supervision matters at all |
| Baseline | Consistency distillation (AnimateLCM-style) | Tests against step-reduction-only baselines |
| Ablation-of-ours | CLOSURE-DTR without L_drift | Isolates the contractive drift penalty |
| Ablation-of-ours | CLOSURE-DTR with fake-score endpoint reweighting only (no Sinkhorn coupling) | Tests whether the Sinkhorn coupling is necessary rather than decorative |
| Diagnostic metric | K-step marginal discrepancy: W2^2 between student and teacher state marginals after K=1,2,4,8 chained transitions, measured with the same debiased Sinkhorn estimator on held-out rollouts | Directly tests the composition assumption (per-endpoint closure composes into K-step contraction) |
| Diagnostic metric | Empirical Sinkhorn-vs-exact-W2 gap and estimated Lipschitz constant of D on held-out rollouts, reported as a function of batch size B in {16,32,64,128} and sigma in {0.001,0.01,0.1} | Bounds the assumptions empirically rather than asserting them |

### Why this setup validates the claim

The central claim is that endpoint marginal closure plus contractive drift control reduces the accumulation of distributional error across large on-policy transitions in few-step video distillation. AnyFlow 2.0 is the correct baseline because it already applies joint trajectory-distribution supervision to the same on-policy states, so any gain over it must come from the endpoint closure and drift terms rather than from distribution supervision in general. Pure velocity regression tests the weaker sub-claim that distributional supervision matters at all, and consistency distillation tests whether the effect is merely a step-count artifact. The no-drift ablation is the diagnostic hinge: if the closure term alone produces the gain, the drift penalty is unnecessary; if removing it collapses long-horizon quality while short-horizon FVD stays flat, the contractive mechanism is doing the work we claim. The fake-score-endpoint-reweighting ablation tests whether the Sinkhorn coupling is necessary rather than decorative: if reweighting the existing fake-score loss at endpoints matches CLOSURE-DTR, the coupling adds nothing. The K-step marginal discrepancy diagnostic directly tests the composition assumption: if per-endpoint closure composes into a K-step contraction, the K-step discrepancy should shrink with K relative to AnyFlow 2.0; if it grows despite zero per-endpoint residual, the composition assumption fails and the central causal story is wrong. FVD at fixed low NFE is the right primary metric because it is sensitive to both marginal mismatch and diversity loss, exactly the two failure modes the closure certificate and Sinkhorn term are designed to address; VBench-Long consistency provides a long-horizon read where drift accumulation is most visible.

### Expected outcome and causal chain

**vs. AnyFlow 2.0 (DTR only)** — On a long-clip case where many large transitions are chained, the baseline's fake score supervises only intermediate states within each transition, so endpoint marginal error is never corrected and compounds across transitions, producing late-clip flicker and semantic drift. Our method instead matches the student endpoint marginal to the teacher marginal at each s_{k+1} via the Sinkhorn closure term, reseeding each transition from a corrected marginal. We expect a small FVD gap on short clips but a clearly widening gap on long clips, with the largest divergence in the final third of each sequence. The K-step marginal discrepancy diagnostic should show the gap growing with K for AnyFlow 2.0 and staying bounded for CLOSURE-DTR if the composition assumption holds.

**vs. Pure velocity regression distillation** — On a case where the teacher trajectory forks into multiple plausible continuations, pure velocity regression averages the velocity field, so the student collapses toward a mean trajectory and loses motion diversity. Our method instead keeps the joint trajectory-distribution supervision and adds endpoint closure, so the student is pushed toward the full teacher marginal rather than its mean. We expect comparable FVD but a markedly higher diversity/consistency score and visibly richer motion on multi-modal prompts.

**vs. Consistency distillation (AnimateLCM-style)** — On a case with large noise-level gaps, consistency distillation enforces self-consistency of the student map without anchoring to the teacher's endpoint distribution, so errors are self-consistent but wrong, yielding blurry or over-smoothed frames. Our method instead anchors each endpoint to a teacher sample through L_close, so the student map is corrected by teacher signal rather than only by itself. We expect a clear FVD advantage concentrated on large-transition regimes and parity on small-transition regimes.

**vs. CLOSURE-DTR without L_drift (ablation)** — On a case where repeated on-policy rollouts amplify a small perturbation, the ablation has no penalty on expansion of perturbations, so the transition map's Lipschitz constant drifts above one and late rollouts diverge. Our method instead enforces a contraction bound via L_drift, keeping perturbation growth bounded. We expect the ablation to match on single-transition FVD but degrade sharply on multi-transition long-clip metrics, isolating the drift penalty's role.

**vs. CLOSURE-DTR with fake-score endpoint reweighting only (no Sinkhorn coupling)** — On a case where the endpoint marginal is mismatched but the fake score can still separate student and teacher samples at the endpoint, reweighting the fake-score loss at endpoints may reduce the discriminator value without correcting the marginal. Our method instead uses the Sinkhorn coupling to directly penalize the W2^2 endpoint discrepancy. We expect the reweighting-only ablation to close some of the gap to AnyFlow 2.0 but to leave a residual FVD and K-step discrepancy gap relative to full CLOSURE-DTR, demonstrating that the Sinkhorn coupling is necessary rather than decorative.

### What would falsify this idea

If the gain over AnyFlow 2.0 is uniform across short and long clips rather than concentrated where endpoint drift accumulates, the closure mechanism is not doing what we claim. If removing L_drift leaves long-clip metrics unchanged, the contractive penalty is inert and the central causal story is wrong. If the K-step marginal discrepancy grows with K despite zero per-endpoint L_close, the composition assumption fails and per-endpoint closure does not compose into a K-step contraction.

## References

1. AnyFlow 2.0: Large-Scale Video Diffusion Distillation with Distributional Trajectory Regression
