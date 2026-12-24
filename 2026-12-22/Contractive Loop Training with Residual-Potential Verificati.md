# Contractive Loop Training with Residual-Potential Verification for Looped Language Models

## Motivation

Looped language models such as OmegaLoop rely on the empirical tendency that intermediate loop states are progressively more accurate and therefore usable as shallow drafts for speculative decoding, but neither OmegaLoop's Cross-Loop Residual updates nor its Stochastic Loop Training imposes any cross-loop invariant, so this tendency is unverified and can silently fail when an intermediate state is off the refinement trajectory. MoEUT similarly shows that shared-layer recurrence improves compositional generalization while suffering from a parameter-compute mismatch, yet it likewise supervises depth without constraining how a hidden state must change from one loop to the next. The structural root cause is that loop depth is treated as a free axis: nothing in the objective or decoder requires the hidden-state sequence produced by the shared core to be monotone in a refinement potential or to be consistent with deeper-loop predictions, so shallow-draft validity remains an assumption rather than a checkable property.

## Key Insight

If the shared core is trained so that a scalar residual potential computed from each loop's hidden state is non-increasing along the loop trajectory and the coda's shallow predictions agree with deeper-loop predictions under a coda-consistency invariant, then a shallow loop state is by construction a valid refinement step, making progressive accuracy a checkable property of the trajectory rather than an empirical tendency.

## Method

**What it is.** Contractive Loop Training (CLT) is a training and inference procedure for prelude-core-coda looped language models that augments OmegaLoop's Cross-Loop Residual (CLR) update and Stochastic Loop Training with (i) a depth-consistency loss enforcing a monotone residual potential over the shared core, and (ii) a draft-verification gate that accepts a shallow-loop prediction only when it satisfies a cross-loop consistency invariant with deeper-loop outputs. The load-bearing assumption is stated explicitly: the residual potential V_l is taken to be a monotone proxy for remaining error along the loop trajectory, i.e. a smaller V_l means the hidden state is closer to the deep-loop fixed point; this assumption fails when the core oscillates or when the residual stream carries scale drift unrelated to refinement, in which case V_l reflects update magnitude rather than remaining error. To make the assumption checkable rather than asserted, V_l is defined as a scale-normalized residual, V_l = ||h_{l+1} - h_l||_2 / (||h_l||_2 + 1e-6), and a diagnostic correlation between V_l and the distance to the deep-loop hidden state is reported (see experiment).

**How it works.**

```pseudocode
# Model: prelude P, shared core C with CLR update, coda D
# h_0 = P(x); h_{l+1} = CLR(h_l, C(h_l, l))
# p_l = D(h_l)  for every supported loop depth l in {1..L}

# --- Training (per batch, stochastic loop depth sampling) ---
for each sequence x, target y:
    sample L ~ Uniform{1..L_max}            # stochastic loop training
    compute h_1..h_L by iterating the shared core
    for l in 1..L:
        p_l = D(h_l)
        L_ce(l) = cross_entropy(p_l, y)     # per-depth supervision

    # residual potential: scale-normalized norm of the shared-core update
    r_l = || h_{l+1} - h_l ||_2             # CLR residual magnitude
    V_l = r_l / (|| h_l ||_2 + 1e-6)        # scale-invariant scalar potential at depth l

    # (1) monotone depth-consistency loss: V must not increase along loops
    L_mono = mean_l relu(V_{l+1} - (1 - eps) * V_l)   # eps = 0.05 slack

    # (2) coda-consistency invariant: shallow and deep predictions agree
    #     on the argmax token whenever the deep loop is more confident
    for l in 1..L-1:
        agree_l = 1[ argmax p_l == argmax p_L ]
        L_cons  = mean_l (1 - agree_l) * softplus(margin(p_L) - margin(p_l))

    L_total = mean_l L_ce(l) + lambda_mono * L_mono + lambda_cons * L_cons
    update P, C, D with gradient of L_total

# --- Inference: draft-verification gate ---
for each generated token:
    run prelude once, then core for l = 1..L_deep
    shallow draft  d = argmax p_{l_draft}     # l_draft = floor(L_deep / 2)
    deep proposal  g = argmax p_{L_deep}
    # gate: accept draft only if potential is monotone AND coda invariant holds
    potential_ok = (V_{l_draft+1} <= V_{l_draft}) and (V_{L_deep} <= V_{l_draft})
    coda_ok      = (d == g) or (margin(p_{L_deep}) <= tau)   # tau = 0.5
    if potential_ok and coda_ok:
        emit d                               # shallow draft accepted
    else:
        emit g                               # fall back to deep proposal
```

**Why this design.** We chose a scale-normalized residual-norm potential V_l = ||h_{l+1} - h_l||_2 / (||h_l||_2 + 1e-6) over a learned energy head because the CLR update already produces the numerator as a byproduct of the identity residual stream, so no new parameters are introduced and the potential is directly tied to the mechanism OmegaLoop uses to carry state across loops; dividing by ||h_l||_2 removes the trivial scale-drift failure mode in which the hinge penalty could be minimized by shrinking the residual stream norm, accepting the cost that the normalized quantity is still a coarse proxy for refinement quality and can be dominated by oscillation. We chose a hinge-style monotone penalty with a slack epsilon over a hard projection or equality constraint because enforcing exact non-increase at every step would fight the stochastic loop training's deliberate variation in loop depth and could collapse the core update toward zero, accepting the cost that a small amount of potential increase is tolerated. We chose a coda-consistency term that only penalizes disagreement when the deep prediction has a larger margin, rather than requiring argmax agreement everywhere, because shallow loops are expected to be less confident and forcing agreement would suppress legitimate early uncertainty, accepting the cost that the invariant is conditional and must be checked at inference. Finally, we chose a deterministic gate (potential monotonicity plus coda agreement with a margin threshold) over a learned acceptance head because a learned gate would reintroduce the calibration problem that OmegaLoop's speculative decoding already assumes away; the deterministic rule is checkable from quantities the forward pass already computes. A domain expert would not describe this as a variant of OmegaLoop's Stochastic Loop Training, because OmegaLoop supervises each depth independently with cross-entropy and leaves cross-loop relations unconstrained, whereas CLT adds an explicit trajectory-level contract that couples adjacent depths through the potential and shallow-to-deep predictions through the coda invariant.

**Why it measures what we claim.** The scale-normalized residual potential V_l = ||h_{l+1} - h_l||_2 / (||h_l||_2 + 1e-6) measures refinement progress under the assumption that the shared core's update magnitude, relative to the state norm, is monotonically related to how much the hidden state still needs to change to reach a fixed point; this assumption fails when the core oscillates or when the residual stream carries scale drift unrelated to refinement, in which case V_l reflects update magnitude rather than remaining error. The monotone hinge L_mono measures trajectory contract satisfaction under the assumption that a non-increasing potential is necessary for each loop to be a valid refinement of the previous one; this assumption fails when a legitimate refinement requires a temporary increase in update magnitude, in which case L_mono penalizes a valid trajectory. The coda-consistency term L_cons measures shallow-draft validity under the assumption that a shallow prediction agreeing with a higher-margin deep prediction is a safe draft; this assumption fails when both depths are confidently wrong in the same way, in which case agreement reflects shared error rather than correctness. The inference gate's potential_ok and coda_ok conditions measure whether a shallow draft satisfies the same contract at test time under the assumption that the training-time monotonicity and agreement generalize to unseen inputs; this assumption fails under distribution shift, in which case the gate reflects in-distribution contract satisfaction rather than guaranteed draft correctness.

## Contribution

(1) A training objective and inference-time gate, Contractive Loop Training (CLT), that binds each loop's hidden state to a refinement contract via a residual-norm potential monotonicity loss and a conditional coda-consistency invariant layered on OmegaLoop's CLR update and Stochastic Loop Training. (2) A design principle that shallow-draft validity for looped speculative decoding can be made checkable from quantities already computed by the forward pass, without a learned acceptance head or log-probability calibration. (3) An analysis of when residual-norm monotonicity and argmax agreement are valid proxies for refinement progress and draft correctness, including the oscillation and shared-error failure modes.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | Downstream reasoning tasks from looped-LM scaling studies (addition, p-hop induction, math word problems, plus a held-out depth-disagreement split of 512 examples) | Matches predicted depth-refinement failure mode and provides a calibration set for the gate |
| Primary metric | Accuracy at fixed decoding budget (tokens generated per unit latency) | Tests whether shallow drafts stay correct |
| Diagnostic metric | Spearman correlation between V_l = ||h_{l+1}-h_l||_2/(||h_l||_2+1e-6) and distance ||h_l - h_L||_2 to the deep-loop hidden state, reported per layer and per task | Directly tests the load-bearing assumption that V_l tracks remaining error |
| Baseline | OmegaLoop (CLR + Stochastic Loop Training) | Tests contract addition, not architecture |
| Baseline | Standard looped Transformer | Tests whether CLR alone suffices |
| Baseline | Non-looped depth-matched Transformer | Tests parameter-efficiency claim |
| Ablation-of-ours | CLT without monotone potential loss | Isolates trajectory contract contribution |
| Ablation-of-ours | CLT with unnormalized V_l = ||h_{l+1}-h_l||_2 | Tests whether scale normalization is what makes the potential track refinement |

### Why this setup validates the claim

The central claim is that adding a trajectory-level contract to looped training makes shallow-loop predictions trustworthy enough to gate decoding, so accuracy per unit decoding latency improves with loop depth rather than saturating. OmegaLoop is the right primary baseline because it shares CLR and Stochastic Loop Training, so any gap isolates the contribution of the monotone potential and coda-consistency terms rather than architecture. The standard looped Transformer baseline tests whether CLR's identity residual stream is doing the work, and the non-looped depth-matched model tests whether looped parameter efficiency is real. The ablation, dropping only the monotone loss, separates the potential contract from the agreement term; the unnormalized-potential ablation tests the load-bearing assumption that scale normalization is what makes V_l a refinement proxy. The diagnostic correlation is the direct test of that assumption: if V_l does not correlate with distance to the deep-loop hidden state, the potential is not measuring refinement and the contract cannot be doing the claimed work. Accuracy at fixed decoding budget is the right metric because the claimed benefit is not raw capability but reliable refinement per loop; a method that only raises accuracy by spending more loops would not show it. The 512-example depth-disagreement split is the calibration set on which the gate's margin threshold tau is validated before being applied to the test split.

### Expected outcome and causal chain

**vs. OmegaLoop** — On a case where an early loop already produces a near-correct token but later loops oscillate and flip the argmax, OmegaLoop's per-depth cross-entropy leaves cross-loop relations unconstrained, so its shallow predictions are unverified and its speculative decoding must fall back or accept an unstable draft. Our method instead enforces a non-increasing scale-normalized residual potential and a margin-conditioned agreement term, so the shallow draft is checked against the deep proposal before emission. We expect a noticeable accuracy gain at fixed decoding budget concentrated on items where loop-depth predictions disagree, with parity on items where all depths agree, and a positive Spearman correlation between V_l and ||h_l - h_L||_2 on the depth-disagreement split.

**vs. Standard looped Transformer** — On a case requiring several refinement steps, such as multi-hop induction, a standard looped Transformer without CLR carries state through a plain residual that can accumulate scale drift, so its update magnitude stops tracking remaining error and shallow predictions degrade. Our method inherits CLR's identity residual stream and adds a potential that penalizes non-decreasing normalized update magnitude, so refinement stays monotone across loops. We expect a gap that grows with loop depth and is largest on the deepest required reasoning subsets, while remaining small on shallow memorization-heavy subsets.

**vs. Non-looped depth-matched Transformer** — On an instance where the same computation must be applied repeatedly, a non-looped depth-matched model spends separate parameters per layer and cannot reuse a shared update, so it generalizes worse to longer compositions at equal parameter count. Our method reuses one shared core with a contract that keeps each loop a valid refinement, so it should match or exceed the non-looped model on compositional subsets despite far fewer parameters. We expect parity on simple tasks and a clear advantage on length-extrapolation subsets, with the advantage widening as required depth increases.

### What would falsify this idea

If the accuracy gain over OmegaLoop is uniform across all subsets rather than concentrated where loop-depth predictions disagree, the contract is not doing the claimed work and the improvement is a generic regularization effect. If the ablation without the monotone loss matches full CLT, or if the Spearman correlation between V_l and ||h_l - h_L||_2 is near zero on the depth-disagreement split, the residual-norm potential is not the causal mechanism and the central claim about trajectory contracts is wrong.

## References

1. OmegaLoop: Towards Scalable Deep Looping in Language Models
