# Action-Attribution Masks for Causal Closure in Action-Conditioned Video Generation

## Motivation

Action-conditioned video generators such as Iris-5B in ABot-World-0.5 produce plausible state trajectories, yet nothing in their training forces each latent state change to be attributable to a specific action token; the scaling study itself shows multi-agent reactions and long-term memory plateau at 5B parameters, and that plateau is structural rather than a data-volume issue. PhysTracer and EventAlign supply temporally annotated causal events and bind prompts to latents, but this is alignment, not causal closure: the generator can render a correct-looking rollout in which the wrong action, or no action, is the actual driver of a state delta, and no existing branch of the field binds state deltas to action tokens. The root cause is that the training objective rewards next-latent likelihood under the full action prefix, so credit for a delta is never localized to the token that caused it.

## Key Insight

If every latent state delta is forced to be reconstructible from a single action token (or an explicit no-op token) through a per-action causal mask, then swapping that token becomes the only degree of freedom that can change the delta, making action-to-state attribution an invariant of the generator rather than an emergent and unverified property.

## Method

**What it is.** We introduce **AAM (Action-Attribution Masking)**, a training-time mechanism for action-conditioned video generators that augments the generator with a per-action causal mask and an auxiliary attribution head, trained with a counterfactual consistency loss. Inputs: a video latent trajectory `z_{0:T}`, an action token sequence `a_{1:T}` (plus an explicit `no-op` token), and the generator's per-step latent deltas `Δz_t = z_t − z_{t−1}`. Outputs: the usual next-latent prediction, plus an attribution distribution `q_t ∈ Δ^{T+1}` over which action token (or no-op) explains `Δz_t`.

**Load-bearing assumption (swap-locality).** AAM assumes that swapping a single action token `a_j` changes the generator's latent delta `Δz_t` only at steps `t` inside the hand-specified temporal mask window `j ≤ t ≤ j+K`; i.e., the action-to-state response of an autoregressive action-conditioned video generator is local in time and separable per token. This assumption is stated explicitly because it is what makes the counterfactual consistency loss and the attribution target well-posed. It is not assumed to hold a priori: we measure the empirical swap-response support radius (see Phase 2b below) and use the measured reach to calibrate the mask and the attribution target, so the loss penalizes only changes outside the *measured* reach rather than outside an assumed local window.

**How it works.**

```pseudocode
# Generator G: action-conditioned video model (Iris-5B-style)
# Attribution head H: 2-layer MLP, hidden=256, GeLU activation, on per-step latent delta + action embeddings
# Causal mask M: T x (T+1) binary, M[t, j] = 1 iff action j is allowed to explain delta at step t
#   M is initialized from temporal precedence with horizon K=3, then calibrated per dataset
#   by the empirical swap-response support radius (Phase 2b) before the main training loop.

for each training batch (z_{0:T}, a_{1:T}):
    # Phase 1: standard action-conditioned generation
    z_hat = G(z_0, a_{1:T})
    L_gen = || z_hat - z_{0:T} ||^2

    # Phase 2: attribution head on TRUE deltas (teacher-forced)
    for t in 1..T:
        q_t = H(Δz_t, {a_j}_{j<=t}, no-op)          # softmax over j in 1..t plus no-op
        # mask out actions j > t (cannot cause past deltas) and j < t - K (horizon K=3)
        q_t = mask_and_renorm(q_t, M[t, :])

    # Phase 2b: empirical swap-response support radius (calibration, run once per dataset before main training)
    # For a held-out set of 512 clips, for each sampled step t and alternative action a'_j (j <= t):
    #   compute r_{j,t} = || Δz_swap_t - Δz_t || for all t, and record the set of t where r_{j,t} > τ (τ=0.01).
    #   The empirical reach R_j = { t : r_{j,t} > τ } is used to set M[t, j] = 1 iff t ∈ R_j.
    #   If R_j extends beyond K=3, the mask is widened to the measured reach; if R_j is empty, M[t,j]=0.
    #   The measured reach is also used as the target for q_t in Phase 3 (argmax_j M[t,:]).

    # Phase 3: counterfactual consistency loss
    for each sampled step t and sampled alternative action a'_j (j <= t):
        a_swap = a_{1:T} with a_j replaced by a'_j
        z_swap = G(z_0, a_swap)
        Δz_swap_t = z_swap[t] - z_swap[t-1]
        # counterfactual target: delta must change ONLY at steps where j is in the mask
        L_cf += || (Δz_swap_t - Δz_t) * (1 - M[t, j]) ||^2      # no change outside mask
        L_cf += max(0, margin - || (Δz_swap_t - Δz_t) * M[t, j] ||^2)  # change inside mask

    # Phase 4: invariance loss (unchanged action sequence -> identical trajectory)
    z_re = G(z_0, a_{1:T})   # re-run with same actions, different noise seed
    L_inv = || z_re - z_hat ||^2

    L = L_gen + λ_attr * CE(q_t, argmax_j M[t,:]) + λ_cf * L_cf + λ_inv * L_inv
    # λ_attr = 0.1, λ_cf = 1.0, λ_inv = 0.5, margin = 0.05, horizon K = 3 (initial, then calibrated by Phase 2b)
```

**Why this design.** We chose a per-action mask `M` grounded in temporal precedence over a learned attention map because a learned map can assign credit to any token and therefore cannot enforce closure, accepting the cost that the mask must be hand-specified per dataset (horizon `K=3` is a hyperparameter tied to the action granularity of PhysTracer events). We chose an explicit `no-op` token over treating 'no action' as the absence of a token because the no-op token gives the attribution head a well-defined target for background drift, accepting the cost that the model can now attribute too much to no-op and must be regularized by `λ_attr`. We chose counterfactual consistency with a margin term over pure likelihood because likelihood rewards plausible rollouts regardless of which action caused them, accepting the cost of an extra forward pass per sampled counterfactual (we sample one swap per step per batch to bound compute). We chose an invariance loss over a fixed-seed deterministic generator because stochastic generators are the deployment target, accepting that `L_inv` must be weighted carefully (`λ_inv=0.5`) to avoid collapsing the generator to a deterministic mean. A domain expert would not describe this as a variant of EventAlign or PhysTracer: those align prompts to latents and curate causal events, whereas AAM intervenes on the action sequence at training time and requires the generator's output to satisfy a swap-invariance property that alignment alone never produces.

**Why it measures what we claim.** The attribution distribution `q_t` measures *causal necessity of action token j for delta Δz_t* because the counterfactual consistency loss makes `q_t`'s target equal to the mask `M[t,j]` exactly when swapping `a_j` changes `Δz_t` and only then; this assumption fails when the generator's response to a swap is non-local (a swap at step `j` ripples into steps outside the mask through accumulated state), in which case `q_t` reflects the generator's non-local sensitivity rather than local causal attribution. The counterfactual change norm `||Δz_swap_t − Δz_t|| * M[t,j]` measures *localized action effect* because the mask restricts the comparison to steps where action `j` is permitted to act; this assumption fails when the mask horizon `K` is mis-specified (an action's true effect exceeds `K` steps), in which case the norm reflects mask truncation rather than true causal reach. The invariance loss `L_inv` measures *reproducibility of the action-to-state map* because two forward passes with identical action sequences should yield identical trajectories under the deterministic-component assumption; this assumption fails when the generator's stochasticity is action-independent noise, in which case `L_inv` reflects noise variance rather than causal closure. The empirical swap-response support radius (Phase 2b) measures *the actual temporal reach of each action token* because it directly records the set of steps where a held-out swap changes the latent delta; this assumption fails when the held-out swaps are not representative of the training distribution, in which case the measured reach reflects swap-selection bias rather than the generator's true causal reach.

## Contribution

(1) A training-time action-attribution masking mechanism (AAM) with a per-action causal mask, an explicit no-op token, and an auxiliary attribution head that forces each latent state delta to be reconstructible from a single action token. (2) A counterfactual consistency objective that turns action-token swaps into a supervision signal for localized causal effect, converting PhysTracer-style temporally annotated causal events from alignment targets into closure constraints. (3) A design principle: action-to-state attribution can be enforced as an invariant of the generator at training time rather than verified post hoc, which is a structural alternative to scaling parameters or retrieval for the multi-agent and long-term-memory plateau.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | PhysTracer-curated causal event clips (ABot-style) | Temporally annotated events give ground-truth action-effect windows. |
| Primary metric | Localized counterfactual attribution accuracy | Directly tests whether q_t tracks true causal reach. |
| Baseline | Iris-5B (action-conditioned, no attribution) | Tests whether attribution is needed at all. |
| Baseline | EventAlign-style prompt-latent alignment | Tests whether alignment alone yields causal closure. |
| Baseline | Naive autoregressive + extended context | Tests whether masking beats generic memory fixes. |
| Ablation-of-ours | AAM with learned (unmasked) attention map | Tests whether the hand-specified mask is load-bearing. |
| Control | Capacity-matched control: same parameter count as AAM, no counterfactual loss | Tests whether the subset-concentrated gain is attributable to added capacity rather than the counterfactual loss. |

### Why this setup validates the claim

The central claim is that forcing the generator to satisfy a swap-invariance property under a temporally-precedence mask produces attribution that reflects local causal necessity, not mere plausibility. Each baseline isolates one sub-claim. Iris-5B, trained on the same data without any attribution head or counterfactual loss, tests whether the attribution signal exists at all in a standard action-conditioned generator — if it does, our whole mechanism is redundant. The EventAlign-style alignment baseline tests whether binding prompts to latents (without intervening on the action sequence) already yields closure; if alignment suffices, the counterfactual loss is unnecessary. The naive autoregressive baseline tests whether the gain is just a memory/context fix rather than a causal-credit fix. The learned-attention ablation tests the load-bearing assumption that a hand-specified mask is required for closure. The capacity-matched control tests whether the predicted subset-concentrated gain is attributable to added parameters rather than the counterfactual loss. The primary metric — accuracy of q_t against the known PhysTracer event window — is the right detector because it is exactly the quantity the counterfactual consistency loss is designed to make equal to the mask, so a gain concentrated on events where the mask is well-specified and parity elsewhere is the predicted signature; a uniform gain would not distinguish our mechanism from generic capacity. Additionally, we measure the empirical swap-response support radius (Phase 2b) on a held-out set of 512 clips to test the swap-locality assumption directly: if the measured reach extends far beyond K=3, the mask is widened accordingly and the attribution target is updated, so the evaluation reflects the generator's actual causal reach rather than an assumed local window.

### Expected outcome and causal chain

**vs. Iris-5B (no attribution)** — On a clip where a single contact event (e.g., a push) drives a later displacement, Iris-5B generates a plausible rollout but its latent deltas are explained by whichever token is most correlated in training, so it cannot localize the push to the correct step. Our method adds the counterfactual swap loss, which forces Δz to change only inside the push's mask window, so attribution concentrates on that token. We expect a clear attribution-accuracy gap on multi-event clips and near-parity on single-event clips.

**vs. EventAlign-style alignment** — On a case where two actions are temporally adjacent and visually similar, prompt-latent alignment binds both to the same latent context and cannot separate their contributions, so the baseline's implicit credit is smeared across both. Our method intervenes by swapping one action and requiring no change outside its mask, which breaks the symmetry. We expect the baseline to show near-chance attribution on adjacent-action pairs while ours stays well above chance, with the gap shrinking as action spacing grows.

**vs. Naive autoregressive + extended context** — On a long rollout where an early action's effect is delayed past the context window's effective memory, the naive model's compounding error makes the delta at the delayed step look driven by recent tokens, misattributing credit. Our mask with horizon K=3 plus retrieval-style global conditioning keeps the early action eligible, so attribution stays on the true cause. We expect the baseline's attribution accuracy to decay with rollout length while ours stays roughly flat, diverging most on long-horizon delayed-effect clips.

**vs. AAM with learned attention map (ablation)** — On a case where the true cause is an early action but a later salient action is visually dominant, the learned map assigns credit to the salient later token because nothing forbids it. Our hand-specified mask forbids future-token credit by construction, so attribution cannot collapse onto the decoy. We expect the ablation to match ours on simple clips but drop sharply on decoy-action clips, confirming the mask is load-bearing.

**vs. Capacity-matched control (same parameter count, no counterfactual loss)** — On multi-event and adjacent-action clips, the capacity-matched control has the same number of parameters as AAM but is trained without the counterfactual consistency loss, so it can only learn attribution from the standard next-latent likelihood. We expect the control to show attribution accuracy close to Iris-5B on the subsets where the counterfactual loss is designed to help, and to match AAM only on single-event clips where attribution is trivial. A gain of AAM over the control concentrated on multi-event and adjacent-action subsets would confirm that the counterfactual loss, not added capacity, drives the improvement.

### What would falsify this idea

If our attribution-accuracy gain over Iris-5B and the alignment baseline is uniform across single-event, adjacent-action, delayed-effect, and decoy subsets rather than concentrated on the subsets where the predicted failure mode occurs, the mechanism is not doing what we claim. Likewise, if the learned-attention ablation matches ours everywhere, the hand-specified mask is not load-bearing and the central design choice is wrong. Additionally, if the empirical swap-response support radius measured in Phase 2b extends far beyond K=3 for most actions, the swap-locality assumption is violated and the mask calibration must be reported as a diagnostic rather than a fixed hyperparameter.

## References

1. ABot-World-0.5: Reliable Physical Intelligence via Scaling
