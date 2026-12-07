# ReconcileMem: Contradiction-Aware Memory Reconciliation for Video World Models

## Motivation

Across the VRAG branch (Learning World Models for Interactive Video Generation), the long-term spatial memory branch (Video World Models with Long-term Spatial Memory), and the persistent 3D-map branch (Learning 3D Persistent Embodied World Models), memory conditioning is treated as monotone-beneficial accumulation: stored state is written once and read back as-is, with no rule for what happens when a regenerated observation disagrees with what was stored. This structural omission means that on revisit sequences the model has no way to refine beliefs — it can only overwrite (forgetting the earlier observation) or oscillate between conflicting states, so long-horizon consistency cannot converge even when the underlying scene is static. The issue is meta-level: all three branches inherit the same 'write-once, read-unconditionally' memory contract, so no single branch can fix it without a reconciliation operator at the update step.

## Key Insight

If each memory slot carries an explicit confidence derived from cross-view geometric support rather than from the generator's own likelihood, then contradiction between stored content and new observation becomes a locally decidable event, and a confidence-weighted fusion rule makes revisit beliefs a contraction toward the true static scene instead of an oscillation between overwrite and ignore.

## Method

**What it is.** ReconcileMem is a memory-update operator inserted into an autoregressive video world model's spatial memory. Its inputs are (i) the current memory bank M = {(k_i, v_i, c_i, t_i, N_i)} of keyframe latents v_i with per-slot confidence c_i, last-seen timestep t_i, and a null-residual calibration set N_i (a set of residuals obtained by re-rendering the stored latent through the generator at the same pose, see step 2b), and (ii) a new observation o_t produced when the model regenerates a region already covered by some slots. Its outputs are a reconciled memory bank M' and a per-slot contradiction flag φ_i that is fed back as a conditioning token to the video generator.

**Load-bearing assumption (stated explicitly).** The operator assumes that the reprojection residual r_i between a stored keyframe latent and a regenerated observation of the same region is dominated by genuine scene-content disagreement rather than by the generator's own stochastic resampling noise, pose drift, and non-rigid appearance change. Because this assumption is not guaranteed (E1/E6 note compounding error is irreducible in autoregressive generation; VideoPhy reports only 39.6% caption+physics adherence for CogVideoX-5B), the contradiction test below is *null-calibrated*: φ_i is set only when r_i exceeds a high quantile of a per-slot null distribution estimated under a known-no-conflict condition, not a fixed absolute threshold. Confidence c_i is initialized from the null-calibrated support rather than 1.0, and the 3-strike pruning is gated on pose diversity rather than raw count.

**How it works.**

```pseudocode
# Called after each generated frame o_t whose camera pose p_t is known
# (pose from the same action conditioning used by the base world model)

def reconcile(M, o_t, p_t, tau_match=0.35, beta=2.0, q_null=0.95,
              n_null=16, min_pose_sep=5.0, max_hypotheses=4):
    # 1. Match: which stored slots does this observation re-observe?
    K = retrieve_by_pose(M, p_t, radius=tau_match)      # geometric match, not descriptor NN
    if K is empty:
        M.add(new_slot(o_t, c=1.0, t=now, N=[])); return M, phi=[]

    # 2. Geometric support score: reproject stored slot latents into o_t's frame
    #    and measure agreement of depth + photometric residual.
    for slot in K:
        r_i = reprojection_residual(slot.v, o_t, p_t)   # lower = more support
        s_i = exp(-beta * r_i)                          # support in (0,1]

    # 2b. Null calibration: estimate the residual distribution under a
    #     known-no-conflict condition by re-rendering the stored latent
    #     through the generator at the same pose p_t (n_null=16 samples).
    for slot in K:
        if slot.N is empty:
            slot.N = [reprojection_residual(slot.v, render(slot.v, p_t), p_t)
                      for _ in range(n_null)]
        r_null_i = quantile(slot.N, q_null)             # e.g. 95th percentile

    # 3. Null-calibrated contradiction test: is the disagreement explainable
    #    by the generator's own resampling noise?
    for slot in K:
        phi_i = 1 if (r_i > r_null_i and s_i < slot.c) else 0

    # 4. Confidence-weighted reconciliation (the operator itself)
    for slot in K:
        w_new = s_i / (s_i + slot.c)                    # trust new observation
        w_old = slot.c / (slot.c + s_i)                 # trust stored content
        if phi_i == 0:
            slot.v = w_new * o_t_region(slot) + w_old * slot.v
            slot.c = min(1.0, slot.c + s_i)             # evidence accumulates
        else:
            # contradiction: keep BOTH as a two-hypothesis slot, do not overwrite
            slot.v = w_new * o_t_region(slot) + w_old * slot.v
            slot.c = abs(slot.c - s_i)                  # confidence drops on conflict
            slot.hypotheses.append((o_t_region(slot), s_i, now, p_t))
            slot.hypotheses = slot.hypotheses[-max_hypotheses:]  # bounded growth
        slot.t = now

    # 5. Prune hypotheses that have been contradicted >=3 times by
    #    pose-diverse independent views (min_pose_sep=5.0 deg/units).
    for slot in K:
        kept = []
        for h in slot.hypotheses:
            diverse = [g for g in slot.hypotheses
                       if pose_distance(g.p, h.p) >= min_pose_sep]
            if len(diverse) < 3 or h.support >= 0.5:
                kept.append(h)
        slot.hypotheses = kept
    return M, phi
```

The contradiction flags φ are appended to the action/conditioning stream of the base video model (e.g., the VRAG global-state conditioning of E1/E6 or the 3D-map conditioning of E2/E7), so the generator learns to render a region differently when its memory slot is flagged as contested.

**Why this design.** We chose geometric reprojection residual over a learned descriptor-distance for the match/support score because a descriptor distance conflates 'different view of the same surface' with 'different surface', which is exactly the ambiguity that makes revisit consistency hard; the cost is that ReconcileMem requires known camera poses at update time, which the base world models already consume as action conditioning (E1, E2). We chose a confidence-weighted convex fusion over a hard overwrite-or-keep rule because a hard rule is what the existing long-term-spatial-memory framework (E3) already does implicitly via retrieval, and it is precisely that hard rule that oscillates; the cost is that fusion blurs genuinely changed regions, which we accept because the contradiction flag routes those cases to the two-hypothesis path instead of blurring them. We chose to retain contradictory hypotheses rather than discard the older one because discarding is monotone accumulation in disguise and re-introduces the forgetting failure documented in E3; the cost is memory growth, bounded by the 3-strike pruning rule. A domain expert would not describe ReconcileMem as a variant of retrieval-augmented generation (E1's VRAG) because VRAG retrieves stored content to condition generation and never modifies the store; ReconcileMem's contribution is the store-update operator and its contradiction flag, which retrieval has no analogue for.

**Why it measures what we claim.** The reprojection residual r_i measures *observational disagreement attributable to geometry* because we assume the camera pose p_t is accurate and the scene is locally rigid between t_i and now; this assumption fails when the region contains independently moving objects or when pose drift exceeds one pixel, in which case r_i reflects motion or pose error rather than a genuine belief conflict. The null-calibrated threshold r_null_i (95th percentile of n_null=16 re-renders of the stored latent at the same pose) measures *the generator's own resampling noise floor* because we assume the re-render distribution is representative of no-conflict residuals; this fails when the generator's sampling variance is state-dependent (e.g., higher on textureless or specular regions), in which case the null is mis-estimated and φ_i is either over- or under-triggered. The support score s_i = exp(-β r_i) measures *evidence strength of the new observation* because we assume residual noise is approximately exponential-tailed under correct geometry; this fails under specular or textureless surfaces, where s_i under-reports support and the slot is wrongly flagged. The contradiction flag φ_i measures *belief conflict requiring refinement* because we assume stored confidence c_i is comparable across slots (it is, since c accumulates from the same s_i scale); this fails for slots initialized by the base model's first observation with c=1.0, which are over-trusted and under-flagged until first contradicted. The confidence update c ← |c − s| measures *belief refinement* because we assume independent contradictions should reduce confidence monotonically; this fails if the same viewpoint is revisited repeatedly, in which case confidence collapses on redundant rather than independent evidence — mitigated by the 3-strike pruning which only counts pose-diverse views (min_pose_sep=5.0).

## Contribution

['A memory-update operator, ReconcileMem, that replaces monotone accumulation with confidence-weighted reconciliation plus a two-hypothesis contradiction path, inserted into the spatial-memory conditioning stream of autoregressive video world models.', "A geometric-support confidence signal derived from cross-view reprojection residual, which makes contradiction locally decidable without relying on the generator's own likelihood, and a conditioning-token interface that lets the video generator consume contradiction flags.", 'A revisit benchmark protocol with deliberately contradictory observations (synthetic scene edits and pose-noise injections) that distinguishes convergent belief refinement from oscillation and overwrite.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Synthetic static-scene revisit dataset with ground-truth poses and depth (primary); PokéLogic closed-loop playthroughs (secondary) | De-risks pose/depth dependency; history-dependent events test conflict |
| Primary metric | Partner-recall + story-event consistency rate (PokéLogic); revisit consistency rate (synthetic) | Directly detects forgetting and contradiction handling |
| Baseline | Standard autoregressive training (PokéWorld baseline) | Isolates value of memory reconciliation over plain training |
| Baseline | Long-term spatial memory retrieval (E3-style) | Tests whether hard retrieval rule oscillates on conflict |
| Baseline | VRAG global-state conditioning (E1/E6) | Tests whether conditioning-only memory suffices |
| Baseline | Log-odds fusion over the same slots (Bayesian occupancy-grid style) | Tests whether ReconcileMem reduces to known fusion |
| Ablation-of-ours | ReconcileMem without contradiction flag φ | Isolates flag's role in routing contested regions |
| Ablation-of-ours | ReconcileMem with fixed tau_conf instead of null-calibrated threshold | Tests whether null calibration is necessary |
| Diagnostic | Instrument E1/E2/E3 baselines to log store modifications after write | Quantifies the claimed 'write-once' contract |

### Why this setup validates the claim

The central claim is that revisit inconsistency in video world models stems from a missing *store-update* operator, not from insufficient retrieval or conditioning. The synthetic static-scene revisit dataset is the right primary testbed because it provides ground-truth poses and depth, so the reprojection residual r_i can be validated against true geometric disagreement and the null-calibrated threshold can be checked against a known noise floor; this de-risks the load-bearing assumption that r_i is dominated by scene-content disagreement rather than generator resampling noise. PokéLogic is the secondary testbed because its failures are explicitly history-dependent: whether the partner appears and whether a story event fires depends on facts established minutes to hours earlier, so a model that silently overwrites or forgets its memory will fail on exactly those events. The standard-training baseline tests whether reconciliation matters at all beyond scaling; the E3-style retrieval baseline tests whether the hard overwrite-or-keep rule that ReconcileMem replaces is itself the source of oscillation; the VRAG baseline tests whether conditioning on stored content without modifying the store is sufficient; the log-odds fusion baseline tests whether ReconcileMem's contribution reduces to classical Bayesian fusion. The φ-free ablation is the decisive control: if removing the contradiction flag erases our gain, the gain is attributable to conflict routing rather than to fusion or pose-matching. The fixed-threshold ablation tests whether null calibration is necessary or whether a fixed tau_conf suffices. Partner-recall and story-event consistency are the right metrics because they are the observable consequences of belief conflict — a blurred-but-unflagged memory would still pass smooth-rendering metrics while failing these. The diagnostic that instruments E1/E2/E3 baselines to log store modifications after write converts the meta-level motivation into measured evidence: if the baselines never modify their stores after write, the 'write-once' contract is confirmed; if they do, the motivation is weakened.

### Expected outcome and causal chain

**vs. Standard autoregressive training (PokéWorld baseline)** — On a case where the model revisits a region after a story event that changed its contents, the baseline produces a frame inconsistent with the established history because it has no persistent store to update and carries state only through a bounded context window. Our method instead reconciles the new observation against stored slots and flags the contested slot, so we expect a noticeable gap on history-dependent story-event subsets but near-parity on short-horizon, single-visit subsets. The diagnostic separating store-conflict errors from context-truncation errors will show that the baseline's failures on long-horizon events are attributable to context truncation, not store conflict, whereas our method's gains are concentrated on store-conflict cases.

**vs. Long-term spatial memory retrieval (E3-style)** — On a case where the same region is re-observed under a slightly different pose with mild depth noise, the baseline oscillates between stored and new content because its hard overwrite-or-keep rule treats any disagreement as replacement, producing flicker across revisits. Our method instead fuses under confidence weights and only escalates to the two-hypothesis path when the null-calibrated residual exceeds the 95th percentile of the per-slot null distribution, so we expect fewer revisit inconsistencies concentrated on the noisy-pose subset, with parity on clean-pose revisits.

**vs. VRAG global-state conditioning (E1/E6)** — On a case where a stored slot was initialized with high confidence but is later contradicted, the baseline keeps conditioning on the stale slot because it never modifies the store, so the generator renders the outdated content confidently. Our method instead drops slot confidence on conflict and emits φ, routing the generator to render the contested region differently, so we expect the largest gap precisely on slots that were first-seen-confident-then-contradicted.

**vs. Log-odds fusion over the same slots** — On a case where the same region is re-observed with mild noise, the log-odds baseline fuses evidence but has no mechanism to signal contested regions to the generator, so it blurs genuinely changed content and cannot route the generator to re-render. Our method instead emits φ and retains two hypotheses, so we expect a gap on regions with genuine content change (e.g., story events) but parity on static regions with only noise.

**vs. ReconcileMem without contradiction flag φ** — On a case where a stored slot is contradicted, the φ-free ablation fuses the new observation into the stored latent without signaling the generator, so the generator renders a blurred average of old and new content. Our method instead flags the slot and routes the generator to render the contested region differently, so we expect the φ-free ablation to fail on the same first-seen-confident-then-contradicted cases where VRAG fails, confirming that the flag is the decisive component.

**vs. ReconcileMem with fixed tau_conf instead of null-calibrated threshold** — On a case where the generator's resampling noise is high (e.g., textureless regions), the fixed-threshold variant will flag false contradictions because r_i exceeds tau_conf even without genuine conflict. Our method instead uses the per-slot null distribution to set the threshold, so we expect fewer false positives and better precision on the contradiction flag, with the gap concentrated on high-noise regions.

### What would falsify this idea

If the gain over the E3-style retrieval baseline is uniform across clean-pose and noisy-pose revisits rather than concentrated where pose noise and contradiction co-occur, then the reconciliation operator is not doing what we claim and the improvement comes from something other than conflict handling. Likewise, if removing the contradiction flag φ leaves performance unchanged, the store-update story is wrong and conditioning alone suffices. If the diagnostic shows that E1/E2/E3 baselines already modify their stores after write, the 'write-once' motivation is false and the contribution reduces to a fusion variant.

## References

1. PokéWorld: Training Video World Models for an Hours-Long Role-Playing Game
