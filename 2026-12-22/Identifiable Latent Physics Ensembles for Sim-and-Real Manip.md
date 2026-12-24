# Identifiable Latent Physics Ensembles for Sim-and-Real Manipulation Transfer

## Motivation

Existing sim-to-real transfer methods—both OT-style joint-distribution alignment (Generalizable Domain Adaptation for Sim-and-Real Policy Co-Training) and real-to-sim-to-real scene construction with photorealistic rendering (CoSiT)—condition transfer on observable distributional or visual similarity, but neither establishes that the task-relevant feature space is identifiable under unobserved physical parameters such as friction, contact dynamics, and sensor noise. This shared structural gap means that aligned observable distributions can still correspond to different latent physical regimes, so a policy that transfers in simulation can fail on the real robot even when visual and marginal alignment metrics look good.

## Key Insight

Task-relevant features are transferable exactly when they are invariant across the equivalence class of latent physical parameters consistent with the same observable demonstration, so explicitly parameterizing that equivalence class and testing invariance across a simulation ensemble—rather than aligning observables alone—makes the transferable feature space identifiable.

## Method

**What it is.** We introduce **LATENT-ID** (Latent-Aware Transfer with Identifiable Non-observable Task Ensembles), a framework that augments CoSiT's VLM-constructed scene with an explicit latent physical parameter vector, generates a simulation ensemble by sampling parameters consistent with the real observation, and extracts a policy feature space that is invariant across the ensemble while using the video diffusion renderer only as a consistency check. Inputs: a real-world visual observation and a small set of real demonstrations; outputs: a latent-conditioned simulation ensemble, an invariance-tested task-relevant feature extractor, and a transfer policy.

```pseudocode
# Phase 1: Latent scene augmentation (extends CoSiT's VLM scene construction)
scene = VLM_construct_scene(real_observation)          # CoSiT component
latent_params = ParameterizeLatent(scene, theta_dim=8)
# theta = [friction, restitution, contact_stiffness, mass_scale,
#          sensor_noise_std, latency_ms, damping, actuator_gain]
# Prior: independent uniform ranges per dimension, set per task family
# (e.g. friction ~ U[0.2,1.2], restitution ~ U[0.0,0.6],
#  contact_stiffness ~ U[1e3,1e5], mass_scale ~ U[0.5,1.5],
#  sensor_noise_std ~ U[0.0,0.05], latency_ms ~ U[0,50],
#  damping ~ U[0.0,0.5], actuator_gain ~ U[0.7,1.3])

# Phase 2: Consistency-constrained ensemble generation
real_traj = collect_real_demonstrations(n_real)
# Observable signature: vector of task-relevant contact-event statistics
# (contact onset time, peak contact force, contact duration, slip distance,
#  object displacement at contact, gripper closure at contact), each
# z-scored against the real-demonstration distribution.
# ObservableSignatureDistance = L2 norm of the z-scored signature vector.
# Equivalence-class sampling: rejection sampling from Prior(theta) with
# acceptance if ObservableSignatureDistance(sim_traj_k, real_traj) < eps_obs.
# eps_obs is annealed over 4 stages: [0.30, 0.20, 0.15, 0.10],
# drawing 256 candidates per stage and retaining up to K=32 accepted
# members per stage; the final ensemble E is the union of accepted
# members across stages, with each member weighted by its acceptance
# stage (w_k = 1 for the final stage, 0.5 for earlier stages).
# Report effective sample size ESS = (sum_k w_k)^2 / sum_k w_k^2.
# If ESS < 8, widen eps_obs by 0.05 and resample (max 3 retries).
ensemble = []
for stage, eps in enumerate([0.30, 0.20, 0.15, 0.10]):
    for k in 1..256:
        theta_k ~ Prior(theta)
        sim_traj_k = PhysicsSim(scene, theta_k)
        if ObservableSignatureDistance(sim_traj_k, real_traj) < eps:
            ensemble.append((theta_k, sim_traj_k, stage))
            if len(ensemble) >= K: break
# Result: equivalence class E = {theta_k consistent with real observation}
# with per-member weights w_k and reported ESS.

# Phase 3: Invariance-tested feature extraction
for each candidate feature f in FeatureBank(policy_encoder):
    # Compute sensitivity of f to latent parameters within E
    # (weighted variance over accepted ensemble members)
    var_E(f) = WeightedVar_{theta_k in E}[ f(sim_traj_k), weights=w_k ]
    # Compute task relevance: correlation with task success label
    rel(f) = |Corr(f, task_success)|
    # Invariance score: high relevance, low latent sensitivity
    score(f) = rel(f) / (var_E(f) + lambda_reg)   # lambda_reg=1e-3
select F_inv = top-M features by score(f) (M=64)
# Calibration check: hold out 20% of real demonstrations (n_cal >= 8)
# and compute the rank correlation between score(f) and the stability
# of f across the held-out real demonstrations; report this correlation
# alongside ESS and the eps_obs sensitivity sweep.

# Phase 4: Policy training with invariance regularization
policy = TrainPolicy(
    features=F_inv,
    data=ensemble + real_demos,
    loss = BC_loss + beta * InvariancePenalty(F_inv, E)   # beta=0.1
)

# Phase 5: Visual consistency check (NOT sole transfer criterion)
renderer = CoSiT_video_diffusion_renderer
for (theta_k, sim_traj_k, stage) in ensemble:
    rendered_k = renderer(sim_traj_k)
    visual_consistency_k = LPIPS(rendered_k, real_traj)
# Flag ensemble members with high visual inconsistency for down-weighting
# but do NOT discard them solely on visual grounds
weight_k = exp(-gamma * visual_consistency_k)   # gamma=2.0

# Phase 6: Deploy policy on real robot; measure transfer success
```

**Why this design.** We chose to explicitly parameterize latent physical factors (friction, contact dynamics, sensor noise) as a low-dimensional vector rather than relying on domain randomization over unstructured simulator settings, because unstructured randomization conflates task-relevant and task-irrelevant variation and cannot support an invariance test; the cost is that the parameterization must be manually specified per task family. We chose to constrain the ensemble by observable signature distance to the real demonstration rather than accepting all sampled parameters, because the equivalence class must be consistent with the observed data for invariance to be meaningful; the cost is that the tolerance eps_obs is a hyperparameter that trades ensemble diversity against fidelity, which is why we anneal it over four stages and report the effective sample size of the accepted set. We chose to use the video diffusion renderer as a down-weighting consistency check rather than as the primary transfer criterion (as in CoSiT), because visual similarity is neither necessary nor sufficient for physical transferability; the cost is that visually implausible but physically valid ensemble members may be retained. Unlike CoSiT, which uses photorealistic rendering as the bridge to real execution, and unlike OT-style co-training (Generalizable Domain Adaptation for Sim-and-Real Policy Co-Training), which aligns observable joint distributions, LATENT-ID's core mechanism is an invariance test over the latent equivalence class—a domain expert would not describe it as a variant of either because neither prior method constructs or tests invariance over an explicit latent parameter equivalence class.

**Why it measures what we claim.** The variance var_E(f) measures latent-parameter sensitivity of feature f because the ensemble E is assumed to be an unbiased sample of the equivalence class of physical parameters consistent with the real observation; this assumption fails when the prior over theta is misspecified or when the observable signature distance is too loose, in which case var_E(f) reflects sampling noise or irrelevant parameter variation rather than genuine latent sensitivity. We make this assumption explicit and partially check it by reporting the effective sample size ESS of E and by sweeping eps_obs over [0.10, 0.15, 0.20, 0.30] to show how var_E(f) and the selected feature set change. The relevance term rel(f) measures task relevance because task success labels are assumed to be a sufficient statistic for the task-relevant subspace; this assumption fails when success labels are sparse or noisy, in which case rel(f) reflects label noise rather than task relevance. The invariance score score(f) measures the identifiability of feature f as task-relevant and transferable because the ratio of relevance to latent sensitivity is assumed to be monotone in transferability; this assumption fails when a feature is relevant and invariant in simulation but coupled to an unmodeled real-world factor, in which case score(f) reflects simulated invariance rather than real-world transferability. We partially check this monotonicity by holding out a small real-demonstration split and reporting the rank correlation between score(f) and the stability of f across held-out real demonstrations. The visual consistency weight weight_k measures ensemble-member plausibility because LPIPS to the real trajectory is assumed to be monotone in physical fidelity; this assumption fails when the renderer is out-of-distribution for novel contact dynamics, in which case weight_k reflects rendering artifacts rather than physical plausibility.

## Contribution

['LATENT-ID, a framework that explicitly parameterizes unobserved physical factors (friction, contact dynamics, sensor noise) in CoSiT-style VLM-constructed scenes and constructs a consistency-constrained simulation ensemble representing the latent equivalence class of the real observation.', 'An invariance-testing procedure that selects task-relevant features by their sensitivity across the latent ensemble, operationalizing identifiability of the transferable feature space rather than relying on observable distributional or visual alignment alone.', 'A design principle for using video diffusion rendering as a consistency check that down-weights but does not discard physically valid ensemble members, decoupling visual plausibility from physical transferability.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | CoSiT real-to-sim-to-real manipulation suite | Matches prior transfer evidence and task family |
| Dataset (second family) | Articulated object manipulation tasks (e.g., drawer/cabinet opening) | Tests generality across a distinct latent parameter set |
| Primary metric | Real-robot task success rate | Directly measures the claimed transfer outcome |
| Secondary metric | Effective sample size ESS of E and eps_obs sensitivity sweep | Checks whether the equivalence class is well-sampled |
| Secondary metric | Rank correlation between score(f) and held-out real-demonstration feature stability | Checks the monotonicity assumption empirically |
| Baseline | CoSiT fixed-policy transfer | Tests whether visual proxy alone suffices |
| Baseline | SGFT simulation-guided fine-tuning | Tests whether latent invariance adds value over value-guided adaptation |
| Baseline | OT sim-and-real co-training | Tests whether latent equivalence beats observable-distribution alignment |
| Ablation-of-ours | LATENT-ID without invariance selection | Isolates the invariance-test mechanism |
| Ablation-of-ours | LATENT-ID with fixed eps_obs=0.15 (no annealing) | Isolates the effect of the annealed equivalence-class sampling |

### Why this setup validates the claim

The design asks whether an explicit latent equivalence class plus invariance-tested features produces better real-robot transfer than the two established bridges: CoSiT's photorealistic proxy and the OT/co-training family's observable distribution alignment. CoSiT tests the claim that visual fidelity alone is the transfer criterion; SGFT tests whether simulation priors need only guide exploration; OT co-training tests whether aligning observable joint distributions is sufficient. The ablation removes the invariance test while keeping the ensemble and renderer, so any gain can be attributed to latent sensitivity selection rather than extra simulation data. Real-robot success rate is the right primary metric because the central claim is physical transferability, not visual similarity or simulated accuracy; a method that only improves LPIPS or simulation success would not validate the idea. The second task family and the ESS/eps_obs sweep test whether the equivalence-class construction is stable rather than an artifact of one hyperparameter, and the held-out real-demonstration correlation tests whether score(f) actually predicts real-world feature stability. This combination makes the prediction falsifiable: gains should concentrate on contact-rich, force-sensitive tasks where latent physical parameters matter, and vanish where the domain gap is purely visual.

### Expected outcome and causal chain

**vs. CoSiT fixed-policy transfer** — On a case where the real object has different friction or contact stiffness than the VLM-constructed proxy, CoSiT produces a visually plausible but physically mistimed policy because its bridge is photorealistic rendering, not latent physical consistency. Our method instead samples a latent ensemble consistent with the real contact signature and selects features invariant across that ensemble, so the policy does not latch onto friction-sensitive cues. We expect a noticeable success-rate gap on contact-rich tasks but near parity on visually dominated, low-contact tasks.

**vs. SGFT simulation-guided fine-tuning** — On a case where zero-shot transfer fails and real exploration is expensive, SGFT produces slow or unsafe adaptation because its simulation value function guides exploration but does not identify which physical parameters are unobservable and task-relevant. Our method instead constrains the ensemble to an observation-consistent equivalence class and regularizes the encoder toward latent-invariant features, reducing the real samples needed to find a successful policy. We expect SGFT to improve with more real data while LATENT-ID reaches comparable success with substantially fewer real demonstrations, especially on force-sensitive manipulation.

**vs. OT sim-and-real co-training** — On a case where simulation and real observations share marginal statistics but differ in action-conditioned contact dynamics, OT co-training produces a policy that aligns observable distributions yet remains sensitive to unmodeled latent factors because it never constructs an explicit equivalence class. Our method instead tests feature variance within the latent-consistent ensemble and down-weights latent-sensitive features, so the policy relies on task-relevant invariants. We expect a clear gap on tasks with hidden dynamics variation and parity where the domain gap is purely observational.

### What would falsify this idea

If LATENT-ID's gain over CoSiT, SGFT, and OT co-training is uniform across all task subsets rather than concentrated on contact-rich, latent-sensitive tasks, or if removing the invariance selection produces no drop, then the central claim that latent equivalence-class invariance drives transfer is wrong. Additionally, if the held-out real-demonstration rank correlation between score(f) and feature stability is near zero, or if the selected feature set changes substantially across the eps_obs sweep, then the invariance score is not a reliable measure of transferability.

## References

1. CoSiT: Construct, Simulate, and Transfer for Real-to-Sim-to-Real Robot Manipulation
