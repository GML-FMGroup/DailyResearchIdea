# Engine-Invariant Executable Reconstruction for Physical Vision-Language Models

## Motivation

VisionCoder and related physical-reasoning VLMs such as PhysVLM and PhysVLM-AVR acquire their physical priors by executing or supervising programs inside a single fixed simulator with a predetermined dynamics and contact repertoire, so simulator-specific regularities can be mistaken for general physical understanding. Because the executable program is only ever verified under one dynamics model, the training signal cannot distinguish a physically correct reconstruction from one that merely satisfies that engine's particular parameterization, leaving transferability outside the training engine unestablished.

## Key Insight

A reconstruction is physically grounded only if its executable program remains feasible and dynamically consistent across a counterfactually varied family of engines and contact parameters, so invariance of execution outcomes across regimes is the property that separates genuine physical structure from simulator-specific artifacts.

## Method

**What it is.** Engine-Invariant Executable Reconstruction (EIER) is a training and verification procedure for video-to-executable-simulation-program models. Its input is a video of an interactive object together with a sampled regime set of physics engines or parameterized simulators; its output is an executable program and a scalar invariance reward that is used in self-bootstrapped SFT and agentic RL.

**How it works.**
```pseudocode
Input: video v, object category c, asset bank A
Output: program p, invariance reward R_inv

0. Calibration (run once, before training):
   - Build a calibration set C of 256 ground-truth programs (hand-authored or
     simulator-verified) over 64 object categories, plus 256 deliberately
     corrupted programs (perturbed contact order / COM trajectory / mass).
   - For each engine pair (g_i, g_j) in the pool, execute every program in C
     under both engines on the canonical interaction protocol and record the
     per-component disagreement vector d_ij = [|F_i-F_j|, |S_i-S_j|,
     contact-order disagreement, |COM_i-COM_j|, |pen_i-pen_j|, |E_i-E_j|].
   - Set the engine-pair noise floor sigma_ij = median(d_ij) over C.
   - Restrict the training ensemble to engines whose contact models are
     commensurable: keep only pairs with sigma_ij <= tau_commensurable = 0.15
     on the contact-order component; engines failing this are moved to the
     held-out evaluation pool.
   - Fit a per-object contact-richness gate rho(c) in [0,1] from C: fraction of
     calibration programs in category c whose contact-order component exceeds
     sigma_ij; objects with rho(c) < 0.2 (deformation-dominated) are excluded
     from the invariance reward and scored only on appearance.

1. Sample a regime ensemble G = {g_1,...,g_K}, K=4, drawn without replacement from:
   - engine pool: {PyBullet, MuJoCo} for training (two commensurable engines);
     {Isaac Gym, parameterized soft-contact simulator} held out for evaluation
   - per-engine parameter jitter: friction mu ~ U[0.3,1.2], restitution e ~ U[0.0,0.6],
     contact stiffness k ~ logU[1e3,1e5], solver iterations in {20,50,100}
   - asset distribution shift: mass scale s ~ U[0.7,1.3], geometry scale ~ U[0.9,1.1]

2. Generate candidate program p = M_theta(v)  # M_theta is the VLM policy

3. For each regime g in G:
     execute p under g on the canonical interaction protocol
       (drop, push, grasp-and-lift, topple)
     record trajectory tau_g, contact events C_g, feasibility flag F_g,
       and terminal stability S_g

4. Compute per-regime physical consistency vector:
     phi_g = [F_g, S_g, contact-order agreement, COM trajectory deviation,
              penetration depth, energy drift]

5. Compute invariance reward:
     phi_g_norm = phi_g / max(sigma_ij, eps)   # normalize by measured engine-pair noise floor
     R_inv = min_g phi_g_norm  -  lambda * Var_g(phi_g_norm)   # lambda = 0.5
     where min_g enforces worst-regime feasibility and Var_g penalizes
     regime-dependent behavior beyond the calibrated noise floor;
     R_inv is set to 0 for objects with rho(c) < 0.2

6. Self-bootstrapped SFT: keep top-q=0.2 programs by R_inv per category
   as pseudo-labels; fine-tune M_theta with cross-entropy on these programs

7. Agentic RL: sample G fresh each rollout; optimize E[R_inv + R_appearance]
   with GRPO, vision encoder and projector frozen

8. Return p and R_inv
```

**Why this design.** We chose a worst-regime minimum plus variance penalty over a mean-across-regimes reward because a program that is feasible in three engines and catastrophically infeasible in one has not learned transferable physics, accepting the cost that the reward is dominated by the hardest sampled regime and can be noisy when K is small. We chose to resample the regime ensemble every RL rollout rather than fixing a validation engine set because a fixed set can be overfit by the policy, accepting higher gradient variance in exchange for preventing regime memorization. We chose to keep the vision encoder and projector frozen as in VisionCoder because the invariance signal should shape the program-generation head rather than distort visual features, accepting that visual grounding errors are not corrected by this objective. We chose executable-program re-execution over a learned invariance classifier because only re-execution yields a counterfactual outcome under an intervened dynamics model, accepting the engineering cost of maintaining multiple engine adapters. We chose to calibrate the reward against a measured engine-pair noise floor and to restrict the training ensemble to commensurable contact models because rigid-body and soft-contact engines are not equivalent parameterizations of one dynamics, and without this calibration the variance term would penalize legitimate model disagreement rather than simulator-specific overfitting. A domain expert would not describe this as a variant of VisionCoder's single-engine verification or of PhysAgent-style tool augmentation: those methods treat one simulator as an oracle, whereas EIER treats the simulator as a nuisance variable to be marginalized by requiring outcome invariance.

**Why it measures what we claim.** The worst-regime feasibility term min_g F_g measures transferable physical feasibility because the assumption is that a program encoding true physical structure will remain feasible under bounded perturbations of friction, restitution, and contact stiffness; this assumption fails when an engine's contact solver is itself numerically unstable at extreme stiffness, in which case the term reflects solver artifacts rather than physical incorrectness. The cross-regime variance Var_g(phi_g_norm) measures the absence of simulator-specific overfitting because the assumption is that genuine physical dynamics produce contact-order and COM trajectories that are stable across engines up to bounded numerical tolerance; this assumption fails when two engines implement different contact models (e.g., rigid vs. soft contact) that legitimately produce different contact-order timing, in which case the variance reflects legitimate model disagreement rather than spurious artifacts. The contact-order agreement and COM deviation components measure dynamical consistency because the assumption is that the canonical interaction protocol exercises the object's physically relevant degrees of freedom; this assumption fails for objects whose behavior is dominated by unmodeled properties such as deformation, in which case these components reflect protocol coverage rather than physical understanding. The calibration step makes the load-bearing assumption explicit: we assume that a program encoding genuine physical structure produces outcomes invariant across the sampled engine ensemble up to the measured engine-pair noise floor sigma_ij, so that cross-engine disagreement above sigma_ij is a valid signal of simulator-specific overfitting rather than legitimate divergence between different contact models; this assumption fails when rigid vs. soft contact models produce systematic disagreement above sigma_ij, in which case the normalized variance reflects model disagreement and the commensurability filter excludes those engine pairs from training.

## Contribution

(1) Engine-Invariant Executable Reconstruction (EIER), a verification and reward framework that re-executes generated simulation programs across a sampled ensemble of physics engines and jittered contact parameters, using a worst-regime feasibility minus cross-regime variance objective. (2) The design principle that simulator identity should be treated as a nuisance variable in executable-code physical grounding, with regime resampling per RL rollout to prevent overfitting to a fixed verification engine. (3) An engine-perturbed reconstruction evaluation protocol reporting worst-regime feasibility and cross-regime dynamical variance in addition to single-engine appearance and feasibility metrics.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | VisionCoder-Sim + held-out engine pool (Isaac Gym, soft-contact simulator) | Tests invariance on unseen dynamics regimes |
| Primary metric | Worst-regime feasibility rate on held-out engines | Directly measures transferable physical feasibility |
| Baseline | VisionCoder (single-engine verification) | Tests whether multi-engine invariance adds transfer |
| Baseline | PhysAgent-style tool augmentation | Tests whether re-execution beats oracle tool use |
| Baseline | Engine-fixed RL (no regime resampling) | Tests whether resampling prevents regime memorization |
| Baseline | Domain-randomization baseline (engine parameter jitter, average feasibility) | Isolates worst-regime reward from generic multi-engine exposure |
| Baseline | Learned invariance classifier | Tests whether re-execution beats a learned invariance signal |
| Ablation-of-ours | EIER without variance penalty | Isolates worst-regime term from variance term |
| Ablation-of-ours | EIER without noise-floor calibration | Tests whether calibration separates physical correctness from engine agreement |
| Downstream task | RoboVQA-val and OpenEQA physical-reasoning splits | Tests transfer beyond synthetic benchmark |
| Calibration diagnostic | R_inv on 256 ground-truth vs. 256 corrupted programs | Shows R_inv separates correct from incorrect physics |

### Why this setup validates the claim

The central claim is that treating the physics engine as a nuisance variable—rather than an oracle—forces the program-generation head to encode transferable physical structure. The evaluation logic follows directly: VisionCoder tests the sub-claim that single-engine verification is insufficient by measuring whether a program verified in one engine survives held-out engines; PhysAgent-style augmentation tests whether tool-based oracle access can substitute for cross-regime invariance; engine-fixed RL tests whether the resampling schedule is what prevents regime memorization rather than mere multi-engine exposure. The domain-randomization baseline tests whether generic multi-engine exposure with average feasibility already captures the benefit, isolating the worst-regime min-plus-variance reward; the learned invariance classifier tests whether re-execution is necessary. The ablation without the variance penalty isolates whether the worst-regime minimum alone suffices or whether penalizing regime-dependent behavior is necessary; the ablation without noise-floor calibration tests whether the calibration step is what separates physical correctness from engine agreement. The calibration diagnostic directly measures whether R_inv assigns higher scores to ground-truth programs than to deliberately corrupted ones. Worst-regime feasibility on held-out engines is the right primary metric because it is the exact quantity the reward optimizes for and the exact quantity that distinguishes transferable physics from engine-specific overfitting; a method that merely improves average feasibility while failing catastrophically on one engine has not learned the claimed structure. This combination is falsifiable: if EIER's gains are uniform across engines rather than concentrated on the hardest held-out regime, the invariance mechanism is not doing the claimed work.

### Expected outcome and causal chain

**vs. VisionCoder (single-engine verification)** — On an object whose contact behavior depends on restitution and friction (e.g., a toppling stack), VisionCoder verifies the program in one engine and accepts a program tuned to that engine's contact solver, so it fails when re-executed under a held-out engine with different contact stiffness. Our method instead samples a regime ensemble and requires worst-regime feasibility, so the program-generation head is pushed toward contact-order and COM trajectories that survive bounded dynamics perturbations. We expect a noticeable gap on held-out-engine feasibility, concentrated on objects with contact-rich interactions, with near-parity on rigid-body drop cases where engine differences are minimal.

**vs. PhysAgent-style tool augmentation** — On a case where the VLM must reason about an occluded or unmodeled property, PhysAgent queries a single simulator as an oracle and trusts its output, so it inherits that simulator's contact-model bias and produces a program that is feasible only under the oracle's dynamics. Our method instead treats the simulator as a nuisance variable and marginalizes over an ensemble, so the same program must satisfy feasibility and stability across multiple dynamics models. We expect PhysAgent to match or slightly exceed EIER on in-distribution single-engine tasks but to fall behind on held-out-engine worst-case feasibility, with the gap widening as engine disagreement increases.

**vs. Engine-fixed RL (no regime resampling)** — On a fixed validation engine set, the policy can memorize that engine's solver quirks, producing programs that pass the fixed set but fail on a newly sampled regime. Our method resamples the ensemble each rollout, so the policy cannot overfit to a particular engine-parameter combination and must learn regime-invariant structure. We expect the fixed-engine baseline to show high feasibility on its training engines but a sharp drop on held-out engines, while EIER shows a flatter profile across engines—the diagnostic signature of regime memorization versus genuine invariance.

**vs. Domain-randomization baseline (engine parameter jitter, average feasibility)** — The domain-randomization baseline randomizes friction, restitution, and stiffness during training but optimizes average feasibility across regimes, so it can accept a program that is feasible in most regimes and catastrophically infeasible in one. Our method uses the worst-regime minimum plus variance penalty, so the hardest sampled regime dominates the reward. We expect the domain-randomization baseline to match EIER on average feasibility but to fall behind on worst-regime feasibility, with the gap concentrated on contact-rich objects where one regime is much harder than the others.

**vs. Learned invariance classifier** — A learned invariance classifier predicts whether a program is invariant from features without re-executing it under intervened dynamics, so it can only learn correlations present in its training distribution and cannot produce a counterfactual outcome under a new engine parameterization. Our method re-executes the program under each sampled regime, so the reward is grounded in actual execution outcomes. We expect the learned classifier to match EIER on in-distribution regimes but to degrade on held-out engines and on corrupted programs, while EIER's R_inv separates ground-truth from corrupted programs by a larger margin.

**vs. EIER without variance penalty** — Removing the variance penalty leaves only the worst-regime minimum, so a program that is feasible in the worst regime but behaves differently across regimes is not penalized. We expect the ablation to match full EIER on worst-regime feasibility but to show higher cross-regime variance and lower contact-order agreement, isolating the variance term's contribution.

**vs. EIER without noise-floor calibration** — Removing the calibration step leaves the raw cross-engine variance penalty, so legitimate rigid-vs-soft contact disagreement is penalized as if it were overfitting. We expect the uncalibrated ablation to show lower R_inv on ground-truth programs and a smaller separation between ground-truth and corrupted programs, isolating the calibration step's contribution.

### What would falsify this idea

If EIER's gain over VisionCoder is uniform across held-out engines rather than concentrated on the hardest sampled regime, or if the variance-penalty ablation matches full EIER on held-out worst-regime feasibility, or if the noise-floor calibration does not improve separation between ground-truth and corrupted programs, then the claimed invariance mechanism is not doing the work and the central claim is wrong. Similarly, if engine-fixed RL or the domain-randomization baseline matches EIER on unseen engines, resampling and the worst-regime reward are not preventing regime memorization and the design rationale fails.

## References

1. VisionCoder: Reinforcing Physical Understanding by Reconstructing the World as Executable Code
