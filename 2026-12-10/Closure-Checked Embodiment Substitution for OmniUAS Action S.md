# Closure-Checked Embodiment Substitution for OmniUAS Action Spaces

## Motivation

Cross-embodiment pretraining such as Kairos 3.2 assumes a fixed 256-dim OmniUAS plus 32-dim latent action space can absorb any target embodiment's control interface through Latent2Real, but this is a dimensionality assumption, not a verified property: substituting embodiments can silently make some native actions unrepresentable (closure failure under projection) or admit spurious action combinations no embodiment can execute. The field's trajectory toward ever-larger heterogeneous pretraining corpora (200K hours of egocentric data in Kairos 3.2) makes this structural gap binding, because each new embodiment adds a control interface whose image under projection is never checked against the reachable set.

## Key Insight

Embodiment substitution preserves the reachable action set if and only if the learned projection into OmniUAS is a closure operator on the embodiment's admissible control set, so closure can be enforced as a measurable idempotence-and-reconstruction property rather than assumed from dimensionality.

## Method

**What it is.** CLOSURE-UAS takes an embodiment's native control interface (a bounded admissible action set A_e with a dynamics-induced reachable manifold) and a pretrained OmniUAS encoder/decoder pair, and produces (i) a closure operator Π_e: A_e → R^256 whose image is certified against the reachable set, and (ii) a scalar closure defect per embodiment used as a training signal and a gating check before transfer.

**Load-bearing assumption (stated explicitly).** The method assumes that the idempotence residual ||P_e(D(P_e(a))) - P_e(a)||^2, computed on samples a ~ S_e from the native admissible set, is a valid and discriminative measure of whether Im(P_e) is a closure operator whose image matches the reachable set — i.e., that low sampled idempotence error implies the substitution neither loses native actions nor admits unreachable ones. This assumption is not proven; it is tested by the calibration procedure in Phase 2b and by the falsification criteria in the experiment. The method also assumes P_e is non-expansive and that decoder boundary noise is bounded below tau_idem; when this fails (high-curvature or clipped-boundary embodiments), idempotence error is dominated by decoder saturation rather than genuine closure violation, and the defect is reported as a saturation flag rather than a closure verdict.

**How it works.**

```pseudocode
# Inputs: embodiment e with native action sampler S_e, OmniUAS enc E, dec D (256->native), latent L (32)
# Hyperparams: tau_recon=0.02, tau_idem=0.01, tau_spur=0.05, K=8 samples, lambda_c=1.0, lambda_s=0.5
# Adapter P_e: 3-layer MLP, hidden=512, GeLU, input dim = native action dim, output dim = 256
# Negative sampler N_e: 2-layer MLP, hidden=256, GeLU, input dim = 256, output dim = 256

Phase 1 - Closure operator fit:
  for each e:
    freeze E, D; learn adapter P_e (native -> 256) with loss:
      L_recon = E_{a~S_e}[ || D(P_e(a)) - a ||^2 ]          # reconstruction (no action lost)
      L_idem  = E_{a~S_e}[ || P_e(D(P_e(a))) - P_e(a) ||^2 ] # idempotence: Pi_e o Pi_e = Pi_e
      L_spur  = E_{z~N_e(a)}[ max(0, dist(z, Im(P_e)) - tau_spur) ]  # adversarial spurious-point penalty
      L_closure = L_recon + lambda_c*L_idem + lambda_s*L_spur
    # N_e is trained adversarially: maximize dist(z, Im(P_e)) subject to D(z) admissible,
    # with 1 gradient step per P_e step, so spurious points are searched where they can occur.

Phase 2 - Reachable-set check (per embodiment):
  sample K=8 native action sequences of length 50; roll out dynamics; collect reachable states
  compute closure defect  delta_e = max( L_recon, L_idem, L_spur )
  if delta_e > tau_recon: mark embodiment UNCLOSED -> exclude from transfer set

Phase 2b - Calibration of the spurious term (per embodiment):
  fit a held-out density-ratio classifier C_e (logistic regression on 256-dim features) to distinguish
  real P_e(a) samples (a~S_e, n=512) from decoded-then-re-encoded samples D(P_e(a)) (n=512);
  report the classifier's held-out AUC as a measurable off-manifold mass estimate;
  compare AUC against ground-truth reachability from dynamics rollouts (fraction of decoded actions
  that are dynamically reachable) to validate that the spurious term tracks true spurious representability.

Phase 3 - Transfer with closure constraint:
  train Latent2Real-style transfer only on CLOSED embodiments;
  add closure regularizer lambda_c*L_idem to the transfer objective so substitution does not expand/shrink Im(P_e)
```

**Why this design.** We chose a learned per-embodiment adapter P_e over a single shared linear projection because embodiment control interfaces differ nonlinearly, accepting the cost of one adapter per embodiment that must be fit before transfer. We chose to enforce idempotence explicitly over relying on reconstruction alone because reconstruction can hold while the image admits points outside the reachable set—idempotence is the algebraic signature of a closure operator and catches spurious representability that reconstruction misses. We chose an adversarial negative sampler N_e over a Gaussian spurious-point penalty because Gaussian samples in 256 dimensions place negligible mass near arbitrary low-dimensional manifolds, so a Gaussian estimator under-penalizes rare spurious regions; N_e explicitly searches the complement of Im(P_e) where spurious points can actually occur, accepting the cost of an adversarial training loop. We chose a hard exclusion gate (delta_e > tau) over soft weighting because the whole point is a checked property, not a preference; a domain expert would not describe this as a variant of Latent2Real, since Latent2Real transfers priors into a fixed space while CLOSURE-UAS certifies the space itself is closed under each substitution. We added the Phase 2b density-ratio calibration because the spurious term is the most approximate component and must be validated against ground-truth reachability rather than assumed.

**Why it measures what we claim.** Reconstruction error ||D(P_e(a)) - a||^2 measures action-set preservation because the assumption is that D∘P_e is identity on the admissible set A_e; this assumption fails when A_e contains boundary actions the decoder clips, in which case the metric reflects decoder saturation rather than true unrepresentability. Idempotence error ||P_e(D(P_e(a))) - P_e(a)||^2 measures closure because the assumption is that a closure operator is idempotent on its image and that P_e is non-expansive with boundary noise bounded below tau_idem; this assumption fails when P_e is non-expansive but not idempotent at the boundary, in which case the metric reflects adapter boundary noise rather than a genuine closure violation. The adversarial spurious-point penalty measures absence of spuriously representable actions because the assumption is that the negative sampler N_e covers the complement of Im(P_e) where spurious points can occur; this assumption fails in high-curvature regions that N_e under-samples, in which case the penalty reflects sampler coverage rather than true spurious representability — which is why Phase 2b validates the term against ground-truth reachability from dynamics rollouts.

## Contribution

['A closure-operator formulation of cross-embodiment action transfer: per-embodiment adapters certified by reconstruction, idempotence, and spurious-mass criteria, turning the fixed-256-dim OmniUAS assumption into a checked per-embodiment property.', 'A closure-defect scalar that empirically distinguishes embodiments whose control interfaces are faithfully absorbed by OmniUAS from those that are not, providing a design principle for which embodiments to include in heterogeneous pretraining.', 'A closure-constrained transfer procedure that restricts Latent2Real-style prior transfer to certified-closed embodiments.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | 3-4 simulated embodiments with distinct action interfaces (position, velocity, torque, delta-EE) plus one real robot | Heterogeneous action interfaces stress per-embodiment closure fitting |
| Primary metric | Downstream success rate on closed vs. unclosed embodiments | Directly tests whether closure gating predicts transfer reliability |
| Baseline | Latent2Real transfer (Kairos3.2-style) | Tests whether closure certification adds over raw prior transfer |
| Baseline | Shared linear projection adapter | Tests whether per-embodiment nonlinearity is necessary |
| Baseline | Reconstruction-only adapter (no idempotence) | Tests whether idempotence catches spurious representability |
| Baseline | Gaussian spurious-point penalty (original L_spur) | Tests whether adversarial negative sampling is necessary |
| Ablation-of-ours | CLOSURE-UAS without spurious-point penalty | Isolates contribution of off-manifold sampling term |
| Calibration metric | Density-ratio AUC vs. ground-truth reachability | Validates the spurious term against dynamics rollouts |

### Why this setup validates the claim

The central claim is that a certified closure operator per embodiment is both necessary and predictive: embodiments with low closure defect transfer reliably, and the certification catches failure modes that reconstruction alone misses. The dataset must contain embodiments with genuinely different native action interfaces so that closure fitting is nontrivial; a homogeneous suite would make all adapters trivially closed and the metric uninformative. Latent2Real-style transfer tests the sub-claim that closure certification adds value beyond simply transferring priors into a fixed OmniUAS space — if closure gating yields no gain over unconditional transfer, the certification is decorative. The shared-linear baseline tests whether nonlinear per-embodiment adapters are required, and the reconstruction-only baseline tests the specific claim that idempotence detects spurious representability that reconstruction cannot. The Gaussian-spurious baseline tests whether the adversarial negative sampler is necessary over the original Gaussian proxy. The ablation isolates the sampled spurious-point term, which is the most approximate component and thus the most likely to be inert. The calibration metric directly tests the load-bearing assumption by comparing the density-ratio AUC against ground-truth reachability from dynamics rollouts. The primary metric is success rate partitioned by predicted closure status, because the claim is predictive, not merely descriptive: the method should sort embodiments into reliable and unreliable transfer sets, and success rate is the outcome that sorting is supposed to protect. Thresholds tau_recon=0.02 and tau_idem=0.01 are pre-registered and sensitivity to them is reported.

### Expected outcome and causal chain

**vs. Latent2Real transfer** — On an embodiment whose native action set includes boundary actions the decoder clips (e.g., a gripper with a hard position limit), unconditional Latent2Real transfer produces a latent space that admits decoded actions outside the admissible set, because it transfers priors into a fixed space with no check that the space is closed under this embodiment's substitution. Our method instead fits P_e with reconstruction and idempotence terms, flags this embodiment as UNCLOSED via elevated delta_e, and excludes it from transfer, so we expect a visible success-rate gap on the unclosed subset with near-parity on closed embodiments — the certification, not the transfer, carries the gain.

**vs. Shared linear projection adapter** — On an embodiment with a nonlinear control interface (e.g., velocity-dependent torque limits), a single shared linear projection cannot represent the admissible set, so reconstruction error stays high and the adapter either clips valid actions or admits invalid ones, degrading downstream manipulation. Our method fits a per-embodiment nonlinear adapter (3-layer MLP, hidden=512), so we expect lower closure defect and higher success on nonlinear-interface embodiments specifically, with parity on embodiments whose interfaces happen to be near-linear — the gain should concentrate where nonlinearity is present.

**vs. Reconstruction-only adapter** — On an embodiment where reconstruction holds but the adapter's image bulges into off-manifold latent regions, the reconstruction-only adapter reports low error and passes the gate, then transfer decodes spurious actions that are representable but unreachable, producing erratic behavior on precise spatial tasks. Our method's idempotence term catches this boundary non-closure, so we expect the reconstruction-only baseline to show a defect-detection blind spot and a corresponding success drop on precise-manipulation subsets that our gate flags in advance.

**vs. Gaussian spurious-point penalty** — On a high-curvature embodiment where Gaussian samples in 256 dimensions place negligible mass near the low-dimensional image manifold, the Gaussian L_spur under-penalizes spurious regions and the gate may pass an adapter with off-manifold mass. Our adversarial negative sampler N_e explicitly searches the complement of Im(P_e), so we expect lower density-ratio AUC (closer to ground-truth reachability) and fewer false-closed verdicts on high-curvature embodiments, with parity on low-curvature embodiments.

### What would falsify this idea

If downstream success rate is uniform across closed and unclosed embodiments — i.e., the closure defect delta_e fails to separate reliable from unreliable transfer — then certification does not predict transfer reliability and the central claim is wrong. Likewise, if the reconstruction-only baseline matches our method on the precise-manipulation subset, idempotence adds nothing and the closure framing collapses to ordinary reconstruction; and if the density-ratio AUC does not correlate with ground-truth reachability from dynamics rollouts, the spurious term is not a valid measure of spurious representability.

## References

1. Kairos3.2: Steerability-Centric Scaling of World-Action Pretraining for Reliable Embodied Agents
