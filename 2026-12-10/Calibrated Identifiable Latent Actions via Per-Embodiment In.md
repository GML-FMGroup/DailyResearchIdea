# Calibrated Identifiable Latent Actions via Per-Embodiment Invertible Maps and Cycle Consistency

## Motivation

Existing cross-embodiment action-space unification, exemplified by Kairos3.2's OmniUAS and Latent2Real, defines action correspondence by dimensionality alone (32-dim latent, 256-dim OmniUAS) and presumes embodiment-invariant semantics without enforcing any calibration or identifiability property, so the same latent coordinate can drive physically inconsistent controls across embodiments and instruction granularities. This structural defect recurs across embodied-agent pretraining trees: UP-VLA improves spatial understanding yet inherits the same uncalibrated VLA action head, and AcTOL learns ordered vision-language representations without any action-space identifiability constraint, so scale and representation gains cannot guarantee that semantically equivalent actions occupy equivalent latent regions.

## Key Insight

Enforcing a per-embodiment invertible calibration map together with a cycle-consistency identifiability loss makes the shared latent action space a quotient of physical control spaces, so semantic equivalence of actions becomes an invariant of the representation rather than an assumption left to scale.

## Method

**What it is.** CIB (Calibration-Identifiability Bridge) is a training-time add-on to the Kairos3.2 OmniUAS/Latent2Real pipeline. Inputs: a batch of (egocentric video segment, hierarchical instruction node at granularity g ∈ {atomic, subtask, long-horizon}, embodiment tag e, physical control vector u_e ∈ R^{d_e}). Outputs: a shared 32-dim latent action z, a per-embodiment invertible calibration map C_e: R^32 → R^{d_e}, and an identifiability-regularized encoder/decoder pair, all trained jointly with the existing world-action objectives.

**How it works.**
```pseudocode
# Per training step, for each embodiment e present in the batch
for e in embodiments(batch):
    # 1. Encode physical control into shared latent
    z      = E_theta(u_e, h_e)                 # h_e = proprioceptive/embodiment context
    # 2. Per-embodiment invertible calibration map (affine + coupling layers, 4 blocks)
    u_hat  = C_e(z)                            # d_e-dim physical control reconstruction
    # 3. Cycle: physical -> latent -> physical must be identity
    L_cycle = || u_hat - u_e ||_2^2
    # 4. Inverse cycle: latent -> physical -> latent must be identity
    z_hat  = E_theta(C_e^{-1}(C_e(z)), h_e)
    L_inv  = || z_hat - z ||_2^2
    # 5. Identifiability: actions with same instruction node across embodiments
    #    must map to the same latent region (contrastive, temperature tau=0.1)
    #    Positive pairs are gated by a physically grounded correspondence check:
    #    a pair (u_e, u_{e'}) is included only if their end-effector pose deltas
    #    in a shared task frame agree within tolerance delta=0.05 rad (or 5 mm).
    #    Pairs failing this check are excluded from L_id (not forced together).
    z_pos  = E_theta(u_{e'}, h_{e'})  for a paired embodiment e' executing the same node
    L_id   = -log( exp(sim(z, z_pos)/tau) / sum_{neg} exp(sim(z, z_neg)/tau) )
    # 6. Granularity consistency: latent for a subtask node = composition of
    #    latents of its atomic children (composition operator = mean pooling)
    L_gran = || z_subtask - mean(z_atomic_children) ||_2^2
    L_e    = L_cycle + lambda_inv*L_inv + lambda_id*L_id + lambda_gran*L_gran
# Total loss adds L_e to the existing Kairos3.2 world-action loss
L_total = L_WAM + lambda_e * mean_e(L_e)     # lambda_inv=0.5, lambda_id=1.0, lambda_gran=0.3, lambda_e=0.2
```

**Why this design.** We chose a per-embodiment *invertible* affine-plus-coupling calibration map (4 coupling blocks, matching the 32-dim latent) over a single shared linear projection because a shared projection cannot absorb embodiment-specific kinematic scaling without collapsing distinct physical controls onto the same latent point, accepting the cost of d_e-dependent parameter count per embodiment. We chose an explicit cycle-consistency loss over an adversarial discriminator because cycle consistency is a direct algebraic identity that is checkable on every batch, accepting the cost that it constrains only the round-trip and not the full latent geometry. We chose a contrastive identifiability loss over a variational or information-bottleneck objective because the paired same-instruction cross-embodiment samples already exist in the hierarchical instruction tree, accepting the cost that pairing quality bounds the identifiability signal. A domain expert would not describe CIB as a variant of Kairos3.2's Latent2Real: Latent2Real is a one-way transfer of motion priors, whereas CIB adds a calibrated, invertible, identifiability-constrained latent quotient that Latent2Real does not possess.

**(D) Assumptions and failure modes.** The cycle loss `||C_e(E_theta(u_e)) - u_e||^2` measures *calibration* because invertibility of C_e is assumed to make the round-trip error equivalent to latent-space distortion; this assumption fails when the encoder E_theta is non-injective on the embodiment's control manifold (e.g., redundant joint configurations), in which case the cycle error reflects encoder aliasing rather than calibration error. The contrastive loss `L_id` measures *cross-embodiment identifiability* because paired same-instruction samples are assumed to be semantically equivalent actions under the instruction tree; this assumption fails when the paired embodiment executes a physically different trajectory for the same node (e.g., different end-effector geometry), in which case L_id reflects trajectory-similarity rather than semantic equivalence. To make this assumption explicit and verifiable, we gate positive pairs in L_id by a physically grounded correspondence check: a pair (u_e, u_{e'}) is included only if their end-effector pose deltas in a shared task frame agree within tolerance delta=0.05 rad (or 5 mm). Pairs failing this check are excluded from L_id rather than forced together. The granularity loss `L_gran` measures *instruction-granularity consistency* because mean-pooling atomic latents is assumed to be the correct composition operator for subtask latents; this assumption fails when subtasks contain ordering or branching that mean-pooling cannot represent, in which case L_gran reflects average latent proximity rather than compositional correctness.

## Contribution

['A calibration-identifiability bridge (CIB) that augments a unified latent action space with per-embodiment invertible calibration maps and a cycle-consistency plus contrastive identifiability objective, turning cross-embodiment action correspondence from a dimensional assumption into an enforced invariant.', 'A granularity-consistency constraint that ties latent actions across atomic, subtask, and long-horizon instruction levels via a composition operator, giving a concrete design principle for aligning hierarchical instruction trees with shared action latents.', 'An analysis of when cycle-consistency and paired-instruction contrastive signals fail to identify cross-embodiment semantics (encoder aliasing, non-equivalent paired trajectories, non-compositional subtasks), yielding a diagnostic for latent action-space calibration.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Kairos3.2 egocentric pretraining corpus (200K hours) | Matches the pipeline CIB plugs into. |
| Primary metric | Cross-embodiment transfer success on held-out embodiment | Directly probes identifiability claim. |
| Baseline | Kairos3.2 Latent2Real (unmodified) | Tests whether CIB adds beyond one-way transfer. |
| Baseline | Shared-linear-projection latent (no invertible C_e) | Tests whether invertibility/calibration matters. |
| Baseline | CIB without L_id (cycle+granularity only) | Tests whether identifiability loss drives transfer. |
| Ablation-of-ours | CIB with mean-pooling replaced by learned composition | Tests granularity-composition assumption. |
| Diagnostic | Latent-space semantic equivalence: nearest-neighbor retrieval of same-instruction cross-embodiment latents (top-1 accuracy) and correlation with downstream transfer success | Grounds identifiability claim in measured quantity. |
| Feasibility | Reduced-scale pretraining on Open X-Embodiment subset (2,000 hours, 3 embodiments) with small held-out embodiment | Tests replication before full corpus. |

### Why this setup validates the claim

The central claim is that a calibrated, invertible, identifiability-constrained latent quotient improves cross-embodiment transfer beyond Kairos3.2's one-way Latent2Real motion-prior transfer. The dataset is the same pretraining corpus Kairos3.2 already scales, so any gain is attributable to CIB's added objectives rather than to more data. The unmodified Latent2Real baseline tests the sub-claim that calibration and invertibility add something transfer lacks; the shared-linear-projection baseline tests the sub-claim that per-embodiment invertible maps are necessary to absorb kinematic scaling; the no-L_id baseline isolates whether the contrastive identifiability term, rather than cycle or granularity terms, produces the transfer gain. The learned-composition ablation tests whether mean-pooling is a defensible composition operator or a bottleneck. The primary metric — success on a held-out embodiment — is the right detector because the predicted effect is specifically cross-embodiment, not in-distribution; a uniform gain on the source embodiment would not distinguish the mechanisms. The diagnostic directly measures latent-space semantic equivalence via nearest-neighbor retrieval of same-instruction cross-embodiment latents and reports its correlation with downstream transfer success, so the identifiability claim is grounded in a measured quantity rather than an assumed pairing. The reduced-scale feasibility protocol on a 2,000-hour Open X-Embodiment subset with 3 embodiments and a small held-out embodiment tests whether the calibration-identifiability gain replicates at that scale before committing to the full corpus.

### Expected outcome and causal chain

**vs. Kairos3.2 Latent2Real** — On a case where a held-out embodiment has joint-space scaling far from the pretraining embodiments, Latent2Real produces degraded control because its one-way motion-prior transfer has no inverse map to reconcile the target embodiment's kinematics with the shared latent. Our method instead routes the new embodiment through an invertible calibration map C_e and enforces cycle consistency, so we expect a noticeable gap on the far-scaling held-out embodiment but near-parity on embodiments close to the pretraining distribution.

**vs. Shared-linear-projection latent** — On a case where two embodiments have redundant joint configurations, the shared linear projection produces collapsed latents for distinct physical controls because it cannot absorb embodiment-specific kinematic scaling without aliasing. Our method instead uses per-embodiment affine-plus-coupling blocks that preserve distinguishability, so we expect a gap concentrated on the redundant-DOF subset and parity on the single-solution subset.

**vs. CIB without L_id** — On a case where the same instruction node is executed with different end-effector geometry across embodiments, the no-L_id variant produces latents that cluster by embodiment rather than by instruction because cycle and granularity losses constrain only round-trip and composition, not cross-embodiment semantic alignment. Our method instead pulls same-node latents together via the contrastive term, so we expect a gap on the cross-embodiment same-instruction subset but parity on within-embodiment tasks.

### What would falsify this idea

If CIB's gain over unmodified Latent2Real is uniform across held-out embodiments rather than concentrated on far-scaling and redundant-DOF subsets, the calibration-identifiability mechanism is not the cause. If the no-L_id variant matches full CIB on the cross-embodiment same-instruction subset, the identifiability claim fails. If the latent-space semantic equivalence diagnostic shows low top-1 retrieval accuracy and no correlation with downstream transfer success, the identifiability claim is not grounded in measured latent structure.

## References

1. Kairos3.2: Steerability-Centric Scaling of World-Action Pretraining for Reliable Embodied Agents
