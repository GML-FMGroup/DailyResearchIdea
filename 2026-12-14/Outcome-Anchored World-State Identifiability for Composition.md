# Outcome-Anchored World-State Identifiability for Compositional Robot Video Prediction

## Motivation

Existing video world models for robotics—EVA (Empowering World Models with Reflection for Embodied Video Prediction), EnerVerse, and persistent 3D-map or VRAG-conditioned models—treat geometric consistency, global-state conditioning, and action-chunk fidelity as proxies for task competence, while benchmarks such as EVA-Bench and ERWBench score OOD prediction and motion without certifying compositional multi-stage task success; Echo-RoboWorld's audited H-packs explicitly omit task-success labels. The structural root cause is that the conditioning state (3D map or retrieval global state) is never tied to a verified outcome variable, so the model can achieve high fidelity and low action loss while remaining unidentifiable with respect to whether predicted action-conditioned futures compose into a successful manipulation sequence under OOD task structure. This leaves outcome-anchored world-state identifiability and compositional generalization unresolved across the join of reflection-based prediction, persistent spatial memory, and retrieval-augmented world modeling.

## Key Insight

Replacing the unverified conditioning state with an outcome-anchored compositional success predicate—a monotone sub-task automaton over verified end-effector and object-relation transitions—makes geometric identifiability and task-success identifiability the same conditioning variable, so a predicted future cannot score as consistent without also being certified as composing into task success.

## Method

## OASIS: Outcome-Anchored State Identifiability for Compositional Video World Models

### (A) What it is
OASIS is a training and evaluation framework that couples a video world model's persistent conditioning state to a verified compositional task-success variable. Inputs: an instruction, initial RGB-D observation, commanded action chunk, and a sub-task predicate automaton for the task. Outputs: an action-conditioned future video, an updated persistent 3D state map, and a binary compositional success certificate with per-stage transition witnesses.

**Load-bearing assumption (stated explicitly):** OASIS assumes that a per-task-family sub-task automaton over end-effector and object-relation predicates is a sufficient and faithful certificate of compositional task success, so that conditioning the persistent state on the automaton stage index makes geometric identifiability and task-success identifiability the same variable. This assumption is load-bearing and is not taken on faith: Section (B) Step 1 calibrates each predicate against human-verified success labels and records per-predicate precision/recall, and Step 3b intervention-tests whether the model actually uses Z_task. Where calibration fails, the predicate is marked unverified and the certificate abstains rather than asserting success.

### (B) How it works

```pseudocode
# Inputs: instruction I, initial RGB-D obs O0, action chunk a_{1:T},
#         sub-task automaton A = (S, s0, F, delta, phi) with predicates phi_k
# Step 1 — Automaton construction and predicate calibration (offline, per task family)
for each task family:
    define ordered sub-task predicates phi_1..phi_K over
        (end-effector pose, gripper state, object-relation graph)
    delta(s, phi_k) -> s' only if phi_k holds on the verified trajectory
    F = {s_K}; compose predicate: C(y) = 1 iff trajectory y reaches s_K
    # Calibration: measure each phi_k on a held-out audit set of N_audit=512
    # human-verified success/failure trajectories (RoboTwin simulator ground-truth
    # end-effector and object poses). Record per-predicate precision p_k and
    # recall r_k. A predicate with p_k < 0.90 or r_k < 0.85 is flagged
    # unverified; the certificate abstains (C(y)=ABSTAIN) when any stage
    # witness relies on an unverified predicate.
    # Partial-order relaxation: delta admits interleaved and recovery
    # transitions (a stage may be revisited without resetting the automaton);
    # monotonicity is enforced only as a soft penalty (Step 5), not a hard gate.

# Step 2 — Outcome-anchored state construction
Z_geo = Persistent3DMap(O0, generated RGB-D frames)   # geometry-grounded map
Z_task = AutomatonState(y_{1:t}, A)                    # verified stage index + witnesses
Z = [Z_geo ; Z_task]                                  # single conditioning vector

# Step 3 — Reflection-conditioned prediction (extends EVA RoG)
for reflection round r = 1..R (R=2):
    h_r = VLM_reflect(I, O0, Z, previous_frames)
    y_r = VideoDiffusion(condition=[h_r, Z, a_{1:T}], autoregressive chunk=8)
    Z_geo <- update(Z_geo, RGBD(y_r))
    Z_task <- advance(Z_task, delta, phi, y_r)        # only advances on verified phi

# Step 3b — Conditioning-sensitivity probe (identifiability test)
# Hold Z_geo and a_{1:T} fixed; perturb Z_task to an incorrect stage index
# (e.g., s_k -> s_{k+1} or s_{k-1}). Measure L2 divergence between generated
# futures under true vs perturbed Z_task. Report mean divergence per stage.
# Near-zero divergence indicates Z_task is decorative, not identifying.

# Step 4 — Compositional success certificate
C(y) = 1 iff Z_task == s_K and every phi_k has a witness frame t_k with
        monotone t_1 < ... < t_K and end-effector/object-relation consistency
        and every phi_k is calibrated (p_k >= 0.90, r_k >= 0.85);
        otherwise C(y) = 0 (or ABSTAIN if an unverified predicate is load-bearing)

# Step 5 — Training objective
L = L_video_fidelity + lambda_geo * L_map_consistency
    + lambda_task * BCE(C_head(Z_task), C(y_verified))
    + lambda_mono * MonotonicityPenalty(Z_task trajectory)
# lambda_geo=0.5, lambda_task=1.0, lambda_mono=0.1
# Stage-index dropout: during training, drop Z_task to a null token with
# probability p_drop=0.1 so the model cannot rely on Z_task being present.

# Step 6 — OOD compositional evaluation
evaluate on held-out task structures: permuted stage orders,
    unseen object combinations, novel predicate compositions
```

### (C) Why this design
We chose to make the compositional success predicate an explicit finite-state automaton over verified end-effector and object-relation transitions rather than a learned success classifier because a learned head would re-introduce the same unverified proxy problem that EVA-Bench and Echo-RoboWorld's label-free H-packs exhibit, accepting the cost that the automaton must be authored per task family. We chose to condition the persistent 3D map and retrieval global state on the same outcome variable Z rather than maintaining separate geometric and task channels because separate channels allow the model to satisfy geometry metrics while failing task composition—the exact shared residual gap—accepting the cost of a higher-dimensional conditioning vector and tighter coupling that can slow early training. We chose a monotonicity penalty on automaton state advancement over a soft per-stage reward because monotone stage transitions are the structural property that distinguishes compositional success from incidental partial progress, accepting the cost that the penalty can under-credit valid non-monotone recoveries. Unlike EVA's reflection-of-generation (RoG) and VRAG's retrieval-augmented global state, which condition on unverified global state and score fidelity, OASIS conditions on a verified outcome variable and certifies composition, so a domain expert would not describe it as a variant of RoG or VRAG retrieval.

### (D) Why it measures what we claim
The compositional success certificate C(y) measures compositional task success because the automaton delta only advances on predicates verified against ground-truth end-effector and object-relation transitions, with per-predicate precision/recall calibrated on a 512-trajectory audit set; this assumption fails when the predicate set is incomplete and a spurious transition satisfies phi_k without true task progress, in which case C(y) reflects predicate satisfaction rather than task competence—mitigated by abstention on unverified predicates. The task-conditioned state Z_task measures outcome-anchored world-state identifiability because conditioning on Z_task forces the video model to predict futures consistent with the verified stage index, and the Step 3b perturbation probe measures whether Z_task actually changes generated futures; this assumption fails when the model ignores Z_task and relies on visual priors, in which case Z_task reflects a decorative conditioning signal rather than an identifying variable. The monotonicity penalty measures compositional coherence because successful multi-stage manipulation requires ordered stage transitions; this assumption fails when tasks admit valid interleaved sub-goals, in which case the penalty reflects order compliance rather than success. The persistent 3D map consistency term measures geometric identifiability because map updates are computed from generated RGB-D frames; this assumption fails under severe occlusion or depth noise, in which case the term reflects reconstruction fidelity rather than spatial identifiability.

### (E) Equivalence and failure mode (explicit)
Equivalence A: automaton predicate satisfaction phi_k on generated frames measures true task progress. This holds when the predicate set is complete and the video model's generated end-effector/object-relation transitions are faithful to the commanded actions. Failure mode F: spurious transitions satisfy phi_k without true progress, or the model ignores Z_task and relies on visual priors. A is tested by (i) per-predicate precision/recall on the 512-trajectory audit set (thresholds p_k >= 0.90, r_k >= 0.85), (ii) the Step 3b conditioning-sensitivity probe, and (iii) the Z_task ablation in the experiment. When A breaks, C(y) reflects predicate satisfaction rather than task competence, and the certificate abstains rather than asserting success.

## Contribution

['OASIS, a framework that replaces unverified global-state conditioning in video world models with an outcome-anchored compositional success predicate automaton, jointly enforcing geometric and task-success identifiability through a single conditioning variable.', 'A compositional task-success certificate with per-stage transition witnesses that extends reflection-based prediction and retrieval-augmented world modeling to certify multi-stage manipulation under OOD task structure.', 'An OOD compositional evaluation protocol with permuted stage orders and novel predicate compositions for video world models, addressing the label-free limitation of audited robot-video data platforms.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | Held-out compositional manipulation suite (EVA-Bench + RoboTwin) | Tests unseen predicate compositions and stage permutations. |
| Primary metric | Compositional success certificate accuracy (C(y)) | Directly measures verified ordered task success, not fidelity. |
| Secondary metric | Conditioning-sensitivity divergence (Step 3b probe) | Tests whether Z_task actually changes generated futures. |
| Secondary metric | Per-predicate precision/recall on 512-trajectory audit set | Calibrates whether phi_k tracks true task progress. |
| Baseline | EVA (RoG reflection) | Tests whether reflection alone yields compositional success. |
| Baseline | EnerVerse-A | Tests whether action-chunk video diffusion without verified state suffices. |
| Baseline | Echo-RoboWorld | Tests whether action-conditioned data scaling without outcome anchoring suffices. |
| Ablation-of-ours | OASIS without Z_task conditioning (Z_geo only) | Isolates the outcome-anchored state contribution. |
| Ablation-of-ours | OASIS with Z_task set to a constant stage index | Tests whether Z_task is decorative rather than identifying. |

### Why this setup validates the claim

The central claim is that coupling a video world model's persistent conditioning state to a verified compositional success variable improves compositional task success under distribution shift, beyond what reflection, action conditioning, or data scaling alone provide. The held-out compositional suite is the right dataset because it contains permuted stage orders, unseen object combinations, and novel predicate compositions—exactly the cases where unverified global state and fidelity-oriented conditioning should break down. The primary metric, compositional success certificate accuracy, is the right metric because it directly checks whether the generated trajectory reaches the terminal automaton state with monotone per-stage witnesses, rather than rewarding visual realism that can mask task failure. The conditioning-sensitivity divergence and per-predicate calibration metrics are the right secondary metrics because they test the load-bearing assumption directly: if Z_task is decorative, perturbing it will produce near-zero divergence; if phi_k is an unfaithful proxy, its precision/recall on the audit set will fall below the 0.90/0.85 thresholds. EVA (RoG) tests the sub-claim that reflection without verified outcome anchoring is insufficient; EnerVerse-A tests whether action-chunk conditioning without verified state suffices; Echo-RoboWorld tests whether action-conditioned data scaling without outcome anchoring suffices. The Z_task ablation is the key falsification control: if removing verified task-state conditioning does not degrade certificate accuracy, then the claimed mechanism is not doing the work.

### Expected outcome and causal chain

**vs. EVA (RoG)** — On a case where the instruction requires an unseen stage permutation (e.g., grasp before approach), EVA's reflection rounds generate plausible but unverified frames because its global state is not tied to a verified stage index, so it can satisfy visual fidelity while advancing stages out of order. OASIS instead advances Z_task only when the automaton predicate is verified against end-effector and object-relation transitions, so the conditioning state cannot silently skip a stage. We expect a noticeable gap on permuted-stage and unseen-composition subsets, with near-parity on in-domain ordered tasks.

**vs. EnerVerse-A** — On a case with novel object combinations where the action chunk is ambiguous, EnerVerse-A predicts action chunks from denoising features conditioned on multi-view video but has no verified compositional success variable, so it can produce a visually coherent future that fails the terminal predicate. OASIS conditions on the same outcome variable Z that the certificate checks, forcing predictions to be consistent with the verified stage index. We expect OASIS to show higher certificate accuracy concentrated on unseen object combinations and novel predicate compositions, with smaller differences on standard in-domain tasks.

**vs. Echo-RoboWorld** — On a case where the commanded trajectory is held or reversed, Echo-RoboWorld's action-conditioned platform generates counterfactual futures but assigns no task success label, so its action-following probe cannot distinguish incidental progress from compositional success. OASIS's automaton state advances only on verified predicates and its certificate requires monotone witnesses, so counterfactual trajectories that violate stage order are explicitly rejected. We expect a clear gap on counterfactual and stage-permutation subsets, and parity on single-stage tasks where ordering is trivial.

### What would falsify this idea

If OASIS's gain over EVA, EnerVerse-A, and Echo-RoboWorld is uniform across in-domain and OOD compositional subsets—rather than concentrated on permuted stages, unseen object combinations, and novel predicate compositions—or if the Z_task ablation matches full OASIS on certificate accuracy, or if the Step 3b perturbation probe shows near-zero divergence when Z_task is perturbed, then the outcome-anchored state is not the causal mechanism and the central claim is wrong.

## References

1. Action-Conditioned Video World Model as a Generalist Robotic Data Platform
