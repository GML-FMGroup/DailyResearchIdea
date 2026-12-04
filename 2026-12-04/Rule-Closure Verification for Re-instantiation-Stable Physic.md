# Rule-Closure Verification for Re-instantiation-Stable Physics-Typed Asset Generation

## Motivation

USDCraft v2 accumulates instance-level simulation fixes in its harness, but its stability-rule set has no closure invariant under material-geometry re-instantiation; a fix stored for one object is not lifted into a rule indexed by the attributes that caused the failure, so structurally similar assets can re-trigger already-repaired failures. This is the same structural gap that recurs across physics-grounded asset generation: PhysX-3D predicts physical properties per asset without any compositional closure of part-level physical models, and SimAvatar drives per-avatar garment/hair simulators without a re-instantiation-stable rule system. The root cause is that fixes and physical models are stored as instances rather than as a closed, attribute-indexed rule set with an explicit completeness invariant.

## Key Insight

A simulation fix becomes re-instantiation-stable exactly when it is lifted into a parametric rule whose guard is the minimal material-geometry attribute region responsible for the failure, and the harness maintains a symbolic closure invariant that every reachable attribute configuration in the generation distribution is covered by at least one rule whose solver-parameter assignment is consistent with all other covering rules.

## Method

**What it is.** We introduce CLOSURE-HARNESS, a rule-closure layer over USDCraft v2's stability-rule module. Its inputs are (i) the accumulated fix log from the self-improving loop, (ii) the attribute schema of the part program (material class, density, Young's modulus, friction, restitution, geometry descriptors such as aspect ratio, thinness, contact-area ratio), and (iii) the generator's attribute prior over parts. Its output is a closed parametric rule set R plus a symbolic certificate that R covers the reachable attribute space with consistent solver-parameter assignments; the harness refuses to re-instantiate a part program whose parts fall outside the certificate.

**Load-bearing assumption (stated explicitly).** The method assumes that a simulation failure's cause can be faithfully represented as an axis-aligned box in the declared material-geometry attribute schema, such that a decision-tree-induced guard over the fix log both (a) isolates the causally responsible attribute region and (b) yields a box decomposition whose UNCOVERED/CONFLICT cells correspond to genuine rule-set gaps rather than artifacts of the box representation — i.e., that solver stability is separable per-attribute and monotone in the merged parameters, so that a finite set of axis-aligned guards can be simultaneously complete and consistent over the reachable attribute space. This assumption is not verified by the certificate itself; it is tested empirically by the ground-truth synthetic experiment in the evaluation.

**How it works.**

```pseudocode
# Phase 1: Fix lifting (per accumulated fix f from USDCraft v2 harness)
for f in fix_log:
    region = minimal_guard(f)          # smallest axis-aligned box in attribute space
                                       # containing f's failing part and no passing part
    rule = ParamRule(guard=region, solver_params=f.resolved_params,
                     provenance=f.id)
    R.add(rule)

# Phase 2: Symbolic closure check (run before any re-instantiation)
# Attribute space A is partitioned by all rule guards into cells
cells = box_decomposition(A, guards(R))   # axis-aligned cell decomposition with memoized lookup
for cell in cells:
    covering = [r for r in R if cell within r.guard]
    if covering == []:  return UNCOVERED(cell)        # completeness violation
    if not consistent(covering): return CONFLICT(cell) # consistency violation
    cell.effective_params = resolve(covering)          # deterministic merge

# Phase 3: Re-instantiation gate
for part p in new_program:
    cell = locate(p.attributes, cells)
    if cell.status != CERTIFIED: reject(p); request_fix(p)
    else: p.solver_params = cell.effective_params
```

`minimal_guard` uses a decision-tree split on the fix log (max depth 6, min samples per leaf 3) to find the smallest attribute box separating failing from passing parts; `resolve` merges covering rules by taking the most conservative (smallest timestep, highest damping) parameter per axis, with ties broken by rule recency. The closure check is re-run after every fix; a fix that creates a CONFLICT triggers a repair of the rule set (splitting the conflicting guard) rather than acceptance. The box decomposition is implemented with an off-the-shelf axis-aligned cell decomposition library with memoized cell lookup; the schema is capped at 8 attributes, and a scaling study from 4 to 8 attributes is reported.

**Why this design.** We chose attribute-indexed parametric guards over USDCraft v2's per-instance fix storage because instance storage cannot express the shared cause of a failure class, accepting the cost that guard induction can over- or under-generalize and must be re-checked symbolically. We chose a box decomposition with an explicit UNCOVERED/CONFLICT certificate over a learned classifier that predicts solver parameters because a classifier gives no completeness guarantee and cannot tell the harness when to refuse re-instantiation, accepting the cost that box decomposition is exponential in attribute dimension and we therefore cap the schema at 8 attributes. We chose conservative parameter merging over majority voting because simulation stability is monotone in damping and timestep, accepting the cost of slightly over-damped assets. A domain expert would not describe this as a variant of USDCraft v2's self-improving harness because USDCraft v2 accumulates fixes without any invariant on the rule set; CLOSURE-HARNESS adds a symbolic closure certificate that USDCraft v2 does not produce and that changes the re-instantiation decision from 'apply nearest stored fix' to 'certify or reject'.

**Why it measures what we claim.** The quantity `UNCOVERED(cell)` measures re-instantiation-stability coverage because the box decomposition partitions exactly the attribute space the generator can sample, so an uncovered cell is a configuration for which no lifted rule exists and a previously repaired failure class can recur; this assumption fails when the generator samples outside the declared schema (e.g., a new material class), in which case UNCOVERED reflects schema incompleteness rather than rule-set incompleteness. The quantity `CONFLICT(cell)` measures rule-set consistency because two covering rules with incompatible solver parameters on the same cell indicate that the fix log contains contradictory resolutions of the same attribute region; this assumption fails when the conflict is due to a stale rule whose provenance object was later re-simulated with different initial conditions, in which case CONFLICT reflects provenance staleness rather than a true inconsistency. The quantity `minimal_guard` region size measures causal attribution of the failure to attributes because the decision-tree split isolates the smallest attribute box that separates failing from passing parts; this assumption fails when two attributes are correlated in the fix log (e.g., density and material class always co-vary), in which case the guard reflects the correlated pair rather than the causally responsible attribute.

## Contribution

['CLOSURE-HARNESS: a rule-closure layer that lifts per-instance simulation fixes into attribute-indexed parametric rules and maintains an explicit symbolic completeness/consistency certificate checked before every re-instantiation.', 'A design principle for simulation-asset generation: re-instantiation stability requires a closure invariant on the rule set, not merely accumulation of fixes, and the invariant is checkable by box decomposition over the attribute schema.', 'A minimal-guard induction procedure that attributes a simulation failure to the smallest material-geometry attribute region separating failing from passing parts, enabling conservative parameter merging across overlapping rules.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | USDCraft v2 development asset library + held-out everyday objects | Provides fix log and unseen objects for re-instantiation |
| Primary metric | Re-instantiation stability rate under action library | Directly measures whether repaired failures recur |
| Baseline 1 | USDCraft v2 nearest-stored-fix re-instantiation | Tests value of closure certificate over instance storage |
| Baseline 2 | Learned classifier predicting solver params | Tests value of symbolic completeness guarantee |
| Baseline 3 | Majority-vote parameter merge | Tests value of conservative monotone merge |
| Ablation-of-ours | CLOSURE-HARNESS without closure check (gate always accepts) | Isolates certificate's contribution from guard lifting |
| Ground-truth synthetic | Controlled synthetic fix log with known causal attribute per failure | Empirically grounds minimal_guard causal-attribution claim |

### Why this setup validates the claim

The central claim is that replacing USDCraft v2's per-instance fix storage with a symbolically certified closed rule set reduces recurrence of repaired simulation failures on newly generated objects, and that this reduction is causally attributable to the certificate rather than to better parameter fitting. The dataset pairing matters: the development library supplies the fix log that Phase 1 lifts into rules, while held-out objects supply part programs the rules have never seen, so any stability gain must come from generalization of lifted guards, not memorization. Baseline 1 tests the sub-claim that instance storage cannot express shared failure causes; Baseline 2 tests the sub-claim that a learned predictor cannot tell the harness when to refuse re-instantiation; Baseline 3 tests the sub-claim that conservative merging is what preserves stability. The ablation, which keeps guard lifting but disables the UNCOVERED/CONFLICT gate, separates the certificate's contribution from the lifting machinery — if the ablation matches the full method, the certificate is decorative. The ground-truth synthetic experiment directly tests the load-bearing assumption by constructing failures whose causal attribute is known, so guard-recovery precision/recall can be measured against ground truth rather than asserted. Re-instantiation stability rate is the right primary metric because it is exactly the quantity the mechanism is designed to move: a failure that was repaired once should not recur on a held-out object whose parts land in a certified cell. If the method works, the gain should concentrate on held-out objects whose parts fall into cells that the fix log populated, with parity elsewhere.

### Expected outcome and causal chain

**vs. USDCraft v2 nearest-stored-fix re-instantiation** — On a case where a held-out object contains a thin, low-friction part whose failure class was repaired on a different object with a different geometry, the baseline applies the nearest stored fix by instance similarity and produces a part that re-fails under the action library because its mechanism cannot express the shared attribute-level cause. Our method instead locates the part in a certified cell whose guard was lifted from the failure class and assigns the resolved conservative parameters, so we expect a noticeable stability gap on held-out objects with recombined part attributes but near parity on objects that closely resemble a single development asset.

**vs. Learned classifier predicting solver params** — On a case where a new part program samples an attribute region never seen during training, the classifier emits a confident parameter prediction with no way to signal that the region is unsupported, so the object is instantiated and fails in simulation. Our method instead returns UNCOVERED for that cell and refuses re-instantiation, requesting a fix rather than shipping an unstable asset. We expect the baseline to show occasional silent failures on out-of-support parts while our method converts those into explicit rejections, yielding a lower failure rate at the cost of a small rejection rate.

**vs. Majority-vote parameter merge** — On a case where two lifted rules cover the same cell with different timesteps and one resolution was only marginally stable, majority voting can select the less conservative timestep and produce jitter or penetration. Our method instead takes the smallest timestep and highest damping per axis, so we expect fewer instability events on cells with overlapping guards, with the gap concentrated on conflict-prone regions and negligible difference on singly-covered cells.

**vs. CLOSURE-HARNESS without closure check** — On a case where guard induction over-generalizes and two rules conflict, the ablated gate accepts the merged parameters and instantiates an unstable asset. Our method detects CONFLICT, splits the guard, and re-certifies before instantiation. We expect the ablation to close much of the gap to the baselines but leave a residual instability on conflict-prone cells, confirming the certificate rather than the lifting is doing the work.

**vs. Ground-truth synthetic (guard recovery)** — On a synthetic fix log where each failure is generated from a known causal attribute region (e.g., failures triggered only when thinness < 0.1 and friction < 0.3), we measure whether minimal_guard recovers that region. We expect precision/recall of recovered guards to be high when attributes are independent, and to degrade when attributes are correlated (e.g., density co-varying with material class), which would empirically confirm the stated failure mode of the causal-attribution assumption.

### What would falsify this idea

If the stability gain over USDCraft v2's nearest-stored-fix baseline is uniform across held-out objects rather than concentrated on objects whose parts land in cells populated by the fix log, or if the no-closure-check ablation matches the full method, then the certificate is not causing the improvement and the central claim is wrong. Additionally, if minimal_guard fails to recover known causal regions in the ground-truth synthetic experiment, the load-bearing assumption that failures are axis-aligned separable is falsified.

## References

1. USDCraft v2: Self-Improving Physics-Typed Programmatic Modeling of Everyday Objects for Simulation
