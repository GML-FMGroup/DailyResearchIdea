# CompoRes: A Factorial Compositionality Residual Protocol for Memory × Embodiment-Shift Manipulation Evaluation

## Motivation

Existing manipulation benchmarks evaluate orthogonal capability axes in isolation and implicitly assume additive decomposition: SAM2Act introduces MemoryBench to measure spatial-memory-dependent success while holding embodiment fixed, and EmbodiVerse measures embodiment/fault robustness across 143 morphologies while not isolating memory load as a controlled factor. Neither branch tests composed task-embodiment pairs, so the field cannot tell whether a policy's success on 'memory-dependent manipulation under embodiment shift plus actuator fault' is predictable from its marginal successes on memory alone and embodiment-shift alone — and the structural reason it cannot is that marginal success rates are measured on different task distributions and different embodiment populations, so no shared reference surface exists on which additivity could even be evaluated. The result is that benchmark-reported gains on either axis are silently non-composable, which is exactly the property a deployment claim requires.

## Key Insight

Compositionality is not a property of a policy but of the evaluation grid: if marginal and composed cells are instantiated from one shared factorial surface with matched task content and matched embodiment perturbations, then the deviation of composed success from the product-of-marginals prediction is an identifiable, per-policy quantity — and that deviation is what reveals whether memory and embodiment robustness share a representation or are separately patched behaviors.

## Method

```pseudocode
# CompoRes: Compositional Residual Evaluation Protocol
# Inputs: policy pi, task pool T, embodiment pool M, fault set F, memory-load levels L

PHASE 0 — Goal-equivalence certification (load-bearing assumption made explicit)
  # LOAD-BEARING ASSUMPTION: The four 2x2 cells (s00, s10, s01, s11) can be
  # instantiated on a single shared factorial surface such that they differ
  # ONLY in the two designated factors. This requires that the goal predicate
  # and success checker remain semantically valid and non-degenerate across
  # memory load, morphology shift, and fault injection. We make this explicit
  # and test it via a per-(t,m) goal-equivalence certificate.
  for each task t in T and embodiment m in M:
     # Define goal as a morphology-relative predicate: normalized end-effector
     # to target distance in the embodiment's own reachable manifold.
     goal_pred(t,m) = ( || ee_pos - target_pos || / reach_radius(m) ) < tau
     # Pre-registered calibration: verify satisfiability with a scripted oracle
     # policy (e.g., motion planner) at m0 and m_shift.
     oracle_success(t,m) = success(oracle_pi, t, m, L0, f=none)
     # Exclude cells where oracle success is not near 1.0 (floor/ceiling artifacts)
     if oracle_success(t,m) < 0.95:
        exclude (t,m) from grid
  # After certification, the remaining grid satisfies the matched-content invariant.

PHASE 1 — Build the shared factorial surface (one grid, four axes)
  axes = { task_content t in T_certified,  embodiment m in M_certified,
           memory_load l in {L0=stateless, L1=short, L2=long},
           fault f in {none, sensor, actuator, missing_config} }
  # Matched-content invariant: for every (t, l) pair, the SAME goal predicate
  # and SAME success checker are used across all m and f.
  # Matched-embodiment invariant: every m appears at every l and every f.
  grid = full_cross(axes)                      # |T_cert|x|M_cert|x3x4 cells
  assert goal_predicate(t,l) identical across (m,f)   # enforced by construction

PHASE 2 — Define the orthogonal factors (split embodiment into morphology and fault)
  A_mem  = {L0, L2}                             # memory axis (SAM2Act-style)
  B_morph = {m0, m_shift}                       # morphology axis
  B_fault = {none, f in F}                      # fault axis (separate from morphology)
  # m0 = nominal embodiment; m_shift = held-out morphology family
  # Now a 2x2x2 design: memory x morphology x fault

PHASE 3 — Measure the 2x2x2 marginal and composed cells
  for each task t in T_certified:
     # For each combination of memory (L0/L2), morphology (m0/m_shift), fault (none/f)
     s000 = success(pi, t, L0, m0, none)        # baseline
     s100 = success(pi, t, L2, m0, none)        # memory only
     s010 = success(pi, t, L0, m_shift, none)   # morphology only
     s001 = success(pi, t, L0, m0, f)           # fault only
     s110 = success(pi, t, L2, m_shift, none)   # memory + morphology
     s101 = success(pi, t, L2, m0, f)           # memory + fault
     s011 = success(pi, t, L0, m_shift, f)      # morphology + fault
     s111 = success(pi, t, L2, m_shift, f)      # all three
     # each cell averaged over >= K=20 seeds, fixed horizon H

PHASE 4 — Compositionality residual (the reported invariant)
  # For the 2x2 sub-design (memory x embodiment), where embodiment is the
  # combined condition (m_shift, f) vs (m0, none):
  s00 = s000
  s10 = s100
  s01 = s011   # embodiment shift + fault
  s11 = s111   # memory + embodiment shift + fault
  # Additive prediction on the success scale, per task:
  pred_add(t) = s10 + s01 - s00
  # Multiplicative (independence) prediction as a secondary scale:
  pred_mul(t) = (s10 * s01) / max(s00, eps)
  R_add(t) = s11 - pred_add(t)
  R_mul(t) = s11 - pred_mul(t)
  # Report per-task residuals, their distribution over T, and a
  # policy-level scalar: CR = mean_t R_add(t) with bootstrap CI over tasks.

PHASE 5 — Attribution of the residual
  # Does the residual concentrate on memory-dependent task subsets?
  for subset S in {memory_dependent, memory_free}:
     CR_S = mean_{t in S} R_add(t)
  # Interaction contrast: (s11 - s10) - (s01 - s00)
  #   = cost of adding embodiment shift AFTER memory load is present
  #     minus the same cost without memory load.
  interaction(t) = (s11 - s10) - (s01 - s00)

PHASE 6 — Fault-type decomposition (test exchangeability assumption)
  # Estimate interaction separately for each fault type f in {sensor, actuator, missing_config}
  for each f in F:
     s01_f = success(pi, t, L0, m_shift, f)
     s11_f = success(pi, t, L2, m_shift, f)
     interaction_f(t) = (s11_f - s10) - (s01_f - s00)
  # Report mean and CI of interaction_f across tasks, and test consistency of sign/magnitude.

OUTPUT: per-policy tuple (raw success per cell, CR, interaction
        distribution, subset breakdowns, fault-type interactions)
```

**Why this design.** We chose a full factorial grid over a paired-subset design because the residual is only identifiable when the same task-content and goal-predicate surface is instantiated at every factor combination, accepting the cost that the grid grows as |T|·|M|·3·4 and must be subsampled for large morphology pools. We chose to report the additive residual as primary and the multiplicative residual as secondary because additive contrast is the scale on which the interaction term of a 2×2 factorial is conventionally defined, accepting the cost that additive residuals are bounded above by ceiling effects when s00 is already near 1.0; the multiplicative form is retained precisely to expose those ceiling cases. We chose a fixed task pool with matched goal predicates rather than EmbodiVerse's broad 1,000-task sweep because compositionality is a within-task contrast, accepting the cost that CompoRes covers fewer tasks and therefore cannot by itself claim open-world coverage — it is a protocol layered on top of existing benchmark content, not a replacement benchmark. We chose to require every embodiment at every memory level rather than allowing per-cell embodiment sampling because an unbalanced grid confounds the interaction with morphology coverage, accepting the cost of a stricter and more expensive construction. We added a goal-equivalence certification phase (Phase 0) to make the load-bearing assumption explicit and testable: by defining morphology-relative goal predicates and excluding cells where a scripted oracle fails, we ensure that R_add measures policy interaction rather than checker degeneracy. We also split the embodiment factor into separate morphology and fault axes (Phase 2) to avoid contaminating the interaction with fault-type heterogeneity, and we added a fault-type decomposition (Phase 6) to test whether the interaction is consistent across fault types. This differs from the closest prior protocol, SAM2Act's MemoryBench, which varies memory load at a single embodiment: an expert would not describe CompoRes as a variant of MemoryBench because MemoryBench has no second factor and therefore no interaction term to estimate, and it differs from EmbodiVerse because EmbodiVerse's fault axis is never crossed with a controlled memory-load manipulation, so its reported robustness numbers are marginals that CompoRes shows can be non-composable.

**Why this measures what we claim.** The quantity `R_add(t) = s11 - (s10 + s01 - s00)` measures non-additive composition of memory and embodiment robustness because the 2×2 factorial interaction contrast is algebraically identical to this difference, under the assumption that the four cells differ only in the two designated factors and share task content, goal predicate, seed set, and horizon; this assumption fails when a memory-dependent task admits a trivially different success checker under a shifted morphology (e.g., a reach goal that becomes unreachable for the shifted embodiment regardless of memory), in which case R_add reflects a floor/ceiling artifact of the shared checker rather than a policy-level interaction. We address this by the goal-equivalence certification (Phase 0) that excludes such degenerate cells. The subset contrast `CR_S` measures whether the residual is attributable to memory demand specifically because restricting to memory-dependent tasks isolates the factor whose marginal was measured in s10, under the assumption that the memory_dependent / memory_free partition is assigned by task construction and not by observed policy performance; this assumption fails when policies differentially solve the memory_free partition, in which case CR_S reflects partition difficulty rather than memory-specific coupling. The interaction term `(s11 - s10) - (s01 - s00)` measures the marginal cost of embodiment shift conditional on memory load because it is the difference of two within-column contrasts, under the assumption that fault injection and morphology shift are exchangeable realizations of the same 'embodiment robustness' factor; this assumption fails when sensor faults and morphology shift impose qualitatively different demands, in which case the interaction reflects fault-type heterogeneity rather than a single robustness axis. We test this assumption via the fault-type decomposition (Phase 6).

## Contribution

(1) A factorial evaluation protocol, CompoRes, that instantiates memory load and embodiment/fault shift as crossed factors on a single matched task-content surface and reports a per-policy compositionality residual alongside raw per-cell success. (2) A design principle for benchmark composition: marginal robustness numbers from single-axis benchmarks are only composable when the marginal cells share goal predicates and seed sets with the composed cells, made concrete as the matched-content and matched-embodiment invariants. (3) An attribution analysis that decomposes the residual by memory-dependent versus memory-free task subsets and reports the interaction contrast distribution, giving a diagnostic for whether memory and embodiment robustness are jointly or separately represented in a policy.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Matched-goal factorial grid over RLBench tasks (certified via Phase 0) | Same goal predicate at every factor cell; degenerate cells excluded. |
| Primary metric | Compositionality residual CR = mean_t R_add(t) | Direct 2×2 interaction contrast on success scale. |
| Baseline | SAM2Act+ (memory-only) | Tests memory marginal without embodiment crossing. |
| Baseline | EmbodiVerse-style robustness sweep | Tests fault marginal without memory crossing. |
| Baseline | Additive-prediction policy baseline | Tests whether s11 matches s10+s01−s00. |
| Ablation-of-ours | Single-factor CompoRes (memory only, no fault) | Isolates whether residual needs both factors. |
| Ablation-of-ours | Fault-type decomposition (Phase 6) | Tests consistency of interaction across fault types. |

### Why this setup validates the claim

The central claim is that memory robustness and embodiment robustness do not compose additively, and that existing benchmarks cannot see this because each varies only one factor. The factorial grid with matched goal predicates is the only construction in which R_add(t) is algebraically the interaction term rather than a confound of task content. We ensure this by the goal-equivalence certification (Phase 0): for each (t,m) pair, we define a morphology-relative goal predicate and verify with a scripted oracle that success is near 1.0 at both m0 and m_shift; cells failing this check are excluded, so floor/ceiling artifacts are removed before R_add is computed. SAM2Act+ tests the memory sub-claim: it should show a clean memory marginal (s10 > s00) but be blind to the interaction because it never instantiates m_shift × fault. The EmbodiVerse-style sweep tests the embodiment sub-claim: it should show a robustness marginal (s00 > s01) but be blind to memory load. The additive-prediction baseline is the falsification instrument — if observed s11 tracks s10+s01−s00 across tasks, CR collapses toward zero and the compositionality claim dies. The single-factor ablation tells us whether the residual requires both factors or is driven by one alone. The fault-type decomposition tests whether the interaction is consistent across fault types, converting the exchangeability assumption into a testable sub-hypothesis. CR is the right metric because it is the interaction contrast itself, not a proxy, and its per-task distribution exposes concentration rather than averaging it away.

### Expected outcome and causal chain

**vs. SAM2Act+ (memory-only)** — On a memory-dependent task where the shifted morphology also injects a sensor fault, SAM2Act+ maintains its memory-bank advantage and still solves the task, because its memory architecture was tuned against a single nominal embodiment and its success rate never reflects the fault axis. Our method instead crosses the same task with m_shift and fault, so the memory gain is measured under a condition the memory bank was never asked to absorb. We expect SAM2Act+ to show a large s10−s00 gap and near-zero measurable interaction, while CompoRes reports a nonzero CR concentrated on memory-dependent tasks — a visible divergence between the marginal and the composed cell.

**vs. EmbodiVerse-style robustness sweep** — On a task with a long-horizon memory load and an actuator fault, the EmbodiVerse-style sweep reports a robustness number averaged over morphologies with memory held at whatever the policy does by default, so it cannot separate fault cost from memory cost. Its mechanism gap is that the fault axis is never crossed with a controlled memory manipulation, making its robustness figure a marginal. Our method holds memory load fixed at L0 and L2 within the same task and measures the fault cost in each column, so the difference of those costs is the interaction. We expect the sweep's robustness number to look acceptable while CompoRes reveals that the fault cost is materially larger at L2 than at L0 on memory-dependent subsets.

**vs. Additive-prediction policy baseline** — On a task where the shifted morphology makes the goal marginally reachable, the additive predictor s10+s01−s00 overestimates s11 because the memory gain and the fault penalty do not simply sum; the baseline's mechanism assumes factor independence on the success scale. Our method does not assume independence — it measures s11 directly and reports the residual, so the same task yields a signed R_add rather than a prediction. We expect the additive predictor to be well-calibrated on memory-free tasks and to systematically over-predict on memory-dependent tasks under fault, producing a CR that is positive and subset-concentrated rather than uniform.

**vs. Single-factor CompoRes (memory only, no fault)** — This ablation runs the same grid but with fault fixed to none, so it measures only the memory × morphology interaction. If the full CR (with fault) is significantly larger than this single-factor CR, then the fault axis contributes to the non-additivity; if they are similar, the residual is driven by morphology shift alone. We expect the full CR to exceed the single-factor CR on memory-dependent tasks, indicating that fault injection compounds the memory-morphology interaction.

**vs. Fault-type decomposition (Phase 6)** — This ablation estimates the interaction separately for sensor, actuator, and missing-config faults. If the interaction sign and magnitude are consistent across fault types, the exchangeability assumption is supported; if they diverge, the interaction is fault-type specific. We expect actuator faults to produce the largest interaction on memory-dependent tasks, because they directly affect action execution which memory-based policies rely on.

### What would falsify this idea

If CR is statistically indistinguishable from zero across the task pool, or if its magnitude is uniform across memory-dependent and memory-free subsets rather than concentrated where the memory marginal is largest, the compositionality claim is wrong. A second falsifier: if the single-factor ablation reproduces the full CR, the residual does not require the crossed factors and the protocol adds nothing over existing marginals.

## References

1. EmbodiVerse: Benchmarking General Physical Intelligence for Open-World Embodiments
