# Recovery-Equivalence Filtering for Simulator-Grounded VLA Supervision

## Motivation

Across the VLA lineage, supervision is assumed to be closed under the augmentations applied to it: Datum generates scripted demonstrations from simulator state and augments them for execution-error recovery, while CoT-VLA and LLaRA similarly treat goal-prediction and conversation-style action labels as interchangeable supervision without an explicit equivalence condition. The structural failure is that no invariant ties an augmented recovery trajectory back to the simulator-state-derived script, so error substitutions can silently change task semantics while remaining fluent, plausible training targets. This matters because the recovery behavior being trained is then not guaranteed to preserve the original scripted action semantics.

## Key Insight

A recovery augmentation is admissible supervision only if it is bisimilar to the original scripted execution under the simulator's transition relation and goal predicate, which makes semantic equivalence a checkable property of the augmentation pipeline rather than an assumption inherited from scripted demonstration generation.

## Method

## What it is
**RECFIL** (Recovery-Equivalence-Constrained Filtering) takes Datum's simulator-state scripted demonstrations, the simulator transition function, and a set of candidate execution-error augmentations, and returns a filtered or repaired SFT corpus in which every recovery trajectory is certified equivalent to its parent script under a state-transition bisimulation with goal-predicate preservation.

**Load-bearing assumption (stated explicitly).** RECFIL certifies *simulator-equivalence*: equivalence under the simulator's transition function f and state abstraction. It is claimed to coincide with *task-semantic equivalence* only under the assumption that the simulator's state abstraction is complete for all task-relevant distinctions, i.e. no two physically distinct states with divergent real-world continuations are merged into one simulator state. This assumption is not verified by the method itself; it is a precondition on the simulator. Where it fails (contact-rich manipulation with unmodelled friction, where two states are bisimilar in the simulator but not in reality), the certified set is reported as *simulator-equivalent* only, and the closure-rate metric is computed against high-fidelity-physics rollouts rather than the simulator that defined the relation.

## How it works

```pseudocode
INPUT: scripted demos D = {(s_0, l, a_0, s_1, ..., a_T, s_{T+1})},
       simulator step function f(s, a) -> s', goal predicate G(s, l) -> bool,
       error-substitution operator Aug(d, e) -> candidate trajectory d',
       error action set E (the finite set of substitutions Aug can inject),
       horizon H = T + 2 (bounded-horizon closure depth)

PHASE 1 — Semantic-equivalence relation over triples
  For each demo d and its instruction l, build the labelled transition
  system LTS(d) = (S_d, A_d, -->, s_0, F_d) where
    S_d     = states visited in d
    -->     = {(s_t, a_t, s_{t+1})} from simulator f
    F_d     = {s : G(s, l) = true}
  Candidate d' = Aug(d, e) yields LTS(d').
  Define d ~_G d' iff there exists a relation R on S_d x S_d' such that:
    (i)   (s_0, s'_0) in R
    (ii)  for every (s, s') in R and every action a in A_d union E,
          f(s, a) = s_next  implies  exists a' with f(s', a') = s'_next
          and (s_next, s'_next) in R   (and symmetrically)
    (iii) (s, s') in R implies G(s, l) = G(s', l)
  Compute R by greatest-fixpoint partition refinement over the
  finite visited-state sets (depth <= T+2).
  Closure: before refinement, expand S_d and S_d' by bounded-horizon
  closure under all actions in A_d union E up to depth H = T + 2, so
  that f(s, a) for off-trajectory error actions is queried rather than
  assumed; the refinement runs on this closed subgraph, not on the
  visited states alone. The resulting relation is reported as
  simulator-equivalence, not task-semantic equivalence.

PHASE 2 — Admissibility filter
  For each candidate d':
    if d ~_G d'  -> ADMIT d'
    else         -> attempt REPAIR: re-run Aug with the error injected
                    only at steps where the refinement partition places
                    s_t and s'_t in the same bisimulation class;
                    if the repaired trajectory satisfies ~_G -> ADMIT,
                    else DISCARD.

PHASE 3 — SFT corpus construction
  C = D union {admitted d'} ; strip simulator-only fields;
  emit (image, robot state, instruction) -> (reasoning, action) pairs
  exactly as in Datum's SFT format.

PHASE 4 — Closure audit
  Train policy pi on C. Inject the same error distribution e at test
  time; for each rollout, check whether the executed action sequence
  preserves G(s_T, l) and stays within the bisimulation class of the
  scripted trajectory at every step; report closure rate.
  Closure rate is computed on two rollouts: (a) the LIBERO simulator
  that defined the relation, and (b) a high-fidelity-physics rollout
  (RoboSuite contact-rich task set) so that the metric is not
  evaluated only under the abstraction that defined it.
```

## Why this design
We chose a **greatest-fixpoint bisimulation over simulator transition labels** rather than a learned equivalence classifier because the simulator exposes the exact transition relation f, so equivalence can be decided by partition refinement on a finite visited-state graph instead of estimated from data; the cost is that the check is only as faithful as the simulator's state abstraction, so simulator aliasing can admit trajectories that look equivalent in-state but differ in unmodelled physics. We chose **repair-by-re-injection restricted to same-class states** over simply discarding non-equivalent augmentations because discarding would shrink the recovery coverage that Datum's augmentation was introduced to provide, accepting the cost of extra simulator rollouts per candidate; this differs from Datum's augmentation pipeline, which applies error substitutions without any admissibility check, and from LLaRA's self-supervised auxiliary tasks, which expand supervision without a transition-level equivalence condition, so a domain expert would not describe RECFIL as a variant of either. We chose **goal-predicate preservation as a hard conjunct** rather than a soft reward because a recovery trajectory that reaches a different goal state is not a recovery at all, accepting that the predicate must be supplied per task family and is unavailable when goals are only implicitly defined. We chose **filtering before SFT** rather than reward-shaping during RL because the supervision defect is in the labels themselves, so correcting labels at the source avoids teaching the policy to discount noisy recovery targets.

## Why it measures what we claim
The bisimulation relation R computed in Phase 1 measures **semantic equivalence of an augmented recovery trajectory to its simulator-state script** because the assumption that the simulator's transition function and state abstraction are complete for the task's relevant distinctions makes label-preserving bisimulation coincide with task-semantic equivalence; this assumption fails when the simulator merges physically distinct states into one observation (e.g., contact-rich manipulation with unmodelled friction), in which case R reflects equivalence under the simulator's coarse abstraction rather than under real-world dynamics. The admissibility indicator in Phase 2 measures **whether a recovery augmentation is valid supervision** because the assumption that error substitutions act only as step-level perturbations between bisimilar states makes admitted trajectories preserve the script's action semantics; this assumption fails when an error substitution changes the instruction-conditioned goal itself, in which case the indicator reflects local transition equivalence while the global task intent has shifted. The closure rate in Phase 4 measures **whether the trained policy's recovery behavior preserves original scripted action semantics** because the assumption that test-time error injection follows the same distribution as training-time augmentation makes closure under the training invariant predictive of closure at deployment; this assumption fails under distribution shift in error type, in which case the closure rate reflects in-distribution recovery consistency only.

## Contribution

(1) A simulator-grounded recovery invariant that defines semantic equivalence over (state, instruction, action) triples via label-preserving bisimulation with goal-predicate preservation, and an admissibility filter/repair procedure that enforces it on augmented demonstrations before SFT. (2) A corpus-construction and closure-audit protocol that tests whether trained VLA policies preserve original scripted action semantics under injected execution errors, operationalizing the equivalence relation as an empirically checkable property. (3) An analysis of where the invariant is binding, identifying simulator state-abstraction aliasing as the boundary condition under which bisimulation-based admissibility diverges from real-world task equivalence.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | LIBERO scripted demos + Datum error augmentations | Matches the recovery-coverage regime RECFIL targets |
| Dataset (aliasing probe) | RoboSuite contact-rich task set with explicit goal predicates | Tests the simulator-completeness assumption where aliasing bites |
| Primary metric | Recovery closure rate under injected errors | Directly tests the certified invariant, not just success |
| Secondary metric | Closure rate on high-fidelity-physics rollouts | Checks the metric is not evaluated under its own abstraction |
| Baseline | Datum-4B (unfiltered SFT) | Isolates the value of admissibility filtering |
| Baseline | PEAR-27B | Tests whether certified labels close the compute gap |
| Baseline | LLaRA | Tests whether transition-level equivalence beats auxiliary tasks |
| Ablation-of-ours | RECFIL without repair (discard-only) | Separates certification from retained recovery coverage |
| Ablation-of-ours | RECFIL without bounded-horizon closure | Separates closure of the LTS from the refinement itself |

### Why this setup validates the claim

The design isolates the central claim that recovery supervision must be certified equivalent to its parent script before SFT, rather than merely generated. Datum-4B, which applies error substitutions without any admissibility check, is the direct test of that claim: if unfiltered augmentations were already valid supervision, filtering should buy nothing on recovery closure. PEAR-27B tests the secondary claim that the defect is in the labels rather than in scale or RL, since a 27B online-RL policy should already absorb noisy recovery targets if label certification were unnecessary. LLaRA tests that transition-level equivalence is doing work beyond generic self-supervised supervision expansion. The discard-only ablation is the key control: it holds certification constant while removing repair, so any gap between it and full RECFIL is attributable specifically to retained recovery coverage rather than to equivalence checking itself. The no-closure ablation holds the refinement constant while removing the bounded-horizon expansion of the LTS, so any gap is attributable to querying off-trajectory error actions rather than to the refinement procedure. Recovery closure rate under the injected error distribution is the right primary metric because it measures the exact invariant RECFIL certifies — goal-predicate preservation and bisimulation-class membership at every step — whereas task success conflates recovery validity with base policy competence and can improve for reasons unrelated to label quality. A uniform gain in success with no closure-rate separation would therefore not support the claim. The RoboSuite contact-rich probe and the high-fidelity-physics closure measurement are included because the load-bearing assumption — that simulator-level bisimulation coincides with task-semantic equivalence — is exactly what fails under contact-rich aliasing; if the certified set is only simulator-equivalent, the closure rate on high-fidelity rollouts is where that shows up.

### Expected outcome and causal chain

**vs. Datum-4B** — On a case where an error substitution shifts the trajectory into a state whose continuation still reaches the goal but through a different action semantics, the baseline produces a recovery label that teaches the policy an unintended shortcut, because its augmentation pipeline applies substitutions with no admissibility check. Our method instead discards or re-injects that candidate only at steps where the refinement partition places the states in the same bisimulation class, so the admitted label preserves the script's action semantics. We expect a noticeable closure-rate gap concentrated on error types that cross bisimulation boundaries, with near-parity on errors confined within a class.

**vs. PEAR-27B** — On a LIBERO task where the 27B online-RL policy must recover from a mid-episode perturbation, the baseline produces inconsistent recovery behavior because RL absorbs noisy recovery targets as reward signal rather than rejecting them as invalid supervision. Our method instead corrects the supervision at the source, so the 4B policy is trained only on trajectories certified equivalent to their parent script under goal-preserving bisimulation. We expect RECFIL to narrow the closure-rate gap to PEAR-27B substantially while retaining the roughly 1/880 compute advantage, with the gap closing fastest on perturbation types that Datum's augmentation actually covers.

**vs. LLaRA** — On a case where LLaRA's auxiliary tasks expand supervision by re-describing the same trajectory in conversation form, the baseline produces broader instruction coverage but no guarantee that recovery labels stay semantically tied to the script, because its self-supervised tasks carry no transition-level equivalence condition. Our method instead admits an augmentation only when the greatest-fixpoint relation R certifies goal-predicate preservation and stepwise bisimulation. We expect LLaRA to match RECFIL on nominal-task success while trailing clearly on recovery closure, isolating the equivalence condition as the source of the difference rather than supervision volume.

**On the aliasing probe (RoboSuite contact-rich, high-fidelity closure)** — On a contact-rich task where two simulator states are bisimilar but their real continuations diverge, the baseline (unfiltered Datum-4B) admits the same labels as RECFIL, so the two should agree on simulator closure; the separation, if the load-bearing assumption holds, appears on high-fidelity-physics closure. If RECFIL's simulator closure rate is high while its high-fidelity closure rate is not, the certified set is simulator-equivalent only and the semantic-equivalence claim does not transfer; we report both numbers rather than only the simulator one.

### What would falsify this idea

If RECFIL's closure-rate gain over Datum-4B is uniform across all error types rather than concentrated on perturbations that cross bisimulation boundaries, then the equivalence check is not the causal mechanism and the claim fails. Likewise, if the discard-only ablation matches full RECFIL, repair contributes nothing and the design's justification for retaining recovery coverage is wrong; and if the no-closure ablation matches full RECFIL, the bounded-horizon expansion of the LTS is doing no work.

## References

1. Datum: A Simple yet Surprisingly Strong Baseline for Native Robot-Use Agents
