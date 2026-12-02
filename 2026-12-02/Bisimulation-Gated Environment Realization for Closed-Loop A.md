# Bisimulation-Gated Environment Realization for Closed-Loop Agent Post-Training

## Motivation

EnvOpt's closed loop assumes that the behavior patterns exposed by its traceable behavioral map are faithfully re-instantiated as executable training environments, but this coherence is never checked—the loop proceeds on an implicit assumption that intent, executable realization, and realized learning outcome stay connected. The abstract itself concedes that even a capable agent 'frequently loses this connection, showing an incomplete understanding of model behavior, unfaithful implementation of intended environments, and ineffective use of feedback across iterations.' Structurally this fails because the behavioral map and the environment generator are two independently parameterized artifacts with no shared semantic contract: nothing forces the environment to preserve the distribution the map describes, so target-conditioned context refinement can compound drift across iterations rather than correct it.

## Key Insight

A distributional bisimulation relation between the behavioral map and the realized executable environment is a checkable closure certificate that binds intent to execution, because it is the unique equivalence that makes behavior-preservation a decidable property of the map-environment pair rather than an assumption about the generator.

## Method

**What it is.** BEC (Bisimulation-gated Environment Closure) wraps EnvOpt's iteration with a certified gate. Inputs: the current traceable behavioral map M (a labeled set of recurring behavior patterns with empirical transition statistics), a candidate executable environment E produced by iterative environment construction, and a divergence budget ε. Outputs: a pass/fail certificate C(M,E) and, on pass, the environment handed to target-conditioned context refinement; on fail, a divergence-attribution report routed back to environment construction.

**How it works.**

```pseudocode
# BEC iteration k
1. M_k  <- behavioral_map(traces of model pi_k)          # patterns + transition stats
2. E_k  <- iterative_env_construction(targets(M_k))      # candidate executable env
3. Partition the pattern space into observation classes
     O = cluster(M_k.patterns, metric=behavior_signature, k=K)  # K fixed per task
     # Partition-sensitivity check: also build O' = cluster(..., k=K+1)
     # and O'' = cluster(..., k=K-1) for robustness certification
4. For each observation class o in O (and O', O''):
     p_map(o)  <- empirical distribution over next-class labels from M_k
     p_env(o)  <- estimate by rolling out the realized env E_k with
                  N_roll = 500 replay probes seeded from o
     D(o) <- total_variation(p_map(o), p_env(o))
5. D_max <- max over o of D(o)
   D_agg <- sum_o (visit_freq(o) * D(o))   # aggregate drift metric
6. if D_max <= eps AND D_agg <= eps_agg AND
      (D_max(O') <= eps AND D_max(O'') <= eps):   # eps = 0.05, eps_agg = 0.10
       issue certificate C(M_k, E_k) = PASS with witness pairs
       hand E_k to target_conditioned_context_refinement
   else:
       issue C = FAIL with {o* : argmax D(o), D_max, D_agg}
       for each failing class o*, compute the minimal transition
       support S(o*) in M_k that E_k does not realize
       return S(o*) to iterative_env_construction as a repair target
       (max 3 repair rounds per iteration; else flag for human review)
7. pi_{k+1} <- post-train on certified E_k; k <- k+1
```

The gate is a simulation-relation check restricted to the observation classes of the behavioral map: two states are bisimilar iff their next-class distributions match within TV budget ε under all replay probes. The certificate stores the witness pairs that passed, making each iteration's closure auditable. The partition-sensitivity check (step 3 and step 6) certifies that closure holds across a refinement of the partition (K and K+1, K-1), so the certificate attests robustness to cluster coarseness rather than to one arbitrary K.

**Why this design.** We chose a distributional bisimulation check over a pointwise trace-matching check because the behavioral map is a statistical summary, not a single trajectory, so exact trace equality would reject every environment that is behaviorally equivalent but stochastically different—accepting the cost that the gate needs N_roll replay probes per class and can miss rare-but-critical transitions that fall below the probe budget. We chose to route failures as minimal transition-support repair targets rather than rejecting the whole environment because EnvOpt's iterative construction already localizes where realization is unfaithful, and a whole-environment rejection would discard correct portions—accepting the cost of up to 3 repair rounds and a small amount of extra construction compute per iteration. We chose a fixed ε=0.05 TV budget rather than a learned tolerance because a fixed budget makes the certificate comparable across iterations and auditable by a third party, accepting the cost that it may be too tight for high-variance tasks and too loose for low-variance ones. We added a partition-sensitivity check across K, K+1, K-1 because the sufficiency of observation classes is a load-bearing assumption: if the gate certifies only relative to one arbitrary clustering, it may pass environments that are bisimilar under a coarse partition but semantically different under a finer one. A domain expert would not describe this as a variant of EnvOpt: EnvOpt's iterative construction is a generator-side faithfulness effort with no external check, whereas BEC is a verifier that sits between construction and refinement and can block refinement entirely—the mechanism is a gate, not a generation heuristic, and it is also not a variant of standard bisimulation minimization because it operates between a statistical map and an executable environment rather than between two MDPs.

**Why it measures what we claim.** Total-variation distance D(o) between the map's next-class distribution and the environment's replayed next-class distribution measures intent-to-execution fidelity because the assumption is that the behavioral map's observation classes are a sufficient statistic for the training intent—that is, if two environments induce the same next-class distribution for every class, they are interchangeable for the purpose of post-training the target model; this assumption fails when the map's clustering collapses behaviorally distinct transitions into one class, in which case D(o) reflects cluster coarseness rather than realization error. The partition-sensitivity check (certifying only if D_max stays below ε across K, K+1, K-1) empirically tests this sufficiency assumption on the target tasks: if the certificate passes at multiple granularities, the classes are not merely an artifact of one K. The maximum over classes D_max measures worst-case closure because the assumption is that a single failing class is sufficient to corrupt training via the refinement loop; this fails when failures are distributed thinly across many classes each below ε, in which case D_max understates aggregate drift and the certificate passes a jointly unfaithful environment. To detect this failure mode, we add D_agg = sum_o visit_freq(o) * D(o), the class-visitation-weighted sum of per-class divergences, and require D_agg <= eps_agg = 0.10 for certification. The repair-target support S(o*) measures the actionable locus of unfaithfulness because the assumption is that the missing transition support in the map is what the environment generator failed to realize; this fails when the environment realizes the transitions but with wrong reward or termination semantics, in which case S(o*) names a transition that is present and the repair target is misleading.

## Contribution

(1) A closure-certificate mechanism, BEC, that converts EnvOpt's implicit intent-execution coherence assumption into a checkable distributional bisimulation gate between the behavioral map and the realized executable environment, with witness storage for auditability. (2) A failure-attribution procedure that maps a failed certificate to a minimal transition-support repair target fed back into iterative environment construction, turning gate failures into localized repair signals rather than whole-environment rejection. (3) An empirical design finding on how the divergence budget ε trades off environment acceptance rate against post-training gain across closed-loop iterations, characterizing where the gate is binding.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Tool-use agent post-training tasks with executable envs | Matches EnvOpt's recursive self-improvement setting |
| Primary metric | Post-training gain on held-out tasks per certified iteration | Directly measures whether closure predicts learning |
| Baseline | EnvOpt (ungated iterative construction) | Tests whether the gate adds value over generator-only faithfulness |
| Baseline | Pointwise trace-matching gate | Tests distributional bisimulation vs exact-trace rejection |
| Baseline | Whole-environment rejection gate | Tests repair-target routing vs discard-and-retry |
| Baseline | Naive regenerate-and-retry (no gate, extra compute) | Tests whether gate's mechanism is reducible to extra compute |
| Ablation-of-ours | BEC with ε=0 (no tolerance) | Isolates the role of the TV budget |
| Ablation-of-ours | BEC without partition-sensitivity check (fixed K only) | Isolates the role of robustness to cluster coarseness |
| Ablation-of-ours | BEC without D_agg (D_max only) | Isolates detection of thinly distributed failures |

### Why this setup validates the claim

The central claim is that a distributional bisimulation gate between environment construction and context refinement prevents unfaithful environments from corrupting post-training, and that routing failures as minimal transition-support repair targets recovers more usable iterations than whole-environment rejection. The dataset choice matters because the claim is about intent-to-execution fidelity in executable environments, so we need tasks where the behavioral map is a genuine statistical summary of model behavior and where construction can plausibly fail. The primary metric — held-out post-training gain per certified iteration — is the right detector because the predicted effect is not raw training speed but the avoidance of corrupted iterations: an ungated baseline may show higher variance and occasional large drops, while BEC should show fewer corrupted iterations and a tighter gain distribution concentrated where the predicted failure mode occurs. EnvOpt tests whether any external check is needed at all; the pointwise trace-matching gate tests whether our distributional relaxation is what makes the gate usable rather than reject-everything; the whole-environment rejection gate tests whether repair-target routing is the load-bearing mechanism; the naive regenerate-and-retry baseline tests whether the gate's benefit is merely from extra compute (it gets the same number of construction attempts as BEC's repair rounds but no gate). The ε=0 ablation isolates whether the TV budget is doing real work or whether any bisimulation check suffices. The partition-sensitivity ablation tests whether certifying across K, K+1, K-1 is necessary to avoid passing environments that are bisimilar only under a coarse partition. The D_agg ablation tests whether the aggregate-drift metric catches thinly distributed failures that D_max misses. Together these form a falsifiable test: if BEC's advantage is uniform across subsets rather than concentrated on iterations where construction is unfaithful, the causal story is wrong.

### Expected outcome and causal chain

**vs. EnvOpt (ungated)** — On a case where iterative construction produces an environment that realizes the behavioral map's frequent transitions but drops a rare branching pattern, EnvOpt passes it directly to context refinement because it has no external check, so post-training optimizes against a systematically truncated transition support and the resulting policy loses the rare-branch behavior. Our method instead computes D(o) per observation class, detects the elevated divergence on the class containing the rare branch, and blocks refinement until construction repairs that support. We expect a noticeable held-out gain gap on tasks with rare-but-critical branches and near-parity on tasks with homogeneous transition structure.

**vs. Pointwise trace-matching gate** — On a case where the environment is behaviorally equivalent to the map but stochastically different (same next-class distribution, different sample paths), the trace-matching baseline rejects nearly every candidate because exact trace equality almost never holds for a statistical map, so it stalls construction in repair loops and burns the iteration budget. Our method instead accepts on distributional agreement within ε, so it issues a PASS with witness pairs and proceeds to refinement. We expect the trace-matching baseline to show far fewer certified iterations and lower cumulative gain, while BEC's certification rate tracks construction quality rather than collapsing.

**vs. Whole-environment rejection gate** — On a case where construction is faithful for most observation classes but unfaithful for one, the whole-environment baseline rejects the entire environment and discards the correct portions, forcing construction to regenerate from scratch and often reintroducing the same defect. Our method instead routes only the minimal missing transition support S(o*) back as a repair target, preserving correct portions. We expect BEC to reach a certified environment in fewer construction rounds and to show a higher fraction of iterations with positive post-training gain, with the gap largest on tasks where unfaithfulness is localized rather than global.

**vs. Naive regenerate-and-retry (no gate, extra compute)** — On a case where construction is unfaithful, the naive baseline regenerates the environment up to 3 times (matching BEC's repair-round budget) but has no criterion to select among candidates, so it may pick an unfaithful environment by chance or by construction heuristics. Our method uses the certificate to select only environments that pass the gate, so the extra compute is directed by a closure check. We expect BEC to outperform the naive baseline on tasks where unfaithfulness is common, with the gap shrinking when construction is already faithful (both methods pass the first candidate).

### What would falsify this idea

If BEC's post-training gain advantage over EnvOpt is uniform across all task subsets rather than concentrated on iterations and tasks where construction is demonstrably unfaithful (high D_max pre-gate), then the gate is not preventing corruption and the central causal claim is wrong. Likewise, if the ε=0 ablation matches BEC's performance, the distributional tolerance is not load-bearing and the design rationale collapses; if the partition-sensitivity ablation matches full BEC, the robustness check is unnecessary; if the D_agg ablation matches full BEC, the aggregate-drift metric is not needed.

## References

1. EnvOpt: Closed-Loop Environment Optimization for Agent Post-Training
