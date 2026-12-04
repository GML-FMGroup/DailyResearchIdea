# Typed Tool-Composition Grammars with Coverage Certificates for Test-Time Program Search in 3D Scene Understanding

## Motivation

Agentic Geometric Perception (E8) shows that an off-the-shelf coding agent given a natural-language task description and a fixed set of geometric-perception tools can synthesize per-sample inference programs that outperform the strongest fixed method on 15 of 12-task comparisons, yet the paper provides no characterization of when the agent's tool-composition space actually contains a correct inference procedure for an unexpected input. The structural root cause is that the agent searches an unconstrained code space whose relationship to the space of valid geometric inference procedures is undefined, so 'the agent failed' and 'no valid procedure exists in the tool set' are observationally indistinguishable; this same gap recurs across 3D scene understanding pipelines (Inst3D-LMM's fixed MCMF+3D-ISR composition, E1; Video-3D LLM's fixed position-aware video encoding, E5/E11; HUSH's fixed SH-basis heads, E4/E9), each of which hard-codes a single inference procedure with no statement of what inputs it covers. Without a formal object that separates coverage failure from search failure, neither the agent's successes nor its failures can be attributed, and tool-set expansion cannot be targeted.

## Key Insight

A typed tool-composition grammar whose production rules carry declared geometric pre/post-conditions turns 'does a valid inference procedure exist for this input' into a decidable type-inhabitation query over a finite rule set, so that the agent's test-time search can be audited against a coverage certificate rather than against an unconstrained code space.

## Method

**What it is.** We introduce TCG-3D (Typed Composition Grammar for 3D scene understanding), which takes as input (i) a tool library of geometric-perception operators (pose estimators, point trackers, depth/normal estimators, segmenters, view synthesizers, as in E8's tool set), (ii) a per-input goal type derived from the natural-language task description and the observed input modality, and (iii) a set of input facts (available modalities, resolution, calibration, scene scale), and outputs a coverage certificate — a finite derivation tree over grammar rules that either inhabits the goal type (a valid procedure exists and is handed to the coding agent as a skeleton) or exhibits a minimal obstruction set (which tool signatures are missing).

**Load-bearing assumption (stated explicitly).** The certificate's central claim is that grammar inhabitation over declared signatures is equivalent to the existence of a valid inference procedure for the input — i.e., a derivation tree witnessing type-inhabitation is a faithful witness of procedural validity, not merely of signature-level composability. This equivalence holds only if each tool's declared pre/post-conditions are sound (every execution satisfying pre produces a result satisfying post) and complete enough that the grammar's production set covers the tool library. It fails when a tool's post-condition is over-claimed (e.g., a monocular depth estimator declared metric but only affine-invariant up to unknown scale/shift, as in MiDaS/Depth Anything) or when a tool's validity domain is input-data-dependent (pose estimators failing on degenerate/low-parallax motion, point trackers drifting under occlusion) and thus not captured by static typed predicates. In that case the certificate reflects signature-level coverage rather than true procedural validity, and an INHABITED status can coexist with invalid concrete executions. We therefore attach to each post-condition a measured conditional-validity estimate and report a calibrated confidence bound on the derivation rather than a bare binary status (Phase 2b below), and we pair certified-coverage rate with downstream task accuracy on the inhabited subset to detect this failure mode empirically.

**How it works.**

```pseudocode
# Phase 1: Signature extraction (once per tool, offline)
for tool t in library:
    sig[t] = (pre[t], post[t], cost[t])   # pre/post are typed geometric predicates
    # e.g. depth_est: pre = {Image, Intrinsics?}, post = {DepthMap(scale=up_to_affine)}
    #      scale_align: pre = {DepthMap(scale=affine), SparseDepth(metric)}, post = {DepthMap(metric)}

# Phase 2: Grammar construction (once per tool set)
G = empty typed grammar
for each pair (t1, t2) with unifiable post[t1] -> pre[t2]:
    add production  t2 o t1 : pre[t1] -> post[t2]   with cost cost[t1]+cost[t2]
add terminal productions for each tool and each input-fact axiom

# Phase 2b: Signature validation (once per tool, offline; probe set of 256 held-out samples per input-fact regime)
for tool t in library:
    for each input-fact regime r in {calibrated, unknown_intrinsics, unknown_scale, sparse_view, panorama}:
        probe_set[r] = 256 held-out samples matching regime r
        n_success = count over probe_set[r] of executions where post[t] holds within tolerance
                   # tolerance: metric depth within 5% relative error; pose within 2 deg / 0.05 scene-scale;
                   # affine depth within 5% after optimal scale/shift fit
        validity[t, r] = n_success / 256          # empirical conditional-validity estimate
        ci_low[t, r]   = Wilson lower bound at 95% confidence on validity[t, r]

# Phase 3: Per-input coverage query (test time, per sample)
facts = observe(input)                      # typed input facts; also identifies regime r
G_in  = restrict(G, facts)                  # prune productions whose pre is unsatisfiable
cert  = inhabitation_search(G_in, goal_type, max_depth=D=6, max_cost=C)
if cert.status == INHABITED:
    skeleton = cert.derivation               # typed program skeleton
    # calibrated validity bound: product of ci_low[t, r] over tools t on the derivation
    cert.validity_bound = prod_{t in derivation} ci_low[t, r]
    program  = coding_agent.refine(skeleton, task_description)   # fill leaves only
    execute(program)
else:
    obstruction = cert.minimal_unsat_core    # which missing signature blocks coverage
    return obstruction                       # do NOT invoke the agent

# Phase 4: Certificate logging
log(cert.status, cert.derivation_or_obstruction, cert.cost_bound, cert.validity_bound, facts)
```

A derivation tree is a *coverage certificate*: every internal node is a grammar production whose pre/post-conditions are checked against the child's post-condition, and every leaf is either an input fact or a tool whose pre-condition is satisfied by the facts. The obstruction set is a minimal set of tool signatures whose addition would make the goal type inhabitable, computed by re-running Phase 3 with each candidate signature added and recording which additions flip the status; to bound cost, candidates are restricted to a curated set of 10 plausible additions (e.g., metric-depth-from-stereo, scale-from-IMU, intrinsics-from-exif, pose-from-planar-homography) rather than the full library, so obstruction computation is 10 re-runs of Phase 3 per uninhabited sample.

**Why this design.** We chose a *typed grammar with declared pre/post-conditions* over an unconstrained code space because the latter (as in Agentic Geometric Perception, E8) cannot distinguish 'no valid procedure exists' from 'the agent failed to find one', accepting the cost that tool authors must annotate signatures and that the grammar only covers procedures expressible as compositions of the annotated tools. We chose *inhabitation search over the grammar* rather than asking the coding agent to enumerate procedures because inhabitation is a finite search with a cost bound and yields a derivation tree that can be audited, accepting the cost that the grammar's depth bound D=6 may exclude deeply nested but valid procedures. We chose to *hand the agent a typed skeleton and restrict it to filling leaves* rather than letting it write free-form code, because this makes the agent's contribution local and checkable against the certificate, accepting the cost that the agent cannot invent new composition structure outside the grammar. We chose *minimal obstruction sets* over a scalar coverage score because a set names which tool signatures to add, accepting the cost that obstruction computation requires re-runs of Phase 3 over the curated candidate set. We chose to *attach a measured conditional-validity estimate to each post-condition* (Phase 2b) rather than assume soundness, because the literature shows over-claimed post-conditions are the norm (affine depth declared metric), accepting the cost that each tool must be probed on 256 held-out samples per input-fact regime and that the certificate reports a calibrated validity bound rather than a bare binary status. An expert would not describe TCG-3D as a variant of Agentic Geometric Perception because E8's agent searches free-form code with no coverage object, whereas TCG-3D's search is confined to derivations of a typed grammar and its output is a certificate or an obstruction, not a program.

**Why this measures what we claim.** *Grammar inhabitation status* measures *whether a valid inference procedure exists in the tool set for this input* because the assumption that each tool's declared pre/post-conditions are sound (every execution satisfying pre produces a result satisfying post) makes each derivation tree a witness of a valid procedure; this assumption fails when a tool's post-condition is over-claimed (e.g., a depth estimator declared metric but only affine), in which case the certificate reflects signature-level coverage rather than true procedural validity — which is why Phase 2b attaches a measured conditional-validity estimate and the certificate reports a calibrated validity bound (product of per-tool Wilson lower bounds) rather than a bare binary status. *Minimal obstruction set* measures *which tool signatures must be added to expand coverage* because the assumption that adding a signature cannot invalidate existing derivations (monotonicity of the grammar under signature addition) makes the flip-set a faithful cause of the status change; this assumption fails when a new signature's pre-condition conflicts with an existing production's post-condition, in which case the obstruction names a signature that does not in fact restore coverage. *Derivation cost bound C* measures *the cheapest valid procedure available*, because the assumption that tool costs are additive along composition makes the derivation cost equal to the procedure cost; this assumption fails when tools share intermediate computation, in which case the cost bound over-estimates the true cost. *Calibrated validity bound* measures *the probability that the derivation's declared post-conditions hold on this input regime* because the assumption that per-tool probe-set validity transfers to the test input's regime makes the product of Wilson lower bounds a conservative estimate; this assumption fails when the test input is out-of-distribution relative to the probe set, in which case the bound reflects probe-set validity rather than test-input validity.

## Contribution

['A typed tool-composition grammar (TCG-3D) for 3D scene understanding in which each tool carries declared geometric pre/post-conditions and each grammar production is a type-checked composition, yielding a finite search space of valid inference procedures rather than an unconstrained code space.', 'A coverage-certificate mechanism that, per input, either returns a typed derivation skeleton for the coding agent to refine or returns a minimal obstruction set of missing tool signatures, making coverage failure and search failure observationally distinguishable.', "An empirical design principle: restricting the coding agent to leaf-filling within a certified skeleton localizes the agent's contribution to a checkable surface, so agent errors and coverage gaps can be attributed separately."]

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Geometric-perception task suite spanning pose, tracking, view synthesis (E8's 12 tasks), partitioned into five input-fact regimes: calibrated, unknown_intrinsics, unknown_scale, sparse_view, panorama | Matches E8's 12-task spread and stresses tool coverage per regime. |
| Primary metric | Certified-coverage rate (fraction of inputs with INHABITED certificate) | Directly measures the claim: existence of a valid procedure. |
| Secondary metric | Downstream task accuracy on the inhabited subset (pose error, tracking error, view-synthesis PSNR) | Detects over-claimed post-conditions: certificate status vs. true validity. |
| Secondary metric | Calibrated validity bound vs. observed success rate on inhabited subset (reliability diagram, ECE) | Tests whether Phase 2b validity estimates track true procedural validity. |
| Baseline | Agentic Geometric Perception (E8) | Free-form agent search, no coverage object. |
| Baseline | Fixed feed-forward/optimization pipeline | No adaptation to per-input evidence or modality. |
| Baseline | Ablation: TCG-3D without obstruction sets | Tests whether obstruction sets, not just certificates, drive gains. |
| Baseline | Ablation: TCG-3D with binary soundness (no Phase 2b validity estimates) | Tests whether calibrated validity bounds, not just binary certificates, detect over-claimed post-conditions. |

### Why this setup validates the claim

The central claim is that confining procedure search to a typed grammar yields an auditable certificate of whether a valid inference procedure exists, and that this distinguishes genuine coverage gaps from agent search failures. The dataset and task spread from E8 are the right stress test because they mix modalities and evidence sources, so per-input tool coverage genuinely varies — a uniform benchmark would not separate certificate status from raw accuracy. The primary metric, certified-coverage rate, is the right detector because it is exactly the quantity the grammar defines: an input either inhabits the goal type or yields a minimal obstruction, and neither outcome is available to a free-form agent. The secondary metric, downstream task accuracy on the inhabited subset, is the right detector for the load-bearing assumption because it directly tests whether an INHABITED certificate corresponds to a valid concrete execution: if over-claimed post-conditions are common, inhabited inputs will show accuracy drops that the binary certificate hides, and the calibrated validity bound (product of per-tool Wilson lower bounds from Phase 2b) should track those drops in a reliability diagram. E8's agent is the key baseline because it tests the sub-claim that free-form search cannot tell 'no procedure exists' from 'agent failed'; the fixed pipeline tests the sub-claim that per-input evidence restriction matters; the no-obstruction ablation tests whether naming missing signatures — not merely producing certificates — is what converts coverage gaps into actionable additions; the binary-soundness ablation tests whether calibrated validity estimates, not just binary certificates, are what detect over-claimed post-conditions. Together these form a falsifiable test: if certificates add nothing over agent success/failure, or if calibrated validity bounds do not track downstream accuracy on inhabited inputs, the coverage claim collapses.

### Expected outcome and causal chain

**vs. Agentic Geometric Perception (E8)** — On a case where the input is a monocular video with unknown intrinsics and the task requires metric depth plus pose, the baseline's coding agent writes free-form code, fails to compose a scale-alignment step, and returns a plausible-looking but unverifiable program, because it has no object that distinguishes 'no valid composition exists' from 'my search missed one.' Our method instead searches the restricted grammar, finds the derivation depth_est → scale_align → pose_est inhabits the goal type, and hands the agent a typed skeleton with only leaves to fill, because the certificate witnesses the composition. We expect a noticeable gap in certified-coverage rate on the unknown-intrinsics and unknown-scale subsets, with near-parity on well-calibrated subsets where the agent's free-form search already succeeds.

**vs. Fixed feed-forward/optimization pipeline** — On a case where the input modality shifts (e.g., a panorama or a sparse-view capture) and the fixed pipeline's assumed evidence source is absent, the baseline applies its pre-designed inference procedure and degrades silently, because its procedure was chosen in advance and cannot adapt to per-input facts. Our method instead restricts the grammar to facts observed for that input, prunes productions whose pre-conditions are unsatisfiable, and either finds an alternative derivation or returns an obstruction naming the missing signature. We expect the fixed pipeline to show a sharp accuracy drop on the modality-shift subset while our method holds certified coverage, with the gap concentrated exactly where the fixed procedure's pre-conditions are unmet.

**vs. TCG-3D without obstruction sets** — On a case where the goal type is uninhabitable, the ablation returns only a failed status with no diagnostic, so a downstream tool author learns nothing about which signature to add, because it skips the re-runs that compute the minimal unsat core. Our method instead returns a minimal obstruction set whose addition flips the status to inhabited, verified by re-running Phase 3. We expect the ablation to match our certified-coverage rate on inhabited inputs but to provide no actionable signal on uninhabited ones, so the observable difference is concentrated on the uninhabited subset and on how often an added signature actually restores coverage.

**vs. TCG-3D with binary soundness (no Phase 2b validity estimates)** — On a case where a tool over-claims its post-condition (e.g., depth_est declared metric but only affine-invariant), the binary-soundness ablation returns INHABITED with no indication that the concrete execution is invalid, because it assumes signature soundness. Our method instead reports a calibrated validity bound (product of per-tool Wilson lower bounds from Phase 2b) that is low on the unknown-scale regime, and the reliability diagram shows this bound tracking the observed downstream accuracy drop on inhabited inputs. We expect the binary-soundness ablation to show a larger gap between certified-coverage rate and downstream accuracy on inhabited inputs, and our calibrated validity bound to achieve lower ECE against observed success rate, with the difference concentrated on the unknown-scale and unknown-intrinsics regimes where over-claimed post-conditions are most likely.

### What would falsify this idea

If our certified-coverage rate tracks E8's free-form agent success rate uniformly across subsets — including the unknown-scale and modality-shift subsets where the agent's mechanism gap should bite — then the certificate adds no discriminative information and the central claim that grammar inhabitation measures procedural existence is wrong. Likewise, if obstruction sets fail to restore coverage more often than chance when their named signatures are added, the monotonicity assumption underlying the obstruction claim is falsified; and if the calibrated validity bound from Phase 2b does not track downstream accuracy on inhabited inputs (high ECE, no improvement over binary soundness), then the load-bearing assumption that signature-level coverage can be made to reflect procedural validity is falsified.

## References

1. Agentic Geometric Perception
