# Edit-Certified Scene Programs: Constraint-Satisfaction Re-Certification of Object Identity and Physical Parameters under Scene Edits

## Motivation

Editable world models such as Mundo recover a scene program once from context views — object layout, identities, and physical properties are fitted by a vision-language agent and then frozen — so any subsequent object substitution or force change is executed against a coarse geometric proxy whose identities and parameters were never re-validated against the new configuration. Because every ancestor in this line (Mundo, EnerVerse, DreMa) treats the recovered scene state as a one-shot snapshot, edits can silently violate layout-contact constraints and produce physically inconsistent rollouts that a video model then faithfully renders. The structural gap is not a missing verifier but the absence of an edit-invariant representation: nothing carries identity and physical parameters across an edit, so there is no object against which a constraint could be re-checked.

## Key Insight

If object identity and physical parameters are stored as a certificate that is re-derived by solving the contact graph under edited parameters rather than copied from the pre-edit fit, then an edit is admissible exactly when a fixed-point of the constraint system exists — making physical consistency under editing a solvability property of a persistent constraint graph rather than a property of any single recovered snapshot.

## Method

**What it is.** We introduce ECP (Edit-Certified Programs), a scene-program representation in which every program element carries a *persistent certificate* — a tuple (identity key, parameter interval, contact-edge set) — that is re-solved, not inherited, whenever the program is edited. Inputs: a Mundo-style scene program (layout + coarse geometric proxy + fitted physical parameters) and an edit operator (object substitution, mass/friction change, force change). Outputs: either a certified program (all certificates re-satisfied under the edited parameters) or a minimal infeasibility witness naming the violated contact edges.

**Load-bearing assumption (stated explicitly).** ECP assumes that a certificate is edit-invariant: that the contact-constraint system has a fixed point under the edited parameters exactly when object identity and physical parameters are preserved. This equivalence is not assumed to hold unconditionally. It holds only when the feasible parameter set is *identifiable* — i.e., uniquely determined up to tolerance by the observed contact constraints. When the feasible set is non-identifiable (e.g., identical-topology objects, friction–mass trade-offs), the fixed point can exist for a physically consistent but semantically wrong parameter set. ECP therefore treats identifiability as a precondition for certification: a certificate whose feasible interval is not a singleton up to tolerance is marked UNVERIFIED and abstains from certification rather than certifying a non-identifiable scene.

**How it works.**

```pseudocode
# Phase 1: certificate extraction from the base program
for each element e in program.elements:
    id_key[e]  = (shape_signature[e], topology_hash[e])   # edit-invariant identity
    param[e]   = interval_fit(e, delta=0.05)              # interval, not point estimate
    edges[e]   = contact_graph.incident(e)                 # recovered contact edges

# Phase 2: apply edit operator T (substitute object / change force / change params)
program' = T(program)

# Phase 3: re-certification pass (the core operation)
repeat up to K=8 rounds:
    G = build_contact_graph(program')            # nodes=elements, edges=contacts
    for each node n in G:
        # identity re-binding: match n to a certificate by id_key, NOT by position
        cert[n] = nearest_certificate(id_key[n]) # exact match required; else flag NEW
    S = solve_constraint_system(G, cert, tol=1e-3)
    # constraints: non-penetration, static equilibrium, friction cone, reachability
    if S.feasible:
        # identifiability check: feasible interval must be a singleton up to tol
        if not is_identifiable(S.param_interval, tol=1e-3):
            cert[n].status = UNVERIFIED
            break
        for each n: cert[n].param = S.param_interval[n]   # tighten interval
        break
    else:
        witness = S.minimal_unsat_core()          # smallest violated edge set
        program' = repair(program', witness)      # re-fit only witness elements
return CertifiedProgram(program', cert) if S.feasible and all cert[n].status == CERTIFIED else InfeasibilityWitness(witness) or UnverifiedCertificate(cert)
```

Executing a certified program then proceeds exactly as in Mundo: the proxy is simulated under the certified parameters and rendered as proxy frames guiding the video model. The certificate is what the video model is conditioned on, so an uncertified edit cannot reach rendering.

**Why this design.** We chose an *interval* parameter fit over Mundo's point-estimate fit because a point estimate cannot express whether an edit leaves the contact graph solvable, accepting the cost that intervals widen under sparse context views and trigger more repair rounds. We chose *exact id_key matching* over nearest-neighbor descriptor matching because retrieval-style matching is precisely the operation that lets an edited object silently inherit an incompatible parameter set, accepting the cost that genuinely novel objects are flagged NEW and must be fitted from scratch. We chose a *minimal unsat core* to drive repair rather than re-fitting the whole program, because whole-program re-fitting destroys the certificates of untouched elements and reintroduces the one-shot-snapshot failure, accepting the cost that the core computation is combinatorial on dense contact graphs. We chose a *fixed-point loop with K=8* over a single verification pass because a repair can change contacts that invalidate earlier certificates, accepting the cost of bounded rather than exhaustive convergence. We added the *identifiability check* because a feasible fixed point alone does not guarantee that the recovered parameters are uniquely determined by the contact constraints; without it, the certificate could certify a physically consistent but semantically wrong scene. A domain expert would not describe this as Mundo plus a verifier: Mundo is a one-shot recovery pipeline, whereas ECP's load-bearing object is a certificate that is a function of the edited contact graph, so the representation itself changes, not just the post-hoc check.

**Why it measures what we claim.** The quantity `S.feasible` measures *edit-invariance of the scene representation* because the assumption that a certificate is edit-invariant is equivalent to the contact constraint system having a fixed point under the edited parameters — i.e., identity and physics are preserved exactly when the edited configuration is physically realizable; this assumption fails when the edit changes contact topology in a way the interval fit cannot absorb (e.g., substituting an object whose support polygon no longer intersects the table), in which case `S.feasible` reflects geometric infeasibility of the proxy rather than a genuine identity mismatch. The quantity `id_key` match measures *object identity persistence* because the assumption is that shape signature plus contact topology hash is a sufficient statistic for identity across edits; this fails when two distinct objects share topology (two identical mugs), in which case the match reflects geometric coincidence rather than semantic identity. The quantity `witness` (minimal unsat core) measures *which edit caused inconsistency* because the assumption is that the smallest violated edge set is causally responsible; this fails under coupled constraints where removing one edge unmasks a second violation, in which case the witness reflects the first-order violation rather than the root cause. The quantity `is_identifiable` measures *whether the certificate is uniquely determined by the contact constraints* because the assumption is that a singleton feasible interval up to tolerance implies the parameter set is identifiable; this fails when the contact graph provides fewer independent constraints than parameters (e.g., friction–mass trade-off), in which case `is_identifiable` reflects the rank of the constraint Jacobian rather than semantic correctness.

## Contribution

(1) A persistent identity-and-constraint certificate representation for editable scene programs, in which object identity and physical parameters are re-derived by solving the contact graph under edited parameters rather than copied from the pre-edit fit. (2) A re-certification pass that returns either a certified program or a minimal infeasibility witness, turning physical consistency under editing into a solvability property of a constraint system. (3) A design principle: admissible edits are exactly those for which the certificate system has a fixed point, which separates edit-invariance from reconstruction accuracy.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Mundo scene-editing benchmarks (object substitution, mass/friction/force edits) | Directly exercises the edit operators ECP certifies. |
| Dataset | Synthetic parametric block-stacking suite with analytically known feasibility (closed-form equilibrium) | Provides ground-truth validity labels for calibration. |
| Primary metric | Edit-validity rate: fraction of edits yielding certified programs | Directly measures edit-invariance, not rendering fidelity. |
| Secondary metric | Identifiability rate: fraction of certified programs whose feasible interval is a singleton up to tol=1e-3 | Measures whether certificates are uniquely determined. |
| Secondary metric | Proxy-vs-true contact penetration rate on held-out set | Bounds the proxy-faithfulness assumption. |
| Baseline | Mundo one-shot recovery pipeline | Tests whether persistent certificates beat snapshot re-fitting. |
| Baseline | Mundo + post-hoc feasibility verifier | Tests whether re-solved certificates beat a single check. |
| Baseline | Nearest-neighbor descriptor matching (no id_key) | Tests whether exact identity re-binding prevents silent inheritance. |
| Ablation-of-ours | ECP with point-estimate fit instead of interval fit | Isolates the interval-fit contribution to certification. |
| Ablation-of-ours | ECP without identifiability check (certify all feasible fixed points) | Isolates the identifiability precondition. |

### Why this setup validates the claim

The central claim is that a persistent, re-solved certificate makes scene programs edit-invariant, so an edited program is either certified realizable or accompanied by a minimal witness. The metric — edit-validity rate — is the right one because it counts exactly the events the claim predicts (certified edits) rather than proxy rendering quality, which could look good even when physics is silently violated. Mundo one-shot tests the snapshot-failure sub-claim: if re-fitting from scratch each edit is sufficient, ECP gains nothing. Mundo + post-hoc verifier tests the re-solve sub-claim: a single check cannot catch repair-induced contact changes, so ECP's fixed-point loop should diverge from it precisely on chained edits. Nearest-neighbor matching tests the identity sub-claim: descriptor matching should silently inherit incompatible parameters on substituted objects. The point-estimate ablation isolates whether interval width is load-bearing or merely cosmetic. The identifiability ablation tests whether the identifiability precondition is necessary: without it, ECP may certify non-identifiable scenes, inflating edit-validity but producing semantically wrong programs. The synthetic suite provides ground-truth labels to calibrate the edit-validity metric and bound label noise before scaling to real Mundo scenes. The proxy-penetration diagnostic bounds the assumption that proxy feasibility implies physical realizability of the video-model rollout. Together these form a falsifiable design: each baseline targets one mechanism, and the ablations target the representation choices themselves.

### Expected outcome and causal chain

**vs. Mundo one-shot recovery** — On a case where an object is substituted with one of similar appearance but different support geometry, Mundo re-fits from the new context views and produces a program whose proxy is visually plausible but whose static equilibrium is violated at the table contact, because it has no persistent certificate to re-solve. Our method instead re-binds identity by id_key, re-solves the contact system, and either certifies or returns a witness naming the violated support edge. We expect a noticeable edit-validity gap concentrated on substitution edits, with near-parity on pure appearance edits.

**vs. Mundo + post-hoc feasibility verifier** — On a case where a mass change forces a repair that alters a second contact edge, the post-hoc verifier checks the original contact graph once and misses the newly invalidated edge, producing a program that passes the check but fails on execution. Our method's fixed-point loop re-solves after each repair, so the invalidated edge is caught in a later round. We expect the gap to appear on chained/coupled edits and to vanish on single-edge edits.

**vs. Nearest-neighbor descriptor matching** — On a case where two objects share topology (e.g., two mugs), descriptor matching retrieves the wrong certificate and the edited object silently inherits an incompatible friction interval, yielding a program that simulates without apparent error but violates the friction cone. Our method's exact id_key match flags the substituted object as NEW and fits it from scratch. We expect a gap concentrated on same-topology substitutions, with parity on distinct-topology edits.

**vs. ECP without identifiability check** — On a case where friction and mass trade off (e.g., a block on an incline), the un-checked ECP certifies a feasible fixed point with a non-singleton interval, producing a program that is physically consistent but semantically wrong (e.g., wrong friction coefficient). Our method's identifiability check flags the certificate as UNVERIFIED and abstains. We expect the un-checked ECP to show higher edit-validity but lower semantic accuracy on the synthetic suite, while our method maintains both.

### What would falsify this idea

If ECP's edit-validity gain over Mundo one-shot were uniform across all edit types rather than concentrated on substitutions, chained edits, and same-topology cases where the predicted mechanism gaps occur, the certificate would not be doing the causal work we claim. Likewise, if the point-estimate ablation matched ECP's validity rate, interval fitting would be incidental rather than load-bearing; and if the identifiability ablation matched ECP's semantic accuracy, the identifiability precondition would be unnecessary.

## References

1. Mundo: Towards Customizable World Models
