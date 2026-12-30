# Invariant-Checked Pixel Programming for Physics-Consistent Video Generation

## Motivation

Physics-aware video generators such as PixelWorld, WISA, Force Prompting, and PhysCtrl improve physical plausibility only through conditioning, training data, or post hoc benchmark scoring; none establishes a runtime-verifiable relation between the dynamics model and the emitted pixels. PixelWorld removes external simulators and renderers by trusting LLM-written code to compute both scene dynamics and RGB frames, so physical adherence is asserted by code competence rather than enforced. The structural failure is that the dynamics state and rendered pixels are never jointly checked before output, allowing latent physical violations to pass silently.

## Key Insight

A video is physically admissible only when its executed program's intermediate 3D state and emitted pixels jointly satisfy symbolic contact, friction, and energy invariants, so violations can be localized to exact code lines and repaired rather than merely scored after generation.

## Method

**What it is.** Invariant-Checked Pixel Programming (ICPP) takes a text prompt and optional initial image, produces a Python program whose execution emits RGB frames, and returns the program and frames only after every proposed frame passes a joint state–pixel invariant check. The checker consumes the program's intermediate 3D state trace and the emitted RGB frames, returning structured violation records that the LLM uses to repair the code.

**Load-bearing assumption (stated explicitly).** ICPP's checker reads only the trace fields the program itself supplies (declared `contact_pairs`, per-contact `f_t`/`f_n`/`mu`, scalar `work_in`, object identities). The method therefore assumes that this self-declared trace is a faithful and complete description of the physical interaction. If the LLM omits a contact pair, emits heuristic forces, or sets `work_in` to the observed energy gain, the checker will report no violation while the underlying physics is wrong — the gate would be self-certifying. ICPP does not eliminate this assumption; it bounds it by (i) recomputing the checker's inputs from the trace's geometry and an externally specified force model wherever the trace carries enough data, (ii) flagging trace fields that cannot be recomputed as `unverified_fields`, and (iii) reporting checker sensitivity/specificity on injected violations and the correlation of pass rate with an independent VideoPhy-style judge, so the assumption's failure modes are measured rather than hidden.

**How it works.**
```python
# ICPP repair loop
def icpp_generate(prompt, init_image=None, max_rounds=6):
    program = LLM.write_program(prompt, init_image,
                                require_trace=True,
                                trace_schema=TRACE_SCHEMA)  # see below
    for round in range(max_rounds):
        frames, trace = execute_with_trace(program)   # trace: per-frame 3D state
        tracked = track_pixels(frames, trace)          # 2D/3D correspondences
        violations, unverified = check_invariants(trace, frames, tracked)
        if not violations:
            return program, frames, unverified  # unverified fields listed
        prompt_patch = format_violations(violations)   # line numbers + residuals
        program = LLM.repair(program, prompt_patch)
    return program, frames, unverified  # flagged as unverified

# Trace schema the program must emit per frame t:
#   objects: {id, vertices (N x 3), faces, pose (R,t), material}
#   contacts: [{id, a, b, point, normal, f_n, f_t, mu}]   # declared
#   work_in: scalar, external_forces: [{obj, F (3,), applied_at}]
#   contact_pairs: [(a,b)]                                # declared

# Invariant checker (symbolic, deterministic)
def check_invariants(trace, frames, tracked):
    V, U = [], []
    for t in range(len(trace)-1):
        # 1. Contact/penetration: recompute signed distance from geometry,
        #    then cross-check against declared contact_pairs.
        geom_pairs = proximity_pairs(trace[t], radius=0.05)  # from vertices
        declared = set(trace[t].contact_pairs)
        for (a,b) in geom_pairs | declared:
            d = signed_distance_mesh(trace[t][a], trace[t][b])  # mesh-based
            if d < -eps_pen:
                V.append(Violation('penetration', t, a, b, d))
            if (a,b) in geom_pairs and (a,b) not in declared:
                V.append(Violation('undeclared_contact', t, a, b, d))
        # 2. Friction cone: recompute f_t, f_n from external_forces + contact
        #    normal; if forces absent, fall back to declared and mark unverified.
        for c in trace[t].contacts:
            if trace[t].external_forces:
                f_n, f_t = decompose_force(trace[t], c)
            else:
                f_n, f_t = c.f_n, c.f_t
                U.append(('friction', t, c.id))
            if f_t > c.mu * f_n + eps_fric:
                V.append(Violation('friction', t, c.id, f_t - c.mu*f_n))
        # 3. Energy consistency: recompute work_in from external_forces when
        #    present; otherwise use declared scalar and mark unverified.
        E0, E1 = energy(trace[t]), energy(trace[t+1])
        if trace[t].external_forces:
            W = sum(F . dx for F, dx in work_terms(trace[t], trace[t+1]))
        else:
            W = trace[t].work_in
            U.append(('energy', t))
        if E1 - E0 > W + eps_energy:
            V.append(Violation('energy', t, E1 - E0 - W))
        # 4. State-pixel coupling: mask-aware, confidence-weighted.
        for obj in trace[t].objects:
            mask = tracked.mask(obj, t)          # from program object ids
            if mask.visible_fraction < 0.5:
                U.append(('state_pixel', t, obj.id, 'occluded'))
                continue
            pix_disp = tracked.displacement(obj, t, mask=mask)
            proj_disp = project(trace[t+1][obj]) - project(trace[t][obj])
            if norm(pix_disp - proj_disp) > tau_pix:
                V.append(Violation('state_pixel_mismatch', t, obj.id,
                                   norm(pix_disp - proj_disp)))
    return V, U
```
Thresholds `eps_pen=1e-3`, `eps_fric=1e-3`, `eps_energy=1e-2` relative to frame energy, and `tau_pix=2.0` pixels are set per resolution. Violations carry line numbers from the executed AST so the repair prompt points at the responsible code. `unverified` records are returned alongside the program so that pass rate can be reported both with and without unverified fields.

**Why this design.** We chose a deterministic symbolic checker over a learned physics critic because the motivation requires an enforceable constraint, not another learned score that can itself be wrong; the cost is that the checker only covers invariants expressible in closed form (contact, friction cone, energy bookkeeping, projection consistency), so phenomena like fluid turbulence or soft-body deformation are out of scope. We chose to require the LLM to emit an explicit 3D state trace alongside pixels rather than infer state from frames, because state–pixel coupling is the exact gap PixelWorld leaves unverified; the cost is extra program structure and a stricter code contract. We chose line-localized violation records over scalar rewards because repair requires knowing which code line caused the violation; the cost is that the checker must maintain AST-to-state provenance. Relative to PixelWorld, which is training-free LLM pixel programming, ICPP is not a variant of it: PixelWorld trusts the emitted frames, whereas ICPP adds a runtime, executable invariant gate that can reject and localize violations before output. Relative to WISA's post hoc VideoPhy scoring, ICPP checks intermediate state, not only final video.

**Why it measures what we claim.** The signed-distance residual measures contact correctness because the assumption that the program's declared contact pairs match physical proximity makes a negative distance equivalent to penetration; this assumption fails when the LLM omits a contact pair, in which case the residual reflects only declared contacts rather than true collision — ICPP mitigates this by recomputing proximity pairs from mesh geometry and flagging undeclared contacts. The friction-cone residual measures force realism because the assumption that the program's force decomposition is physically meaningful makes cone violation equivalent to non-physical sliding; this assumption fails when forces are heuristic, in which case the residual reflects internal consistency of the heuristic — ICPP recomputes `f_n`/`f_t` from `external_forces` when present and marks the contact unverified otherwise. The energy residual measures conservation because the assumption that `work_in` accounts for all external work makes positive energy gain equivalent to a physics violation; this assumption fails for unmodeled external forces, in which case the residual reflects incomplete bookkeeping — ICPP recomputes work from `external_forces` when present and marks the frame unverified otherwise. The state–pixel displacement residual measures dynamics–render coupling because the assumption that tracked pixels correspond to projected 3D object points makes divergence equivalent to a rendering violation; this assumption fails under occlusion or textureless objects, in which case the residual reflects tracking error rather than physical inconsistency — ICPP uses program-supplied object masks, skips objects with visible fraction < 0.5 as unverified, and reports the residual's false-positive rate under occlusion and textureless conditions.

## Contribution

['ICPP, a runtime invariant-verification layer for LLM pixel programming that jointly checks executed 3D state traces and emitted RGB frames against symbolic contact, friction-cone, energy, and state–pixel coupling invariants and returns line-localized violations for iterative code repair.', 'A design principle showing that physical adherence in training-free video generation can be enforced as a checkable runtime constraint rather than asserted through LLM code competence or measured only post hoc.', 'An open specification of the invariant set, trace contract, and violation-to-repair interface enabling reproducible evaluation across LLM backbones and physics benchmarks.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
|---|---|---|
| Dataset | Physics-focused video benchmark subset: VideoPhy prompts filtered to contact, friction, and energy-consistency categories (target n=300 prompts; first experiment scoped to contact+friction subset, n=150) | Matches the claim's target phenomena and the checker's closed-form scope |
| Primary metric | Verified invariant-pass rate, reported with and without `unverified_fields` (fraction of frames with no violation and no unverified field) | Directly measures the enforced constraint while exposing self-report gaps |
| Secondary metric | VideoPhy-style physical-plausibility judge score (independent, not program-derived) and Spearman correlation between pass rate and judge score | Tests whether the gate tracks real physics rather than program self-consistency |
| Calibration metric | Checker sensitivity/specificity on injected violations (deliberate penetration, friction-cone breach, energy gain) in 200 synthetic programs | Bounds the checker's validity |
| Baseline | PixelWorld | Tests value of runtime invariant gating |
| Baseline | WISA | Tests intermediate-state checking vs post hoc scoring |
| Baseline | PhysCtrl | Tests symbolic invariant gate vs learned physics prior |
| Ablation-of-ours | ICPP without state-pixel check | Isolates the coupling constraint's contribution |
| Ablation-of-ours | ICPP with declared-only trace (no geometry/force recomputation) | Isolates the contribution of independent-input recomputation vs self-reported trace |

### Why this setup validates the claim

The central claim is that a deterministic invariant gate over an explicit state trace, with line-localized repair, produces videos that satisfy closed-form physical constraints more reliably than training-free pixel programming or learned physics priors. PixelWorld tests the value of the gate itself: both methods are training-free LLM pixel programmers, so any gap isolates the runtime rejection-and-repair mechanism rather than a difference in backbone or data. WISA tests whether checking intermediate state adds anything over post hoc video-level scoring, since WISA improves physical alignment through explicit physical conditioning and dataset curation but does not enforce constraints at generation time. PhysCtrl tests the symbolic route against a learned generative-physics prior, which can produce plausible trajectories without guaranteeing the specific invariants we check. The ablation removes only the state-pixel coupling check, so its result isolates whether the 2D/3D correspondence constraint—not the contact, friction, and energy checks—drives the expected gain. The declared-only ablation isolates whether recomputing checker inputs from geometry and external forces (rather than trusting the program's self-report) changes pass rate and judge correlation, directly testing the load-bearing assumption. Verified invariant-pass rate is the right primary metric because the claim is about enforceable constraints, not perceptual quality; a method that looks better but passes fewer checks would not support the claim, and a method that passes more checks on the same prompts directly evidences the mechanism. Because pass rate alone can be satisfied by self-certifying programs, we pair it with an independent VideoPhy-style judge and report the correlation, and we calibrate the checker on injected violations so that sensitivity and specificity are explicit validity bounds rather than assumed.

### Expected outcome and causal chain

**vs. PixelWorld** — On a case where a prompt requires a ball to settle on a surface without sinking, PixelWorld emits frames whose LLM-written code places the ball slightly below the surface because nothing rejects the program; the frames look plausible but violate contact. Our method executes the same kind of program, detects the negative signed distance in the trace, returns a line-localized penetration record, and the LLM repairs the contact offset before output. We expect a clear gap in verified pass rate concentrated on contact and friction prompts, with near parity on prompts involving no contact constraints. We also expect the declared-only ablation to show a smaller gap, confirming that geometry-based recomputation contributes.

**vs. WISA** — On a case where a prompt specifies a block sliding under gravity, WISA conditions generation on physical attributes and is scored only after the video exists, so a subtle energy gain from an unmodeled force is never caught or corrected. Our method checks the energy residual on the intermediate trace and repairs the offending code line, so the same prompt yields a program whose work accounting is consistent. We expect our advantage to appear on energy-consistency and friction-cone prompts, while WISA remains competitive on broad perceptual realism where no closed-form invariant applies.

**vs. PhysCtrl** — On a case where a deformable or multi-contact object must obey a friction cone, PhysCtrl's learned generative-physics network produces a trajectory that looks realistic but is not guaranteed to satisfy the cone bound, and it offers no mechanism to localize or correct a violation. Our method checks the cone residual directly in the trace and repairs the force decomposition, so the emitted program satisfies the constraint by construction. We expect a noticeable gap on friction and contact subsets, with PhysCtrl possibly ahead on visually rich soft-body prompts outside our checker's scope.

### What would falsify this idea

If the gain over PixelWorld were uniform across all prompt subsets rather than concentrated on contact, friction, and energy prompts where the checker can fire, or if the no-state-pixel-check ablation matched full ICPP, then the claimed mechanism—runtime invariant gating and state-pixel coupling—would not be what produces the improvement. A second falsifier: if verified pass rate rose while independent human or VideoPhy-style physical plausibility did not (low or null Spearman correlation), the gate would be enforcing internal consistency of the program rather than real physical correctness; and if the declared-only ablation matched full ICPP, the geometry/force recomputation would not be doing the work the load-bearing assumption requires.

## References

1. PixelWorld: Physically Consistent Video Generation with Pixel Programming
