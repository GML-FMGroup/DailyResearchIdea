# Operator-Grounded Transfer Calibration for Self-Improving Research Agents

## Motivation

Self-improvement evaluations such as RSI-Compass score outer-loop gains against frozen, leakage-free rubrics but decouple the rubric from the update operator that produced the gain, so a promotion decision cannot distinguish a genuine capability gain from an evaluation-methodology artifact; PaperBench similarly relies on a static post-hoc rubric oracle whose grading criteria are fixed before any agent update exists. Across research-agent benchmarks this decoupling recurs structurally: the object being improved and the object being scored are specified independently, so transfer of a self-modification to held-out controls is never tested as part of the promotion criterion.

## Key Insight

A self-modification is promotable only if a control probe whose grading rubric is generated from the same operator specification as the modification preserves the measured gain, making operator-rubric agreement a necessary condition that frozen post-hoc rubrics structurally cannot express.

## Method

**What it is.** Operator-Grounded Transfer Calibration (OGTC) is a promotion layer for outer-loop self-improvement. Its inputs are a candidate self-modification produced by an update operator O, the operator's declarative specification S(O) (the operator's intended effect, target capability, and the edit grammar it is allowed to use), a held-out control probe set C drawn from a leakage-free harness, and the frozen in-loop rubric R_loop. Its output is a promotion decision plus a signed transfer-calibration certificate.

**Load-bearing assumption (stated explicitly).** OGTC assumes that a control rubric generated from the operator's own declarative specification S(O) is an independent, valid instantiation of the same underlying capability as the frozen in-loop rubric R_loop, so that per-item gain rank correlation rho and spec-criteria agreement measure genuine transfer rather than self-consistency between two artifacts derived from the same source. This assumption is load-bearing and is not assumed away: it is made testable by three concrete commitments in the procedure below — (i) S(O) is committed and frozen (SHA-256 commit hash recorded in the certificate) before O.apply is executed, so the specification cannot be edited after seeing m; (ii) R_ctrl is instantiated from the frozen S(O) by an independent rubric-instantiation party (a different model family, or a human auditor on the audited subset) that never sees m, so the rubric and the modification do not share a single author; and (iii) one invariant is anchored to a held-out author-grounded rubric anchor A (co-developed with the task authors, in the manner of PaperBench's author co-developed rubrics) rather than to the operator's own text, so at least one term in the promotion test is not a function of S(O). If the assumption fails — e.g., if a modification that games S(O) passes both invariants — the certificate records the failing term and the audit subset exposes it.

**How it works.**

```pseudocode
OGTC(O, S(O), C, R_loop, A, delta_min=0.05, tau=0.80, n_audit=64):
  0. commit_hash = freeze(S(O))                # S(O) committed BEFORE O.apply; hash in certificate
  1. m = O.apply(agent_state)                  # candidate self-modification
  2. R_ctrl = rubric_from_spec(S(O), C)        # rubric generated FROM the frozen operator spec
       - rubric_from_spec is a concrete algorithm:
           (a) parse S(O).edit_grammar into a JSON schema G (allowed edit types, target fields,
               pre/post-conditions); reject S(O) if G does not parse
           (b) for each control item c in C, prompt an independent rubric-instantiation model
               (different model family from O; temperature 0.0; 3 samples, majority criterion set)
               with the template: "Given operator intended_effect E and edit grammar G, list the
               subtasks of c that E is supposed to change, and for each subtask give a grading
               criterion expressible as an instance of a grammar rule in G."
           (c) each generated criterion must carry a grammar_rule_id in G; criteria with no
               valid grammar_rule_id are dropped and counted as grammar-conformance failures
           (d) human audit on a random n_audit=64 subset of generated rubrics: two auditors
               independently label each criterion valid/invalid; report Cohen's kappa and the
               rubric-generation noise rate (fraction of criteria judged invalid)
  3. g_loop = score(m, R_loop) - score(base, R_loop)        # in-loop gain
  4. g_ctrl = score(m, R_ctrl) - score(base, R_ctrl)        # held-out control gain
  5. rho    = rank_corr( per_item_gain(m, R_loop), per_item_gain(m, R_ctrl) )   # Spearman
  6. agreement = grammar_conformance_rate( R_ctrl.grading_criteria, S(O).edit_grammar )
       # fraction of generated criteria whose grammar_rule_id is a valid rule in G;
       # replaces the semantic-similarity proxy with a measurable grammar-conformance check
  7. anchor_ok = anchor_agreement( R_ctrl.grading_criteria, A ) >= tau
       # A is a held-out author-grounded rubric anchor, not a function of S(O)
  8. invariant_holds = (g_ctrl >= delta_min) and (rho >= tau) and (agreement >= tau) and anchor_ok
  9. if invariant_holds: promote(m); emit certificate(commit_hash, g_loop, g_ctrl, rho, agreement,
                                                       anchor_ok, rubric_noise_rate, kappa)
     else: reject(m); emit certificate with failing term
```

Step 2 is the coupling: the control rubric is not retrieved or reused from R_loop; it is instantiated from the operator's own specification, so the rubric and the modification share a generative source — and the freeze-before-apply commit, the independent rubric-instantiation party, and the author-grounded anchor A are what keep that shared source from collapsing into self-consistency. Step 5 compares per-item gain profiles rather than aggregate scores, so a modification that inflates the in-loop aggregate without preserving item-level structure is caught. Step 6 replaces the semantic agreement proxy with a grammar-conformance check: each generated criterion must be expressible as an instance of a rule in S(O)'s edit grammar, so the coupling claim rests on a measurable equivalence rather than an unstated assumption. The missing equivalence is named explicitly: `agreement` measures whether a rubric whose criteria paraphrase S(O) will grade exactly the edits the operator's grammar permits; the assumption A that closes it is that the operator's description is faithful to its edit grammar; the failure mode F is an operator whose description is fluent but whose edit grammar is broader or narrower than described — grammar_conformance_rate plus the anchor A detect F.

**Why this design.** We chose to generate the control rubric from the operator specification rather than from a fixed rubric bank because a fixed bank is exactly the decoupled oracle used by RSI-Compass and PaperBench, and reusing it would reproduce the artifact we are trying to detect, accepting the cost that rubric generation itself can be noisy and must be audited (hence the n_audit=64 human audit, reported kappa, and measured rubric-generation noise rate). We chose a rank-correlation invariant over an aggregate-threshold invariant because aggregate gains can be produced by a few high-weight items, accepting the cost of lower statistical power on small probes (we pre-register the probe-set size and report the power of the Spearman test before the main comparison). We chose to emit a signed certificate with the failing term rather than a binary promote/reject because post-hoc diagnosis of which invariant failed is what makes the calibration layer usable by a human reviewer, accepting the cost of extra logging. We chose to freeze S(O) before O.apply and to instantiate R_ctrl with an independent party and an author-grounded anchor A because otherwise the coupling is circular rather than a control, accepting the cost of an extra model family and a human-audited subset. This is not a variant of static rubric grading such as PaperBench's post-hoc rubric oracle: there the rubric is fixed before any update exists, whereas here the rubric is a function of the update operator and the promotion test is defined over the joint (operator, rubric) pair.

**Why it measures what we claim.** `g_ctrl` measures transfer of the self-modification to held-out controls because the control probe set is drawn from the same leakage-free harness distribution as the in-loop tasks but never seen by O; this assumption fails when the control probe set is distributionally closer to the in-loop tasks than intended, in which case `g_ctrl` reflects in-distribution memorization rather than transfer. `rho` measures preservation of gain structure because per-item gains on the two rubrics share the same underlying capability if the rubrics are both valid instantiations of S(O); this assumption fails when R_ctrl instantiates S(O) at a different granularity than R_loop, in which case `rho` reflects rubric-granularity mismatch rather than a real loss of transfer. `agreement` (grammar_conformance_rate) measures operator-rubric coupling because each grading criterion must carry a valid grammar_rule_id from S(O)'s edit grammar; this assumption fails when the operator specification is under-specified or its description is broader/narrower than its grammar, in which case `agreement` reflects spec vagueness or grammar-description mismatch rather than genuine coupling. `anchor_ok` measures that at least one invariant is not a function of the operator's own text because A is a held-out author-grounded rubric anchor; this assumption fails when A is itself derived from S(O), in which case `anchor_ok` reflects self-consistency rather than an independent anchor.

## Contribution

(1) Operator-Grounded Transfer Calibration (OGTC), a promotion layer that couples the outer-loop update operator's specification to the generation of held-out control rubrics and gates promotion on a three-term transfer invariant (control gain, per-item rank correlation, operator-rubric agreement). (2) The design principle that a self-improvement claim is identifiable only when the grading rubric is a function of the update operator, turning RSI-Compass's decoupled grading layer into a coupled verification signal. (3) A signed transfer-calibration certificate format that records which invariant term failed, enabling post-hoc diagnosis of evaluation-methodology artifacts.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | RSI-Compass leakage-free research harness | Matches claimed transfer-control setting |
| Dataset | Second leakage-free harness: MLE-bench-lite (and a PaperBench-derived control subset) | Tests failure-mode concentration beyond one rubric structure |
| Primary metric | False-promotion rate under held-out transfer | Directly tests promotion validity |
| Secondary metric | Rubric-generation noise rate + Cohen's kappa on n_audit=64 audited rubrics | Measures rubric instantiation reliability, not just acknowledges it |
| Secondary metric | Spearman power at the available probe-set size (pre-registered) | Checks rank-correlation test has statistical power |
| Baseline | RSI-Compass outer-loop promotion | Existing outer-loop self-improvement promotion |
| Baseline | PaperBench rubric-oracle grading | Fixed-rubric post-hoc grading comparator |
| Baseline | Aggregate-threshold promotion | Tests value of rank-correlation invariant |
| Baseline | Self-description-coupled rubric (rubric from agent's own self-description) | Tests operator-spec coupling is not interchangeable |
| Ablation-of-ours | OGTC without operator-spec rubric | Isolates operator-rubric coupling |
| Ablation-of-ours | OGTC without anchor A (self-referential agreement only) | Isolates the independent anchor term |
| Ablation-of-ours | OGTC without freeze-before-apply commit | Isolates the commit-hash control |

Pre-registered probe construction: we construct three named failure-mode subsets before running the main comparison — (i) high-weight-item exploit cases (synthetic operator edits that target rubric weights directly), (ii) fixed-rubric surface-match cases (edits that satisfy PaperBench-style surface criteria without instantiating S(O).intended_effect), and (iii) skewed-weight probe cases (a few high-weight control items carry positive aggregate gain while most items regress). We report the number of cases per subset and the Spearman power at the available probe-set size before the main comparison.

### Why this setup validates the claim

The design forms a falsifiable test of the central claim that operator-grounded control rubrics and item-level rank agreement catch self-modifications that inflate in-loop scores without transferring. RSI-Compass provides the leakage-free harness and outer-loop promotion setting, so the comparison is against the strongest existing promotion mechanism rather than a strawman; the second harness (MLE-bench-lite and a PaperBench-derived control subset) tests whether the same failure-mode concentration holds beyond one benchmark's rubric structure. PaperBench's fixed-rubric oracle tests whether a decoupled, pre-existing rubric is sufficient; if OGTC adds nothing beyond that, the coupling claim fails. The aggregate-threshold baseline isolates whether the rank-correlation invariant matters, the self-description-coupled baseline tests whether operator-spec coupling is interchangeable with a rubric generated from the agent's own self-description, and the ablation without operator-spec rubric isolates whether rubric generation from S(O) is the active ingredient. The anchor-A ablation and the freeze-before-apply ablation isolate the two controls that keep the shared generative source from collapsing into self-consistency. False-promotion rate is the right primary metric because the method's claim is about rejecting non-transferring modifications, not about raising raw in-loop scores; a method that raises scores while promoting the same bad updates would not validate the idea. Reporting rubric-generation noise rate and kappa on the n_audit=64 audited subset makes the rubric-instantiation reliability a measured quantity rather than an acknowledged cost.

### Expected outcome and causal chain

**vs. RSI-Compass outer-loop promotion** — On a case where an update operator improves in-loop aggregate scores by exploiting a few high-weight items while leaving item-level capability unchanged, the baseline promotes because it grades only the single task outcome against a frozen rubric. Our method instead generates R_ctrl from S(O) and compares per-item gain profiles, so the low rank correlation exposes the non-transferring update and blocks promotion. We expect a noticeable reduction in false-promotion rate on high-weight-item exploit cases, with parity on genuinely transferring updates.

**vs. PaperBench rubric-oracle grading** — On a case where the fixed rubric was written before the update exists, the baseline can grade a modification that satisfies the rubric's surface criteria but does not instantiate the operator's intended effect, producing a false accept. Our method derives grading criteria from the operator's own edit grammar, so grammar_conformance_rate between S(O).edit_grammar and R_ctrl.grading_criteria filters out surface-satisfying but off-target edits. We expect the gap to concentrate on under-specified-operator cases and shrink where the operator spec is precise.

**vs. Aggregate-threshold promotion** — On a case where a few high-weight control items carry a positive aggregate gain while most items regress, the baseline promotes because g_ctrl clears delta_min despite a loss of gain structure. Our method adds the rank-correlation invariant rho, which drops when per-item gain profiles diverge between R_loop and R_ctrl, so the update is rejected. We expect the rank-correlation invariant to catch a distinct subset of false promotions that aggregate thresholds miss, with the largest separation on skewed-weight probes.

**vs. Self-description-coupled rubric** — On a case where the agent's own self-description is fluent but its edit grammar is broader or narrower than described, the self-description-coupled baseline generates a rubric that paraphrases the description and accepts the edit. Our method's grammar_conformance_rate requires each criterion to carry a valid grammar_rule_id from S(O).edit_grammar, and the anchor A is not a function of S(O), so the mismatch is exposed. We expect the gap to concentrate on grammar-description mismatch cases, showing operator-spec coupling is not interchangeable with self-description coupling.

### What would falsify this idea

If OGTC's false-promotion reduction is uniform across subsets rather than concentrated on the predicted failure modes—high-weight-item exploits, fixed-rubric surface matches, and skewed-weight probes—then the mechanism is not doing what we claim. If the ablation without operator-spec rubric matches full OGTC, the coupling claim is wrong; if the anchor-A ablation or the freeze-before-apply ablation matches full OGTC, the independence controls are not doing the work we claim.

## References

1. RSI-Compass: An Extensible Framework for Evaluating Autonomous Research, Self-Improvement, and Recursive Self-Improvement
