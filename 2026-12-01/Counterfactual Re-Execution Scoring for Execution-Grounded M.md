# Counterfactual Re-Execution Scoring for Execution-Grounded Multimodal Agent Evaluation

## Motivation

Execution-grounded benchmarks such as MarrBench score a single terminal checkpoint-weighted result map, so the same score credits both the agent's perceptual reading of the image (which reaches only the vision encoder) and the program-synthesis logic that reconstructs the output; MMRole-Eval has the identical structural problem, scoring MRPAs with a single reward-model comparison that jointly credits multimodal understanding and role-playing consistency. The root cause is not insufficient task coverage but the absence of any intervention on the perceptual channel: because the image is consumed once and never perturbed, perceptual competence and program logic are non-identifiable from the terminal score, and every downstream claim about 'vision ability' is a joint attribution. This recurs across the benchmark tree (MarrBench, MMRole, VideoWebArena's long-context video retention) as a meta-level failure: terminal success is treated as evidence of a capability that was never isolated.

## Key Insight

Because the agent's program is re-executable without the image, holding the program fixed while intervening on the perceptual input creates a paired difference in checkpoint-weighted score whose expectation isolates the perceptual channel, making perceptual competence identifiable under program mediation where a single terminal score cannot be.

## Method

**What it is.** CRES (Counterfactual Re-Execution Scorer) takes a MarrBench-style task, an agent, and its emitted program P, and returns a three-way decomposition of the checkpoint-weighted score: perceptual credit Δ_perc, program-logic credit S_resid, and an interaction term Δ_int, plus per-checkpoint attribution vectors. CRES abstains on any task for which value-level provenance (step 10) cannot be fully resolved; the unresolved-provenance fraction is reported as a first-class coverage statistic.

**How it works.**

```pseudocode
INPUT: task t with checkpoints c_1..c_k and fixed weights w_1..w_k; image I; agent A; hidden GT G
1.  P, a_0 <- A.perceive_and_write(I)          # image reaches encoder once; a_0 = agent's stated answer
2.  S_0   <- ReExecute(P, I_free=True)          # program re-run WITHOUT image access (MarrBench protocol)
3.  S_0   <- CheckpointScore(S_0, G, w)         # baseline terminal score, per-checkpoint vector s_0
4.  FOR each perturbation r in R (R = {blur(sigma=4), occlude(p=0.3, random), rotate(15deg), grayscale}):
5.      I_r  <- r(I)
6.      P_r  <- A.reperceive_and_write(I_r)     # SAME agent, SAME prompt, only percept changed
7.      S_r  <- CheckpointScore(ReExecute(P_r, I_free=True), G, w)
8.      d_r  <- S_0 - S_r                       # paired counterfactual difference, per checkpoint
9.  Delta_perc <- mean_r d_r                     # perceptual credit (scalar + per-checkpoint)
10. P_swap, prov_status <- SubstitutePerceptualSubroutines(P, P_r, I)
        # DYNAMIC value-level provenance: instrument ReExecute(P, I_free=False) on the ORIGINAL image I
        # to record every intermediate value v produced during execution. A value is encoder-derived iff
        # it is bit-identical (exact equality for ints/bools; |a-b| <= 1e-6 for floats) to a tensor
        # returned by the vision-encoder call, OR is the output of an operation all of whose inputs are
        # encoder-derived (transitive closure over the recorded dataflow graph). Opaque library calls
        # (OpenCV, scikit-image, numpy ufuncs) are handled by recording their input/output tensors at
        # the call boundary; provenance is resolved iff every input to the call is itself resolved.
        # prov_status in {RESOLVED, UNRESOLVED}. If UNRESOLVED, CRES abstains on this task.
        # If RESOLVED, P_swap is P with each encoder-derived sub-expression replaced by the
        # corresponding sub-expression from P_r (matched by dataflow position), leaving all control
        # flow and non-perceptual computation identical.
11. S_swap <- CheckpointScore(ReExecute(P_swap, I_free=True), G, w)
12. Delta_int <- S_0 - S_swap - Delta_perc       # residual interaction (perception x logic)
13. S_resid  <- S_0 - Delta_perc - Delta_int     # program-logic credit
14. RETURN (Delta_perc, S_resid, Delta_int, per-checkpoint attribution, prov_status)
```

Step 10 is the load-bearing operation and rests on an explicit assumption: **A_splice** — the encoder-derived sub-expressions of P are semantically interchangeable with the corresponding sub-expressions of P_r, i.e., they carry no control-flow or type dependence on the specific constants beyond their numeric value. `SubstitutePerceptualSubroutines` is implemented as a dynamic, execution-traced substitution: it instruments the re-execution of P on the original image I to record the full dataflow graph of intermediate values, marks a value as encoder-derived iff it is bit-identical (exact for ints/bools, |a-b| <= 1e-6 for floats) to an encoder output or is the output of an operation all of whose inputs are encoder-derived (transitive closure), and handles opaque library calls by recording their input/output tensors at the call boundary. Provenance is RESOLVED iff every input to every opaque call on the encoder-derived path is itself resolved; otherwise UNRESOLVED and CRES abstains. A **splice-coherence check** re-executes P_swap on the original image I (I_free=False) and requires recovery of S_0 within tolerance 1e-3; if coherence fails, the task is flagged COHERENCE_FAIL and its Δ_int is reported separately rather than folded into S_resid. The perturbation set R is fixed at four transforms with a single severity each (no tuning per task).

**Why this design.** We chose perturbation-based re-perception over a learned disentanglement head because the coupling between perception and program logic is operational, not statistical — a head cannot manufacture separability the task does not contain, whereas an intervention on the input can. We chose program splicing (step 10) over simply subtracting Δ_perc from S_0 because the two channels interact (a better percept can enable a simpler program), and the splice gives a direct estimate of that interaction rather than folding it silently into one channel, accepting the cost that splicing requires a provenance pass that abstains on programs whose encoder-derived values flow through unresolved opaque calls. We chose dynamic value-level provenance over a static dataflow pass because MarrBench rewards agents for delegating perception to pretrained operators and library calls, so the perceptual quantities are precisely the ones that cross opaque call boundaries a static pass cannot trace; the dynamic pass records actual tensors at those boundaries and reports the unresolved fraction as a coverage statistic rather than silently mis-attributing. We chose a small fixed perturbation set with one severity over a large swept grid because the paired estimator only needs each perturbation to move the percept off the agent's training distribution, not to characterize a full dose-response curve, accepting that we cannot report a robustness curve. We chose checkpoint-weighted deltas over the scalar score because the checkpoint weights already encode which pixel geometry matters, so per-checkpoint attribution is free. This is not a variant of process-reward or per-step Monte-Carlo credit assignment (VinePPO, PRMs): those methods estimate step value from rollouts of the policy, whereas CRES never samples trajectories and instead holds the program fixed and intervenes on a non-policy input, which is why it can attribute credit to a channel the agent does not control.

**Why it measures what we claim.** Δ_perc measures perceptual competence because the paired difference across a fixed program-perturbation pair is equivalent to the perceptual channel's causal contribution under the assumption that the perturbation changes only encoder-visible information and that the agent's program-synthesis policy is conditionally independent of the perturbation given the percept; this assumption fails when the perturbation also shifts the agent's program structure (e.g., blur induces a different algorithm), in which case Δ_perc reflects a perception-policy interaction rather than perception alone. S_resid measures program-synthesis logic because subtracting both Δ_perc and Δ_int leaves the score the program achieves on a percept it was not tuned to, under the assumption A_splice that the splice in step 10 is a faithful counterfactual for 'same logic, different percept' (encoder-derived sub-expressions are semantically interchangeable with no control-flow or type dependence on the specific constants); this fails when the spliced program is syntactically valid but semantically incoherent, in which case S_resid reflects splice artifacts — which is why the splice-coherence check flags such tasks as COHERENCE_FAIL and reports them separately. Δ_int measures the perception–logic coupling because it is defined as the score gap not explained by the additive channels, under the assumption that additivity is the correct null; this fails when higher-order interactions exist, in which case Δ_int absorbs them. The provenance status prov_status measures whether the decomposition is identified at all: a task is decomposed only when prov_status = RESOLVED and the splice-coherence check passes; otherwise CRES abstains and the task contributes only to the coverage statistic.

## Contribution

(1) A counterfactual re-execution scoring kernel that decomposes execution-grounded benchmark scores into perceptual, program-logic, and interaction credits via paired program-fixed interventions on the perceptual input. (2) A program-splicing operator that isolates the perception–logic interaction term, establishing that additive decomposition is testable rather than assumed. (3) A per-checkpoint attribution analysis protocol that reveals which pixel-geometry checkpoints are perception-limited versus logic-limited across agent families.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | MarrBench 54-task suite, restricted to the subset whose agent programs have prov_status = RESOLVED (pure-Python plus library calls whose encoder-derived inputs are fully traced at the call boundary); report the coverage fraction | Checkpoint-weighted dense outputs with hidden GT; the restriction makes the load-bearing splice assumption testable rather than assumed |
| Primary metric | Agreement (Spearman ρ) of the per-checkpoint Δ_perc vector with held-out perception-only probes, computed on the RESOLVED subset | Directly tests whether perceptual credit is real |
| Secondary metric | Unresolved-provenance fraction and COHERENCE_FAIL fraction, reported as first-class coverage statistics | Makes the load-bearing assumption explicit and measurable |
| Baseline | MarrBench terminal score | Undecomposed score, no channel attribution |
| Baseline | Scalar Δ_perc subtraction (no splice) | Additive credit without interaction term |
| Baseline | Program-swap-only control | Tests whether splice, not perturbation, drives signal |
| Ablation-of-ours | CRES without step 10 (Δ_int forced to zero) | Isolates load-bearing splice operation |
| Ablation-of-ours | CRES with splice-coherence check disabled (COHERENCE_FAIL tasks folded into S_resid) | Tests whether the coherence check is load-bearing |

### Why this setup validates the claim

The central claim is that CRES's three-way decomposition attributes score to the correct channel, not merely that it produces numbers. That claim is falsifiable only if we have an independent handle on what the perceptual channel actually contributes. MarrBench's checkpoint-weighted hidden-GT scoring gives a per-checkpoint vector, so we can compare per-checkpoint attribution against a held-out probe: tasks where the agent's program is fixed and only the encoder input is degraded should move exactly the checkpoints the probe predicts are percept-sensitive. Restricting to the RESOLVED subset and reporting the coverage fraction makes the load-bearing splice assumption explicit: if the dynamic provenance pass resolves only a small fraction of tasks, the decomposition's scope is correspondingly small and we say so rather than generalizing. The splice-coherence check (re-execute P_swap on the original image and require recovery of S_0 within 1e-3) directly tests assumption A_splice; tasks failing it are reported separately so that S_resid is not contaminated by splice artifacts. MarrBench terminal score tests the sub-claim that decomposition is necessary — if the scalar score already predicts the probe pattern, attribution adds nothing. The no-splice baseline tests the sub-claim that the interaction term is real rather than a relabeling of Δ_perc. The program-swap-only control tests whether the splice operation itself, rather than the perturbation, is doing the work. The ablation removes the load-bearing step: if forcing Δ_int to zero leaves the probe agreement unchanged, the interaction term is decorative. The coherence-check ablation tests whether flagging COHERENCE_FAIL tasks matters: if folding them into S_resid leaves probe agreement unchanged, the check is decorative. The metric is the right one because it is a rank-agreement between predicted and observed checkpoint movement, which is exactly the quantity the method claims to estimate; a scalar score cannot be right or wrong about which checkpoints moved.

### Expected outcome and causal chain

**vs. MarrBench terminal score** — On a case where the agent writes a correct algorithm but reads a reflectance cue wrong under a grayscale perturbation, the baseline reports a single depressed score with no indication of which checkpoints moved, because it collapses the checkpoint vector into one number. Our method instead re-executes the perturbed program and returns a per-checkpoint Δ_perc vector, so the reflectance checkpoints show movement while the layout checkpoints stay flat. We expect the baseline to show no rankable structure across checkpoints, whereas CRES's Δ_perc vector should agree with the held-out percept-probe ranking on the majority of RESOLVED tasks, with the gap concentrated on tasks whose checkpoints are heterogeneous in percept-sensitivity.

**vs. Scalar Δ_perc subtraction (no splice)** — On a case where blur induces the agent to switch from an edge-based to a region-based algorithm, the baseline attributes the entire score drop to perception, because it has no channel for the perception–logic coupling. Our method splices the perturbed program's perceptual sub-expressions into the original control flow, so the algorithmic switch is held fixed and the residual is assigned to Δ_int rather than Δ_perc. We expect the baseline to over-attribute to Δ_perc precisely on the subset of tasks where the perturbation changes program structure, and CRES to show a visible Δ_int mass on that subset with near-zero Δ_int elsewhere.

**vs. Program-swap-only control** — On a case where the perturbation changes only a numeric constant that the program then propagates correctly, the control swaps programs and sees little score change, because it never degrades the percept the program reads. Our method's perturbation step moves the percept off-distribution first, so the paired difference registers the perceptual contribution before splicing. We expect the control to show a near-zero signal on constant-propagation tasks, while CRES shows a nonzero Δ_perc there, isolating the perturbation as the source of the signal rather than the splice.

**vs. CRES without step 10 (Δ_int forced to zero)** — On tasks where the perturbation changes program structure, forcing Δ_int to zero folds the perception–logic coupling into Δ_perc, so the per-checkpoint Δ_perc vector should over-predict movement on checkpoints the probe marks as logic-sensitive. We expect probe agreement to drop relative to full CRES on exactly the subset where the no-splice baseline also over-attributes, and to be unchanged on tasks where Δ_int is near zero.

**vs. CRES with splice-coherence check disabled** — On tasks where the splice yields a syntactically valid but semantically incoherent P_swap, folding those tasks into S_resid should depress probe agreement on the logic-sensitive checkpoints, because S_resid then reflects splice artifacts rather than program logic. We expect full CRES (which flags COHERENCE_FAIL tasks and reports them separately) to show higher probe agreement on the RESOLVED-and-coherent subset, with the gap concentrated on the COHERENCE_FAIL tasks.

### What would falsify this idea

If CRES's per-checkpoint Δ_perc vector agrees with the held-out percept-probe ranking no better than the MarrBench terminal score does on the RESOLVED subset, the claim that decomposition attributes credit to the perceptual channel is wrong. Equally fatal: if forcing Δ_int to zero (the ablation) leaves probe agreement unchanged, the interaction term is not measuring a real coupling and the splice is not load-bearing; and if the dynamic provenance pass resolves only a negligible fraction of MarrBench tasks, the decomposition's scope is too small to support the claim.

## References

1. MarrBench: Can Multimodal Agents Solve Classic Vision Tasks?
