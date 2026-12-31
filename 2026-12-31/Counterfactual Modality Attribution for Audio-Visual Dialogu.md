# Counterfactual Modality Attribution for Audio-Visual Dialogue Generation

## Motivation

Existing audio-visual and spoken dialogue generators use temporal alignment between synthesized speech and an unfolding video as the operational proxy for grounding: VisualFD-27k's Streaming Causal Vision-Speech Rollout synchronizes dialogue with video timing, and CoVoMix2's multi-stream transcription alignment synchronizes speakers with sentence-level timing, so a response that is merely correctly timed is treated as grounded. The structural problem is that alignment is a single observable scalar shared by both the visual and acoustic channels, so under the standard one-branch rollout a change in the generated dialogue cannot be attributed to the visual event that caused it rather than to the acoustic timing schedule that co-varies with it. This leaves the field without a cross-modal consistency invariant: no prior work establishes that the same dialogue content generated under systematically varied visual and acoustic conditions differs in a way that tracks the varied modality rather than the alignment artifact.

## Key Insight

Because the reference text and the event-timing schedule are held fixed while only one modality is intervened on, the interaction term between the two counterfactual rollout branches isolates modality-attributable dialogue change from the alignment-induced change that is identical in both branches, so grounding becomes a measurable difference rather than an assumed consequence of temporal synchronization.

## Method

## CAMB — Counterfactual Audio-visual Modality-attribution Benchmark

**(A) What it is.** CAMB is an evaluation protocol and scoring procedure that takes a streaming causal audio-visual dialogue model, a set of VisualFD-27k-grounded dialogues, and an acoustic-attribute control layer, and outputs a per-dialogue modality-attribution score that separates dialogue change caused by a varied visual condition from change caused by a varied acoustic condition, net of temporal-alignment artifacts.

**(B) How it works.**

```pseudocode
INPUT: model M, dialogue d = (text T, timing schedule tau, visual context V, acoustic profile A)
       intervention set {v_i} (visual) and {a_j} (acoustic, from VoxDialogue's 12 attributes)
       distance dist(.) = 0.5 * (1 - cos(Emb(x), Emb(y))) + 0.5 * (1 - BLEU4(x, y))
         where Emb(.) is the frozen sentence encoder of the dialogue model's text head
         (mean-pooled last hidden state, 768-d); BLEU4 is corpus-level smoothed BLEU-4
         computed on the generated response text; both terms are in [0,1] and averaged.

PHASE 1 — Paired counterfactual rollout branches (hold T and tau fixed)
  for each visual intervention v_i:
      R_00 = Rollout(M, T, tau, V,      A)        # baseline branch
      R_10 = Rollout(M, T, tau, V_i,    A)        # visual-only branch
      R_01 = Rollout(M, T, tau, V,      A_j)      # acoustic-only branch
      R_11 = Rollout(M, T, tau, V_i,    A_j)      # joint branch
      R_0t = Rollout(M, T, tau_j, V,    A)        # timing-only nuisance branch (tau_j = tau + delta_j)
      # all five share the identical text T; tau is fixed in 00/10/01/11 and perturbed only in 0t

PHASE 2 — Acoustic-attribute control layer (inspired by VoxDialogue)
  each a_j is a controlled perturbation of exactly one of 12 acoustic attributes
  (speech rate, volume, emphasis, background sound, ...), applied to the
  synthesized speech timing input so that tau is preserved while A_j differs
  from A in one attribute only.
  tau-preservation check: before accepting a_j, re-run M's own timing predictor on
  the perturbed speech input and require |tau_pred(A_j) - tau_pred(A)| < 0.05 s per
  utterance boundary; attributes failing this check (speech rate, emphasis) are
  dropped from the acoustic intervention set and reported separately as timing-coupled.

PHASE 3 — Modality-attribution decomposition
  D_vis   = dist(R_10, R_00)                     # visual-only effect
  D_aco   = dist(R_01, R_00)                     # acoustic-only effect
  D_joint = dist(R_11, R_00)                     # joint effect
  D_tim   = dist(R_0t, R_00)                     # timing-only nuisance effect
  I       = D_joint - D_vis - D_aco              # interaction term
  # alignment artifact is the component of D_vis shared identically across
  # branches because T and tau are fixed; it cancels in I under the additivity
  # assumption stated in (D).
  MAS     = I / (D_vis + D_aco + eps)            # modality-attribution score, eps = 1e-6
  MAS_res = (D_vis - beta * D_tim) / (D_vis + D_aco + eps)
             where beta is the OLS slope of D_vis on D_tim fitted over the 512-dialogue
             calibration split (beta = cov(D_vis, D_tim) / var(D_tim)); MAS_res is the
             nuisance-controlled residual score reported alongside MAS.

PHASE 4 — Attribution test
  require: D_vis > 0 and D_aco > 0 and |I| small relative to D_vis + D_aco
  (dialogue differences track the varied modality, not the alignment artifact)
  report per-attribute MAS, MAS_res, and aggregate over the 12 VoxDialogue attributes.
  Directional prediction (single, non-contradictory): on visually grounded interruption
  subsets, MAS > 0 and MAS_res > 0; on timing-only controls, MAS_res ~ 0.
```

**(C) Why this design.** We chose a four-branch counterfactual design (00/10/01/11) over a single intervention branch because only the interaction term I isolates modality-attributable change from the alignment-induced change that is common to both single-modality branches; the cost is four rollouts per dialogue, which we accept because it is the minimal design that makes attribution identifiable. We chose to hold text T and timing schedule tau exactly fixed across all branches rather than resampling timing, because allowing tau to vary would re-introduce the very alignment confound the method is designed to remove, accepting the cost that the evaluation is restricted to dialogues with a valid fixed timing schedule. We chose to perturb exactly one of VoxDialogue's 12 acoustic attributes per branch rather than applying a global acoustic transformation, because single-attribute perturbations make D_aco attributable to a named acoustic cue, accepting the cost that cross-attribute interactions are measured only through I. We added the timing-only nuisance branch R_0t and the residual score MAS_res because the additivity assumption behind I is not guaranteed by any standard distance, so we measure the timing-sensitivity component directly rather than assuming it cancels. A domain expert would not describe CAMB as a variant of CoVoMix2 or of the VisualFD-27k rollout: those systems generate dialogue and treat temporal alignment as grounding, whereas CAMB is an intervention-based attribution protocol whose output is a counterfactual interaction term that neither system computes.

**(D) Why it measures what we claim.** `D_vis` measures visual grounding because the assumption is that holding T and tau fixed makes any dialogue difference between R_10 and R_00 attributable to the visual intervention alone; this assumption fails when the model's visual encoder leaks timing information into the response, in which case D_vis reflects alignment sensitivity rather than visual grounding. `D_aco` measures acoustic-condition sensitivity because the assumption is that a single-attribute perturbation of A with tau fixed isolates that attribute's effect; this assumption fails when the acoustic perturbation changes the model's perceived timing, in which case D_aco reflects timing sensitivity. The interaction term `I = D_joint - D_vis - D_aco` measures modality-attributable grounding because the assumption is that the alignment artifact is additive and therefore cancels in the interaction; this assumption fails when visual and acoustic effects are super-additive due to cross-modal coupling, in which case I reflects genuine cross-modal interaction rather than an artifact. `MAS = I / (D_vis + D_aco)` measures the degree to which dialogue differences track the varied modality rather than the alignment artifact because the assumption is that the denominator normalizes for overall modality sensitivity; this assumption fails when D_vis + D_aco is near zero, in which case MAS is unstable and we report the raw D_vis, D_aco, I instead. `MAS_res` measures the same quantity with the timing-sensitivity component regressed out using the timing-only branch R_0t, because the assumption is that D_tim captures the alignment artifact linearly; this assumption fails when the artifact is non-linear in the timing perturbation, in which case MAS_res is reported alongside MAS and the discrepancy between them is itself reported as a diagnostic of non-additivity. The equivalence being claimed is: I measures modality-attributable grounding under assumption A (alignment artifact additive across branches, no super-additive visual-acoustic coupling), with failure mode F (cross-modal coupling makes I indistinguishable from genuine interaction); the diagnostic separating additive cancellation from super-additive coupling is the comparison of I against the shuffled-timing control branch R_0t, where a large |I| accompanied by a small D_tim indicates genuine coupling rather than a timing artifact.

## Contribution

(1) CAMB, a four-branch counterfactual rollout protocol and modality-attribution score that separates visual-attributable from acoustic-attributable dialogue change under fixed text and timing, operationalized on VisualFD-27k's streaming causal rollout with a VoxDialogue-inspired 12-attribute acoustic control layer. (2) A design principle: holding text and timing fixed across paired counterfactual branches makes temporal alignment an additive artifact that cancels in the interaction term, so grounding can be measured as an attributable difference rather than assumed from synchronization. (3) A per-attribute attribution report over VoxDialogue's 12 acoustic attributes and visual intervention sets, exposing which modalities a given dialogue model actually grounds on.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | VisualFD-27k dialogues, stratified subsample of 1,000 dialogues (500 interruption, 300 mid-utterance self-revision, 200 no-event control), balanced Chinese/English | Grounded audio-visual full-duplex alignment cases |
| Calibration split | 512 dialogues held out for fitting beta in MAS_res | Fits timing-sensitivity slope without leakage |
| Primary metric | MAS and MAS_res | Separates modality-attributable change from alignment artifacts |
| Diagnostic metrics | D_vis, D_aco, D_joint, D_tim, I | Raw counterfactual effects for additivity checks |
| Distance | dist(x,y) = 0.5·(1−cos(Emb(x),Emb(y))) + 0.5·(1−BLEU4(x,y)) | Concrete, bounded, reproducible dialogue distance |
| Baseline | CoVoMix2 | Dialogue generation without counterfactual attribution |
| Baseline | VisualFD-27k rollout | Streaming causal vision-speech generation baseline |
| Baseline | VoxDialogue-style acoustic probing | Acoustic sensitivity without visual counterfactuals |
| Ablation-of-ours | CAMB without interaction term (report D_vis, D_aco only) | Tests whether interaction term is necessary |
| Ablation-of-ours | CAMB without timing-only branch (MAS only, no MAS_res) | Tests whether nuisance control is necessary |
| Synthetic validation | 200 dialogues with known ground-truth visual contribution injected by construction | Verifies I recovers known contribution and artifact cancels |

### Why this setup validates the claim

The design forms a falsifiable test because each baseline isolates a different sub-claim. CoVoMix2 tests whether a strong dialogue generator can produce plausible outputs without separating visual from acoustic causes; if CAMB scores it poorly on attribution, that shows plausibility is not grounding. The VisualFD-27k rollout tests whether streaming causal alignment alone yields attribution, and VoxDialogue-style probing tests whether acoustic sensitivity alone suffices. The ablation removes the interaction term, so if attribution collapses without it, the central claim that interaction identifies modality-attributable change is supported. The second ablation removes the timing-only branch, so if MAS and MAS_res diverge substantially on interruption subsets, that quantifies how much the additivity assumption is violated in practice. The synthetic validation with known ground-truth visual contribution checks that I recovers the injected contribution and that the alignment artifact cancels under controlled leakage. MAS is the right primary metric because it normalizes the counterfactual interaction by single-modality sensitivity, directly detecting whether dialogue changes track the varied modality rather than a shared alignment artifact; raw D_vis, D_aco, D_tim, and I remain diagnostics, and MAS_res is reported alongside MAS to expose non-additivity.

### Expected outcome and causal chain

**vs. CoVoMix2** — On a case where a visual event changes while text and timing are fixed, CoVoMix2 produces a fluent but visually under-grounded continuation because it generates dialogue without a counterfactual modality decomposition. Our method instead runs paired 00/10/01/11 rollouts and computes the interaction term, so the visual intervention is separated from acoustic and alignment effects. We expect CoVoMix2 to show near-zero or unstable MAS on visual-event subsets while CAMB shows a clear positive MAS concentrated on those subsets.

**vs. VisualFD-27k rollout** — On a case where a visual interruption coincides with a timing boundary, the VisualFD-27k rollout produces a response that reflects streaming alignment but cannot attribute the change to vision versus timing because it treats alignment as grounding. Our method holds text and timing fixed across branches and cancels the shared alignment component in I, so the same instance yields a separable visual effect. We expect the rollout baseline to show inflated D_vis with small I and large D_tim, whereas CAMB shows a larger interaction term on visually grounded interruption cases and MAS_res that remains positive after regressing out D_tim.

**vs. VoxDialogue-style acoustic probing** — On a case where a single acoustic attribute such as volume changes while the visual scene is stable, an acoustic-only probe detects sensitivity but cannot determine whether the response is driven by the acoustic cue or by cross-modal coupling. Our method perturbs one VoxDialogue attribute at a time and compares against the visual branch, so D_aco is attributable to a named cue and I captures coupling. We expect the probe to show high D_aco but no interaction signal, while CAMB shows attribute-specific MAS patterns across the 12 acoustic subsets, with speech-rate and emphasis attributes flagged as timing-coupled and excluded from the tau-preserving set.

### What would falsify this idea

If CAMB's MAS gains are uniform across all subsets rather than concentrated on visually grounded interruption and acoustic-attribute cases, or if removing the interaction term leaves attribution unchanged, then the central claim that the interaction term isolates modality-attributable change is wrong. Additionally, if MAS and MAS_res disagree systematically on interruption subsets while D_tim is large, the additivity assumption behind I is violated and the attribution claim is not supported.

## References

1. VisualFD-27k: Building 27k-Hour Audio-Visual Full-Duplex Dialogue with Streaming Causal Vision-Speech Rollout
