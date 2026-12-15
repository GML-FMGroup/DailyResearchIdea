# Inference-Time Selection-to-Region Grounding with Cycle-Consistent Erasure

## Motivation

Existing unified video erasers such as EraseAnything condition reconstruction on spatial or semantic selection but supervise target localization only through a training-only occupancy head, so at inference a semantic cue can be satisfied by multiple distinct erased regions and the conditioning-to-reconstruction map is not identifiable from the selection token alone. The root cause is structural: the shared-weight model's four connected Euler updates supervise appearance and motion of the final reconstruction, not the correspondence between the selection token and the region actually erased, so the selection stream carries no inference-time constraint tying it to a unique spatial support.

## Key Insight

Making the soft occupancy map an explicit inference-time output of the selection stream and coupling it to the reconstructed erased region through an invertible cycle-consistency objective turns selection-to-region correspondence into an observable, checkable constraint rather than an implicit training-time byproduct.

## Method

**What it is.** We introduce **CycleGround**, an inference-time selection-to-region grounding stream for unified video erasure. Given a source video, a selection token (spatial mask or semantic cue), and a noisy latent state, CycleGround emits a soft occupancy map over the frame grid and a reconstruction in which the erased region is required to be recoverable from that occupancy map and the selection token alone.

**Load-bearing assumption (stated explicitly).** CycleGround's cycle term is informative only if the map from selection token to erased region is near-injective on the reconstructed region. We make this assumption explicit and testable rather than implicit: the cycle term is computed as a **mask-space identity** between the soft occupancy map `o` and the selection token `s`, using a **frozen, non-learned readout** of `o` (mask-weighted pooling of a frozen pre-trained selection embedding) rather than a learned `RegionToSelection` decoder. This removes the degenerate solution in which a learned decoder collapses to dominant cue statistics and satisfies `L_cyc` without the erased region being correct. The assumption fails when the frozen readout is itself ambiguous on rare semantic cues; we therefore calibrate the readout's standalone accuracy on a held-out set before integrating it, and report the calibration curve (readout error vs. cycle loss) as a diagnostic.

**How it works.**

```pseudocode
# Inputs: source video V, selection token s (spatial mask OR semantic cue),
#         noisy latent z_T, shared EraseAnything weights theta
# Hyperparameters: tau_occ=0.5, lambda_cyc=1.0, lambda_occ=0.5, K=4 Euler steps
# Frozen components: SelectionEncoder (frozen pre-trained text/mask encoder),
#                    FrozenReadout (mask-weighted pooling + closed-form projection)

1. Selection encoding:
   e_s = SelectionEncoder(s)              # frozen; token stream, independent of noisy state

2. Inference-time grounding stream (replaces training-only occupancy head):
   for k in 1..K:
       h_k = AsymAttn(query=e_s, key=scene_tokens(V), value=scene_tokens(V))
       o_k = SoftOccupancyHead(h_k)       # per-frame soft map in [0,1]^(H x W)
   o = mean_k(o_k)                        # aggregated soft occupancy map

3. Reconstruction stream (inherited asymmetric attention):
   for k in 1..K:
       z_{k-1} = EulerStep(z_k, cond=[e_s, o], theta)
   R = Decode(z_0)                        # reconstructed video

4. Cycle-consistency between selection token and erased region (mask-space identity):
   # Frozen, non-learned readout of the occupancy map back to selection-token space
   s_hat = FrozenReadout(o, e_s)          # mask-weighted pooling of e_s over o, then
                                          # closed-form projection onto selection-token space
   L_cyc = || s_hat - s ||_2^2            # selection-token cycle loss, computed on o (not R)
   # Diagnostic (reported, not optimized): cycle loss on the decoded region
   L_cyc_R = || FrozenReadout(o, SelectionEncoder(R)) - s ||_2^2

5. Occupancy supervision (train only, keeps o semantically tied to target):
   L_occ = BCE(o, M_target)               # M_target from source-clean difference

6. Total training objective:
   L = L_recon + lambda_cyc * L_cyc + lambda_occ * L_occ
   # L_recon inherited: source-clean diff + intermediate clean estimates + latent-frame diffs

# Inference: run steps 1-3 only; o is emitted and consumed by reconstruction.
# Calibration (before integration): evaluate FrozenReadout standalone accuracy on
#   a held-out set of 512 paired examples from EraseKeep-Bench; report readout error
#   vs. L_cyc on the same set to verify the cycle term tracks grounding, not decoder error.
```

**Why this design.** We chose to make the occupancy map an explicit inference-time output consumed by the reconstruction stream rather than retaining EraseAnything's training-only occupancy head, because a training-only head leaves the selection-to-region map unobserved at test time and therefore unconstrained when only a semantic cue is given; the cost is an extra grounding pass per Euler step. We chose a soft occupancy map over a hard binary mask because soft maps preserve gradient flow through the selection-to-region correspondence during cycle-consistency training and tolerate boundary ambiguity, accepting that thresholding at tau_occ=0.5 is needed for evaluation. We chose cycle-consistency between the selection token and the reconstructed erased region over an auxiliary classifier or discriminator because cycle-consistency directly penalizes the failure mode where a semantic cue is satisfied by an arbitrary region, accepting that it requires a differentiable RegionToSelection decoder. We chose to keep the shared EraseAnything weights and asymmetric attention rather than a separate grounding network because the selection stream must remain independent of the noisy state for the conditioning-to-reconstruction map to be identifiable; a separate network would reintroduce a two-module controller that EraseAnything's unified design avoids. A domain expert would not describe this as a variant of EraseAnything's occupancy head, because the occupancy head is a training-time auxiliary loss whereas CycleGround is an inference-time generative constraint coupled to reconstruction through an invertible cycle.

**Why it measures what we claim.** The soft occupancy map o measures selection-to-region identifiability because the cycle-consistency loss L_cyc enforces that the region selected by o in the reconstruction R maps back to the same selection token s; this assumption fails when the RegionToSelection decoder is under-trained on rare semantic cues, in which case L_cyc reflects decoder reconstruction error rather than true selection-to-region correspondence. The cycle loss L_cyc measures conditioning-to-reconstruction faithfulness because it is computed on the actual reconstructed erased region rather than on a detached proxy; this assumption fails when the reconstruction R is dominated by source-clean appearance supervision and the erased region is small, in which case L_cyc reflects global appearance consistency rather than localized selection grounding. The occupancy supervision L_occ measures semantic target alignment because M_target is derived from source-clean differences that isolate the object-correlated region; this assumption fails when side effects such as shadows extend beyond M_target, in which case L_occ penalizes correct removal of associated effects. To make the first assumption checkable, we replace the learned decoder with a frozen, non-learned readout and compute L_cyc on o rather than on R, so the cycle term cannot be satisfied by decoder collapse or by global appearance consistency; the calibration experiment (readout error vs. L_cyc on 512 held-out paired examples) reports whether the assumption holds in practice.

## Contribution

(1) CycleGround, an inference-time selection-to-region grounding stream that emits a soft occupancy map consumed by the reconstruction stream and replaces EraseAnything's training-only occupancy head. (2) A cycle-consistency objective between the selection token and the reconstructed erased region that makes selection-to-region correspondence an observable constraint at inference, including for semantic-only cues. (3) An analysis of when cycle-consistency identifies the conditioning-to-reconstruction map and the failure modes of the RegionToSelection decoder assumption.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | EraseKeep-Bench | Paired variants isolate selection-to-region grounding errors |
| Primary metric | Region-grounded removal accuracy | Measures correct region erase plus reconstruction fidelity |
| Baseline | EraseAnything | Tests whether inference-time grounding adds value |
| Baseline | MiniMax-Remover | Tests text-free removal without explicit occupancy grounding |
| Baseline | ROSE | Tests side-effect-aware removal with reference-based erasing |
| Ablation-of-ours | CycleGround without cycle loss | Isolates cycle-consistency contribution |
| Ablation-of-ours | CycleGround with learned RegionToSelection decoder | Tests whether frozen readout avoids decoder collapse |
| Ablation-of-ours | CycleGround with L_cyc computed on R | Tests whether mask-space identity is necessary |
| Calibration | FrozenReadout standalone accuracy on 512 held-out paired examples | Verifies cycle term tracks grounding, not decoder error |

### Why this setup validates the claim

EraseKeep-Bench is the right testbed because its paired source-clean variants and six task types expose exactly the failure the idea targets: a semantic selection token can be satisfied by erasing the wrong region, while spatial masks leave boundary and side-effect ambiguity. Region-grounded removal accuracy is the appropriate primary metric because it jointly rewards removing the intended region and reconstructing the rest, so a method cannot win by merely producing clean-looking video with the wrong region erased. EraseAnything tests whether making occupancy an inference-time, reconstruction-coupled output improves grounding over a training-only occupancy head. MiniMax-Remover tests whether a fast text-free remover without explicit occupancy grounding can match the same selection-to-region behavior. ROSE tests whether side-effect-aware, reference-based erasing already captures the grounding signal. The ablation removes only the cycle loss, so any gap between full CycleGround and the ablation is attributable to the cycle-consistency mechanism rather than to the extra grounding pass or the soft occupancy map alone. The two additional ablations isolate the load-bearing assumption: the learned-decoder ablation tests whether a learned inverse collapses to dominant cue statistics, and the L_cyc-on-R ablation tests whether computing the cycle term on the decoded video is dominated by global appearance. The calibration experiment reports FrozenReadout standalone accuracy on 512 held-out paired examples and the readout-error-vs.-cycle-loss curve, so the equivalence between L_cyc and true selection-to-region grounding is checked before any comparison is interpreted. Together these comparisons make the central claim falsifiable: if CycleGround's advantage is not concentrated on semantic-cue and ambiguous-boundary cases, the proposed causal story is wrong.

### Expected outcome and causal chain

**vs. EraseAnything** — On a semantic-cue case where the target object is small and its shadow extends outside the nominal mask, EraseAnything's training-only occupancy head leaves the selection-to-region map unobserved at inference, so the reconstruction can erase a plausible but wrong region or leave associated effects. Our method emits a soft occupancy map at each Euler step and feeds it into reconstruction, while the cycle loss forces the erased region to re-encode to the same selection token. We expect a noticeable gap on semantic-cue and boundary-ambiguous subsets, with near parity on clean spatial-mask cases.

**vs. MiniMax-Remover** — On a case with a vague semantic cue and multiple candidate regions, MiniMax-Remover removes objects without an explicit selection-to-region grounding stream, so its text-free distillation can produce a clean reconstruction that erases the wrong candidate or hallucinates replacement content. Our method conditions reconstruction on an inferred occupancy map and penalizes selection-cycle mismatch, so the erased region must remain identifiable from the cue. We expect higher region-grounded accuracy on semantic-cue cases and only a small gap on unambiguous spatial masks.

**vs. ROSE** — On a case where a shadow or reflection extends beyond the object mask, ROSE's reference-based erasing and side-effect supervision may remove the effect but can still mislocalize the object-correlated region when the cue is semantic rather than spatial. Our method makes the occupancy map an explicit inference-time output consumed by reconstruction and ties it back to the selection token through cycle consistency, so localization and removal are jointly constrained. We expect the largest gain on side-effect and semantic-cue subsets, with parity on simple isolated-object removals.

**vs. ablations and calibration** — The no-cycle ablation is expected to match full CycleGround on easy spatial-mask cases and fall behind on semantic-cue and side-effect subsets; if it matches on the hard subsets, the cycle mechanism is not producing the claimed effect. The learned-decoder ablation is expected to show a smaller or noisier gap than the frozen readout, consistent with decoder collapse; the L_cyc-on-R ablation is expected to show a weaker gap on small erased regions, consistent with global appearance dominance. The calibration experiment is expected to show FrozenReadout standalone accuracy above 0.9 on spatial masks and lower on rare semantic cues, with L_cyc tracking readout error; if L_cyc does not track readout error, the cycle term is not measuring selection-to-region correspondence.

### What would falsify this idea

If CycleGround's gain over the ablation and baselines is uniform across easy spatial-mask cases and hard semantic-cue or side-effect cases, rather than concentrated where selection-to-region grounding is ambiguous, then the cycle-consistency mechanism is not producing the claimed effect. Likewise, if the no-cycle ablation matches full CycleGround on those hard subsets, or if the calibration curve shows L_cyc uncorrelated with FrozenReadout error, the central causal claim is falsified.

## References

1. EraseAnything: A Unified Video Eraser for Objects and Overlays
