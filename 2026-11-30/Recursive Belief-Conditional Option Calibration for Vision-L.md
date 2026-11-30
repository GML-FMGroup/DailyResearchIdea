# Recursive Belief-Conditional Option Calibration for Vision-Language-Action Models

## Motivation

Across the vision-language-action model family, the action or option head conditions its distribution on a single static multimodal state and query, with no explicit recursive belief state whose evolution could be tested for calibration. LightDecision-1 exemplifies this: its permutation-equivariant option head compares options jointly given one shared multimodal state, and its post-training RL calibration is defined relative to that static state, so the reported option probabilities are not calibrated conditional on a task-relevant posterior over latent variables such as object pose or option feasibility. CoT-VLA adds visual chain-of-thought but still produces a short action sequence from a static conditioning context, and OTTER freezes encoders and extracts text-aligned features without any belief update either. The structural gap is that no ancestor in this tree maintains a recursively updated belief and re-normalizes the option distribution after each update, so calibration is only ever established against a feed-forward state.

## Key Insight

If the option kernel is re-normalized after every recursive belief update and trained with a strictly proper scoring rule on held-out belief-conditioned option outcomes, then the resulting option probabilities are calibrated conditional on the posterior over task-relevant latent variables rather than on a single static multimodal state, because the proper scoring rule's minimum is attained exactly at the belief-conditional predictive distribution.

## Method

**What it is.** We introduce BOC-VLA (Belief-conditional Option Calibration for Vision-Language-Action models). Inputs: a stream of camera observations and a language instruction; at each step it outputs a distribution over a variable natural-language option set together with an updated recursive belief state over task-relevant latents (object pose, goal satisfaction, option feasibility).

**Load-bearing assumption (stated explicitly).** The calibration claim holds only if the 32-d-per-variable GRU belief b_t is a sufficient statistic for the task-relevant latents, i.e. P(option | b_t, h_t) = P(option | true latent state). A strictly proper scoring rule guarantees calibration only to the distribution realized at its conditioning variable; if b_t is a lossy self-generated summary, the population minimizer is P(option | b_t), the model's own posterior, not P(option | latent state). To make the proper-scoring-rule guarantee apply to the true conditional, b_t is anchored to an externally grounded latent target during training (step 8a) and the calibration log score is evaluated on held-out steps conditioned on a held-out posterior from a separately trained encoder (step 8b), not on b_t drawn from the model's own posterior. If neither anchor nor independent posterior is available, the claim is restated as calibration to the model's own belief.

**How it works.**

```pseudocode
# BOC-VLA inference/training step at time t
inputs: observation o_t, instruction l, previous belief b_{t-1}, option set O = {o_1..o_K}

1. Encode multimodal state:      h_t = VLM_backbone(o_t, l)            # frozen encoder, as in OTTER
2. Belief update (recursive):    b_t = BeliefUpdater(b_{t-1}, h_t)     # 1-layer GRU, 32-d latent per variable
3. Option branch encoding:       for each option o_k:  z_k = OptionBranch(o_k, h_t, b_t)   # width 256
4. Permutation-equivariant head: logits_k = EquivAttention({z_j}_{j=1..K})_k  # 4 heads, order-invariant
5. Belief-conditional re-normalization:
        p_k = softmax_k( logits_k + log q_k(b_t) )   # q_k(b_t) = belief-conditioned prior over option k
6. Sample / argmax option; execute; observe next o_{t+1}

# Training (post-training phase)
7. Supervised warm start on hard and soft option labels (as in LightDecision-1), soft-label temperature 1.0
8. Belief-conditional proper-scoring calibration (loss weight 1.0):
   8a. Belief anchoring: auxiliary loss L_anchor = || b_t - g(latent_target_t) ||^2, where latent_target_t is an observable proxy for the latents (object pose / feasibility labels, or privileged simulator state) and g is a fixed linear projection to the 32-d belief space; backprop through BeliefUpdater only.
   8b. Held-out calibration: for each held-out step, condition on b_t^held drawn from a held-out posterior produced by a separately trained encoder (a particle filter over the GRU posterior, 64 particles), compute p_k(b_t^held), and evaluate
        loss = - sum_k y_k * log p_k(b_t^held)          # log score = strictly proper scoring rule
   backprop through BeliefUpdater and EquivAttention; encoder frozen.
9. Optional RL fine-tune with the same log-score reward, unbiased gradient estimate
```

Hyperparameters: belief latent dimension 32 per variable, GRU belief updater with 1 layer, option branch width 256, equivariant attention with 4 heads, calibration loss weight 1.0, soft-label temperature 1.0, anchor loss weight 0.5, held-out particle count 64.

**Why this design.** We chose a recursive GRU belief updater over a transformer over the full history because the belief must be a compact sufficient statistic that can be re-normalized at every step without re-encoding the whole trajectory, accepting the cost that long-horizon dependencies beyond the GRU's memory are compressed. We chose to re-normalize the permutation-equivariant option distribution by adding a belief-conditioned log-prior q_k(b_t) rather than re-running the full equivariant head on b_t, because this preserves exact order invariance of the head while injecting belief information, accepting the cost that the prior is a lower-capacity correction than a full belief-conditioned attention pass. We chose a strictly proper log score over the RL calibration used in LightDecision-1 because the log score's minimum is attained at the true conditional distribution, which is exactly the calibration target we need, accepting the cost that the loss is more sensitive to overconfident errors than a Brier-type score. We chose to freeze the VLM encoder (following OTTER) because the calibration signal should update the belief and option head, not the semantic alignments, accepting the cost that encoder-level belief-relevant features are not adapted. A domain expert would not describe BOC-VLA as a variant of LightDecision-1 because LightDecision-1 conditions its permutation-equivariant head on a single static multimodal state and calibrates with RL reward, whereas BOC-VLA introduces a recursive belief state whose evolution is part of the conditioning and uses a proper scoring rule on belief-conditioned option outcomes as the calibration signal.

**Why this measures what we claim.** The log-score loss on p_k(b_t^held) measures belief-conditional calibration of the option distribution because the strictly proper scoring rule's population minimizer is the true conditional distribution P(option | b_t^held, h_t), under the assumption that the held-out belief draws b_t^held are sampled from a held-out posterior produced by a separately trained encoder and that the option outcomes are conditionally independent of the static state given b_t^held; this assumption fails when the held-out posterior is itself misspecified, in which case the log score reflects calibration to that posterior rather than to the true latent state. The belief anchoring loss L_anchor measures belief sufficiency because it forces b_t to be predictive of the observable latent proxy, under the assumption that the proxy captures the task-relevant latents; this assumption fails when the proxy omits a latent that matters for option outcomes, in which case b_t is anchored only to the modeled latents. The permutation-equivariant attention head measures order-invariant option comparison because its output is invariant to option reordering by construction, under the assumption that option identity is carried entirely by the branch encoding z_k; this assumption fails when options share surface tokens and branch encodings collide, in which case the head reflects token similarity rather than option semantics. The belief-conditioned prior q_k(b_t) measures the belief's influence on option feasibility because it is a monotone function of the posterior over feasibility latents, under the assumption that feasibility is a deterministic function of the belief variables; this assumption fails when feasibility depends on unmodeled dynamics, in which case q_k reflects only the modeled latents. The recursive GRU update measures belief evolution because its hidden state is a deterministic function of the observation history, under the assumption that the GRU's memory is sufficient for the task horizon; this assumption fails on very long horizons, in which case b_t reflects a truncated history.

## Contribution

['A novel vision-language-action architecture, BOC-VLA, that maintains an explicit recursive belief state over task-relevant latents and re-normalizes a permutation-equivariant option distribution after each belief update via a belief-conditioned log-prior.', 'A belief-conditional calibration training procedure that uses a strictly proper log scoring rule on held-out belief draws, replacing static-state RL calibration and providing a design principle for calibrating option probabilities conditional on a posterior.', 'An analysis of when belief-conditioned option calibration diverges from static-state calibration, identifying belief sufficiency as the binding condition.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | Real-world manipulation with variable option sets, split into feasibility-flip and stationary episodes (balanced 50/50, 512 calibration examples, 128 held-out episodes) | Tests belief-conditional calibration under open option sets and non-stationary latents |
| Primary metric | Belief-conditional log score on held-out options, conditioned on a held-out posterior (64-particle filter from a separately trained encoder) | Strictly proper; directly targets the calibration claim under the anchored belief |
| Secondary metric | Latent-state probe accuracy: linear probe from b_t to ground-truth object pose and feasibility labels | Tests belief sufficiency directly, attributing gain to belief conditioning rather than extra parameters |
| Baseline | LightDecision-1 | Tests whether recursive belief beats static-state conditioning |
| Baseline | CoT-VLA | Tests whether belief calibration beats visual CoT planning |
| Baseline | OTTER | Tests whether belief-conditioned prior beats frozen semantic alignment |
| Ablation-of-ours | BOC-VLA without belief prior (q_k=1) | Isolates the belief-conditioned re-normalization contribution |
| Ablation-of-ours | BOC-VLA without belief anchoring (L_anchor=0) | Tests whether the sufficiency anchor is doing the claimed work |
| Ablation-of-ours | BOC-VLA with learned feasibility classifier replacing q_k(b_t) | Tests whether the monotone-prior assumption is doing the work |

### Why this setup validates the claim

The central claim is that a recursive belief state, injected as a belief-conditioned log-prior into a permutation-equivariant option head and calibrated with a strictly proper log score on an externally grounded belief, yields better belief-conditional option calibration than static-state conditioning or visual chain-of-thought planning. The dataset must contain variable natural-language option sets and non-stationary task-relevant latents (object pose, goal satisfaction, feasibility), so that belief evolution matters; real-world manipulation with language-conditioned option sets supplies exactly that, and the balanced feasibility-flip / stationary split makes the predicted localization testable. The primary metric, the belief-conditional log score evaluated on a held-out posterior, is the right detector because it is strictly proper and conditioned on an independently produced belief, so its population minimum is the true conditional distribution and a method that merely sharpens confidence cannot game it. The latent-state probe accuracy is the sufficiency check: if b_t does not predict ground-truth pose and feasibility, the calibration gain cannot be attributed to belief sufficiency. LightDecision-1 tests the sub-claim that a recursive belief beats a single static multimodal state; CoT-VLA tests whether explicit belief calibration beats implicit visual planning; OTTER tests whether belief-conditioned feasibility priors beat frozen semantic alignment alone. The ablation removing q_k(b_t) isolates the belief-injection mechanism; the ablation removing L_anchor isolates the sufficiency anchor; the learned-feasibility-classifier ablation tests the monotone-prior assumption. Together these form a falsifiable test because the predicted effect is localized — improvement should concentrate where belief sufficiency matters (long horizons, feasibility-dependent options) and vanish where it does not.

### Expected outcome and causal chain

**vs. LightDecision-1** — On a case where an option's feasibility flips mid-episode because an object has moved out of reach, the baseline produces a confident distribution over the now-infeasible option because its permutation-equivariant head conditions on a single static multimodal state with no memory of the earlier pose. Our method instead re-normalizes the option distribution with a belief-conditioned log-prior q_k(b_t) whose GRU state tracks the pose change and is anchored to pose labels via L_anchor, so we expect a noticeable log-score gap concentrated on feasibility-flip episodes and near-parity on stationary episodes, with the latent-state probe showing b_t predicts pose and feasibility above chance.

**vs. CoT-VLA** — On a case requiring several sequential sub-goals where an early action invalidates a later planned goal, the baseline produces a visually plausible future-frame goal that no longer matches the achieved state because its chain-of-thought commits to image goals without a recursive feasibility estimate. Our method instead maintains b_t across steps and down-weights options whose feasibility latents have degraded, so we expect a lower log score on multi-stage episodes and parity on single-stage ones.

**vs. OTTER** — On a case where the language instruction is semantically aligned but the task-relevant object has drifted, the baseline produces a sharp distribution over the instruction-aligned option because its frozen encoder preserves semantic alignment but carries no task-state belief. Our method instead adds the belief-conditioned prior on top of the same frozen features, so we expect gains concentrated on drift cases and parity where the scene is static, with the ablation (q_k=1) recovering the baseline pattern.

### What would falsify this idea

If the log-score improvement over LightDecision-1 is uniform across stationary and feasibility-flip episodes rather than concentrated where belief sufficiency is predicted to matter, or if the latent-state probe shows b_t does not predict ground-truth pose and feasibility, the central claim that recursive belief conditioning drives the gain would be wrong. Likewise, if removing the belief prior (q_k=1) or the anchoring loss (L_anchor=0) leaves the score unchanged, the belief-injection or sufficiency mechanism is not doing the work we claim.

## References

1. LightDecision-1: An Open-Vocabulary Probabilistic Multimodal Decision Model
