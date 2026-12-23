# Composition-Closed Privacy Embeddings for Video Understanding

## Motivation

Existing privacy-preserving video understanding methods, such as the small-encoder/frozen-decoder framework with Linkability Suppression Loss in arXiv:2612.08468, enforce privacy only per clip against a fixed decoder; they do not require the privacy guarantee to remain valid when an attacker aggregates multiple embeddings or adapts the decoder after deployment. This is structural: a single-clip regularizer constrains each embedding individually, so any function that combines embeddings—such as set-based matching, temporal aggregation, or fine-tuned probe—can re-expose identity and cross-recording links that were suppressed clip-by-clip. The same gap appears across the field: Vid-SME shows membership can be inferred from video-model behavior, and EgoPrivacy shows wearer attributes leak from first-person video even zero-shot, so privacy must be defined over sets of embeddings and adaptive attackers rather than isolated clips.

## Key Insight

Privacy invariance under attacker-side aggregation is a closure property of the encoder's embedding distribution: if the encoder is trained against an adversarial family that includes multi-clip composition and decoder adaptation, and a set-level mutual-information regularizer penalizes any predictive dependence that survives composition, then privacy cannot be recovered by post-hoc aggregation because the attacker family used in training already spans the aggregation operators the attacker can apply.

## Method

## Composition-Closed Privacy Layer (CCPL)

**(A) What it is.** CCPL is a training-time layer around a small on-device video encoder that outputs privacy-protected clip embeddings for a frozen cloud VLM decoder. Its inputs are a batch of clips with action/object labels, person and recording identifiers, and a set of attacker probes; its outputs are encoder parameters whose embeddings remain useful for approved questions while satisfying a set-level privacy objective over arbitrary multi-clip subsets and adapted decoders.

**Load-bearing assumption (stated explicitly).** CCPL's closure claim rests on the assumption that the finite, periodically refreshed attacker ensemble A = {A_1..A_4} spans the aggregation operators and adaptive attacks a real adversary can apply, so that minimizing the max over A yields a genuine closure guarantee over arbitrary multi-clip composition and post-deployment decoder adaptation. This assumption is not guaranteed: the space of set functions over embeddings (attention pooling, learned set encoders, pairwise similarity graphs, temporal-order-sensitive aggregation, cross-recording nearest-neighbor retrieval) is not spanned by mean/stack plus a 3-step fine-tuned decoder. We therefore treat the ensemble max as an empirical surrogate, not a certificate, and we verify it with held-out attack operators never seen during training (see (D) and the experiment).

**(B) How it works.**

```pseudocode
# Inputs: encoder E_theta (small on-device VLM), frozen decoder D,
#         batch of clips {(v_i, y_i, p_i, r_i)} where p=person, r=recording
# Hyperparameters: lambda_task=1.0, lambda_link=1.0, lambda_comp=0.5,
#                  lambda_mi=0.2, K_subsets=8, M_attackers=4, inner_steps=3,
#                  alpha_adv=0.1, beta_mi=0.01, refresh_T=100,
#                  heldout_attack_operators={retrieval_linkage, temporal_reversal}

for each training step:
  1. Encode: z_i = E_theta(v_i)                      # clip embeddings
  2. Utility path: yhat_i = D(z_i); L_task = CE(yhat_i, y_i)
  3. Build attacker ensemble A = {A_1..A_M}:
       - A_1: frozen linear probe on z_i for person id
       - A_2: frozen linear probe on z_i for recording id
       - A_3: multi-clip composition probe: input = mean/stack of K_subsets
              embeddings from the same recording, predict person id
       - A_4: adapted decoder probe: fine-tune a copy of D for inner_steps
              on current batch to predict person id from z_i
  4. Inner maximization (attacker adapts):
       for m in A: update A_m for inner_steps to maximize privacy loss
       L_adv = max_m [ CE(A_m(z), private_label) ]
  5. Outer minimization (encoder hides):
       L_link = LSL(z, r)   # inherited single-clip linkability suppression
       L_comp = mean over sampled subsets S of size 2..K_subsets of
                || mean_{i in S} z_i - mean_{j in S'} z_j ||_1  # composition-closure
       L_mi   = MINE_estimator( z_S ; private_label )      # set-level MI bound
       L_total = lambda_task*L_task + lambda_link*L_link
                 + lambda_comp*L_comp + lambda_mi*L_mi
                 + alpha_adv*L_adv
       update theta by gradient descent on L_total
  6. Every T=100 steps, refresh attacker ensemble A from current encoder
     (re-initialize linear probes, re-fine-tune A_4) to prevent stale attackers.
  7. Held-out verification (not used in L_total): every T=100 steps, evaluate
     leakage under heldout_attack_operators = {retrieval_linkage (nearest-neighbor
     cross-recording matching), temporal_reversal (Vid-SME-style natural vs.
     temporally-reversed frame entropy)} and log as the reported privacy metric.
```

**(C) Why this design.** We chose a min-max attacker ensemble over a single fixed probe because a single probe only certifies privacy against one aggregation function, whereas the motivation requires closure over multi-clip fusion and decoder adaptation; the cost is that the inner maximization is slower and can overfit to the current attacker family. We chose a set-level mutual-information estimator (MINE) over the inherited single-clip LSL because LSL constrains each embedding independently and therefore cannot see correlations that only appear when embeddings are combined; the cost is higher variance in the MI estimate, which we control with a small beta_mi and subset sampling. We chose periodic attacker refresh over training a single static adversary because a static adversary becomes stale as the encoder shifts, and closure requires the attacker family to track the encoder's current output distribution; the cost is additional compute and potential oscillation, mitigated by refreshing every 100 steps. This is not a variant of the frozen-decoder LSL framework in arXiv:2612.08468: that method optimizes a per-clip regularizer against a fixed decoder, while CCPL optimizes a set-level closure objective against an adapting attacker ensemble, so a domain expert would not describe it as LSL with extra terms. We explicitly acknowledge that the ensemble is a finite surrogate and add held-out attack operators as the verification metric rather than claiming the ensemble spans all operators.

**(D) Why it measures what we claim.** The set-level MI estimate measures composition-closure privacy because under the assumption that the MINE critic is trained to convergence on the sampled subsets, its value is monotone in the predictive dependence between composed embeddings and private labels; this assumption fails when subsets are too small or the critic underfits, in which case the estimate reflects sampling noise rather than residual leakage. The inner-max attacker loss measures adaptive-attacker privacy because under the assumption that the attacker ensemble spans the aggregation operators available to a real attacker (mean fusion, stacking, and decoder fine-tuning), the maximum over the ensemble is an empirical surrogate for worst-case attacker success; this assumption fails when an attacker uses an aggregation operator outside the ensemble, in which case the loss reflects only the covered attack family. The composition-closure regularizer measures invariance of set-level embedding statistics because under the assumption that same-recording subsets should have indistinguishable aggregate statistics after privacy protection, the L1 distance between subset means is a direct measure of residual linkability; this assumption fails when legitimate task-relevant variation differs across recordings, in which case the regularizer penalizes useful signal rather than leakage. The utility path measures task preservation because under the assumption that the frozen decoder's approved-question accuracy is the intended utility, cross-entropy on approved labels is a faithful proxy; this assumption fails when the decoder is later adapted, in which case utility measured on the frozen decoder may not transfer. The held-out attack operators measure whether the training-time ensemble max is a valid surrogate: retrieval_linkage and temporal_reversal are never included in L_total, so any leakage they expose is evidence that the ensemble does not span the attacker space; this assumption fails when the held-out operators are themselves within the ensemble's span, in which case the verification is circular.

## Contribution

(1) A composition-closed privacy layer (CCPL) that replaces single-clip linkability suppression with a min-max objective over an attacker ensemble spanning multi-clip fusion and decoder adaptation, plus a set-level mutual-information regularizer over composed embeddings. (2) A design principle that privacy for video understanding must be defined as closure under attacker-side aggregation, with periodic attacker refresh as the mechanism that keeps the closure condition aligned with the encoder's evolving output distribution. (3) An evaluation protocol that measures privacy under multi-clip composition and adapted-decoder attackers rather than only single-clip probes.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | Toyota Smarthome and Charades | Multi-clip recordings with identities; matches privacy threat |
| Primary metric | Task accuracy at fixed privacy budget | Utility under matched leakage, not leakage alone |
| Baseline | Standard collaborative inference | No privacy protection; upper utility reference |
| Baseline | LSL per-clip regularization | Single-clip linkability suppression; no set-level closure |
| Baseline | Fixed single-probe adversarial training | Non-adaptive attacker; no composition or decoder adaptation |
| Ablation-of-ours | CCPL without set-level MI and composition terms | Isolates contribution of closure objective |
| Held-out attack metric | Retrieval-based cross-recording linkage and Vid-SME-style temporal-reversal attack, never used in L_total | Tests whether ensemble max is a valid surrogate |
| Calibration sweep | lambda_comp in {0.0, 0.1, 0.5, 1.0, 2.0}, report L_comp vs. actual attacker linkage | Checks L_comp tracks real leakage, not variance collapse |

### Why this setup validates the claim

This design tests the central claim that privacy must be enforced over sets of clips and against adapting attackers, not merely per clip against a fixed probe. Standard collaborative inference establishes the utility ceiling and the unprotected leakage floor, so any privacy gain can be read against a known reference. The LSL per-clip baseline tests the sub-claim that single-clip regularization is insufficient once an attacker combines multiple embeddings from the same recording; if CCPL only matches LSL, the closure claim is unsupported. The fixed single-probe baseline tests the sub-claim that a static attacker underestimates leakage under decoder adaptation and multi-clip fusion. The ablation removes the set-level MI and composition terms while keeping the attacker ensemble, so any remaining gap isolates the closure objective from adversarial training alone. Using task accuracy at a fixed privacy budget is the right primary metric because it forces privacy gains to be compared at equal leakage, preventing trivial utility collapse from masquerading as success. The held-out attack operators are the load-bearing verification: because retrieval_linkage and temporal_reversal are never in L_total, leakage they expose directly tests the assumption that the finite ensemble spans the attacker space. The lambda_comp calibration sweep tests whether L_comp is a valid proxy for linkage or merely a variance-collapse regularizer.

### Expected outcome and causal chain

**vs. Standard collaborative inference** — On a case where two clips from the same recording are encoded and an attacker matches them, the baseline produces high clip re-identification and recording linkage because raw embeddings retain identity and location cues. Our method instead suppresses same-recording aggregate statistics and set-level dependence because the composition and MI terms penalize exactly the correlations that multi-clip attackers exploit. We expect a large drop in re-identification and linkage with task accuracy close to the unprotected baseline, mirroring the reported pattern of roughly 0.84 to 0.31 re-identification at near-parity accuracy.

**vs. LSL per-clip regularization** — On a case where an attacker averages or stacks several embeddings from one recording, the LSL baseline produces weak protection because its regularizer constrains each embedding independently and cannot see cross-clip correlations. Our method instead optimizes a set-level objective over sampled subsets, so the aggregate statistics that enable linkage are directly penalized. We expect a noticeable gap on multi-clip composition attacks and on recording linkage, while single-clip re-identification is comparable to LSL, indicating the gain is concentrated where the predicted failure mode occurs.

**vs. Fixed single-probe adversarial training** — On a case where the attacker fine-tunes a copy of the cloud decoder to recover private labels, the fixed-probe baseline produces overestimated privacy because its static linear probe becomes stale as the encoder shifts. Our method instead refreshes the attacker ensemble and includes an adapted-decoder probe in the inner maximization, so the encoder hides against the attack family that actually matters. We expect the fixed-probe baseline to show a privacy gap under decoder adaptation that CCPL closes, with the largest difference on the adapted-decoder attack and little difference on the frozen linear probe.

**vs. Held-out attack operators (retrieval_linkage, temporal_reversal)** — On a case where an attacker uses an operator never seen in training, the ensemble-max surrogate may overestimate privacy because the operator lies outside the ensemble's span. We expect CCPL to reduce but not eliminate held-out leakage; the residual gap between ensemble-max leakage and held-out leakage is the empirical measure of how far the finite ensemble is from spanning the attacker space. If held-out leakage remains high while ensemble-max leakage is low, the load-bearing assumption is falsified and the closure claim is unsupported.

### What would falsify this idea

If CCPL's privacy gain over LSL is uniform across single-clip and multi-clip attacks rather than concentrated on composition and adapted-decoder attacks, the closure mechanism is not doing the claimed work. If the ablation without set-level MI and composition terms matches full CCPL on multi-clip linkage, the central set-level claim is wrong. If held-out attack operators (retrieval_linkage, temporal_reversal) expose leakage comparable to the unprotected baseline while ensemble-max leakage is low, the finite attacker ensemble does not span the attacker space and the closure claim is falsified. If the lambda_comp sweep shows L_comp decreasing while actual attacker linkage stays flat or increases, L_comp is measuring variance collapse rather than linkability.

## References

1. Privacy-Preserving Video Understanding with Small Vision-Language Models
