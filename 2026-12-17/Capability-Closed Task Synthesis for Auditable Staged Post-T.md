# Capability-Closed Task Synthesis for Auditable Staged Post-Training

## Motivation

Across post-training pipelines, quality is judged by aggregate downstream scores, so the task distribution that produced those scores is not identifiable or auditable from the verification signals, and a pipeline can silently drop a capability while its benchmark average rises. Apriel Agent Preview is a concrete instance: AutoSynthData generates verifiable tasks targeting capability gaps with controlled difficulty, then staged training, distillation, and merging consolidate specialists, but the abstract reports no per-capability coverage invariant, no re-check of verification witnesses after distillation or merging, and no bounded accounting of capability loss. The root cause is structural: without a typed certificate attached to each task and a closure invariant over the union of verified capability tags, there is no compositional object whose preservation or loss can be measured across stages.

## Key Insight

A capability ledger closed by a typed verification certificate is a monotone object under staged training, distillation, and merging, so capability coverage can only be preserved or explicitly decremented and reported, never silently lost.

## Method

**What it is.** CCT (Capability-Closed Task synthesis) wraps AutoSynthData so that every generated task is emitted as a typed record `(capability_tag, difficulty_bin, verification_witness)` and every post-training stage must accept a ledger `L = {tag -> (task_ids, witness_hashes, difficulty_histogram)}` and emit a ledger `L'` together with a per-tag closure report. The ledger is split into two disjoint partitions per tag: `L_train` (tasks the model is optimized on) and `L_probe` (a held-out, never-trained-on certified probe set, 20% of each tag's certified tasks, stratified across difficulty bins 1..5, fixed before any training and frozen by `witness_hash`). Inputs: a capability-gap taxonomy, an AutoSynthData generator, a verifier for each task family, and the staged training/distillation/merging schedule; outputs: a post-trained model plus an auditable ledger chain `L_0 -> L_1 -> ... -> L_k` with per-tag preservation or bounded loss, reported separately for `L_train` and `L_probe`.

**Load-bearing assumption (stated explicitly).** CCT assumes that a task's deterministic verification witness passing on the current model's output is a valid, stage-invariant measurement of that capability tag's retention, so that per-tag ledger counts and closure ratios track capability coverage rather than witness-passing. This assumption is named A. It fails (failure mode F) when the witness is weak (e.g. a format check that passes without the underlying capability) or when the verifier version drifts between stages. CCT therefore (i) computes CLOSURE only over `L_probe`, whose witnesses are never used as a training reward, (ii) attaches a witness-strength calibration to every certificate, and (iii) reports closure ratios stratified by `witness_type` and by verifier version, so that a tag is reported `preserved` only if it passes a witness the model was never optimized against.

**How it works.**
```pseudocode
# Phase 0: taxonomy, certificate schema, witness-strength calibration
CAPS = taxonomy of capability-gap tags (e.g. cross_app_workflow, policy_customer_service,
       knowledge_grounded_support, spreadsheet_analysis, plus a broad_capability control set)
CERT = (task_id, cap_tag, difficulty_bin in {1..5}, witness_type in {executable, reference_solution, format_check},
        witness_payload, verifier_id, verifier_version, witness_hash, witness_strength)
# witness_strength = pass rate of a fixed weak calibration model (the untuned base model) on this witness,
# measured once at synthesis time over the 20% probe partition; witnesses with base pass rate > 0.5 are
# tagged witness_type=format_check and reported separately, never pooled with executable witnesses.
PROBE_FRACTION = 0.20   # per tag, stratified over difficulty bins 1..5

# Phase 1: certified synthesis
def synth(cap_gap, target_bin, n):
    tasks = AutoSynthData.generate(cap_gap, controlled_difficulty=target_bin, n=n)
    certs = []
    for t in tasks:
        w = verifier_for(cap_gap).produce_witness(t)   # executable check or reference solution
        if verifier_for(cap_gap).check(t, w) is True:
            certs.append(CERT(t.id, cap_gap, target_bin, w.type, w.payload,
                              verifier_id, verifier_version, sha256(w), strength=base_pass_rate(t)))
    return certs

# Phase 2: ledger construction, train/probe split, and closure invariant
def build_ledger(certs):
    L = defaultdict(list)
    for c in certs: L[c.cap_tag].append(c)
    L_train, L_probe = {}, {}
    for tag, cs in L.items():
        cs = sorted(cs, key=lambda c: (c.difficulty_bin, c.task_id))
        n_probe = max(1, int(PROBE_FRACTION * len(cs)))
        L_probe[tag] = cs[:n_probe]      # frozen, never passed to train()
        L_train[tag] = cs[n_probe:]
    return L_train, L_probe

CLOSURE(L_probe, L_probe_prev, epsilon=0.02):
    # invariant computed ONLY over the held-out probe partition:
    # for every tag present in L_probe_prev, |L_probe[tag]| >= (1-epsilon)*|L_probe_prev[tag]|
    # OR the tag is explicitly marked DROPPED with a reason and reported.
    report = {}
    for tag in L_probe_prev:
        kept = len(L_probe.get(tag, []))
        need = (1-epsilon)*len(L_probe_prev[tag])
        by_type = {wt: (sum(1 for c in L_probe.get(tag, []) if c.witness_type == wt),
                        sum(1 for c in L_probe_prev[tag] if c.witness_type == wt))
                   for wt in ('executable', 'reference_solution', 'format_check')}
        report[tag] = {'status': 'preserved' if kept >= need else ('dropped' if kept == 0 else 'degraded'),
                       'ratio': kept / max(1, len(L_probe_prev[tag])), 'by_witness_type': by_type}
    return report

# Phase 3: staged training with re-checked certificates
L_train, L_probe = build_ledger(synth_all(CAPS))
L_probe_prev = copy(L_probe)
for stage in [foundation, specialization_1, specialization_2, ...]:
    tasks = select_from(L_train, stage.cap_tags, stage.difficulty_range)   # probe tasks never selected
    model = train(model, tasks)                       # SFT/RL as in AutoSynthData
    # re-check witnesses against the current model's outputs, on the probe partition only
    L_probe = {tag: [c for c in cs if verifier_for(tag).check(model_output(model, c.task_id), c.witness)]
               for tag, cs in L_probe.items()}
    report = CLOSURE(L_probe, L_probe_prev)
    log(stage, report)
    L_probe_prev = copy(L_probe)

# Phase 4: distillation and merging under the same invariant
specialists = [train(model, L_train_for(tag)) for tag in specialist_tags]
merged = merge(specialists)                            # weight merge as in Apriel
L_probe_merged = {tag: [c for c in cs if verifier_for(tag).check(model_output(merged, c.task_id), c.witness)]
                  for tag, cs in L_probe.items()}
final_report = CLOSURE(L_probe_merged, L_probe_initial)
assert all(r['status'] != 'dropped' for r in final_report.values()) or report_drops(final_report)
```

**Why this design.** We chose an executable verification witness over a scalar reward or LLM-judge score because a witness is re-checkable by a deterministic verifier after every stage, accepting the cost that witness construction is limited to task families with checkable answers and that some enterprise capabilities (e.g. open-ended policy tone) can only be covered by a weaker witness type; we record `witness_type` and `witness_strength` so the ledger is honest about this. We chose a per-capability ledger with a fixed epsilon-closure invariant over a single aggregate benchmark because aggregate scores cannot distinguish a pipeline that traded one capability for another, accepting the cost that the invariant is conservative and will flag benign redistribution as degradation. We chose to re-check certificates against the *current* model after distillation and merging rather than trusting the training-set ledger, because distillation and weight merging can silently overwrite specialist behavior; this costs one forward pass per certified probe task per stage (20% of the certified set, so ~0.2x the training-set forward cost), which is small relative to the ~12,500 GPU-hour training budget but non-trivial at scale. We chose a typed certificate schema with verifier versioning over free-form metadata because re-checking requires the verifier used at synthesis time to be reproducible, accepting the cost of maintaining verifier versions. We chose to compute CLOSURE only over the held-out probe partition because the training partition is the reward the model was optimized against, so its pass rate measures witness-satisfaction rather than capability retention. This is not a variant of AutoSynthData's difficulty-staged generation: AutoSynthData produces verifiable tasks but has no ledger, no closure invariant, and no post-distillation re-verification, so it cannot report which capability tags survived a merge.

**Why it measures what we claim.** The probe ledger count `|L_probe[tag]|` after re-checking measures capability coverage for that tag because the assumption is that a task whose verification witness still passes under the current model's output is evidence that the capability is retained, and because the probe tasks were never used as a training reward; this assumption fails when the witness is weak (e.g. a format check that passes without the underlying capability), in which case the count reflects witness-passing rather than capability, which is why closure ratios are reported stratified by `witness_type` and `witness_strength`. The closure ratio `|L_probe[tag]| / |L_probe_prev[tag]|` measures preservation across a stage because the assumption is that the same certified probe task set is re-evaluated under the same verifier version; this fails when verifier versions drift or probe tasks are held out, in which case the ratio reflects verifier change rather than model change, which is why the same probe set is re-run under two verifier versions to bound drift. The `difficulty_bin` histogram measures controlled-difficulty calibration because the assumption is that the generator's difficulty label is validated by the witness's pass rate on a held-out probe model; this fails when the probe model is too weak or too strong, in which case the histogram reflects label noise. The `witness_type` field measures verifiability strength because the assumption is that executable witnesses are strictly stronger than judge scores; this fails when a task family has no executable witness, in which case the ledger marks that tag as weakly verified rather than hiding it.

## Contribution

(1) A capability-closure ledger and invariant for AutoSynthData-style post-training, in which every generated task carries a typed certificate (capability tag, controlled difficulty bin, re-checkable verification witness) and every stage must emit a per-tag preservation or bounded-loss report. (2) A re-verification protocol that re-checks certificates against the current model after staged training, distillation, and weight merging, making capability loss identifiable from the verification signal rather than only from aggregate benchmarks. (3) An auditable ledger chain artifact that exposes the task distribution and its per-capability composition at each stage of an enterprise-agent post-training recipe.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Certified capability-gap task suite, split 80% `L_train` / 20% held-out `L_probe` per tag (stratified over difficulty bins 1..5) | Probe tasks are never trained on, so closure is not memorization |
| Primary metric | Per-tag probe closure ratio after merge, stratified by `witness_type` | Detects silent capability loss, not aggregate scores |
| Secondary metric | Witness-strength calibration: Spearman correlation between probe witness pass rate and independent capability judgment (held-out judge model + 200 human-labeled items per tag) | Tests whether witness pass rate tracks capability |
| Secondary metric | Verifier-drift bound: probe closure ratio re-computed under two verifier versions on the same frozen probe set | Separates verifier change from model change |
| Baseline | AutoSynthData staged recipe | Same generator without ledger or closure invariant |
| Baseline | Task-count bookkeeping baseline (per-tag task counts logged, no typed certificate, no re-verification) | Isolates what the typed certificate and re-check add |
| Baseline | Gemma base model | Untuned reference for capability coverage |
| Baseline | Peer-sized open-weight model | Tests whether gains exceed scale-matched training |
| Ablation-of-ours | No post-merge re-verification | Isolates value of re-checking certificates |
| Ablation-of-ours | Closure computed on `L_train` instead of `L_probe` | Isolates the reward-hacking gap between training and probe partitions |
| Ablation-of-ours | Pooled closure (all `witness_type` together) vs stratified | Isolates whether weak witnesses mask capability loss |

### Why this setup validates the claim

The central claim is that a typed, per-capability ledger with a closure invariant and post-merge re-verification can detect and prevent silent capability loss that aggregate benchmarks miss, under the explicit assumption A that witness pass rate is a sufficient statistic for capability retention. The AutoSynthData baseline uses the same generator and staged schedule but lacks the ledger, so any gap between it and CCT isolates the ledger-and-closure mechanism rather than task quality. The task-count bookkeeping baseline already tracks per-tag counts, so any remaining gap isolates what the typed certificate, witness-strength calibration, and re-verification add. The Gemma base and peer-sized baselines anchor whether observed per-tag preservation reflects genuine retention rather than a floor effect. The no-re-verification ablation removes only post-merge re-checking, testing whether that step is what catches overwritten specialist behavior. The `L_train`-closure ablation directly tests assumption A: if closure on `L_train` is high while closure on `L_probe` is low, the witness is being satisfied without capability retention, which is the failure mode F the design is built to expose. The witness-strength calibration and verifier-drift re-run bound the two ways A can break. Per-tag probe closure ratio is the right primary metric because it directly operationalizes the invariant over a set the model was never optimized against: aggregate scores can stay flat while one capability tag is traded for another, whereas probe closure ratios expose exactly that redistribution. Together these form a falsifiable test: if CCT's advantage appears only on aggregate metrics and not on per-tag probe closure, or if `L_train` and `L_probe` closure agree everywhere, the mechanism claim fails.

### Expected outcome and causal chain

**vs. AutoSynthData staged recipe** — On a case where specialization stages then weight-merge specialists, the baseline produces a merged model whose aggregate score looks fine but whose policy-governed customer-service tag has silently degraded, because it has no per-tag ledger and never re-checks witnesses after merging. Our method instead re-runs each certified probe witness against the merged model and reports the degraded tag via CLOSURE, because the ledger and re-verification step make overwrite visible. We expect a noticeable gap on per-tag probe closure ratios for specialist tags that were merged, with near-parity on tags untouched by merging.

**vs. Task-count bookkeeping baseline** — On a case where a specialist tag is overwritten by a merge, the bookkeeping baseline logs that the tag's tasks were present in the training set and reports no loss, because it never re-checks outputs. Our method instead reports a probe closure ratio below 1-epsilon for that tag, because the typed certificate carries a re-checkable witness. We expect the gap to be concentrated on tags whose witnesses are executable, with smaller gaps on `format_check` tags where both methods are weak.

**vs. Gemma base model** — On a case where a capability-gap task requires cross-application workflow reasoning, the base model produces plausible but unverified outputs that fail the executable witness, because it was never post-trained on certified tasks for that tag. Our method instead trains on witness-certified tasks and re-checks them on the held-out probe set, so the tag's probe ledger count reflects retention on tasks never optimized against. We expect CCT to show substantially higher probe closure ratios on the targeted capability tags while remaining close to base on the broad-capability control set, indicating no collateral regression.

**vs. Peer-sized open-weight model** — On a case where a peer-sized model was trained on aggregate data, it may match overall benchmark scores while underperforming on a narrow enterprise tag, because aggregate training does not guarantee per-tag coverage. Our method instead enforces a per-tag closure invariant over the probe set, so it should preserve narrow tags even when aggregate performance is comparable. We expect a concentrated gap on the narrowest capability tags, with parity on aggregate scores, which is the signature the ledger is designed to surface.

**vs. Ablation: closure on `L_train` instead of `L_probe`** — On a case where the model is trained to satisfy a format-check witness, the `L_train` closure ratio stays near 1.0 while the `L_probe` closure ratio drops, because the training partition is the reward the model was optimized against. Our method reports the drop on `L_probe`, because probe witnesses are never used as a training reward. We expect the `L_train`-minus-`L_probe` closure gap to be largest on `format_check` tags and smallest on `executable` tags, which is the direct test of assumption A.

### What would falsify this idea

If CCT's per-tag probe closure ratios are uniformly no better than AutoSynthData's across all tags, or if the ablation without post-merge re-verification shows identical closure reports, then the ledger-and-recheck mechanism is not doing the claimed work and the central claim is wrong. A second falsifier: if `L_train` closure and `L_probe` closure agree within noise on every tag, then witness pass rate is not decoupled from capability retention and the probe split adds nothing; a third: if probe closure ratios change materially between two verifier versions on the same frozen probe set, the measurement is verifier drift rather than capability loss.

## References

1. Apriel Agent Preview: Efficient Post-Training for Enterprise Agents
