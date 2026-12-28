# Identifiability-Stratified Day Attribution for Egocentric Memory Benchmarks

## Motivation

EgoSandbox/EgoDays composes 28-day near-duplicate egocentric histories and generates grounded QA pairs, but the benchmark never establishes whether a queried detail is uniquely attributable to one day given the composed schedule; this is why the best memory method reaches only 43.4% accuracy versus 77.7% with evidence frames given, and why analysis shows methods fail to identify the right day even when relevant evidence is retained (E2, E7). The root cause is structural: cross-day discrimination is left implicit in synthetic routine recombination, so generic retrieval can surface relevant evidence without any mechanism that contrasts candidate days on schedule-derived discriminative events, and evaluation cannot separate inherently ambiguous questions from memory failures.

## Key Insight

A question's day-attribution difficulty is a property of the composed schedule's counterfactual event signatures—not of the memory model—so conditioning evaluation on a model-free identifiability score and forcing the memory index to contrast candidate days on those signatures separates genuine day-disambiguation ability from retrieval luck.

## Method

**What it is.** We introduce IDA (Identifiability-stratified Day Attribution), an evaluation protocol plus memory-index mechanism for EgoSandbox/EgoDays. Inputs: the composed multi-day schedule (per-day event lists, timestamps, recording provenance), generated QA pairs, the composed footage itself (used only for the empirical visual-separability term), and a memory method's index over the 28-day history. Outputs: per-question identifiability scores, a stratified/filtered benchmark, and a day-attribution answer with a calibrated confidence.

**Load-bearing assumption (stated explicitly).** We assume that a question's day-attribution difficulty is determined by the composed schedule's symbolic deviation signatures (event type, time-window, object, location) relative to a per-slot modal routine template, so that a model-free id_score computed from the schedule alone is a valid, unbiased stratifier of whether the gold day is recoverable from the video. This assumption is not taken on faith: because the schedule is a symbolic abstraction of recombined Ego4D recordings, the same symbolic slot can be realized by visually distinct footage and two symbolically distinct signatures can be visually indistinguishable. We therefore (i) replace the per-slot majority template with a leave-one-day-out template so a day's own events cannot contaminate its routine baseline, (ii) multiply the symbolic separability term by an empirical visual-separability term estimated from the actual composed footage, and (iii) carve out the evidence-frames-given oracle's residual errors as an explicit 'unanswerable-by-construction' stratum rather than counting them as memory failure. The assumption is thus made testable rather than assumed.

**How it works.**

```pseudocode
# Event-signature schema (concrete fields)
# event = {type: str, time_window: [t_start, t_end] in 5-min bins,
#          object: str, location: str, provenance: recording_id}
# sim(a, b) = 1.0 if type==type and object==object and location==location
#             and |t_start_a - t_start_b| <= 2 bins (10 min)
#             else 0.0  (exact-match similarity; no learned embedding)
# sigma(d): extracted from the QA pair's grounded evidence span by matching
#           the queried detail d against the schedule event list; if multiple
#           events match, sigma(d) is the set of all matching events.

# Phase 1: Model-free identifiability scoring (uses schedule + footage)
for each QA pair q with queried detail d and gold day g*:
    for each day g in {1..28}:
        S(g) = set of schedule events on day g whose (type, time-window, object, location)
               matches the query's evidence signature sigma(d)
    # leave-one-day-out routine template: T_{-g} = per-slot majority over the
    # other 27 days (not including g), so g's own events cannot contaminate T
    sig(g) = ordered tuple of discriminative events on day g that differ from
             T_{-g}
    # symbolic separability term (schedule only)
    sym(q) = 1 - max_{g != g*} sim(sig(g), sig(g*)) / (sim(sig(g*), T_{-g*}) + eps)
    # empirical visual-separability term (footage only, model-agnostic)
    # vis(q) = leave-one-day-out accuracy of a fixed visual matcher on the
    #          evidence frames of g* vs. the best-matching other day, averaged
    #          over 5 random frame samples per day; in {0,1}
    vis(q) = 1 if the fixed visual matcher (frozen CLIP ViT-B/32 cosine
             similarity, threshold 0.75) ranks g* first among all 28 days
             else 0
    # joint identifiability score
    id_score(q) = sym(q) * vis(q)   # in [0,1]; 1 = gold day uniquely
                                    # distinguishable symbolically AND visually
    # oracle residual: if the evidence-frames-given oracle answers q incorrectly,
    # q is placed in the 'unanswerable-by-construction' stratum regardless of
    # id_score, and excluded from memory-failure accounting

# Phase 2: Stratified protocol
strata = quantile_bins(id_score, K=3)  # low / mid / high identifiability
# plus explicit 'unanswerable-by-construction' stratum from oracle residuals
report accuracy per stratum and per cumulative day count n in {7,14,21,28}
filtered_set = {q : id_score(q) >= tau=0.5}
# template-size sensitivity: recompute T_{-g} and id_score with 7/14/21/28 days
# to verify the '~7 days suffices' claim rather than assume it

# Phase 3: Day-disambiguation memory index (DDA)
build index over 28-day history:
    for each day g: store event-signature vector sig(g) and evidence embeddings
at query time for q:
    candidates = top_M days by evidence retrieval similarity (M=5)
    for each candidate day g in candidates:
        contrast_score(g) = sum over discriminative events e in sig(g) of
            w(e) * match(e, query_evidence_signature)
            where w(e) = 1 / freq_T(e)  # inverse routine frequency
    day_hat = argmax_g contrast_score(g)
    # calibrated confidence via held-out probe set (512 questions, stratified
    # by id_score stratum; isotonic regression on margin = contrast_score(day_hat)
    # - second_best)
    conf = calibrate(contrast_score(day_hat) - second_best, probe_set)
    return day_hat, conf
```

**Why this design.** We compute identifiability from the schedule alone rather than from model behavior because a model-dependent score would confound benchmark difficulty with model capacity, accepting the cost that schedule-only scores ignore visual evidence quality; we therefore multiply by an empirical visual-separability term estimated from the footage so the score is anchored to the observable ceiling rather than to the symbolic abstraction alone. We use a leave-one-day-out modal-routine template T_{-g} to define discriminative events rather than raw event rarity because near-duplicate routines differ only in deviations from the routine, accepting that template estimation requires at least ~7 days per profile and that we must report sensitivity to template size (7/14/21/28 days). We contrast candidate days on inverse-frequency-weighted discriminative events rather than relying on generic embedding retrieval because retrieval surfaces relevant frames but cannot rank near-identical days, accepting higher index construction cost. This is not a variant of standard RAG or k-NN retrieval (e.g., Toolformer/Gorilla-style descriptor matching): those retrieve evidence by similarity, whereas DDA computes a counterfactual contrast between candidate days' deviation signatures that retrieval treats as interchangeable. Confidence calibration uses a held-out probe set rather than raw log-probs because LLM log-probs are not calibrated for day-attribution correctness.

**Why it measures what we claim.** The identifiability score id_score(q) measures unique evidence-to-day attribution because it assumes that a day is identifiable exactly when its deviation signature is separable from all other days' signatures relative to the leave-one-day-out routine template AND the composed footage visually separates the gold day from the best-matching alternative; this assumption fails when two days share identical deviation signatures or when symbolically distinct signatures are visually indistinguishable (same kitchen, same object, same lighting), in which case the score reflects schedule degeneracy or visual degeneracy rather than question answerability. The contrast_score(g) measures day-disambiguation evidence because it assumes that inverse-frequency-weighted discriminative events are the sufficient statistics distinguishing near-duplicate days; this assumption fails when the queried detail is a routine (non-discriminative) event, in which case the score reflects routine matching rather than day attribution. The calibrated confidence measures attribution reliability because it assumes the held-out probe set is exchangeable with test questions within an identifiability stratum; this assumption fails under distribution shift in schedule composition, in which case confidence reflects probe-set fit rather than true attribution probability. The 'unanswerable-by-construction' stratum (oracle residuals) measures the portion of questions that no memory method can answer because the evidence frames themselves do not support the gold answer; this assumption fails when the oracle's errors are due to answer-formatting rather than evidence insufficiency, in which case the stratum reflects oracle noise rather than inherent unanswerability.

## Contribution

(1) IDA, a model-free identifiability scoring and stratification protocol for multi-day egocentric memory benchmarks that separates inherently ambiguous questions from memory failures. (2) DDA, a day-disambiguation memory index that contrasts candidate days on inverse-frequency-weighted schedule deviation signatures with probe-calibrated attribution confidence. (3) A stratified EgoDays evaluation reporting accuracy as a function of identifiability stratum and accumulating near-duplicate days.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | EgoDays (EgoSandbox), 5 profiles × 28 days, 1,000 questions | 28-day recurring routines with grounded QA pairs |
| Primary metric | Day-attribution accuracy by identifiability stratum (low/mid/high + unanswerable-by-construction) | Separates routine degeneracy from real attribution ability |
| Baseline | Evidence-frames-given oracle | Upper bound for answerable questions |
| Baseline | Generic embedding retrieval memory | Tests whether similarity retrieval alone suffices |
| Baseline | Reported best memory method (43.4%) | Matches paper's reference point |
| Ablation-of-ours | DDA without inverse-frequency weighting | Isolates discriminative-event contrast contribution |
| Ablation-of-ours | DDA with schedule-only id_score (no visual-separability term) | Isolates the empirical visual-separability contribution |
| Diagnostic | Correlation of id_score with oracle per-question correctness | Validates id_score predicts answerability before DDA |
| Diagnostic | Template-size sensitivity (7/14/21/28 days) | Verifies the '~7 days suffices' claim |

### Why this setup validates the claim

The central claim is that day-attribution failures on EgoDays are largely a routine-degeneracy problem: questions whose gold day has no separable deviation signature are unanswerable regardless of memory quality, while separable questions are answerable if the index contrasts deviation signatures rather than retrieving similar evidence. EgoDays is the right dataset because its configurable schedules let us compute identifiability from the schedule alone, independent of any model, so a model-dependent difficulty score cannot confound benchmark difficulty with capacity. The evidence-frames-given condition (77.7% in the source) anchors the ceiling: it tells us how much headroom exists when the day is effectively supplied, and its ~22% residual is explicitly carved out as an 'unanswerable-by-construction' stratum rather than counted as memory failure. Generic embedding retrieval tests the sub-claim that similarity retrieval surfaces relevant frames but cannot rank near-identical days; the reported best memory method (43.4%) anchors the current floor. The ablation removes inverse-frequency weighting, so if the gain disappears, the mechanism is not doing the claimed work. Stratified accuracy is the right metric because a uniform gain would be consistent with generic capacity improvements, whereas a gap concentrated in high-identifiability strata is the signature the causal story predicts. Before introducing DDA, we run a diagnostic correlating id_score with the reported best memory method's per-question correctness and with oracle correctness; if low-identifiability questions already show near-chance accuracy for all baselines and high-identifiability questions show high oracle accuracy, the degeneracy claim is grounded before any mechanism is added. We also report id_score sensitivity to template size (7/14/21/28 days) to verify the '~7 days suffices' claim rather than assume it.

### Expected outcome and causal chain

**vs. Evidence-frames-given oracle** — On a case where the queried detail is a deviation event on day 17 (e.g., a shifted appointment), the oracle receives the evidence frames and answers correctly because the day is supplied. Our method must recover that day from the 28-day index; we expect it to match the oracle closely on high-identifiability questions but trail on low-identifiability ones, where two days share identical deviation signatures. The observable signal is a large oracle gap on the low stratum and near-parity on the high stratum, confirming that remaining errors are schedule degeneracy rather than retrieval failure. We additionally expect id_score to predict oracle accuracy monotonically across strata (high > mid > low), validating the visual-separability term; if it does not, the schedule-only premise is falsified.

**vs. Generic embedding retrieval memory** — On a case where days 9 and 22 have near-identical routines and differ only in one shifted event, similarity retrieval returns both days' frames as interchangeable because their embeddings are nearly identical, producing the wrong day or an arbitrary tie. Our method instead computes a counterfactual contrast over inverse-frequency-weighted deviation signatures, so the single shifted event dominates the score and day 22 wins. We expect a noticeable accuracy gap on the mid and high identifiability strata, with parity on low-identifiability questions where no method can separate the days.

**vs. Reported best memory method** — On a case where the correct day is recoverable but the memory method retains relevant evidence yet still misattributes it, the baseline fails because it identifies the right day among many similar ones only by generic matching, which the source analysis shows is the dominant error. Our method instead ranks candidate days by deviation-signature contrast, directly targeting that failure. We expect the largest gain on questions where relevant evidence is retained but the day is ambiguous, and little gain where evidence is missing entirely, matching the source's retained-but-misattributed error profile.

**vs. DDA without inverse-frequency weighting** — On a case where a routine event and a rare deviation both match the query, the unweighted ablation lets the frequent routine event dominate the contrast score and selects a modal day. Our method weights by inverse routine frequency, so the rare deviation event decides the attribution. We expect the ablation to recover part of the gain on high-identifiability questions but lose most of it on mid-identifiability questions, showing that the weighting, not just the contrast structure, carries the improvement.

**vs. DDA with schedule-only id_score (no visual-separability term)** — On a case where two days have symbolically distinct deviation signatures but visually indistinguishable footage (same kitchen, same object, same lighting), the schedule-only score places the question in the high stratum and attributes the failure to memory, whereas the joint score places it in the low stratum or the unanswerable-by-construction stratum. We expect the schedule-only variant to overstate memory failure in the high stratum and to mis-rank questions relative to oracle correctness; the joint score should track oracle accuracy more closely, confirming the visual-separability term is load-bearing.

### What would falsify this idea

If the accuracy gain from DDA is uniform across identifiability strata rather than concentrated in the high and mid strata where deviation signatures are separable, the claim that the method targets day-disambiguation rather than generic memory capacity is wrong. Likewise, if the unweighted ablation matches DDA on mid-identifiability questions, inverse-frequency weighting is not the operative mechanism and the design's causal story fails. If id_score does not predict oracle accuracy monotonically across strata, or if the schedule-only variant matches the joint score on oracle correlation, the load-bearing assumption that symbolic deviation signatures determine answerability is falsified.

## References

1. Towards Everyday Egocentric Assistants: Benchmarking Memory Across Recurring Daily Experiences
