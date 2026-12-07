# Case study: how far can 200 labels take a behavioural demand-intelligence system?

This technical case study records the executed comment-ranking evaluation. The
[applied case study](APPLIED_DECISION_SCIENCE.md) describes the untested forecasting
and recommendation hypotheses.

The word-and-character SVM had average precision of 0.653 versus 0.616 for regex
rules on the original discussion-group splits. Linking near-duplicate discussions
before splitting reversed the ordering (0.598 versus 0.634). The linked paired
95% interval for SVM minus rules spans zero (−0.157 to +0.088). The linked protocol
changed both repeated-content separation and fold composition. These development
results establish sensitivity to the split and leave the choice between the
models uncertain. The sample was stratified on rule predictions, so the
comparisons apply to the observed development sample. [Original evaluation](../reports/ml/evaluation_report.md) · [Linked-group evaluation](../reports/ml/leakage_sensitivity/report.md)

## 1. Data

| | Status | Detail |
|---|---|---|
| Public comments (YouTube, Reddit) | Observed; full set **not in repo** | 22,159 processed rows in the canonical local build (2021-09-13 to 2026-12-07); regenerating needs a YouTube API key |
| Human-labelled corpus | Observed, private snapshot | 200 rows, 23 discussion groups, 1 annotator, 197 YouTube / 3 Reddit |
| Weekly demand proxy | Derived | Sum of calibrated P(actionable) per week. A discussion proxy, **not** sales |
| Forecasts | Model output | On a 304-row demo extract only (`evaluation_status = demo_only`) |
| Marketing mix data | **Synthetic** | Simulated with known ground truth; not Square Enix data |

**Executed:** `python -m src.ml.dataset_audit` → `reports/data_quality/dataset_audit.md`.
Two classes have zero labels and three have fewer than 10. First-pass vs final labels from
the single annotator agree on 57% of rows (κ 0.30).

### The sampling-design problem (found in this review)

`scripts/sample_intent_audit.py` drew the labelled corpus as 100 comments the rule
classifier called `general_discussion`, plus 20 comments for each class the rule
predicted. The inclusion probabilities were never recorded. Consequences, all
**executed** and measured:

- Rule-positive strata are oversampled, so class-wise scores are conditional on
  selection. For example, 17 of 18 `confusion_barrier` rows were sampled because
  the rule fired. This does not prove recall is near 1 by construction or quantify
  population bias; the original sampling frame is missing.
- Actionable comments are over-represented. The sample base rate is 0.30; a
  design-weighted estimate, using population rule-label shares from
  `reports/figures/intent_distribution.png`, puts it at **0.15**.

The private training queue recorded strata and allocation fractions. Capped and targeted
rows have unknown inclusion probabilities and cannot support population weighting.
A representative frozen evaluation sample remains proposed work.

## 2. Evaluation protocol (executed)

Original command with the private corpus — `python -m src.ml.model_comparison --with-embedding` →
[`reports/ml/evaluation_report.md`](../reports/ml/evaluation_report.md)

- 5-fold **group** cross-validation, so whole videos and threads are held out, repeated
  over 3 fold seeds. Every model sees identical folds.
- Calibration (Platt) and the decision threshold are fitted on a group-held-out
  validation split *inside* each training fold. TF-IDF and model weights are fitted per
  fold.
- Uncertainty comes from 1,000 **paired** group-bootstrap replicates: each resample of
  groups scores every model, so differences have their own intervals. A model is called
  better only when that interval excludes zero.
- Ranking metrics use the binary actionable target, which is what a review queue needs.
  Ties are broken in expectation. Intent-level ranking is not reported, because eight
  classes have no single relevance order.

Models: majority; regex rules (Platt-calibrated two-level score); TF-IDF logistic
regression; TF-IDF linear SVM; word+char TF-IDF SVM; and a **compact transformer
baseline**, frozen `all-MiniLM-L6-v2` sentence embeddings (22M parameters, pinned
revision) with a class-balanced logistic head.

## 3. Results (executed)

| Model | PR-AUC [95%] | Lift@20 | Brier | Design-weighted PR-AUC [95%] |
|---|---|---|---|---|
| majority | 0.31 [0.23–0.37] | 1.10 | 0.212 | 0.16 [0.10–0.23] |
| rules | 0.62 [0.52–0.72] | 2.27 | 0.145 | 0.31 [0.20–0.49] |
| logistic | 0.57 [0.47–0.67] | 2.11 | 0.176 | 0.37 [0.23–0.54] |
| linear_svm | 0.59 [0.49–0.69] | 2.28 | 0.172 | 0.37 [0.23–0.53] |
| char_word_svm | 0.65 [0.56–0.75] | 2.50 | 0.157 | 0.43 [0.27–0.61] |
| embedding (frozen MiniLM) | 0.49 [0.42–0.58] | 2.00 | 0.206 | 0.32 [0.22–0.49] |

Exploratory paired intervals (pointwise, without multiplicity correction) suggest:

- The rule baseline beats the majority baseline (the only pairing tested against
  majority). Each non-majority model's PR-AUC interval lies above the base rate on the original splits, both on the sample
  (0.30) and design-weighted (0.15).
- word+char SVM > logistic, and word+char SVM > word-only SVM, on PR-AUC (both on the
  sample and design-weighted) and on Brier.
- Both TF-IDF SVMs > the frozen-encoder baseline on PR-AUC.

What they **do not support**:

- Any supervised model being better than the rule baseline. On the sample the rules
  rank second; design-weighted, they rank fifth. The paired difference intervals contain zero in both cases,
  and the closest call (word+char SVM vs rules, design-weighted) has a 95% interval of
  −0.00 to +0.25.
- The frozen-encoder result as a verdict on transformers. Its head uses the same
  untuned C = 1 as the TF-IDF model on normalised 384-dimensional inputs, so it may be
  under-fitted.

**Errors** (aggregate counts in the [evaluation report](../reports/ml/evaluation_report.md)):

- On the original splits at the reference seed, the word-and-character SVM's
  false-positive rate was 52% for comments over 25 words and 9% for comments of
  eight words or fewer. [Length slices](../reports/ml/model_comparison/group_cv/error_slices_char_word_svm.csv)
- All four supervised models made the same mistake on 25 rows. These are
  candidates for adjudication. [Aggregate errors](../reports/ml/evaluation_report.md#error-analysis-reference-seed)

## 4. Forecasting and monitoring (executed, demo data only)

On the 304-row demo extract, the naive forecast has the lowest matched-origin WAPE
(0.82 vs 0.93 Bayesian). That comparison rests on 6 forecasts, and one origin produces
the whole gap (`reports/demo_forecasting/matched_origin_sensitivity.json`). No model is
recommended. Monitoring flags persistent bias, and interval coverage is reported per
model. A full-data run is **blocked** on the missing canonical data
(`scripts/check_full_data_readiness.py` exits 2 and lists the inputs).

## 5. Operational paths

The repository includes group-aware evaluation, batch inference with probability
provenance, and forecasting bias and interval monitoring. The retained reports
support inspection from a clean checkout. The private corpus and prediction
exports are required to reproduce the original analyses. [Architecture](ARCHITECTURE.md) · [Release review](RELEASE_REVIEW.md)

## 6. Limitations of these results

- **Not final held-out performance.** Every number is cross-validated on the same 200
  rows the taxonomy, rules and model families were designed around
  (`evaluation_status = development_preliminary`).
- **Sampling design.** The sample is stratified on the rule baseline's predictions. The
  design-weighted figures use population shares read from a chart rounded to 0.1%,
  made when the rule set may have differed; their effective sample size is 124 of 200.
  They are a sensitivity analysis, not a corrected estimate.
- **Small, clustered data.** There are 23 discussion groups, and the top three hold 34%
  of rows. Group-bootstrap intervals are wide because of this, and they are the honest
  width; narrower intervals need more groups, not more comments from the same videos.
- **Labels.** There is one annotator, with a first-pass vs final κ of 0.30.
  Inter-annotator agreement is unmeasured, so label noise bounds every metric.
- **Coverage.** 197 of 200 rows are YouTube, so Reddit performance is unmeasured. Two
  classes have no labels, and the class-wise F1 for classes under 10 rows moves by large
  steps with a single prediction.
- **Baselines.** The frozen encoder's head is untuned, and no transformer was
  fine-tuned. The rule baseline's class-wise F1 is conditional on the selected sample.
- **Scope of the target.** Every score describes behavioural intent expressed in public
  discussion. None of it is a purchase, sales or revenue estimate.

## 7. Proposed experiments (not run)

1. **Frozen evaluation tier**: about 300 comments from at least 40 unseen groups, two-stage
   group sample, double-annotated and adjudicated (protocol §Two tiers). This is the only
   route to a `final_held_out` number.
2. **Design-weighted final evaluation** using the recorded inclusion probabilities
   instead of chart-read shares.
3. **Tuned and fine-tuned transformer baselines**: a nested C search for the MiniLM head;
   fine-tuning DistilBERT or MiniLM with `src/ml/transformer.py` once at least 1,000
   labels exist. On 140 training rows per fold, fine-tuning would mostly measure
   variance.
4. **Length-controlled evaluation**: stratify the next batch by length bucket, and report
   metrics per bucket, to separate "long comment" from "actionable".
5. **Full-data forecasting** with the sensitivity analysis, once the canonical signals
   are rebuilt.

## Reproduce

See [release review notes](RELEASE_REVIEW.md) for clean-checkout commands and private input requirements.

## Follow-up research review

See [`RESEARCH_REVIEW.md`](RESEARCH_REVIEW.md) for the reviewed PR scope, corrected
statistical claims, current validation, data search and remaining blockers. No
final held-out result or commercial deployment claim is justified.

The MiniLM result uses the original folds. A linked-fold refit remains
outstanding.
