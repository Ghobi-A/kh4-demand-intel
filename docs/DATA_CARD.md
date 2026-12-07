# Data card

## Sources

Public community discussion about Kingdom Hearts IV:

- **YouTube** comments on official/franchise-related videos (comment
  permalinks embed the video ID, used as the discussion-group ID).
- **Reddit** posts and comments from franchise-related subreddits
  (permalinks embed the submission ID).

All content was publicly posted. This is an unofficial portfolio
project, not affiliated with Square Enix or Disney.

## Volumes

- Canonical processed signal set: **22,159 rows** (YouTube 21,796, Reddit 363), with
  creation times from 2021-09-13 to 2026-12-07 (local and private, not in the repo). It
  combines three collections: April 2026 (4,831 rows kept), the 9 June 2026 trailer
  backups (6,033 kept) and a re-scrape of the June and D23 trailers on 2026-12-07
  (11,299 new rows kept), after platform+ID deduplication.
- Committed derivative: `data/processed/weekly_demand_signals.csv` (274 weekly periods)
  and its `.meta.json`, stamped `volume_representative = false` because the April and
  June collection caps were not recorded. The final week (from 2026-12-07) is incomplete.
- Manually reviewed labelled corpus: **200 rows**
  (private snapshot), sampled half for
  precision slices and half for recall slices of the rule classifier.

## Composition and imbalance

Current labelled class counts (see
`reports/data_quality/labelled_data_report.md` for the generated
version): general_discussion 140, frustrated_demand 25,
confusion_barrier 18, nostalgia_reactivation 8, high_intent 7,
new_customer_interest 2; `content_drought_fatigue` and
`expectation_decay` have **zero** labelled rows. Actionable vs general
is 60/140. Max/min imbalance ratio is 70:1.

## Known biases

- **Platform bias:** 197 of 200 labelled rows are YouTube; Reddit is
  barely represented in the labelled set.
- **Selection bias:** rows were sampled *stratified on the rule
  classifier's prediction*: 100 rows the rule called `general_discussion`
  plus 20 per rule-predicted class (`scripts/sample_intent_audit.py`). The
  inclusion probabilities were not recorded. The sample base rate of
  actionable comments is 0.30; a design-weighted estimate using the
  population rule-label shares in `reports/figures/intent_distribution.png`
  gives about 0.15. Rule metrics are conditional on this selected sample; their population bias
  cannot be quantified without the original frame. The chart-weighted 0.15 is
  an illustrative assumption, not verified population prevalence. New queues
  record allocation fractions, leaving unknown inclusion probabilities blank
  (`docs/ANNOTATION_PROTOCOL.md`).
- **Topic/creator bias:** only 23 discussion groups; a handful of videos
  dominate.
- **Language bias:** predominantly English; rules and models are not
  evaluated for other languages.

## Timestamps

Each signal carries the creation time supplied by the source API (YouTube
`publishedAt`, Reddit `created_utc`), parsed to timezone-aware UTC in one place
(`src/timestamps.py`). Scrape time is recorded separately and is never
substituted for creation time.

A missing timestamp stays missing. Two earlier defects are fixed: a Reddit
comment with no `created_utc` used to default to 0 and become a real-looking
1970 timestamp, and a YouTube comment with no `publishedAt` used to be dropped
entirely, which biased volume counts downwards. Rows without a usable timestamp
are excluded from weekly aggregation and counted in the output metadata rather
than being placed in an arbitrary bucket.

An optional, network-dependent enrichment path
(`python -m src.enrich_timestamps`) re-fetches creation times for rows collected
before this handling existed. It is never part of the normal pipeline or CI, and
identifiers it cannot resolve are reported as unresolved rather than filled in.

## Derived demand proxies

The weekly table (`data/processed/weekly_demand_signals.csv`) aggregates scored
signals into complete weekly periods. Its headline column,
`actionable_probability_mass`, is the sum of calibrated P(actionable) over the
comments observed in a period: an expected actionable-signal volume, **not**
sales, revenue or units.

Each row records `probability_source`:

| Value | Meaning |
|---|---|
| `oof_supervised` | Out-of-fold, from a model trained without this row or its discussion group |
| `persisted_supervised` | From the persisted trained model, for rows outside the labelled corpus |
| `excluded_training_row` | In the corpus but no out-of-fold value; excluded from the proxy |
| `unavailable` | No usable probability; contributes nothing |

Rows are matched to the labelled corpus by record id, falling back to normalised
text when a private extract lacks record IDs. The rule
baseline's fixed 0.7/0.3 confidence indicator is never used as a probability.

The canonical weekly table is described above. Separately, the demo weekly table under
`data/demo/` is built from the class-stratified 304-row portfolio extract. That extract samples up to 60 rows per intent class,
so its weekly volumes are **not volume-representative** and it is stamped
`sample_only = true`, `volume_representative = false`,
`evaluation_status = demo_only`.

## Synthetic marketing data

`data/synthetic/` contains simulated marketing data with known ground-truth
parameters and is **not Square Enix data**. It never mixes with the real signals
above: see `docs/MMM_LAB.md`.

## Privacy

The review tree ships aggregate research outputs and independently authored
software fixtures. Original comments, source identifiers, timestamps at the
comment level and permalinks are withheld. The empirical audit, the canonical 22,159-row signal set and the
304-row demo forecasting input are private; only aggregates are committed. The scoring dashboard uses a separate
synthetic fixture. Earlier public commits pre-date this work and may still
contain restricted material. See [release review notes](RELEASE_REVIEW.md).

## Annotation reliability

One annotator (`annotator_1`). The raw audit file keeps a first-pass
`manual_label` beside the final `corrected_label`: they agree on 56.6% of the
196 rows with both (Cohen's κ 0.30), most often because a first-pass
`frustrated_demand` or `nostalgia_reactivation` became `general_discussion`.
That is a same-annotator revision rate, not inter-annotator agreement. Full
breakdown: `reports/data_quality/dataset_audit.md` (`python -m src.ml.dataset_audit`).

## Expanding the corpus

`python -m src.ml.annotation_queue build` writes a stratified, blind queue
(random control, rare-class candidates, Reddit, unseen groups, rule/model
disagreement) with provenance in a separate file and a 15% double-annotation
overlap. It never writes a label. Completed batches are QC-checked with
`validate` and kept as `human_reviewed_unmerged` until a reviewed merge.

## Limitations

200 labelled rows across 23 groups is far too small for stable
supervised estimates; two taxonomy classes cannot be learned or
evaluated at all. All model results are development-preliminary until
the re-audit and expansion (see `docs/EXPERIMENT_DESIGN.md`).
