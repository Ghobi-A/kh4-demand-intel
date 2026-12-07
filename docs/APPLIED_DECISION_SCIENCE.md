# Applied case study — Beyond Search Volume

Can a games team make better forecasts or discovery decisions by measuring **what players express** in public discussion alongside **how much attention** a title receives? Kingdom Hearts IV is the independent development case. The executed work evaluates comment ranking and its sensitivity to the split. The predictive experiments below are proposals.

## Executed evidence and the decision it supports

| Stage 1 average precision | Original discussion groups | Near-duplicate-linked groups |
| --- | ---: | ---: |
| Word-and-character SVM | 0.653 | 0.598 |
| Regex rules | 0.616 | 0.634 |

The linked-group paired SVM-minus-rules 95% interval spans zero (−0.157 to +0.088). Linking changed the isolation of repeated wording and the fold composition. The reversal therefore shows that the ordering is sensitive to the evaluation design, and the comparison gives insufficient evidence to switch from rules to the SVM. The empirical comparison used a private development sample of 200 comments across 23 discussions, labelled by one annotator and stratified on rule predictions. [Original evaluation](../reports/ml/evaluation_report.md) · [Linked-group evaluation](../reports/ml/leakage_sensitivity/report.md) · [Paired differences](../reports/ml/leakage_sensitivity/paired_differences.csv) · [Dataset audit](../reports/data_quality/dataset_audit.md)

Tone alone is a weak definition of usefulness for a review queue. In this sample, 98 of 134 positive comments were general discussion and 17 of 41 negative comments contained actionable intent. A community manager with twenty review slots could compare candidates on precision@20 and review effort in an independently labelled, prospective sample. As an illustration, five additional percentage points of precision@20 would mean one additional useful record per twenty reviewed. [Aggregate sentiment and intent counts](../reports/data_quality/labelled_data_report.json) · [Annotation protocol](ANNOTATION_PROTOCOL.md)

## Public industry context

Square Enix’s public Single Gamer View write-up describes bringing game telemetry, website, sales and marketing data into BigQuery through Pub/Sub and Dataflow. It discusses Google Trends and Supermetrics in the context of marketing analytics. In a separate recommendation example, BigQuery ML recommends game demos using player milestones and similar-player information, with feedback on whether and how long a recommended demo was played. These examples motivate testing new aggregate features against strong first-party baselines. This independent case study uses public materials and has no affiliation with Square Enix or access to its internal data. [Tatsuo Yoshida and Arjun Gill, Google Cloud, 24 June 2024](https://cloud.google.com/blog/products/data-analytics/square-enix-builds-a-customer-data-platform-with-google-cloud)

## Proposed predictive tests

Search and social-attention features measure attention. Community features would measure expressed behaviours such as newcomer interest, reactivation language, or confusion about where to start. First-party actions provide outcomes for the commercial tests. Each experiment compares a baseline and an augmented model on the same cases using the same modelling and tuning protocol. The incremental quantity is the paired out-of-sample performance difference between the two feature sets.

### H1. Future search interest

**Hypothesis.** Lagged community behavioural-intent features improve future search-interest forecasts beyond historical search interest, known events and conventional social-attention features.

- **Target and baseline.** Forecast future search interest on a fixed, comparable scale for each title and horizon. Start with historical search interest, events known at the forecast origin, and lagged attention measures such as trailer views and comment volume.
- **Incremental feature set.** Add lagged intent rates or probability aggregates and track scoring coverage. Retain comment volume in both models so that an apparent gain from greater attention alone does not count as a semantic gain.
- **Evaluation.** Use matched rolling origins and the same losses, such as MAE and horizon-specific bias. Report paired uncertainty that respects dependence across nearby origins and related titles. Save as-of search snapshots or apply scaling based on information available at each origin. Freeze the text model before the evaluation window or rebuild it with training, labels and calibration available by each cutoff.

Schaer, Kourentzes and Fildes used pre-release Google Trends as a predictor of competing video-game sales. H1 instead makes future search interest the outcome and tests what community semantics add to an attention baseline. [Original paper](https://doi.org/10.1111/poms.13790) · [Existing forecast validation and its limits](FORECASTING.md#validation-design)

### H2. First-party wishlist or preorder forecasts

**Hypothesis.** Community-intent features improve first-party wishlist or preorder forecasts beyond existing internal and external predictors.

Choose one outcome and define the title, market, platform and forecast horizon before evaluation. Compare the incumbent forecast, including its available first-party history and existing external predictors, with the same model augmented by as-of community features. Report paired forecast errors and calibration across later launch cohorts. Test whether gains hold on titles or franchises absent from tuning, and report coverage when public discussion is sparse. A predictive gain could support launch planning. An intervention such as changing a store page still requires a causal test. The permissioned first-party outcomes and predictor histories are unavailable to this project.

### H3. Item-level recommendation cold start

**Hypothesis.** Aggregate item-level community features improve recommendation ranking for new or sparsely observed titles beyond suitable first-party baselines.

- **Candidate task.** Rank eligible titles already available for recommendation at a historical cutoff. Define new and sparse cohorts using only the interaction counts available then. Aggregate community features by title while resolving aliases and distinguishing incidental references from expressed intent.
- **Baselines.** Compare time-aware popularity, catalogue-content ranking, and the applicable first-party collaborative or hybrid ranker. Compare each relevant baseline with and without the community features using the same candidate set and exposure protocol. Keep titles with no usable community signal in the evaluation and report their coverage.
- **Evaluation.** Use later windows, hold out launch cohorts where appropriate, and keep related sessions or repeated records from inflating apparent evidence. Build features and popularity statistics as of the cutoff and reserve later interactions for judging relevance. Retain legitimate prior player history when it would be available at serving time. Report NDCG@K, Recall@K and catalogue coverage for the new and sparse cohorts, with uncertainty that accounts for repeated observations. Log eligibility and exposure so an unobserved interaction is interpreted in context.

A comment-level ranking result gives no estimate of item-level ranking lift. This project lacks the permissioned first-party catalogue, exposures and interactions needed for H3. Public aggregates can be evaluated as item features without linking commenters to player identities.

## Supporting demonstrations

The existing forecasting run illustrates matched-origin comparisons, bias monitoring and uncertainty on the retained discussion proxy from a class-stratified sample. The separate marketing mix simulation demonstrates recovery checks and scenario uncertainty against known synthetic truth. Both support the methodology. Neither estimates performance on H1, H2 or H3. [Demo forecast report](../reports/demo_forecasting/forecast_report.md) · [Synthetic MMM report](../reports/mmm/mmm_report.md)
