# Beyond Search Volume: Evaluating the Incremental Predictive Value of Community Behavioural Signals in Gaming Demand Intelligence

**The strongest result is a reversal in model ordering.** On a development sample of Kingdom Hearts IV discussions, the word-and-character SVM had higher average precision than regex rules for ranking actionable comments on the original discussion-group splits. The order reversed when discussions connected by near-duplicate text were kept together before splitting. [Original evaluation](reports/ml/evaluation_report.md) · [Linked-group evaluation](reports/ml/leakage_sensitivity/report.md)

| Stage 1 average precision | Original discussion groups | Near-duplicate-linked groups |
| --- | ---: | ---: |
| Word-and-character SVM | 0.653 | 0.598 |
| Regex rules | 0.616 | 0.634 |

On the linked splits, the paired SVM-minus-rules 95% interval was −0.157 to +0.088. The reversal shows sensitivity to evaluation design. Linking changed both the separation of repeated wording and the composition of the folds, so the change cannot be attributed entirely to leakage. The interval spans zero, leaving neither model with an established advantage. [Paired differences](reports/ml/leakage_sensitivity/paired_differences.csv) · [Research review](docs/RESEARCH_REVIEW.md)

**Research question.** Does the meaning of community discussion add predictive value beyond search interest, social attention and known events? Could those signals also improve first-party forecasts or help rank titles with little interaction history? This independent project has evaluated how to identify actionable discussion. The incremental forecasting and recommendation hypotheses remain untested.

## 1. Sentiment versus behavioural intent

Sentiment measures tone. Behavioural intent captures signals such as expressed purchase intent, interest from a newcomer, or frustration with a barrier. In the annotated sample, 98 of 134 VADER-positive comments (73%) were general discussion, while 17 of 41 VADER-negative comments (41%) carried an actionable signal under the taxonomy. This distinction matters when deciding what to review with a limited budget. [Aggregate sentiment and intent counts](reports/data_quality/labelled_data_report.json) · [Annotation guide](docs/ANNOTATION_GUIDE.md)

The development sample contains 200 comments across 23 discussions, with one annotator and 197 of 200 rows from YouTube. Sampling was stratified on rule predictions, and two intent classes have no labels. The results describe this selected sample. The underlying records are private. [Dataset audit](reports/data_quality/dataset_audit.md) · [Data card](docs/DATA_CARD.md)

## 2. Evaluation robustness and correlated observations

Holding out videos and threads accounts for dependence within a discussion. Near-duplicate wording can also appear across discussions. The linked evaluation found one such pair and combined its two discussions, reducing 23 discussion groups to 22 splitting units before assigning folds. The two protocols show why a model comparison depends on the unit of evaluation as well as the metric. The existing cross-validation remains development evidence. [Linked-group summary](reports/ml/leakage_sensitivity/summary.json) · [Research review](docs/RESEARCH_REVIEW.md)

The same issue matters for recommenders. Repeated interactions with a title and related observations within a player session can make randomly split records look more independent than they are. A cold-start evaluation needs later prediction windows, a cohort of new or sparse titles defined at each cutoff, and features built from information available then. Future interactions, popularity totals and later community posts must stay outside earlier feature snapshots. Earlier interactions can remain available when the production task legitimately has that history. [Applied case study](docs/APPLIED_DECISION_SCIENCE.md)

## 3. Incremental information beyond attention

Schaer, Kourentzes and Fildes (2022) studied forecasting competitors’ new video-game sales using pre-release Google Trends search traffic, the forecaster’s historical sales data and product characteristics. They report more than 18% higher predictive accuracy relative to models using internally available sales data and product characteristics alone in their study. That finding establishes a reason to include search interest in the baseline for the proposed experiment. [“Predictive competitive intelligence with prerelease online search traffic,” *Production and Operations Management*, 31(10), 3823–3839](https://doi.org/10.1111/poms.13790) · [Original article record and abstract](https://eprints.lancs.ac.uk/id/eprint/178567/)

**H1 · Untested.** Lagged community behavioural-intent features improve forecasts of future search interest beyond historical search interest, known events and conventional social-attention features such as views and comment volume.

Compare both feature sets on the same future target, forecast origins and horizons. Use the same modelling and tuning protocol and hold out later periods. The current demo forecasts discussion-derived quantities. It has no search-interest target and provides no estimate of H1. [Proposed design](docs/APPLIED_DECISION_SCIENCE.md#h1-future-search-interest) · [Forecast validation](docs/FORECASTING.md#validation-design)

## 4. First-party forecasting and recommendation cold start

In a June 2024 Google Cloud article, Tatsuo Yoshida of Square Enix and Arjun Gill describe **Single Gamer View**, a customer data platform that brings game, player and marketing data into BigQuery using Pub/Sub and Dataflow. They discuss Google Trends as an external aggregate source for marketing analytics and describe a separate personalised demo recommendation workflow. The public account gives context for the proposed tests below. It provides no evidence that community intent improves either task. [Yoshida and Gill, Google Cloud, 24 June 2024](https://cloud.google.com/blog/products/data-analytics/square-enix-builds-a-customer-data-platform-with-google-cloud)

- **H2 · Untested.** Community-intent features improve first-party wishlist or preorder forecasts beyond existing internal and external predictors. The comparison requires permissioned, time-stamped outcome and predictor data unavailable to this project.
- **H3 · Untested.** Aggregate item-level community features improve recommendation ranking for new or sparsely observed titles beyond suitable first-party baselines. The comparison requires permissioned catalogue, exposure and interaction data unavailable to this project.

The [applied case study](docs/APPLIED_DECISION_SCIENCE.md) describes the baseline, feature cutoff and evaluation for each hypothesis. This is independent research with no affiliation with Square Enix or Disney. Its industry context comes from public sources.

## Supporting demonstrations

| Demonstration | What the checkout contains |
| --- | --- |
| [Discussion forecasting](docs/FORECASTING.md) | Rolling-origin forecasts and monitoring over weekly aggregates from a private, class-stratified discussion sample. The outputs carry `demo_only` provenance. [Stored forecast report](reports/demo_forecasting/forecast_report.md) |
| [Synthetic marketing mix](docs/MMM_LAB.md) | A Bayesian marketing mix and scenario demonstration using simulated spend and sales with known ground truth. [Stored MMM report](reports/mmm/mmm_report.md) |

The weights in `src/score.py` are subjective exploratory heuristics. The dashboard’s scoring fixture is synthetic and serves software demonstration.

## Run locally

```bash
python -m pip install -e '.[ml,app]'
streamlit run app.py
```

The hosted Streamlit deployment requires sign-in. The local dashboard displays the retained aggregate reports and labels its authored synthetic fixtures. Live Inference discloses its rule fallback when a compatible local model and authorised corpus are both unavailable. The [architecture diagram](docs/ARCHITECTURE.md) explains the components. The [release review notes](docs/RELEASE_REVIEW.md) cover private inputs, software checks, the API, and historical repository exposure.
