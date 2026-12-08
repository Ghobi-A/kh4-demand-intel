# Recommendation Intelligence: does collaborative filtering beat a well-tuned popularity baseline?

**Short answer: not on its own.** On a chronological hold-out of 50,000 Steam accounts, implicit ALS
scored **22% lower NDCG@10 than recency-weighted popularity** (0.0398 vs 0.0511). Combining the two
was the only configuration that beat the strongest baseline: **NDCG@10 0.0560, +9.6%** (paired 95%
CI +0.0041 to +0.0058). ALS adds the most value for highly active accounts. Metadata (content)
models were the only ones that reached long-tail and brand-new games.

All numbers come from `reports/recsys/` and are reproduced with:

```bash
python -m src.recsys.experiment --config configs/recsys/steam.yaml
```

## 1. Problem

A publisher's storefront has to choose which games to show each player. The offline proxy used
here asks: **given an account's reviews up to a cutoff, which games will it review next quarter?**
The data is the public McAuley Lab Steam review benchmark (see
[`RECSYS_DATA_CARD.md`](RECSYS_DATA_CARD.md)), because no permissioned first-party interaction data
is available to this project. A review is a weak, self-selected engagement signal. It is not a
purchase. The data is kept entirely separate from the Kingdom Hearts discussion corpus.

## 2. What the data looks like (`reports/recsys/eda.json`, `figures/`)

| Property | Value | Consequence for design |
| --- | --- | --- |
| Interactions / accounts / games | 4.83M / 2.50M / 15,207 | Full-catalogue ranking is feasible; no negative sampling needed |
| Density | 1.3e-4 | Collaborative signal is thin for most accounts |
| Accounts with exactly one review | 67% (median 1, p99 12) | Most users are near-cold; ALS fold-in needed at inference |
| Games covering 50% / 80% of reviews | 309 / 1,293 (item Gini 0.88) | Popularity is a hard baseline; track popularity bias |
| Test-quarter targets on games with no prior review | 16.8% | New-game recommendation is a large, separate problem |
| Test-quarter accounts with no prior review | 265k of 469k | New players can only receive non-personalised lists |
| Metadata coverage | genres 97%, publisher 96%, release date ~100% | Content features are usable; no descriptions, no franchise links |
| Negative feedback | none (all reviews `recommended=True`) | Pure positive implicit feedback |

Review volume grows strongly from 2014 to 2017, and much of each month's activity concerns recent
releases. That temporal drift explains why time-decayed popularity is so strong.

## 3. Evaluation protocol and leakage controls

* **Global chronological splits.** Validation uses history before 2017-07-01 and targets in Q3
  2017. Test refits on history before 2017-10-01 and uses Q4 2017 targets. There is no random or
  leave-last-out split, so later interactions from other users never leak into training.
* **History-only preprocessing.** ID encodings, TF-IDF vocabularies, popularity counts, playtime
  imputation and the ALS training-user filter (≥2 reviews) are all computed from history.
* **Duplicates.** Duplicate (account, game) pairs keep the earliest review. Targets exclude games
  already in an account's history.
* **Identical candidate sets.** Every model ranks all 13,545 games with any history review and
  masks the account's own history. There is no negative sampling.
* **Selection on validation only.** All hyperparameters and blend weights, and the choice of the
  *strongest baseline*, were made on validation NDCG@10. The test window was evaluated once.
* **Uncertainty.** 95% percentile bootstrap over accounts (1,000 resamples). Comparisons with the
  baseline use a paired bootstrap on the same accounts. These intervals cover sampling variation
  among accounts within one quarter. They do **not** cover variation across time periods, so
  "excludes zero" is not a claim that the result generalises to other quarters.
* **Future availability.** Brand-new games are excluded from the main ranking and evaluated
  separately: strictly (only games released before the cutoff), and under a clearly labelled
  assumption that upcoming releases' store pages are known at the cutoff.
* **Leakage tests** live in `tests/recsys/test_recsys.py`. They check split boundaries,
  history-only encodings, target/history disjointness, masking, strict cold-item candidates, and
  that the pipeline reproduces bit-identical metrics.

## 4. Models

| Model | Selected on validation | Notes |
| --- | --- | --- |
| Global popularity | n/a | Distinct reviewers per game |
| Recency-weighted popularity | half-life 60 days (grid 7–365) | Exponentially decayed counts |
| Item-item CF | k=400, shrink=100 | Cosine with shrinkage; block-wise top-k |
| Content-based | genres, specs, developer, publisher | TF-IDF; user profile = mean of history |
| Implicit ALS | 64 factors, reg=100, α=5 (14-trial seeded random search) | Hu-Koren-Volinsky with confidence `1 + α·log1p(hours)`; own CG implementation (Takács 2011), checked against an exact solver; exact fold-in for any account |
| Hybrid ALS + content | weight 0.7 on ALS | Per-user z-score blend |
| Blend ALS + recency popularity | weight 0.5 | Same blend form |

BPR was not run. With pure positive feedback, ALS already in place and ALS failing to beat
popularity, a second pairwise factorisation model is unlikely to change the conclusion. The
experiment that would change it is a better temporal model (§9). No neural models were trained:
the baselines give no reason to expect that extra capacity is the bottleneck, given that two
thirds of accounts have a single review.

## 5. Results: test quarter (Q4 2017, 50,000 sampled warm accounts)

| Model | NDCG@5 | NDCG@10 [95% CI] | NDCG@20 | Recall@20 | Precision@10 | HitRate@10 | MRR | Coverage@20 | Diversity (ILD) | Fit s | ms/user |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Global popularity | 0.0301 | 0.0388 [0.0375, 0.0400] | 0.0556 | 0.135 | 0.0092 | 0.089 | 0.038 | 0.2% | 0.81 | 0.02 | 0.11 |
| **Recency popularity (strongest baseline)** | 0.0350 | **0.0511** [0.0497, 0.0524] | 0.0655 | 0.159 | 0.0132 | 0.126 | 0.044 | 0.2% | 0.82 | 0.07 | 0.09 |
| Item-item CF | 0.0277 | 0.0355 [0.0343, 0.0367] | 0.0446 | 0.097 | 0.0087 | 0.081 | 0.035 | 82.9% | 0.81 | 4.3 | 0.15 |
| Content-based | 0.0085 | 0.0099 [0.0092, 0.0106] | 0.0119 | 0.023 | 0.0022 | 0.021 | 0.010 | 82.0% | 0.34 | <0.1 | 0.52 |
| Implicit ALS | 0.0311 | 0.0398 [0.0385, 0.0411] | 0.0488 | 0.104 | 0.0095 | 0.090 | 0.038 | 6.6% | 0.83 | 81 | 0.21 |
| Hybrid ALS + content | 0.0315 | 0.0401 [0.0388, 0.0414] | 0.0495 | 0.106 | 0.0095 | 0.091 | 0.039 | 11.1% | 0.81 | 81 | 0.78 |
| **Blend ALS + recency** | 0.0403 | **0.0560** [0.0547, 0.0574] | 0.0738 | 0.177 | 0.0140 | 0.134 | 0.051 | 4.9% | 0.83 | 81 | 0.39 |

Difference from recency popularity (paired bootstrap, `paired_vs_strongest_baseline.csv`):

| Model | ΔNDCG@10 [95% CI] | Relative | ΔRecall@20 |
| --- | --- | ---: | ---: |
| Blend ALS + recency | +0.0049 [+0.0041, +0.0058] | **+9.6%** | +0.018 (+11.2%) |
| Implicit ALS | −0.0112 [−0.0131, −0.0095] | −22.0% | −0.055 |
| Hybrid ALS + content | −0.0110 [−0.0127, −0.0091] | −21.5% | −0.053 |
| Item-item CF | −0.0155 [−0.0172, −0.0138] | −30.4% | −0.063 |
| Content-based | −0.0412 [−0.0427, −0.0396] | −80.6% | −0.136 |

Validation told the same story (`validation_tuning.csv`): the ALS + recency blend scored 0.0525,
recency popularity 0.0487 and ALS 0.0373.

**Popularity bias.** Every model except content and item-item CF fills more than 99% of slots with
short-head games (the 9% of the catalogue that covers 80% of reviews). The winning blend covers
4.9% of the catalogue with an exposure Gini of 0.99. Its accuracy gain comes with almost no
long-tail exposure.

**Latency** (4-core container): ALS fits 701k training accounts × 13.5k games in about 81 s (15
iterations). Inference is under 1 ms per account for every model, including exact fold-in.

## 6. Segments (NDCG@20; segment rows have no intervals and are descriptive)

| Segment (accounts) | Popularity | Recency pop. | Item-item | Content | ALS | Blend |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 prior review (21,201) | 0.066 | 0.077 | 0.044 | 0.013 | 0.051 | **0.084** |
| 2–4 (18,326) | 0.055 | 0.065 | 0.048 | 0.013 | 0.050 | **0.074** |
| 5–19 (9,400) | 0.037 | 0.047 | 0.041 | 0.008 | 0.044 | **0.056** |
| 20+ (1,073) | 0.017 | 0.022 | 0.030 | 0.005 | 0.035 | 0.031 |
| Targets among head games | 0.069 | 0.081 | 0.050 | 0.011 | 0.061 | **0.092** |
| Targets among long-tail games | 0.000 | 0.000 | **0.019** | 0.013 | 0.000 | 0.000 |

* Personalisation pays off as history grows. For accounts with 20+ prior reviews, ALS scores
  NDCG@20 0.035 against 0.022 for recency popularity, the reverse of the overall result. The
  aggregate is dominated by sparse accounts, for whom "what is popular now" is the best guess.
* Long-tail targets are reached only by item-item CF and content. Everything ALS-based and
  everything popularity-based scores essentially zero there.

## 7. Cold start

* **New players** (20,000 sampled accounts with no history): only non-personalised lists are
  possible. Recency popularity achieved NDCG@10 0.088 against 0.068 for global popularity (+30%,
  paired CI +0.018 to +0.023).
* **New games** (ranking only games with no prior review, for warm accounts):

| Candidate set | Games | Accounts | Random | Content | ALS attribute-mapping hybrid |
| --- | ---: | ---: | ---: | ---: | ---: |
| Strict: released before cutoff | 13,389 | 13,992 | 0.0004 | **0.0200** [0.018, 0.022] | 0.0115 [0.010, 0.013] |
| Assumes upcoming releases known | 16,235 | 42,104 | 0.0004 | **0.0235** [0.022, 0.025] | 0.0159 [0.015, 0.017] |

  Metadata carries real signal for new games: roughly 50× random. The attribute-to-factor hybrid
  (ridge from metadata to ALS item factors) is worse than direct content similarity.
* **Tag sensitivity.** Adding user-generated tags doubles content NDCG@10, from 0.0099 to 0.0196.
  Tags were scraped in 2018 and can contain post-cutoff information, so this number is not
  reported as a result. It shows that richer *release-time* descriptors (store descriptions,
  publisher tags) are worth acquiring.

## 8. Unsuccessful experiments, stated plainly

1. **ALS did not beat recency-weighted popularity** at any setting in the search. Validation
   picked the strongest regularisation (reg=100). That setting pushes ALS towards popular games,
   which is consistent with weak collaborative signal for most accounts.
2. **The ALS + content hybrid did not help accuracy.** It scored NDCG@10 0.0401 against 0.0398
   for ALS, with overlapping intervals; no paired test was run for that pair. It did raise
   coverage from 6.6% to 11.1%.
3. **Item-item CF was weaker than ALS on accuracy** but gave by far the most catalogue coverage
   (83%) and the only meaningful long-tail recall.
4. **The metadata-to-ALS mapping for new games underperformed plain content similarity.**
5. Engineering failures fixed along the way: the first full run ran out of memory, once in
   item-item similarity and once in cold-item scoring. Both now run in blocks. A test caught a
   parquet round-trip that silently dropped list-valued metadata.

## 9. Commercial interpretation (hypothetical publisher)

Offline NDCG measures agreement with *later public reviews*. It does not measure revenue,
retention or conversion, and nothing below claims those outcomes.

* **Storefront personalisation.** Start from a recency-aware popularity ranking, which is cheap,
  robust and strong. Blend ALS in for returning players; offline it added about 10% relative
  NDCG@10. The gain is concentrated in players with longer histories.
* **Game discovery and back catalogue.** The accuracy-optimal blend shows almost exclusively
  short-head titles. If back-catalogue engagement is a business goal, it needs an explicit
  objective, such as a reserved slot for item-item or content recommendations, because the
  accuracy metric alone will not surface long-tail games.
* **Franchise cross-selling.** "Similar game" lists from co-review data (dashboard) are
  plausible, but the data has no franchise field, and franchise effects were not measured.
* **New players.** Use time-decayed popularity, possibly segmented by onboarding answers. It beat
  global popularity by 30% offline.
* **New releases.** Collaborative models cannot score a game nobody has interacted with.
  Metadata similarity can, and it performed about 50× better than random. Publisher-supplied
  descriptions and tags available at launch are the obvious next feature investment.

### Hypothetical A/B test

| Element | Design |
| --- | --- |
| Variants | Control: recency popularity. Treatment: ALS + recency blend (w = 0.5). Optional third arm: blend plus a reserved long-tail slot |
| Unit and randomisation | Player account, hashed into arms and sticky for the test. Stratify by prior-activity segment (1, 2–4, 5–19, 20+) |
| Primary metric | Recommendation-attributed conversion (purchase or install within 7 days of an impression) per exposed player |
| Secondary | Click-through on recommendation slots, playtime of converted titles, catalogue share of impressions |
| Guardrails | Total store revenue per player, refund rate, page latency (p95), share of impressions on the top 1% of titles, complaint or hide rate |
| Sample size | Size the test from the control's baseline conversion and a minimum detectable effect agreed with stakeholders. For a binary metric, n per arm ≈ 2·(z₁₋α/₂ + z₁₋β)²·p(1−p)/δ²: at p = 2%, an absolute δ = 0.2pp needs ~77k players per arm at α = 0.05, power 0.8. CUPED on pre-period spend can reduce it |
| Duration | At least two full weekly cycles, avoiding or blocking on major sales and launches, which shift popularity sharply |
| Risks | Novelty effects; interference through shared popularity signals; feedback loops (treatment changes future training data); seasonality around sales; inflated false positives from peeking (pre-register the analysis or use sequential testing) |

## 10. Limitations

* One public PC storefront with review-based interactions, and positive feedback only.
  Transferring these findings to a console publisher's purchase or play data is unvalidated.
* Display-name identities are ambiguous. Dropping colliding names removes some real heavy users,
  which may bias against collaborative methods.
* One test quarter (Q4, which includes seasonal sales). Intervals do not include temporal
  variation, so no significance claim is made beyond this window.
* Accounts are sampled (50k test, 20k validation) from 175k eligible. Segment results carry no
  intervals.
* No descriptions or franchise data; tags may leak post-cutoff information.
* The hyperparameter search was modest (14 ALS trials). The best setting sat at the edge of the
  regularisation grid, so a wider search might move ALS somewhat. It is unlikely to close a 22%
  gap.

## 11. Recommended next experiment

**A time-aware collaborative model evaluated over several rolling quarters.** Add a recency
component inside the collaborative model rather than only blending at score level. Options are
decayed confidence weights in ALS, or a sequential model such as SASRec, which was designed for
this dataset and for which the dataset now gives a concrete reason. Evaluate across four or more
rolling cutoffs, so that period-to-period variation enters the uncertainty and the blend's gain
can be checked for stability. Track long-tail exposure as a co-primary metric.
