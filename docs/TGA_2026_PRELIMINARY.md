# Kingdom Hearts IV at The Game Awards 2026 · Preliminary results

The first authorised YouTube API capture on 11 December 2026 retrieved **759 top-level comments** from two English-language uploads. The first 20 minutes after each upload's own publication are the matched window.

| Upload | Eligible top-level comments | VADER-positive | Mean VADER compound | Regex actionable |
|---|---:|---:|---:|---:|
| KINGDOM HEARTS English | 623 | 245 (39.3%) | +0.133 | 10 (1.6%) |
| The Game Awards excerpt | 26 | 13 (50.0%) | +0.246 | 2 (7.7%) |

The publisher upload accounted for 96% of eligible comments in the matched slice. The excerpt had only two actionable rule hits. The observations are descriptive and cover surviving comments on two uploads with different audiences. The existing English heuristics were used without fitted-model evaluation or individual comment-language validation. Engagement and sentiment provide no observed purchase or wishlist outcomes.

The Japanese publisher upload had comments disabled, so Japanese evaluation is blocked. The later recapture below supports a comparison with the shared two-hour window in the June Direct and D23 study. The EIDR leak is documented as a possible anticipation effect. A later reply collection is kept separate from the historical top-level comment series.

This is a companion readout. The machine-readable totals below are a mirror of the canonical analysis from Demand Intelligence, including API observation times and withheld windows. Raw comments and account information are kept private. [Aggregate results](../reports/tga_2026_december/preliminary.json) · [Demand Intelligence](https://github.com/Ghobi-A/Demand-Intelligence)

## Supplementary IGN media upload

[IGN’s upload](https://www.youtube.com/watch?v=4_6pQY1diaw) was published at 01:49:00 UTC. At 02:25:01 UTC, the API returned 14,240 views, 868 likes and 118 video comments. The collector saved 100 top-level comments, all timestamped. The first 20 minutes contained 66 eligible comments, with 34 VADER-positive (51.5%), mean compound +0.187, and one actionable regex hit (1.5%). The source is a third-party media upload with its own audience and collection time. The original two-upload comparison retains its original denominator. [IGN aggregate results](../reports/tga_2026_december/ign_earliest.json)

## 11 December recapture and matched two-hour comparison

The API recapture ran from 11:23 to 11:25 UTC, roughly 9½ hours after publication. It returned 2,659 top-level comments. The two-hour slice uses the creation times of comments still retrievable at recapture. It cannot recover comments removed before then. The view counts in the aggregate file are from the recapture, so they cannot be compared as two-hour engagement. [Recapture aggregates](../reports/tga_2026_december/recapture_1123.json)

| Upload | Eligible comments in first two hours | VADER-positive | Mean VADER compound | Regex actionable |
|---|---:|---:|---:|---:|
| KINGDOM HEARTS English | 1,569 | 44.1% | +0.170 | 17 (1.08%) |
| The Game Awards excerpt | 53 | 50.9% | +0.195 | 2 (3.77%) |
| IGN | 176 | 45.5% | +0.159 | 1 (0.57%) |

On the same KINGDOM HEARTS channel, the June Direct teaser had 4,195 eligible comments, mean compound +0.098 and 7.32% actionable. The D23 extended trailer had 559, +0.241 and 3.40% actionable. TGA fell between them on comment volume and average sentiment, and had the lowest regex actionable share of the three. The releases differ in format, timing and audience, and the EIDR leak may have influenced anticipation. These are descriptive differences in available comments. The English rules are unvalidated on these cohorts, and the data contain no purchase or wishlist outcomes. [Historical two-hour benchmarks](https://github.com/Ghobi-A/Demand-Intelligence/blob/main/reports/event_study/video_window_metrics.csv)

The Japanese upload still had comments disabled. Its recapture returned 319,383 views.

## Disney and PlayStation uploads and character mentions

The 12 December recapture, from 08:40 to 08:42 UTC, retrieved 3,290 top-level comments across the three uploads below. The keyword analysis uses comments still retrievable from the first two hours after each upload's own publication time. The Disney and PlayStation uploads went live more than two hours after the KINGDOM HEARTS upload.

| Upload | Published 11 Dec UTC | Top-level comments captured | First two hours | Vincent or Valentine | Final Fantasy or FF | Zootopia | Haunted Mansion |
|---|---:|---:|---:|---:|---:|---:|---:|
| [KINGDOM HEARTS](https://www.youtube.com/watch?v=FBlKkt0Vj3Y) | 01:44:23 | 2,516 | 1,584 | 266 (16.8%) | 152 (9.6%) | 221 | 205 |
| [Disney](https://www.youtube.com/watch?v=sOqoTo8o9NQ) | 04:00:22 | 561 | 185 | 19 (10.3%) | 14 (7.6%) | 30 | 26 |
| [PlayStation](https://www.youtube.com/watch?v=8GQrxFL3PQ8) | 04:18:06 | 213 | 29 | 4 (13.8%) | 1 (3.4%) | 3 | 1 |

On the KINGDOM HEARTS upload, Vincent or Valentine was the most frequent of these four keyword groups. The case-insensitive scan counted each comment once per group and allowed overlap across groups. The Final Fantasy group included variants such as FF7 and FFVII. The counts use retrievable comments before sentiment preprocessing. They measure explicit mentions. Excitement, speculation, implicit references and desire for the wider cast to return need separate annotation. The small PlayStation sample and staggered release times limit comparisons across channels.
