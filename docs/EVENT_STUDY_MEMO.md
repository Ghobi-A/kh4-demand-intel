# June Direct versus D23 2026: matched-window event study

**Scope.** This memo describes YouTube comments on five selected trailer videos: two from the 9 June 2026 Nintendo Direct and three from D23 2026. It is a descriptive comparison of two events and does not estimate overall KH4 demand. The analysis is retrospective and kept apart from the weekly forecasting features. The leakage safeguards in `src/temporal.py` and `src/events.py` are unchanged.

## Findings

1. **Every D23 video was more positive and less often actionable than every June video. This video-level comparison is the primary evidence.** Over the first 7 days, the rule-derived actionable rate was 7.2–7.7% across the two June videos and 2.9–4.6% across the three D23 videos. Mean VADER compound was 0.114–0.142 for June and 0.178–0.247 for D23. The video ranges do not overlap in any window (2 hours, 24 hours, 7 days or 28 days). Dropping any single video leaves the direction unchanged: the actionable gap stays between −3.5 and −4.5 points and the compound gap between +0.08 and +0.12. Pooled over comments, the 7-day gap is −4.1 points in actionable rate (3.6% against 7.6%) and +0.100 in compound. The comment-level bootstrap intervals for these (−4.8 to −3.4 points, and 0.086 to 0.114) **understate the uncertainty**. They treat comments as independent, but comments cluster within five videos, so the effective sample is closer to five than to thousands.
2. **Most of the actionable gap is one rule-derived theme.** `frustrated_demand` made up 5.9% of June's first-7-day comments against 1.6% for D23, and `content_drought_fatigue` 0.66% against 0.16%. D23 had slightly more `high_intent` (0.97% against 0.74%) and `new_customer_interest` (0.31% against 0.08%). `frustrated_demand` is a regex rule label, and its precision has not been validated on these event comments, so the gap may partly reflect how the rules match rather than what people meant.
3. **June drew more comments per video. The pooled totals are closer because D23 has an extra video.** At 2 hours, June averaged 2,627 comments per video (range 1,058–4,195) and D23 963 (559–1,549). At 28 days the figures were 4,548 and 2,426. Pooled 28-day totals were 9,095 across two videos for June and 7,277 across three for D23. The weekly table had made June look roughly 40% larger: 8,837 against 6,323 comments in the event weeks. That difference survives per video, but its size depends on which videos were selected.
4. **Comment persistence shows no consistent difference between events.** About 98% of each June video's 28-day comments arrived within 7 days. Two D23 videos match that pattern. The third, the KINGDOM HEARTS channel's extended D23 trailer, kept 9.7% of its comments for days 8–28. Median time to half of 28-day volume was 1.0–1.5 hours for June and 2.9–6.3 hours for D23.
5. **Search interest shows a sharper June spike and a longer D23 tail.** In one shared daily Google Trends series for "Kingdom Hearts 4", June peaked at 100 and D23 at 62, both on the event day. Over days 7–27 D23 averaged 6.1 index points against 4.2 for June. The total excess over the pre-June baseline was similar: 214 and 209 index points across 28 days.

## What limits these comparisons

- **Video selection.** June has two first-party uploads, from Nintendo of America and KINGDOM HEARTS. D23 has three: Pixar's showcase upload, a third-party media channel's upload, and the KINGDOM HEARTS channel. Two of the D23 videos are extended "Coco" trailers published about a day after the showcase. Channel audiences differ, so volumes compare these five videos, not the two events' total reach.
- **Release timing.** Each window starts at its own video's `publishedAt`, verified through the YouTube Data API. The June uploads went up at 14:58–14:59 UTC. Pixar's D23 upload went up at 02:55 UTC on 15 August, which is the evening of 14 August in the US. The third-party and KINGDOM HEARTS uploads followed on 16 August at 00:02 and 03:05 UTC. Broadcast start times were not independently verified.
- **Collection completeness.** The data is top-level comment threads only, without replies. The collected top-level count is 54–80% of each video's API comment total, which includes replies. No video reached the 20,000 cap. Views and comment totals were read on 7 December 2026 and are not matched to the windows. Lifetime API comments per thousand views were 3.7–5.7 for the June videos and 2.1–2.4 for D23.
- **Survivorship.** An early snapshot, taken 2.5 hours after publication, exists only for the June videos. Of those early comments, 2.6–2.8% were missing from the December re-scrape, presumably deleted. The canonical dataset keeps them. Dropping them changes June's 7-day actionable rate by less than 0.1 percentage point. D23 has no snapshot, so its deletion rate cannot be measured, and its immediate-reaction counts are survivors only.
- **Intervals.** Bootstrap intervals resample comments within videos. They cover comment-level noise only and understate the uncertainty, because comments cluster within videos and the videos themselves were selected. With two and three videos, no interval can account for video choice, so the video-level ranges are the primary comparison.
- **Google Trends.** The daily data is worldwide web search, integer-rounded and scaled to 0–100 within one request. Both events come from the same request, so they share one scale. Pre-event baselines are 2–3 index points, so ratios against them are coarse; prefer the absolute index points. Historical hourly data was not available, because Google returned HTTP 400, so the 2-hour and 24-hour windows have no search equivalent. Day bins follow the request's timezone setting (UTC), which only approximately aligns them with video time. Search interest also includes other KH4 news in each window.

## Forecasting feasibility gate: blocked

The gate script's mechanical status is `ready_to_run`, because the canonical 22,159-row signal set, the weekly table and the fetch manifest are now present. For any substantive forecast this pass treats the gate as **blocked**, for these reasons:

- The weekly table is `volume_representative = false`. Collection caps for the April and June cohorts were not recorded, and four April videos stopped at exactly 500 comments.
- The primary target, `actionable_probability_mass`, is unavailable without an authorised labelled corpus. Only rule-label counts exist.
- Collection since April covers five selected YouTube trailers and no Reddit, so weekly volume tracks those videos rather than overall discussion.
- There is a six-week gap with no data (27 April to 1 June), and the final week (from 7 December) is incomplete.

No forecasting model was fitted.

## Reproduce

```bash
python -m src.event_study \
  --snapshot-dir data/private/raw/youtube/trailer_2026_06_09 \
  --rescrape-dir data/private/raw/youtube/d23_2026 \
  --trends data/private/trends_daily_2026.csv
```

The command needs the private canonical `data/processed/signals_scored.csv` and the private raw files. It writes aggregate tables and charts to `reports/event_study/`. The Trends series came from `pytrends` (`TrendReq(hl="en-US", tz=0)`, keyword "Kingdom Hearts 4", timeframe `2026-05-01 2026-10-15`, worldwide) and is committed as `reports/event_study/google_trends_daily.csv`.

Charts: [matched windows](../reports/event_study/matched_windows.png) · [differences](../reports/event_study/differences.png) · [themes](../reports/event_study/themes_7d.png) · [persistence](../reports/event_study/persistence.png) · [Google Trends](../reports/event_study/google_trends.png)
