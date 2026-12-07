"""Retrospective matched-window event study: June 2026 Direct vs D23 2026.

Descriptive comparison of YouTube comments on a fixed set of event videos,
using windows anchored at each video's own verified publication time
(``data/reference/event_videos.csv``). Retrospective only: nothing here is
written into, or read by, the point-in-time weekly forecasting features in
``src/temporal.py`` / ``src/events.py``, so the existing leakage guards are
untouched.

Inputs are the canonical scored signals (local, private). Outputs are
aggregate tables only (no text, IDs, usernames or links).
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.temporal import ACTIONABLE_INTENTS

LOGGER = logging.getLogger(__name__)

DEFAULT_SIGNALS_PATH = Path("data/processed/signals_scored.csv")
#: Full video list with IDs (private). The committed
#: ``data/reference/event_videos.csv`` withholds IDs of non-official uploads.
DEFAULT_VIDEOS_PATH = Path("data/private/event_videos_full.csv")
DEFAULT_OUTPUT_DIR = Path("reports/event_study")

WINDOWS: dict[str, pd.Timedelta] = {
    "2h": pd.Timedelta(hours=2),
    "24h": pd.Timedelta(hours=24),
    "7d": pd.Timedelta(days=7),
    "28d": pd.Timedelta(days=28),
}
EVENT_ORDER = ["KH4 Nintendo Direct trailer", "D23 2026 Showcase KH4 trailer"]
EVENT_SHORT = {EVENT_ORDER[0]: "June Direct", EVENT_ORDER[1]: "D23"}


class IncompleteWindowError(ValueError):
    """Raised when a window extends past the collection cutoff."""


def load_event_videos(path: Path = DEFAULT_VIDEOS_PATH) -> pd.DataFrame:
    videos = pd.read_csv(path)
    videos["published_at"] = pd.to_datetime(videos["published_at"], utc=True)
    return videos


def window_frame(
    signals: pd.DataFrame,
    videos: pd.DataFrame,
    collection_cutoff: pd.Timestamp,
) -> pd.DataFrame:
    """Return one row per comment per window it falls inside.

    Each comment is aligned to its own video's publication time. A comment is
    in window ``w`` when ``0 <= age < w``. Windows that would end after the
    collection cutoff are refused rather than silently truncated.
    """
    yt = signals[signals["source"].eq("youtube")].copy()
    yt["timestamp"] = pd.to_datetime(yt["timestamp"], utc=True, format="ISO8601")
    merged = yt.merge(
        videos[["video_id", "event_name", "published_at"]],
        left_on="parent_id",
        right_on="video_id",
        how="inner",
    )
    merged["age"] = merged["timestamp"] - merged["published_at"]
    frames = []
    for name, width in WINDOWS.items():
        late = videos["published_at"] + width > collection_cutoff
        if late.any():
            raise IncompleteWindowError(
                f"{name} window exceeds the collection cutoff for "
                f"{videos.loc[late, 'video_id'].tolist()}"
            )
        inside = merged[(merged["age"] >= pd.Timedelta(0)) & (merged["age"] < width)].copy()
        inside["window"] = name
        frames.append(inside)
    out = pd.concat(frames, ignore_index=True)
    out["actionable"] = out["intent_label"].isin(ACTIONABLE_INTENTS)
    return out


def _metrics(group: pd.DataFrame) -> pd.Series:
    n = len(group)
    return pd.Series(
        {
            "comments": n,
            "mean_compound": group["vader_compound"].mean() if n else np.nan,
            "positive_share": group["sentiment_label"].eq("positive").mean() if n else np.nan,
            "negative_share": group["sentiment_label"].eq("negative").mean() if n else np.nan,
            "actionable_rate": group["actionable"].mean() if n else np.nan,
        }
    )


def video_window_metrics(windows: pd.DataFrame) -> pd.DataFrame:
    keys = ["event_name", "video_id", "window"]
    return windows.groupby(keys).apply(_metrics, include_groups=False).reset_index()


def event_window_metrics(windows: pd.DataFrame) -> pd.DataFrame:
    pooled = (
        windows.groupby(["event_name", "window"]).apply(_metrics, include_groups=False).reset_index()
    )
    per_video = windows.groupby(["event_name", "window", "video_id"]).size()
    stats = per_video.groupby(["event_name", "window"]).agg(
        videos="size", comments_per_video_mean="mean", comments_per_video_min="min",
        comments_per_video_max="max",
    )
    return pooled.merge(stats.reset_index(), on=["event_name", "window"])


def bootstrap_differences(
    windows: pd.DataFrame, n_boot: int = 2000, seed: int = 42
) -> pd.DataFrame:
    """D23 minus June differences with 95% intervals.

    Comments are resampled within each video (stratified), so each video's
    volume is held fixed. With two and three videos the intervals reflect
    comment-level noise only and understate uncertainty, because comments are
    clustered within videos. Treat the video-level ranges as primary.
    """
    rng = np.random.default_rng(seed)
    rows = []
    june, d23 = EVENT_ORDER
    for window in WINDOWS:
        sub = windows[windows["window"].eq(window)]
        arrays = {}
        for event in EVENT_ORDER:
            ev = sub[sub["event_name"].eq(event)]
            arrays[event] = [
                g[["vader_compound", "actionable"]].to_numpy(float)
                for _, g in ev.groupby("video_id")
            ]
        def stat(groups, resample):
            parts = [
                g[rng.integers(0, len(g), len(g))] if resample else g for g in groups if len(g)
            ]
            allv = np.vstack(parts)
            return allv[:, 0].mean(), allv[:, 1].mean()
        point = np.subtract(stat(arrays[d23], False), stat(arrays[june], False))
        boots = np.array(
            [np.subtract(stat(arrays[d23], True), stat(arrays[june], True)) for _ in range(n_boot)]
        )
        for i, metric in enumerate(["mean_compound", "actionable_rate"]):
            lo, hi = np.percentile(boots[:, i], [2.5, 97.5])
            rows.append(
                {"window": window, "metric": metric, "d23_minus_june": point[i],
                 "ci_low": lo, "ci_high": hi, "excludes_zero": bool(lo > 0 or hi < 0)}
            )
    return pd.DataFrame(rows)


def theme_shares(windows: pd.DataFrame, window: str = "7d") -> pd.DataFrame:
    sub = windows[windows["window"].eq(window)]
    counts = sub.groupby(["event_name", "intent_label"]).size().rename("comments").reset_index()
    counts["share"] = counts["comments"] / counts.groupby("event_name")["comments"].transform("sum")
    counts["window"] = window
    return counts


def persistence(windows: pd.DataFrame) -> pd.DataFrame:
    """Attention persistence per video over its first 28 days."""
    rows = []
    sub = windows[windows["window"].eq("28d")]
    for (event, video), g in sub.groupby(["event_name", "video_id"]):
        hours = np.sort(g["age"].dt.total_seconds().to_numpy() / 3600)
        n = len(hours)
        first_day = (hours < 24).sum()
        late = ((hours >= 7 * 24) & (hours < 28 * 24)).sum()
        rows.append(
            {
                "event_name": event,
                "video_id": video,
                "comments_28d": n,
                "share_after_24h": float((hours >= 24).mean()),
                "share_after_7d": float((hours >= 7 * 24).mean()),
                "hours_to_50pct": float(hours[int(np.ceil(0.5 * n)) - 1]),
                "hours_to_90pct": float(hours[int(np.ceil(0.9 * n)) - 1]),
                "day8_28_daily_rate_vs_day1": float((late / 21) / first_day) if first_day else np.nan,
            }
        )
    return pd.DataFrame(rows)


def leave_one_video_out(windows: pd.DataFrame, window: str = "7d") -> pd.DataFrame:
    """D23 minus June differences with each video dropped in turn."""
    sub = windows[windows["window"].eq(window)]
    rows = []
    for video in sorted(sub["video_id"].unique()):
        means = sub[sub["video_id"].ne(video)].groupby("event_name")[
            ["vader_compound", "actionable"]
        ].mean()
        diff = means.loc[EVENT_ORDER[1]] - means.loc[EVENT_ORDER[0]]
        rows.append({"window": window, "dropped_video": video,
                     "mean_compound_diff": diff["vader_compound"],
                     "actionable_rate_diff": diff["actionable"]})
    return pd.DataFrame(rows)


def survivorship_check(
    snapshot_dir: Path, rescrape_dir: Path, videos: pd.DataFrame
) -> pd.DataFrame:
    """Share of early-snapshot comments absent from the later re-scrape.

    Only videos with an early snapshot can be checked; the rest are reported
    as not measurable rather than assumed complete.
    """
    rows = []
    for row in videos.itertuples():
        snap = snapshot_dir / f"youtube_comments_{row.video_id}.csv"
        later = rescrape_dir / f"youtube_comments_{row.video_id}.csv"
        if not snap.exists() or not later.exists():
            rows.append({"event_name": row.event_name, "video_id": row.video_id,
                         "measurable": False})
            continue
        early = pd.read_csv(snap, usecols=["id", "timestamp"])
        kept = set(pd.read_csv(later, usecols=["id"])["id"])
        age = (pd.to_datetime(early["timestamp"], utc=True, format="ISO8601")
               - row.published_at).dt.total_seconds() / 3600
        missing = ~early["id"].isin(kept)
        first2 = age < 2
        rows.append({
            "event_name": row.event_name, "video_id": row.video_id, "measurable": True,
            "snapshot_comments": len(early), "snapshot_max_age_hours": float(age.max()),
            "missing_later": int(missing.sum()), "missing_share": float(missing.mean()),
            "missing_share_first_2h": float(missing[first2].mean()) if first2.any() else np.nan,
        })
    return pd.DataFrame(rows)


def daily_curve(windows: pd.DataFrame) -> pd.DataFrame:
    sub = windows[windows["window"].eq("28d")].copy()
    sub["day"] = (sub["age"].dt.total_seconds() // 86400).astype(int)
    out = sub.groupby(["event_name", "video_id", "day"]).size().rename("comments").reset_index()
    out["cumulative_share"] = out.groupby("video_id")["comments"].cumsum() / out.groupby(
        "video_id"
    )["comments"].transform("sum")
    return out


def plot_charts(
    event_metrics: pd.DataFrame, video_metrics: pd.DataFrame, curve: pd.DataFrame,
    themes: pd.DataFrame, diffs: pd.DataFrame, out_dir: Path,
) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colours = {EVENT_ORDER[0]: "#2a6fdb", EVENT_ORDER[1]: "#d9822b"}
    order = list(WINDOWS)
    paths = []

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for event in EVENT_ORDER:
        vm = video_metrics[video_metrics["event_name"].eq(event)]
        key = "video_label" if "video_label" in vm.columns else "video_id"
        for vid, g in vm.groupby(key):
            g = g.set_index("window").reindex(order)
            axes[0].plot(order, g["comments"], marker="o", color=colours[event], alpha=0.8)
        em = event_metrics[event_metrics["event_name"].eq(event)].set_index("window").reindex(order)
        axes[1].plot(order, em["actionable_rate"] * 100, marker="o", color=colours[event],
                     label=EVENT_SHORT[event])
        axes[2].plot(order, em["mean_compound"], marker="o", color=colours[event])
    axes[0].set_yscale("log")
    axes[0].set_title("Comments per video (one line per video)")
    axes[1].set_title("Rule-derived actionable rate (%)")
    axes[2].set_title("Mean VADER compound")
    axes[1].legend(frameon=False)
    for ax in axes:
        ax.set_xlabel("Window from each video's publication")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    paths.append(out_dir / "matched_windows.png")
    fig.savefig(paths[-1], dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    key = "video_label" if "video_label" in curve.columns else "video_id"
    for (event, vid), g in curve.groupby(["event_name", key]):
        ax.step(g["day"] + 1, g["cumulative_share"], where="post", color=colours[event], alpha=0.8)
    ax.set_xlabel("Days since publication")
    ax.set_ylabel("Cumulative share of 28-day comments")
    ax.set_title("Attention persistence (blue June, orange D23)")
    ax.set_xscale("log")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    paths.append(out_dir / "persistence.png")
    fig.savefig(paths[-1], dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 3.8))
    t = themes[~themes["intent_label"].eq("general_discussion")]
    labels = sorted(t["intent_label"].unique())
    x = np.arange(len(labels))
    for i, event in enumerate(EVENT_ORDER):
        s = t[t["event_name"].eq(event)].set_index("intent_label").reindex(labels)["share"].fillna(0)
        ax.bar(x + (i - 0.5) * 0.4, s * 100, 0.4, color=colours[event], label=EVENT_SHORT[event])
    ax.set_xticks(x, labels, rotation=30, ha="right")
    ax.set_ylabel("% of first-7-day comments")
    ax.set_title("Behavioural themes, first 7 days (general discussion omitted)")
    ax.legend(frameon=False)
    fig.tight_layout()
    paths.append(out_dir / "themes_7d.png")
    fig.savefig(paths[-1], dpi=130)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    for ax, metric, title in zip(
        axes, ["actionable_rate", "mean_compound"], ["Actionable rate", "Mean compound"]
    ):
        d = diffs[diffs["metric"].eq(metric)].set_index("window").reindex(order)
        scale = 100 if metric == "actionable_rate" else 1
        ax.errorbar(order, d["d23_minus_june"] * scale,
                    yerr=[(d["d23_minus_june"] - d["ci_low"]) * scale,
                          (d["ci_high"] - d["d23_minus_june"]) * scale],
                    fmt="o", color="#444")
        ax.axhline(0, color="grey", lw=0.8)
        ax.set_title(f"D23 minus June: {title}" + (" (pp)" if scale == 100 else ""))
        ax.set_xlabel("Comment-level 95% CI: understates uncertainty (clustered in 5 videos)",
                      fontsize=8)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    paths.append(out_dir / "differences.png")
    fig.savefig(paths[-1], dpi=130)
    plt.close(fig)
    return paths


TRENDS_TERM = "Kingdom Hearts 4"


def trends_summary(series: pd.Series, event_days: dict[str, str]) -> pd.DataFrame:
    """Search uplift and persistence from one daily Google Trends series.

    Both events must come from the same request so they share one 0-100
    normalisation. Values are integers, so ratios over a baseline of 2-3 are
    coarse; absolute index points are reported alongside them.
    """
    series = series.sort_index()
    june_baseline = None
    rows = []
    for event, day in event_days.items():
        t = pd.Timestamp(day)
        pre = series[t - pd.Timedelta(days=28): t - pd.Timedelta(days=1)]
        post = series[t: t + pd.Timedelta(days=27)]
        base = float(pre.median())
        if june_baseline is None:
            june_baseline = base
        rows.append({
            "event_name": event, "event_day": day, "pre28_median": base,
            "day0_index": float(series.get(t, np.nan)), "peak_index": float(post.max()),
            "peak_day_offset": int((post.idxmax() - t).days),
            "mean_index_d0_6": float(post.iloc[:7].mean()),
            "mean_index_d7_27": float(post.iloc[7:28].mean()),
            "d7_27_over_pre28": float(post.iloc[7:28].mean() / base) if base else np.nan,
            "days_above_2x_pre28": int((post > 2 * base).sum()),
            "excess_index_points_d0_27_vs_first_baseline": float(
                (post - june_baseline).clip(lower=0).sum()
            ),
        })
    return pd.DataFrame(rows)


def plot_trends(series: pd.Series, event_days: dict[str, str], path: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colours = ["#2a6fdb", "#d9822b"]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for colour, (event, day) in zip(colours, event_days.items()):
        t = pd.Timestamp(day)
        seg = series[t - pd.Timedelta(days=7): t + pd.Timedelta(days=27)]
        ax.plot((seg.index - t).days, seg.to_numpy(), marker=".", color=colour,
                label=EVENT_SHORT.get(event, event))
    ax.axvline(0, color="grey", lw=0.8)
    ax.set_xlabel("Days from event day")
    ax.set_ylabel("Google Trends index (one shared series)")
    ax.set_title(f'Worldwide web search: "{TRENDS_TERM}"')
    ax.legend(frameon=False)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def label_videos(frame: pd.DataFrame, videos: pd.DataFrame) -> pd.DataFrame:
    """Replace video IDs with descriptive labels in an output table."""
    if "video_label" not in videos.columns:
        return frame
    mapping = dict(zip(videos["video_id"], videos["video_label"]))
    out = frame.copy()
    for column in ("video_id", "dropped_video"):
        if column in out.columns:
            target = "video_label" if column == "video_id" else "dropped_video_label"
            out.insert(out.columns.get_loc(column), target, out[column].map(mapping))
            out = out.drop(columns=column)
    return out


def run_event_study(
    signals_path: Path = DEFAULT_SIGNALS_PATH,
    videos_path: Path = DEFAULT_VIDEOS_PATH,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    collection_cutoff: str | pd.Timestamp = "2026-12-07T15:46:25Z",
    charts: bool = True,
    snapshot_dir: Path | None = None,
    rescrape_dir: Path | None = None,
    trends_path: Path | None = None,
) -> dict[str, pd.DataFrame]:
    signals = pd.read_csv(signals_path)
    videos = load_event_videos(videos_path)
    windows = window_frame(signals, videos, pd.Timestamp(collection_cutoff))
    results = {
        "video_window_metrics": video_window_metrics(windows),
        "event_window_metrics": event_window_metrics(windows),
        "differences": bootstrap_differences(windows),
        "themes_7d": theme_shares(windows, "7d"),
        "persistence": persistence(windows),
        "daily_curve": daily_curve(windows),
        "leave_one_video_out": leave_one_video_out(windows),
    }
    if snapshot_dir is not None and rescrape_dir is not None:
        survivors = survivorship_check(snapshot_dir, rescrape_dir, videos)
        results["survivorship"] = survivors
        early_only = set()
        for row in survivors[survivors["measurable"]].itertuples():
            early = pd.read_csv(snapshot_dir / f"youtube_comments_{row.video_id}.csv",
                                usecols=["id"])["id"]
            later = set(pd.read_csv(rescrape_dir / f"youtube_comments_{row.video_id}.csv",
                                    usecols=["id"])["id"])
            early_only |= set(early[~early.isin(later)])
        sensitivity = window_frame(
            signals[~signals["id"].isin(early_only)], videos, pd.Timestamp(collection_cutoff)
        )
        results["survivor_only_event_metrics"] = event_window_metrics(sensitivity)
    output_dir.mkdir(parents=True, exist_ok=True)
    if trends_path is not None and Path(trends_path).exists():
        raw = pd.read_csv(trends_path, parse_dates=["date"]).set_index("date")
        series = raw[TRENDS_TERM]
        days = {EVENT_ORDER[0]: "2026-06-09", EVENT_ORDER[1]: "2026-08-15"}
        results["google_trends_daily"] = series.rename("index").reset_index()
        results["google_trends_summary"] = trends_summary(series, days)
        if charts:
            plot_trends(series, days, output_dir / "google_trends.png")
    results = {name: label_videos(frame, videos) for name, frame in results.items()}
    for name, frame in results.items():
        frame.to_csv(output_dir / f"{name}.csv", index=False)
    if charts:
        plot_charts(
            results["event_window_metrics"], results["video_window_metrics"],
            results["daily_curve"], results["themes_7d"], results["differences"], output_dir,
        )
    return results


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--signals", type=Path, default=DEFAULT_SIGNALS_PATH)
    parser.add_argument("--videos", type=Path, default=DEFAULT_VIDEOS_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--collection-cutoff", default="2026-12-07T15:46:25Z")
    parser.add_argument("--snapshot-dir", type=Path, default=None,
                        help="Early snapshot of per-video comment files (survivorship check)")
    parser.add_argument("--rescrape-dir", type=Path, default=None,
                        help="Later re-scrape of the same videos")
    parser.add_argument("--trends", type=Path, default=None,
                        help="Daily Google Trends CSV (pytrends interest_over_time output)")
    args = parser.parse_args()
    run_event_study(args.signals, args.videos, args.output_dir, args.collection_cutoff,
                    snapshot_dir=args.snapshot_dir, rescrape_dir=args.rescrape_dir,
                    trends_path=args.trends)


if __name__ == "__main__":
    main()
