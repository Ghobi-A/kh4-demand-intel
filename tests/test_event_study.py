import pandas as pd
import pytest

from src.event_study import (
    EVENT_ORDER,
    IncompleteWindowError,
    bootstrap_differences,
    event_window_metrics,
    leave_one_video_out,
    persistence,
    survivorship_check,
    trends_summary,
    window_frame,
)

JUNE, D23 = EVENT_ORDER
PUB = {"a": "2026-06-09T15:00:00Z", "b": "2026-06-09T15:00:00Z",
       "c": "2026-08-15T03:00:00Z", "d": "2026-08-16T00:00:00Z"}


def _videos() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "video_id": list(PUB),
            "event_name": [JUNE, JUNE, D23, D23],
            "published_at": pd.to_datetime(list(PUB.values()), utc=True),
        }
    )


def _signals() -> pd.DataFrame:
    rows = []
    offsets = ["-1min", "0min", "1h59min", "2h", "23h", "6D", "27D23h", "28D"]
    for vid, pub in PUB.items():
        for i, off in enumerate(offsets):
            ts = pd.Timestamp(pub) + pd.Timedelta(off)
            rows.append(
                {
                    "source": "youtube",
                    "id": f"{vid}{i}",
                    "parent_id": vid,
                    "timestamp": ts.isoformat(),
                    "vader_compound": 0.5 if vid in "cd" else -0.5,
                    "sentiment_label": "positive" if vid in "cd" else "negative",
                    "intent_label": "frustrated_demand" if vid in "ab" else "general_discussion",
                }
            )
    rows.append({"source": "reddit", "id": "r1", "parent_id": "a",
                 "timestamp": PUB["a"], "vader_compound": 0.0,
                 "sentiment_label": "neutral", "intent_label": "high_intent"})
    return pd.DataFrame(rows)


CUTOFF = pd.Timestamp("2026-12-07T00:00:00Z")


def test_windows_are_half_open_and_anchored_per_video() -> None:
    w = window_frame(_signals(), _videos(), CUTOFF)
    counts = w.groupby(["window", "video_id"]).size().unstack()
    # 2h: 0min and 1h59min only; pre-publication and exactly-2h excluded.
    assert (counts.loc["2h"] == 2).all()
    assert (counts.loc["24h"] == 4).all()
    assert (counts.loc["7d"] == 5).all()
    assert (counts.loc["28d"] == 6).all()
    assert not w["source"].eq("reddit").any()


def test_window_past_collection_cutoff_is_refused() -> None:
    with pytest.raises(IncompleteWindowError):
        window_frame(_signals(), _videos(), pd.Timestamp("2026-09-01T00:00:00Z"))


def test_event_metrics_and_differences() -> None:
    w = window_frame(_signals(), _videos(), CUTOFF)
    em = event_window_metrics(w).set_index(["event_name", "window"])
    assert em.loc[(JUNE, "7d"), "actionable_rate"] == 1.0
    assert em.loc[(D23, "7d"), "actionable_rate"] == 0.0
    assert em.loc[(JUNE, "7d"), "videos"] == 2
    diffs = bootstrap_differences(w, n_boot=50).set_index(["window", "metric"])
    assert diffs.loc[("7d", "actionable_rate"), "d23_minus_june"] == -1.0
    assert diffs.loc[("7d", "mean_compound"), "d23_minus_june"] == pytest.approx(1.0)
    loo = leave_one_video_out(w)
    assert len(loo) == 4 and (loo["actionable_rate_diff"] == -1.0).all()


def test_persistence_shares() -> None:
    p = persistence(window_frame(_signals(), _videos(), CUTOFF)).set_index("video_id")
    # 28d comments at ages 0, 1h59, 2h, 23h, 6d, 27d23h -> 2 of 6 after 24h.
    assert p.loc["a", "comments_28d"] == 6
    assert p.loc["a", "share_after_24h"] == pytest.approx(2 / 6)
    assert p.loc["a", "share_after_7d"] == pytest.approx(1 / 6)


def test_survivorship_check_marks_unsnapshotted_videos(tmp_path) -> None:
    snap, later = tmp_path / "snap", tmp_path / "later"
    snap.mkdir()
    later.mkdir()
    pd.DataFrame({"id": ["x1", "x2", "x3", "x4"],
                  "timestamp": [PUB["a"]] * 4}).to_csv(
        snap / "youtube_comments_a.csv", index=False)
    pd.DataFrame({"id": ["x1", "x2", "x3"]}).to_csv(later / "youtube_comments_a.csv", index=False)
    out = survivorship_check(snap, later, _videos()).set_index("video_id")
    assert out.loc["a", "missing_share"] == 0.25
    assert not out.loc["c", "measurable"]


def test_trends_summary_uses_one_shared_baseline() -> None:
    idx = pd.date_range("2026-05-01", "2026-10-15", freq="D")
    s = pd.Series(2.0, index=idx)
    s[pd.Timestamp("2026-06-09")] = 100
    s[pd.Timestamp("2026-08-15")] = 50
    out = trends_summary(s, {JUNE: "2026-06-09", D23: "2026-08-15"}).set_index("event_name")
    assert out.loc[JUNE, "peak_index"] == 100
    assert out.loc[D23, "pre28_median"] == 2
    assert out.loc[D23, "excess_index_points_d0_27_vs_first_baseline"] == 48
