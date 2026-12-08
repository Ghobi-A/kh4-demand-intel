"""Streamlit dashboard for Kingdom Hearts IV demand intelligence."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
import streamlit as st

ML_REPORT_DIR = Path("reports/ml")
ARTIFACT_METADATA_PATH = Path("artifacts/hierarchical/metadata.json")
DEFAULT_SIGNALS_PATH = "data/demo/signals_scored_demo.csv"
DEFAULT_VIDEO_SCORES_PATH = "data/demo/video_scores_demo.csv"
SIGNALS_PATH = Path(os.getenv("SIGNALS_PATH", DEFAULT_SIGNALS_PATH))
VIDEO_SCORES_PATH = Path(os.getenv("VIDEO_SCORES_PATH", DEFAULT_VIDEO_SCORES_PATH))
REQUIRED_SIGNAL_COLUMNS = {
    "intent_label",
    "sentiment_label",
    "demand_score",
    "activation_score",
    "risk_score",
}
REQUIRED_VIDEO_COLUMNS = {"parent_id", "mean_demand_score"}


@st.cache_data
def load_csv(path: Path) -> pd.DataFrame:
    """Load a CSV file and cache it for repeat dashboard interactions."""
    return pd.read_csv(path)


def positive_share(df: pd.DataFrame) -> float:
    """Return the share of rows labelled positive."""
    if df.empty or "sentiment_label" not in df.columns:
        return 0.0
    return float((df["sentiment_label"] == "positive").mean())


def negative_share(df: pd.DataFrame) -> float:
    """Return the share of rows labelled negative."""
    if df.empty or "sentiment_label" not in df.columns:
        return 0.0
    return float((df["sentiment_label"] == "negative").mean())


def sorted_unique_values(df: pd.DataFrame, column: str) -> list[str]:
    """Return sorted non-null values as strings for sidebar filters."""
    if column not in df.columns:
        return []
    return sorted(df[column].dropna().astype(str).unique().tolist())


def filter_dataframe(df: pd.DataFrame, filters: dict[str, list[str]]) -> pd.DataFrame:
    """Apply selected multi-select filters to a dataframe."""
    filtered = df.copy()
    for column, selected_values in filters.items():
        if selected_values and column in filtered.columns:
            filtered = filtered[filtered[column].astype(str).isin(selected_values)]
    return filtered


def require_files() -> bool:
    """Show clean guidance when dashboard input files are missing."""
    missing_paths = [path for path in [SIGNALS_PATH, VIDEO_SCORES_PATH] if not path.exists()]
    if not missing_paths:
        return True

    st.warning(
        "Dashboard data files are missing, so charts cannot be rendered yet. "
        "Synthetic demo data should exist for clean deployment; full local "
        "pipeline outputs can be supplied with environment variables."
    )
    st.markdown(
        "Missing dashboard inputs:\n"
        + "\n".join(f"- `{path}`" for path in missing_paths)
    )
    st.info(
        "By default the app loads `data/demo/signals_scored_demo.csv` and "
        "`data/demo/video_scores_demo.csv`. To use full local data, set "
        "`SIGNALS_PATH` and `VIDEO_SCORES_PATH` before running Streamlit. "
        "If `data/processed/signals_intent.csv` already exists, regenerate "
        "local scored outputs with: `python -m src.score`."
    )
    return False


def validate_columns(
    signals_df: pd.DataFrame,
    video_scores_df: pd.DataFrame,
) -> bool:
    """Validate expected dashboard columns and show actionable messages."""
    missing_signal_columns = REQUIRED_SIGNAL_COLUMNS - set(signals_df.columns)
    missing_video_columns = REQUIRED_VIDEO_COLUMNS - set(video_scores_df.columns)

    if not missing_signal_columns and not missing_video_columns:
        return True

    st.warning("Dashboard inputs were found, but some expected columns are missing.")
    if missing_signal_columns:
        st.markdown(
            f"Missing columns in `{SIGNALS_PATH}`: "
            f"`{sorted(missing_signal_columns)}`"
        )
    if missing_video_columns:
        st.markdown(
            f"Missing columns in `{VIDEO_SCORES_PATH}`: "
            f"`{sorted(missing_video_columns)}`"
        )
    st.info(
        "Regenerate the dashboard inputs by running the pipeline through sentiment "
        "→ intent → score. If `data/processed/signals_intent.csv` already exists, "
        "run: `python -m src.score`."
    )
    return False


HEURISTIC_LABEL = "heuristic: subjective weights, not validated"

PANEL_CLASSIFICATION = pd.DataFrame(
    [
        {"Panel": "Events: weekly volume, matched event windows, Google Trends",
         "Kind": "Empirical aggregates",
         "Basis": "22,159 public comments (2021-09-13 to 2026-12-07) and one Google Trends series; counts and means only"},
        {"Panel": "Overview findings, Model Performance, Model Comparison, Error Analysis, Drift",
         "Kind": "Model-generated",
         "Basis": "Aggregate evaluation reports from a private 200-row labelled corpus"},
        {"Panel": "Forecasting, Forecast Monitoring",
         "Kind": "Model-generated (demo)",
         "Basis": "Demo-only weekly sample; not a measured forecast"},
        {"Panel": "Demand Intelligence: demand, activation and risk scores",
         "Kind": "Heuristic",
         "Basis": f"{HEURISTIC_LABEL}; shown on synthetic fixture rows"},
        {"Panel": "Marketing Science Lab, Scenario Planner",
         "Kind": "Synthetic",
         "Basis": "Simulated spend and sales with known ground truth; not Square Enix data"},
        {"Panel": "Live Inference",
         "Kind": "Model-generated",
         "Basis": "Local model if configured, otherwise the regex rule fallback"},
    ]
)


def render_header() -> None:
    """Render title and project framing."""
    st.title("Kingdom Hearts IV Demand Intelligence")
    st.info(
        "**Dashboard data** — This release uses authored synthetic fixtures and retained "
        "aggregate statistics. The original comment corpus is excluded from the release."
    )
    st.markdown("**What each panel shows**")
    st.dataframe(PANEL_CLASSIFICATION, hide_index=True, width="stretch")
    st.caption(
        "Empirical NLP findings summarise the private development sample. Forecasting uses "
        "retained weekly discussion aggregates. The scoring fixture and marketing-mix "
        "simulation are synthetic demonstrations."
    )
    with st.expander("About this project", expanded=False):
        st.markdown(
            "**Problem:** Fan sentiment alone does not reveal whether discussion "
            "signals purchase intent, reactivation, confusion, or churn risk.\n\n"
            "**Method:** Public community discussion is cleaned, classified into an "
            "eight-class behavioural intent taxonomy (rule baseline plus supervised "
            "models evaluated with group-held-out splits), scored, aggregated into "
            "weekly demand proxies and forecast. A separate synthetic marketing mix "
            "model demonstrates identifiability diagnostics.\n\n"
            "**Key finding:** Positive sentiment is not the same as behavioural "
            "intent; nostalgia, new-customer interest, frustration, and confusion "
            "need separate treatment.\n\n"
            "**Validation:** A 200-row single-annotator audit corpus, group-aware "
            "cross-validation and regression tests. All model results are "
            "development-preliminary; see the Overview tab for status and limits."
        )


def render_demand_filters(signals_df: pd.DataFrame) -> dict[str, list[str]]:
    """Render the Demand Intelligence filters and return selected values.

    They sit inside the tab rather than the sidebar: the sidebar is shared by
    every tab, where these filters would appear but do nothing.
    """
    filters: dict[str, list[str]] = {}
    columns = [c for c in ["source", "intent_label", "sentiment_label", "parent_id"]
               if sorted_unique_values(signals_df, c)]
    if not columns:
        return filters
    with st.expander("Filters", expanded=False):
        slots = st.columns(len(columns))
    for slot, column in zip(slots, columns):
        values = sorted_unique_values(signals_df, column)
        if values:
            filters[column] = slot.multiselect(
                label=column,
                options=values,
                default=[],
            )

    return filters


def render_kpis(filtered_df: pd.DataFrame) -> None:
    """Render headline KPI cards."""
    total_signals = len(filtered_df)
    activation_signals = int(filtered_df["activation_score"].sum())
    risk_signals = int(filtered_df["risk_score"].sum())

    columns = st.columns(5)
    columns[0].metric("Total signals", f"{total_signals:,}")
    columns[1].metric("Positive share", f"{positive_share(filtered_df):.1%}")
    columns[2].metric("Negative share", f"{negative_share(filtered_df):.1%}")
    columns[3].metric("Activation signals (heuristic)", f"{activation_signals:,}")
    columns[4].metric("Risk signals (heuristic)", f"{risk_signals:,}")
    st.caption(f"Activation and risk flags are {HEURISTIC_LABEL}.")


def render_charts(filtered_df: pd.DataFrame, video_scores_df: pd.DataFrame) -> None:
    """Render distribution and score charts."""
    st.header("Signal overview")

    chart_columns = st.columns(2)
    sentiment_counts = filtered_df["sentiment_label"].value_counts().sort_index()
    intent_counts = filtered_df["intent_label"].value_counts().sort_values(ascending=False)

    with chart_columns[0]:
        st.subheader("Sentiment distribution")
        st.bar_chart(sentiment_counts)

    with chart_columns[1]:
        st.subheader("Intent distribution")
        st.bar_chart(intent_counts)

    st.subheader(f"Activation vs risk summary ({HEURISTIC_LABEL})")
    activation_risk = pd.DataFrame(
        {
            "signal_type": ["activation", "risk"],
            "count": [
                int(filtered_df["activation_score"].sum()),
                int(filtered_df["risk_score"].sum()),
            ],
        }
    ).set_index("signal_type")
    st.bar_chart(activation_risk)

    st.subheader(f"Overall top videos by mean demand score ({HEURISTIC_LABEL})")
    top_videos = video_scores_df.sort_values(
        "mean_demand_score",
        ascending=False,
    ).head(15)
    st.bar_chart(top_videos.set_index("parent_id")["mean_demand_score"])


def display_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Limit the dashboard to scoring fields, plus authored demo text."""
    columns = ["source", "intent_label", "sentiment_label", "engagement",
               "demand_score", "risk_score", "activation_score"]
    if SIGNALS_PATH == Path(DEFAULT_SIGNALS_PATH):
        columns.append("text")
    return df[[column for column in columns if column in df.columns]]


def render_tables(filtered_df: pd.DataFrame, video_scores_df: pd.DataFrame) -> None:
    """Render row-level and video-level tables."""
    st.header("Priority tables")
    filtered_df = display_columns(filtered_df)

    st.caption(f"Demand, activation and risk scores are {HEURISTIC_LABEL}.")
    st.subheader("Top 25 highest demand rows")
    st.dataframe(
        filtered_df.sort_values("demand_score", ascending=False).head(25),
        width="stretch",
    )

    st.subheader("Top 25 risk rows")
    risk_rows = filtered_df[filtered_df["risk_score"] > 0]
    st.dataframe(
        risk_rows.sort_values("demand_score", ascending=False).head(25),
        width="stretch",
    )

    st.subheader("Video-level score table")
    st.dataframe(
        video_scores_df.sort_values("mean_demand_score", ascending=False),
        width="stretch",
    )


def render_explainability() -> None:
    """Render concise scoring explanation."""
    st.header("How to read the scores")
    st.warning(f"All scores on this tab are {HEURISTIC_LABEL}.")
    st.markdown(
        "- `demand_score` is a heuristic score calculated as "
        "`(intent_weight + sentiment_weight) * "
        "(1 + log1p(clipped_engagement) / 5)`, so engagement amplifies "
        "the intent/sentiment signal without turning the table into a raw "
        "popularity leaderboard.\n"
        "- `activation_score` marks rows with purchase, reactivation, or new-player "
        "interest signals.\n"
        "- `risk_score` marks rows with frustration, confusion, fatigue, or expectation "
        "decay signals.\n"
        "- This is a heuristic decision-support prototype for portfolio review and "
        "analysis, not a forecast or production demand model."
    )


def model_status() -> str:
    """Read the model evaluation status from run/artefact metadata."""
    for path in [ARTIFACT_METADATA_PATH, ML_REPORT_DIR / "run_metadata.json"]:
        if path.exists():
            status = json.loads(path.read_text()).get("evaluation_status", "")
            if status == "final_held_out":
                return "Final held-out evaluation"
            if status:
                return "Development / preliminary evaluation"
    return "Development / preliminary evaluation"


def _show_markdown_report(path: Path, missing_hint: str) -> bool:
    if not path.exists():
        st.info(missing_hint)
        return False
    st.markdown(path.read_text())
    return True


def render_demand_tab(signals_df: pd.DataFrame, video_scores_df: pd.DataFrame) -> None:
    """Original demand-intelligence dashboard content."""
    filters = render_demand_filters(signals_df)
    filtered_df = filter_dataframe(signals_df, filters)

    if filtered_df.empty:
        st.warning("No rows match the selected filters. Clear filters to see results.")
        return

    if SIGNALS_PATH == Path(DEFAULT_SIGNALS_PATH):
        st.info("Synthetic dashboard fixture for software demonstration only. All rows and group IDs are invented.")
    else:
        st.info("Locally supplied signals. Shares and counts describe the selected input.")
    render_kpis(filtered_df)
    render_charts(filtered_df, video_scores_df)
    render_tables(filtered_df, video_scores_df)
    render_explainability()


def render_model_performance_tab() -> None:
    st.header("Model performance")
    st.caption(f"Model status: {model_status()}")
    summary_path = ML_REPORT_DIR / "results_summary.csv"
    if not summary_path.exists():
        st.info(
            "No benchmark results found. Run `python -m src.ml.benchmark` to "
            "generate reports under `reports/ml/`."
        )
        return
    summary = pd.read_csv(summary_path)
    headline_columns = [
        column
        for column in [
            "model",
            "n_seeds",
            "stage1_f1_mean",
            "stage1_f1_std",
            "stage1_pr_auc_mean",
            "stage2_macro_f1_mean",
            "flat_macro_f1_mean",
            "e2e_macro_f1_mean",
            "e2e_macro_f1_std",
            "lift_at_10pct_mean",
        ]
        if column in summary.columns
    ]
    st.subheader("Benchmark summary (mean over seeds)")
    st.dataframe(summary[headline_columns], width="stretch")

    figure_columns = st.columns(2)
    calibration_path = ML_REPORT_DIR / "figures" / "calibration_stage1.png"
    gains_path = ML_REPORT_DIR / "figures" / "cumulative_gains.png"
    if calibration_path.exists():
        figure_columns[0].image(str(calibration_path), caption="Stage 1 calibration")
    if gains_path.exists():
        figure_columns[1].image(str(gains_path), caption="Cumulative gains")
    st.warning(
        "Preliminary development benchmark on the current 200-row audit "
        "corpus — not final held-out performance."
    )


def paired_view(pairs: pd.DataFrame, reference: str, metric: str) -> pd.DataFrame:
    """Orient saved paired differences to the chosen reference, preserving intervals."""
    frame = pairs[pairs["metric"] == metric].copy()
    reverse = frame["model"] == reference
    flipped = frame[reverse].copy()
    flipped["model"] = frame.loc[reverse, "versus"]
    flipped["versus"] = reference
    flipped["mean_difference"] = -frame.loc[reverse, "mean_difference"]
    flipped["ci_low"] = -frame.loc[reverse, "ci_high"]
    flipped["ci_high"] = -frame.loc[reverse, "ci_low"]
    return pd.concat([frame[frame["versus"] == reference], flipped], ignore_index=True)


def render_model_comparison_tab() -> None:
    st.header("Model comparison")
    st.caption("Decision: keep the current model for a research demo; collect evidence before deployment.")
    comparison_dir = ML_REPORT_DIR / "model_comparison"
    linked_dir = ML_REPORT_DIR / "leakage_sensitivity"
    st.warning(
        "Original PR #26 folds contain one cross-video near-duplicate pair. "
        "Use the linked-group sensitivity to assess robustness; no result here is final held-out performance."
    )
    if (linked_dir / "paired_differences.csv").exists():
        protocol = st.radio("Evaluation protocol", ["Original PR folds (six models)",
                                                   "Near-duplicate linked groups (classical models)"],
                            key="comparison_protocol")
        if protocol.startswith("Near-duplicate"):
            comparison_dir = linked_dir
    pairs_path = comparison_dir / "paired_differences.csv"
    points_path = comparison_dir / "point_estimates.csv"
    if pairs_path.exists() and points_path.exists():
        import altair as alt

        pairs = load_csv(pairs_path)
        points = load_csv(points_path)
        st.subheader("Does a model improve on the baseline?")
        col1, col2 = st.columns(2)
        references = [m for m in ["rules", "logistic", "linear_svm", "char_word_svm", "embedding"]
                      if m in set(points["model"])]
        reference = col1.selectbox("Compare against", references,
                                   key="paired_reference")
        metric = col2.selectbox("Comparison metric", ["pr_auc", "lift_at_20", "brier", "weighted_pr_auc"],
                                key="paired_metric")
        view = paired_view(pairs, reference, metric)
        st.caption(
            "Difference = model minus baseline. Lower Brier is better; higher ranking metrics are better. "
            "Intervals crossing zero leave the ordering unresolved. Pointwise 95% paired group-bootstrap "
            "intervals are exploratory: multiple comparisons and development selection limit any claim."
        )
        if metric == "weighted_pr_auc":
            st.warning("Chart-derived weighting is an assumption sensitivity analysis, not population performance.")
        base = alt.Chart(view).encode(y=alt.Y("model:N", title=None))
        interval = base.mark_rule(strokeWidth=3).encode(x="ci_low:Q", x2="ci_high:Q")
        dot = base.mark_point(filled=True, size=90).encode(
            x=alt.X("mean_difference:Q", title=f"Difference in {metric}"),
            tooltip=["model", "mean_difference", "ci_low", "ci_high"],
        )
        zero = alt.Chart(pd.DataFrame({"zero": [0]})).mark_rule(strokeDash=[4, 4]).encode(x="zero:Q")
        st.altair_chart(interval + dot + zero, width="stretch")
        st.subheader("What can a fixed review budget find?")
        budget = st.select_slider("Comments reviewed out of 200", options=[10, 20, 30, 60], value=20,
                                  key="review_budget")
        cols = ["model", f"precision_at_{budget}", f"recall_at_{budget}", f"lift_at_{budget}"]
        st.dataframe(points[cols], hide_index=True, width="stretch")
        st.caption("Expected tie handling; observed on the selected 200-row development corpus. These are not forecasts of reviewer productivity in the wild.")
    # The paired, group-held-out comparison is the evidence the README and case
    # study cite, so it leads; the older per-split benchmark sits below it.
    with st.expander("Protocol, uncertainty and full evaluation report"):
        _show_markdown_report(
            (comparison_dir / "report.md") if comparison_dir == linked_dir else ML_REPORT_DIR / "evaluation_report.md",
            "No paired evaluation report yet. Run `python -m src.ml.model_comparison`.",
        )
    with st.expander("Repeated group-holdout benchmark (per-split view)"):
        _show_markdown_report(
            ML_REPORT_DIR / "model_comparison.md",
            "No benchmark report yet. Run `python -m src.ml.benchmark`.",
        )
    with st.expander("Rule vs model disagreements"):
        _show_markdown_report(
            ML_REPORT_DIR / "rule_model_comparison.md",
            "No rule-vs-model report yet. Run `python -m src.ml.error_analysis`.",
        )


def render_error_analysis_tab() -> None:
    st.header("Error analysis")
    st.info("Individual error records are withheld. The evaluation report retains aggregate error counts.")
    _show_markdown_report(
        ML_REPORT_DIR / "evaluation_report.md",
        "No aggregate evaluation report available.",
    )


def render_drift_tab() -> None:
    st.header("Offline distribution-shift analysis")
    _show_markdown_report(
        ML_REPORT_DIR / "drift_report.md",
        "No drift report yet. Run `python -m src.ml.drift`.",
    )


EVENT_STUDY_DIR = Path("reports/event_study")
WEEKLY_PATH = Path("data/processed/weekly_demand_signals.csv")
WINDOW_ORDER = ["2h", "24h", "7d", "28d"]
WINDOW_HOURS = {"2h": 2, "24h": 24, "7d": 168, "28d": 672}
EVENT_SHORT = {
    "KH4 Nintendo Direct trailer": "June Direct",
    "D23 2026 Showcase KH4 trailer": "D23",
}


def events_outputs_available() -> bool:
    """True when the committed event-study aggregates exist."""
    return (EVENT_STUDY_DIR / "event_window_metrics.csv").exists()


def _weekly_complete() -> pd.DataFrame | None:
    if not WEEKLY_PATH.exists():
        return None
    weekly = load_csv(WEEKLY_PATH)
    weekly["period_start"] = pd.to_datetime(weekly["period_start"], utc=True)
    meta_path = WEEKLY_PATH.with_suffix(".meta.json")
    if meta_path.exists():
        import json

        if json.loads(meta_path.read_text()).get("final_period_complete") is False:
            weekly = weekly[weekly["period_start"] < weekly["period_start"].max()]
    return weekly


def render_events_tab() -> None:
    st.header("Events: June Direct vs D23 2026")
    st.info(
        "**Empirical aggregates.** Counts, means and rates from public YouTube comments on "
        "five selected trailer videos, plus one Google Trends series. A descriptive "
        "comparison of two events, not a measure of overall KH4 demand. No comment text "
        "or identifiers are shown."
    )

    weekly = _weekly_complete()
    if weekly is not None:
        st.subheader("Weekly comment volume, 2026")
        st.caption(
            "Canonical corpus, complete weeks only (the partial week starting 2026-12-07 is "
            "excluded). Not volume-representative: April and June collection caps were not "
            "recorded, and since April only five YouTube trailers are covered."
        )
        recent = weekly[weekly["period_start"] >= pd.Timestamp("2026-01-01", tz="UTC")]
        st.bar_chart(recent.set_index("period_start")[["youtube_comments", "reddit_comments"]])

    if not events_outputs_available():
        st.info("Event-study tables are not present in this checkout.")
        return
    metrics = load_csv(EVENT_STUDY_DIR / "event_window_metrics.csv")
    videos = load_csv(EVENT_STUDY_DIR / "video_window_metrics.csv")
    metrics["event"] = metrics["event_name"].map(EVENT_SHORT)
    videos["event"] = videos["event_name"].map(EVENT_SHORT)

    st.subheader("Matched windows by video (primary comparison)")
    st.caption(
        "Each window starts at that video's own publication time. Rule-derived actionable "
        "rate uses regex intent labels whose precision on these comments is unvalidated."
    )
    metric = st.selectbox(
        "Metric", ["actionable_rate", "mean_compound", "comments"], key="event_metric"
    )
    videos["hours_since_publication"] = videos["window"].map(WINDOW_HOURS)
    videos["window"] = pd.Categorical(videos["window"], WINDOW_ORDER, ordered=True)
    metrics["window"] = pd.Categorical(metrics["window"], WINDOW_ORDER, ordered=True)
    pivot = videos.pivot_table(
        index="hours_since_publication", columns="video_label", values=metric, observed=True
    )
    st.caption("x-axis: window length in hours (2 h, 24 h, 7 days = 168 h, 28 days = 672 h).")
    st.line_chart(pivot.sort_index())
    st.dataframe(
        videos[["event", "video_label", "window", "comments", "mean_compound",
                "actionable_rate"]].sort_values(["event", "video_label", "window"]),
        hide_index=True, width="stretch",
    )

    st.subheader("Pooled by event")
    st.dataframe(
        metrics[["event", "window", "videos", "comments", "comments_per_video_mean",
                 "mean_compound", "actionable_rate"]].sort_values(["event", "window"]),
        hide_index=True, width="stretch",
    )
    diffs_path = EVENT_STUDY_DIR / "differences.csv"
    if diffs_path.exists():
        st.caption(
            "D23 minus June with comment-level 95% intervals. These understate uncertainty: "
            "comments cluster within five videos."
        )
        st.dataframe(load_csv(diffs_path), hide_index=True, width="stretch")

    persistence_path = EVENT_STUDY_DIR / "persistence.csv"
    if persistence_path.exists():
        st.subheader("Attention persistence (first 28 days)")
        st.dataframe(load_csv(persistence_path), hide_index=True, width="stretch")

    trends_path = EVENT_STUDY_DIR / "google_trends_daily.csv"
    if trends_path.exists():
        st.subheader('Google Trends: "Kingdom Hearts 4", worldwide, daily')
        st.caption(
            "One shared 0-100 series for both events; integer-rounded with small baselines."
        )
        trends = load_csv(trends_path)
        trends["date"] = pd.to_datetime(trends["date"])
        st.line_chart(trends.set_index("date")["index"])
        summary_path = EVENT_STUDY_DIR / "google_trends_summary.csv"
        if summary_path.exists():
            st.dataframe(load_csv(summary_path), hide_index=True, width="stretch")
    st.markdown("[Event-study memo](docs/EVENT_STUDY_MEMO.md)")


def inference_method(model_dir, model_info: dict) -> tuple[str, str]:
    """(kind, sentence) naming the method Live Inference is using right now."""
    if model_dir is None:
        return (
            "rules",
            "**Active inference method: regex rule baseline (fallback).** No trained "
            "model could be loaded or trained here "
            f"({model_info.get('error', 'unknown reason')}). Its 0.7/0.3 confidence "
            "indicator is not a probability.",
        )
    origin = (
        "trained from the configured local labelled corpus"
        if model_info.get("source") == "trained_this_session"
        else "loaded from the persisted training artefact"
    )
    return (
        "supervised",
        f"**Active inference method: supervised two-stage `{model_info.get('model_name')}` "
        f"classifier** with calibrated P(actionable), {origin} (seed "
        f"{model_info.get('seed')}, dataset hash `{model_info.get('dataset_hash')}`, "
        f"status `{model_info.get('evaluation_status')}`).",
    )


def render_live_inference_tab() -> None:
    st.header("Live inference")
    st.caption(f"Model status: {model_status()}")
    st.warning(
        "Illustrative inference. A supervised model requires a compatible local model artefact or authorised labelled corpus."
    )
    from src.ml.inference import ensure_live_model

    model_dir, model_info = ensure_live_model()
    kind, sentence = inference_method(model_dir, model_info)
    (st.success if kind == "supervised" else st.warning)(sentence)
    text = st.text_area(
        "Enter a comment to classify",
        value="Still waiting for news, Square please give us something",
    )
    if not st.button("Classify"):
        return
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

    from src.ml.inference import predict_text
    from src.score import INTENT_WEIGHTS, SENTIMENT_WEIGHTS
    from src.sentiment import label_from_compound

    result = predict_text(text, artifact_dir=model_dir) if model_dir else predict_text(text)
    compound = SentimentIntensityAnalyzer().polarity_scores(str(text))["compound"]
    sentiment_label = label_from_compound(compound)
    intent_label = result["intent_label"]
    demand_score = INTENT_WEIGHTS.get(intent_label, 0.0) + SENTIMENT_WEIGHTS.get(
        sentiment_label, 0.0
    )

    used_rules = result.get("model_name") == "rules"
    st.caption(
        f"Classified by `{result.get('model_name')}`"
        + (" (rule baseline: no probability)" if used_rules else " (supervised model)")
    )
    columns = st.columns(3)
    if "actionable_probability" in result:
        columns[0].metric("Actionable probability", f"{result['actionable_probability']:.2f}")
    elif "rule_confidence_indicator" in result:
        columns[0].metric("Rule confidence indicator", f"{result['rule_confidence_indicator']:.1f}")
    columns[1].metric("Predicted intent", intent_label)
    if "intent_probability" in result:
        columns[2].metric("Intent probability", f"{result['intent_probability']:.2f}")

    st.write(
        {
            "is_actionable": result.get("is_actionable"),
            "sentiment": sentiment_label,
            "demand_score_base": round(demand_score, 2),
            "activation_flag": intent_label
            in {"high_intent", "nostalgia_reactivation", "new_customer_interest"},
            "risk_flag": intent_label
            in {
                "frustrated_demand",
                "confusion_barrier",
                "content_drought_fatigue",
                "expectation_decay",
            },
            "model_name": result.get("model_name"),
        }
    )


# --- Forecasting, monitoring and marketing-science views -------------------
# These read artefacts generated by the experiment scripts. The dashboard never
# fits a Bayesian model at page-load time, so a lightweight deployment works
# without PyMC installed.


def _forecast_artefacts():
    """Load forecasting results, or None with guidance when absent."""
    from src.services import ArtefactMissingError, load_forecast_artefacts

    try:
        return load_forecast_artefacts()
    except ArtefactMissingError as exc:
        st.info(str(exc))
        return None


def _render_provenance_banner(metadata: dict) -> None:
    """Say plainly whether these results describe the full dataset or a sample."""
    if metadata.get("data_type") == "synthetic_fixture":
        st.info("Synthetic fixture for software testing and reproducibility demonstrations.")
    elif metadata.get("sample_only"):
        st.error(
            "**Demo smoke run — not a substantive result.** These figures come "
            "from the class-stratified portfolio extract, which is not "
            "volume-representative. They exist to show the pipeline runs. "
            "Measured results require a run over the full local dataset: "
            "`python scripts/build_temporal_dataset.py --input "
            "data/processed/signals_scored.csv && python scripts/run_forecasting.py`."
        )
    else:
        st.caption(
            f"Run `{metadata.get('run_id')}` · commit `{metadata.get('git_commit')}` · "
            f"evaluation status `{metadata.get('evaluation_status')}`"
        )


def render_forecasting_tab() -> None:
    st.header("Forecasting")
    st.caption(
        "Forecasts of observable behavioural demand proxies derived from public "
        "community discussion. These are not sales, revenue, or unit forecasts."
    )
    artefacts = _forecast_artefacts()
    if artefacts is None:
        return
    _render_provenance_banner(artefacts.metadata)

    targets = list(artefacts.metadata.get("targets", {}))
    if not targets:
        st.info("No targets were modelled in this run.")
        return
    target = st.selectbox("Target", options=targets, key="forecast_target")
    details = artefacts.metadata["targets"][target]

    if not details.get("usable"):
        st.warning(f"`{target}` was not modelled: {details.get('reason')}")
        return

    columns = st.columns(4)
    columns[0].metric("Selected model", str(details.get("selected_model")))
    columns[1].metric("Likelihood", str(details.get("likelihood")))
    columns[2].metric("Forecast origins", len(details.get("origins") or []))
    columns[3].metric("Non-empty periods", details.get("non_empty_periods"))

    st.markdown(
        "`actionable_probability_mass` is the sum of calibrated P(actionable) over "
        "the comments observed in a period: an expected actionable-signal volume, "
        "not expected purchases."
    )

    observed = artefacts.observed
    forecast = artefacts.forecast
    if not observed.empty and "target" in observed.columns:
        series = observed[observed["target"] == target].copy()
        if not series.empty:
            st.subheader("Observed series")
            if "period_start" in series.columns:
                series["period_start"] = pd.to_datetime(series["period_start"], utc=True)
                st.line_chart(series.set_index("period_start")["actual"])
            else:
                st.line_chart(series["actual"])

    if not forecast.empty and "target" in forecast.columns:
        rows = forecast[forecast["target"] == target]
        if not rows.empty:
            st.subheader("Forecast with interval")
            st.dataframe(
                rows[["period_start", "horizon_step", "forecast", "lower", "upper"]],
                width="stretch",
            )
            chart_frame = rows.set_index("horizon_step")[["forecast", "lower", "upper"]]
            st.line_chart(chart_frame)

    if not artefacts.comparison.empty:
        st.subheader("Model comparison (rolling-origin backtest)")
        st.caption(
            "Selection uses WAPE first, then mean absolute error, signed bias and "
            "interval coverage. A model that wins on WAPE but forecasts "
            "persistently in one direction is demoted."
        )
        subset = artefacts.comparison
        if "target" in subset.columns:
            subset = subset[subset["target"] == target]
        st.dataframe(subset, width="stretch")

    for reason in details.get("selection_reasoning") or []:
        st.markdown(f"- {reason}")

    diagnostics = details.get("bayesian_diagnostics") or {}
    if diagnostics:
        st.subheader("Bayesian diagnostics")
        columns = st.columns(4)
        columns[0].metric("Max R-hat", f"{diagnostics.get('max_r_hat', float('nan')):.4f}")
        columns[1].metric("Min bulk ESS", f"{diagnostics.get('min_ess_bulk', float('nan')):.0f}")
        columns[2].metric("Divergences", diagnostics.get("divergences"))
        columns[3].metric("Converged", "yes" if diagnostics.get("converged") else "no")
        for warning in diagnostics.get("warnings", []):
            st.warning(warning)


def render_forecast_monitoring_tab() -> None:
    st.header("Forecast monitoring")
    st.caption(
        "A forecast that is consistently wrong in the same direction costs more "
        "in planning than one with a slightly larger but unbiased error."
    )
    artefacts = _forecast_artefacts()
    if artefacts is None:
        return
    _render_provenance_banner(artefacts.metadata)

    monitoring = artefacts.monitoring
    if monitoring.empty:
        st.info("No monitoring table yet. Run `python scripts/run_forecasting.py`.")
        return

    targets = sorted(monitoring["target"].unique()) if "target" in monitoring.columns else []
    target = st.selectbox("Target", options=targets, key="monitoring_target") if targets else None
    subset = monitoring[monitoring["target"] == target] if target else monitoring

    models = sorted(subset["model"].unique())
    model = st.selectbox("Model", options=models, key="monitoring_model")
    rows = subset[subset["model"] == model].sort_values(["origin", "horizon_step"])

    st.subheader("Forecast versus actual")
    st.line_chart(rows.set_index("origin")[["actual", "forecast"]])

    st.subheader("Rolling error and signed bias")
    st.line_chart(rows.set_index("origin")[["rolling_mae", "rolling_bias"]])

    flags = artefacts.bias_flags.get(target, {}).get("models", {}).get(model, {})
    if flags:
        persistent = flags.get("persistent_bias")
        sufficient = flags.get("sufficient_evidence", True)
        columns = st.columns(4)
        columns[0].metric("Mean signed error", f"{flags.get('mean_signed_error', float('nan')):.3f}")
        coverage = flags.get("interval_coverage")
        columns[1].metric(
            "Interval coverage", "—" if coverage is None else f"{coverage:.0%}"
        )
        # "Unknown" is a third state, not a quiet "no": too few forecasts to judge.
        columns[2].metric(
            "Persistent bias",
            "unknown" if persistent is None else ("yes" if persistent else "no"),
        )
        columns[3].metric("Forecasts", flags.get("n_forecasts", "—"))
        st.caption(f"Interval calibration: {flags.get('interval_calibration')}")

        if not sufficient:
            st.warning(
                f"Only {flags.get('n_forecasts')} forecasts for this model — too few "
                "to call bias or interval calibration either way. A run of four "
                "same-signed errors in six happens about one time in five by "
                "chance, so the figures above are observations, not verdicts."
            )
            for run in flags.get("observed_bias_runs", []):
                st.caption(
                    f"Observed (not concluded): {run['direction'].replace('_', ' ')} "
                    f"over {run['length']} consecutive periods."
                )
        elif persistent:
            for run in flags.get("bias_runs", []):
                st.error(
                    f"Persistent {run['direction'].replace('_', ' ')} over "
                    f"{run['length']} consecutive periods "
                    f"(mean signed error {run['mean_signed_error']:.3f})."
                )
        else:
            st.success("No persistent directional bias detected at the configured thresholds.")

    with st.expander("Monitoring table", expanded=False):
        st.dataframe(rows, width="stretch")


def render_marketing_lab_tab() -> None:
    st.header("Marketing Science Lab")
    st.error(
        "**SYNTHETIC DATA.** Everything on this tab is simulated by "
        "`src/mmm/synthetic.py`. **This is not Square Enix data.** No figure here "
        "describes real media spend, pricing, or commercial performance, and none "
        "of it comes from the Kingdom Hearts IV community signals analysed on the "
        "other tabs."
    )
    from src.services import ArtefactMissingError, load_mmm_artefacts

    try:
        artefacts = load_mmm_artefacts()
    except ArtefactMissingError as exc:
        st.info(str(exc))
        return

    metadata = artefacts["metadata"]
    st.caption(
        f"Run `{metadata.get('run_id')}` · generator seed `{metadata.get('generator_seed')}` · "
        f"recovery checks passed {metadata.get('recovery_checks_passed')}/"
        f"{metadata.get('recovery_checks_total')}"
    )
    st.markdown(
        "Kingdom Hearts IV is unreleased, so no spend, price or sales data exists "
        "for it. Simulating the data from a known process makes the marketing-science "
        "methods demonstrable **and** checkable: the model is scored on whether it "
        "recovers the parameters that generated the data."
    )

    contributions = artefacts["contributions"]
    if not contributions.empty:
        st.subheader("Posterior channel contribution (simulated sales)")
        st.dataframe(contributions, width="stretch")
        st.bar_chart(contributions.set_index("channel")["contribution_mean"])
        st.caption(
            "Credible intervals on contribution are wide and overlapping. Point "
            "estimates should never be quoted without them."
        )

    curves = artefacts["response_curves"]
    if not curves.empty:
        st.subheader("Media response curves (adstock then saturation)")
        pivot = curves.pivot_table(index="spend", columns="channel", values="response_mean")
        st.line_chart(pivot)
        st.caption(
            "Each curve rises and flattens: the marginal return falls as spend "
            "grows, which is why moving budget between channels does not move "
            "simulated sales proportionally."
        )

    recovery = artefacts["recovery"]
    if not recovery.empty:
        st.subheader("Recovery against known ground truth")
        st.dataframe(recovery, width="stretch")

    diagnostics = metadata.get("diagnostics_summary", {})
    if diagnostics:
        st.subheader("Diagnostics")
        columns = st.columns(4)
        columns[0].metric("Max R-hat", f"{diagnostics.get('max_r_hat', float('nan')):.4f}")
        columns[1].metric("Min bulk ESS", f"{diagnostics.get('min_ess_bulk', float('nan')):.0f}")
        columns[2].metric("Divergences", diagnostics.get("divergences"))
        columns[3].metric("Converged", "yes" if diagnostics.get("converged") else "no")
        for warning in diagnostics.get("warnings", []):
            st.warning(warning)

    for note in metadata.get("identifiability_notes", []):
        st.markdown(f"- {note}")


def render_scenario_planner_tab() -> None:
    st.header("Scenario planner")
    st.caption(
        "Two separate modes. The behavioural mode asks what observable community "
        "demand would look like under a hypothetical; the marketing mode asks a "
        "budget question of a wholly synthetic market. They are never combined."
    )
    from src.services import ArtefactMissingError, behavioural_scenario, mmm_scenario

    mode = st.radio(
        "Scenario mode",
        options=["REAL BEHAVIOURAL SCENARIO", "SYNTHETIC MARKETING SCENARIO"],
        key="scenario_mode",
    )

    if mode == "REAL BEHAVIOURAL SCENARIO":
        st.info(
            "Real public Kingdom Hearts IV discussion signals. The output is a "
            "change in expected actionable-signal volume, not sales."
        )
        target = st.text_input("Target", value="actionable_probability_mass")
        level_shift = st.slider("Sustained change in actionable discussion", 0.5, 2.0, 1.2, 0.05)
        event_pulse = st.slider("Event pulse multiplier", 1.0, 4.0, 1.0, 0.1)
        pulse_periods = st.slider("Pulse duration (weeks)", 0, 8, 1)
        if st.button("Run behavioural scenario"):
            try:
                result = behavioural_scenario(
                    level_shift=level_shift,
                    event_pulse=event_pulse,
                    pulse_periods=pulse_periods,
                    target=target,
                    label="dashboard_scenario",
                )
            except ArtefactMissingError as exc:
                st.warning(str(exc))
                return
            if result.get("sample_only"):
                st.error(
                    "These posterior samples come from the demo smoke run over the "
                    "stratified sample and are not a substantive result."
                )
            columns = st.columns(3)
            columns[0].metric("Baseline total", f"{result['total_baseline']:.2f}")
            columns[1].metric("Scenario total", f"{result['total_scenario']:.2f}")
            columns[2].metric("Difference", f"{result['total_difference_mean']:+.2f}")
            st.caption(
                f"90% interval on the difference: {result['total_difference_lower']:.2f} "
                f"to {result['total_difference_upper']:.2f}"
            )
            st.dataframe(
                pd.DataFrame(
                    {
                        "horizon_step": range(1, result["horizon"] + 1),
                        "baseline": result["baseline_mean"],
                        "scenario": result["scenario_mean"],
                        "difference": result["difference_mean"],
                    }
                ),
                width="stretch",
            )
            for warning in result.get("warnings", []):
                st.warning(warning)
            st.caption(result["interpretation"])
        return

    st.error(
        "**SYNTHETIC DATA.** This mode simulates a marketing plan in a simulated "
        "market. **This is not Square Enix data** and it is not a forecast of real "
        "commercial performance."
    )
    from_channel = st.selectbox(
        "Move budget from", ["social_spend", "paid_search_spend", "video_spend"]
    )
    to_channel = st.selectbox(
        "Move budget to", ["video_spend", "paid_search_spend", "social_spend"]
    )
    fraction = st.slider("Share of the source channel's budget to move", 0.05, 0.5, 0.20, 0.05)
    price_change = st.slider("Price change", -10.0, 10.0, 0.0, 0.5)
    promotion = st.selectbox("Promotion", ["unchanged", "on", "off"])

    if st.button("Run marketing scenario"):
        if from_channel == to_channel:
            st.warning("Choose two different channels to reallocate between.")
            return
        try:
            result = mmm_scenario(
                reallocations=[(from_channel, to_channel, fraction)],
                price_change=price_change,
                promotion={"unchanged": None, "on": True, "off": False}[promotion],
                label=f"move_{int(fraction * 100)}pct_{from_channel}_to_{to_channel}",
            )
        except ArtefactMissingError as exc:
            st.warning(str(exc))
            return

        columns = st.columns(3)
        columns[0].metric("Baseline simulated sales", f"{result['baseline_expected_sales']:,.0f}")
        columns[1].metric("Scenario simulated sales", f"{result['scenario_expected_sales']:,.0f}")
        columns[2].metric("Difference", f"{result['difference_mean']:+,.0f}")
        st.caption(
            f"{int(result['interval_level'] * 100)}% interval: "
            f"{result['difference_lower']:,.0f} to {result['difference_upper']:,.0f} "
            f"· probability of an increase {result['probability_of_increase']:.0%} "
            f"· total spend change {result.get('spend_change', 0.0):+,.0f} "
            "(a reallocation is budget-neutral)"
        )
        st.subheader("Channel contribution change")
        st.bar_chart(pd.Series(result["channel_contribution_change"]))
        for warning in result.get("warnings", []):
            st.warning(warning)
        st.caption(result["interpretation"])


# --- Overview: the most defensible findings first ---------------------------
# Every number here is read from a generated artefact, so the cards cannot
# drift from the reports they summarise. Missing artefacts degrade to a note.

DATA_QUALITY_DIR = Path("reports/data_quality")
GROUP_CV_DIR = ML_REPORT_DIR / "group_cv"
DEMO_FORECAST_DIR = Path("reports/demo_forecasting")
FULL_FORECAST_DIR = Path("reports/forecasting")
MMM_DIR = Path("reports/mmm")

BLOCKED_WORK = [
    "Full-data forecasting evaluation: the canonical scored signal set "
    "(`data/processed/signals_scored.csv`) is not in the repository.",
    "Learning or evaluating `content_drought_fatigue` and `expectation_decay`: "
    "zero human-labelled rows.",
    "Reddit performance: 3 of 200 labelled rows.",
    "Inter-annotator agreement: one annotator; a second, independent pass on the "
    "double-annotation sample is needed.",
    "Final held-out evaluation: requires an expanded corpus and a test set frozen "
    "before further model changes.",
]


def _read_json_file(path: Path) -> dict:
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {}


def overview_data() -> dict:
    """Collect the headline evidence from generated artefacts (no Streamlit calls)."""
    labelled = _read_json_file(DATA_QUALITY_DIR / "labelled_data_report.json")
    audit = _read_json_file(DATA_QUALITY_DIR / "dataset_audit.json")
    readiness = _read_json_file(DATA_QUALITY_DIR / "full_data_readiness.json")
    group_cv = _read_json_file(GROUP_CV_DIR / "summary.json")

    ranking = None
    per_seed_path = GROUP_CV_DIR / "per_seed.csv"
    if per_seed_path.exists():
        per_seed = pd.read_csv(per_seed_path)
        means = per_seed.groupby("model")[["pr_auc", "lift_at_10pct", "brier", "base_rate"]].mean()
        best = means["pr_auc"].idxmax()
        interval = group_cv.get("summaries", {}).get(best, {}).get("group_bootstrap_95", {})
        ranking = {
            "model": best,
            "pr_auc": float(means.loc[best, "pr_auc"]),
            "pr_auc_95": interval.get("pr_auc"),
            "lift_at_10pct": float(means.loc[best, "lift_at_10pct"]),
            "lift_95": interval.get("lift_at_10pct"),
            "base_rate": float(means.loc[best, "base_rate"]),
        }
        pairs_path = ML_REPORT_DIR / "model_comparison" / "paired_differences.csv"
        if pairs_path.exists():
            pairs = pd.read_csv(pairs_path)
            versus_rules = pairs[
                (pairs["versus"] == "rules") & (pairs["metric"] == "pr_auc")
                & (pairs["model"] != "majority")
            ]
            ranking["supervised_beating_rules"] = int(
                versus_rules["verdict"].str.endswith("better (interval excludes 0)")
                .where(~versus_rules["verdict"].str.startswith("rules"), False).sum()
            )
            ranking["supervised_compared_with_rules"] = int(len(versus_rules))

    forecast_dir = FULL_FORECAST_DIR if (FULL_FORECAST_DIR / "run_metadata.json").exists() else DEMO_FORECAST_DIR
    forecast_meta = _read_json_file(forecast_dir / "run_metadata.json")
    sensitivity = _read_json_file(forecast_dir / "matched_origin_sensitivity.json").get(
        "actionable_probability_mass", {}
    )

    mmm_meta = _read_json_file(MMM_DIR / "run_metadata.json")
    mmm_scenario = _read_json_file(MMM_DIR / "scenario_example.json")

    revision = audit.get("annotation_revision", {})
    return {
        "sentiment_vs_intent": labelled.get("sentiment_vs_intent"),
        "labelled_rows": labelled.get("total_rows"),
        "labelled_groups": labelled.get("unique_groups"),
        "source_distribution": labelled.get("source_distribution", {}),
        "empty_classes": labelled.get("empty_classes", []),
        "first_pass_kappa": revision.get("first_pass_vs_final_kappa"),
        "ranking": ranking,
        "forecast_status": forecast_meta.get("evaluation_status", "missing"),
        "forecast_sample_only": bool(forecast_meta.get("sample_only", True)),
        "forecast_sensitivity": sensitivity,
        "full_data_status": readiness.get("status", "unknown"),
        "mmm_checks": (mmm_meta.get("recovery_checks_passed"), mmm_meta.get("recovery_checks_total")),
        "mmm_scenario": mmm_scenario,
    }


def _ci(interval) -> str:
    if not interval:
        return ""
    return f" (group-bootstrap 95%: {interval[0]:.2f}–{interval[1]:.2f})"


def render_overview_tab() -> None:
    st.header("Overview")
    data = overview_data()
    st.markdown("### Can community discussion help a marketer decide what to investigate?")
    st.markdown(
        "This case study separates enthusiasm from expressed intent, ranks comments for human "
        "review, and tests whether discussion proxies can be forecast. Start here, explore "
        "paired model comparisons, then inspect errors before trying a scenario."
    )

    status = st.columns(3)
    status[0].metric("NLP models", "Development")
    status[0].caption("Preliminary; not final held-out performance.")
    status[1].metric(
        "Forecasting evidence",
        "Demo sample" if data["forecast_sample_only"] else data["forecast_status"],
    )
    status[1].caption(f"Full-data run: `{data['full_data_status']}`.")
    status[2].metric("Marketing mix model", "Synthetic")
    status[2].caption("Simulated data. Not Square Enix data.")

    st.subheader("What the data is")
    sources = ", ".join(f"{k} {v}" for k, v in data["source_distribution"].items())
    st.markdown(
        f"- **Empirical NLP aggregates:** drawn from public YouTube and Reddit discussions about "
        f"KH4. The human-labelled corpus has **{data['labelled_rows']} rows across "
        f"{data['labelled_groups']} discussion groups** ({sources}); classes with no "
        f"labelled rows: {', '.join(f'`{c}`' for c in data['empty_classes']) or 'none'}.\n"
        "- **Dashboard demo:** synthetic fixture for exercising the scoring and display path.\n"
        "- **Synthetic data:** the *Marketing Science Lab* and the synthetic mode of "
        "the *Scenario Planner* use simulated spend and sales with known ground truth.\n"
        "- Community discussion is not sales, revenue, or commercial demand."
    )

    st.subheader("Most defensible findings")
    findings = []
    sentiment = data["sentiment_vs_intent"]
    if sentiment and sentiment["positive"] and sentiment["negative"]:
        findings.append(
            "**Sentiment is not behavioural intent.** In the human-labelled corpus, "
            f"{sentiment['positive_general']} of {sentiment['positive']} VADER-positive "
            f"comments ({sentiment['positive_general'] / sentiment['positive']:.0%}) are "
            f"non-actionable discussion, while {sentiment['negative_actionable']} of "
            f"{sentiment['negative']} negative comments "
            f"({sentiment['negative_actionable'] / sentiment['negative']:.0%}) carry an "
            "actionable signal (frustrated demand, confusion). Sample: 200 rows sampled "
            "around rule behaviour, single annotator."
        )
    ranking = data["ranking"]
    if ranking:
        findings.append(
            f"**Actionable-signal ranking is promising in development, with wide uncertainty.** "
            f"Out-of-fold, group-held-out PR-AUC {ranking['pr_auc']:.2f}{_ci(ranking['pr_auc_95'])} "
            f"against a base rate of {ranking['base_rate']:.2f}; Lift@10% "
            f"{ranking['lift_at_10pct']:.1f}{_ci(ranking['lift_95'])} ({ranking['model']})."
            + (
                f" Against the regex rule baseline, {ranking['supervised_beating_rules']} of "
                f"{ranking['supervised_compared_with_rules']} supervised models are better on "
                "PR-AUC by a paired group bootstrap; the labelled sample is stratified on the "
                "rule's own predictions, so this comparison is conditional on that design "
                "(`reports/ml/evaluation_report.md`)."
                if "supervised_compared_with_rules" in ranking
                else ""
            )
            + " These original folds contain a cross-video near-duplicate pair; the Model "
            "Comparison tab separates them from the linked-group sensitivity."
        )
    sensitivity = data["forecast_sensitivity"]
    if sensitivity.get("available"):
        findings.append(
            "**No forecasting model is reliable on this history, and the "
            "naive-vs-Bayesian ranking is not robust.** "
            f"{sensitivity.get('verdict', '')} (Demo sample, not a measured result.)"
        )
    passed, total = data["mmm_checks"]
    scenario = data["mmm_scenario"]
    if passed is not None:
        text = (
            f"**The synthetic MMM shows its identifiability limits.** It passes "
            f"{passed}/{total} recovery checks against known ground truth but swaps "
            "the top two channels and under-attributes total media contribution."
        )
        if scenario:
            text += (
                f" A budget-neutral 20% social-to-video move changes simulated sales by "
                f"{scenario['difference_mean']:+,.0f} (90% interval "
                f"{scenario['difference_lower']:+,.0f} to {scenario['difference_upper']:+,.0f})."
            )
        findings.append(text)
    for item in findings:
        st.markdown(f"- {item}")

    st.subheader("Limits and blocked work")
    if data["first_pass_kappa"] is not None:
        st.markdown(
            f"- One annotator; first-pass vs final label kappa "
            f"{data['first_pass_kappa']:.2f} (a revision rate, not inter-annotator agreement)."
        )
    for item in BLOCKED_WORK:
        st.markdown(f"- {item}")

    with st.expander("From a signal to a marketing decision", expanded=True):
        st.dataframe(pd.DataFrame([
            {"Observed signal": "Confusion about where to start", "Review action": "Inspect examples; test onboarding content", "Evidence still needed": "Representative labels and a randomized content test"},
            {"Observed signal": "Frustration during a news gap", "Review action": "Review communication themes", "Evidence still needed": "Repeated observations across independent threads"},
            {"Observed signal": "Explicit interest or nostalgia", "Review action": "Form a reactivation research hypothesis", "Evidence still needed": "Consent-based first-party wishlist or conversion outcomes"},
        ]), hide_index=True, width="stretch")
    with st.expander("What would justify deployment?"):
        st.markdown(
            "1. Freeze representative unseen discussion groups before further model choices.\n"
            "2. Obtain independent human labels and adjudicate disagreements, including missing classes and Reddit.\n"
            "3. Evaluate once under a predeclared ranking budget, calibration tolerance and review cost.\n"
            "4. Validate temporal stability and a prospective human-review pilot with monitoring and rollback.\n"
            "5. Use first-party outcomes and controlled experiments before making claims about sales or media ROI."
        )

    st.subheader("Evidence")
    links = {
        "Portfolio readiness audit": "docs/PORTFOLIO_READINESS_AUDIT.md",
        "Group-aware CV evaluation": "reports/ml/group_cv_report.md",
        "Dataset and annotation audit": "reports/data_quality/dataset_audit.md",
        "Full-data readiness": "reports/data_quality/full_data_readiness.md",
        "Forecast report (demo)": "reports/demo_forecasting/forecast_report.md",
        "Synthetic MMM report": "reports/mmm/mmm_report.md",
    }
    st.markdown(
        "\n".join(
            f"- {name} · `{path}`"
            + ("" if Path(path).exists() else " (not generated in this deployment)")
            for name, path in links.items()
        )
    )


def _render_demand_intelligence() -> None:
    if require_files():
        signals_df = load_csv(SIGNALS_PATH)
        video_scores_df = load_csv(VIDEO_SCORES_PATH)
        if validate_columns(signals_df, video_scores_df):
            if SIGNALS_PATH != Path(DEFAULT_SIGNALS_PATH) or VIDEO_SCORES_PATH != Path(DEFAULT_VIDEO_SCORES_PATH):
                groups = pd.concat([signals_df["parent_id"], video_scores_df["parent_id"]]).dropna().unique()
                labels = {group: f"Group {i}" for i, group in enumerate(groups, 1)}
                signals_df = signals_df.assign(parent_id=signals_df["parent_id"].map(labels))
                video_scores_df = video_scores_df.assign(parent_id=video_scores_df["parent_id"].map(labels))
            render_demand_tab(signals_df, video_scores_df)


def render_recommendation_tab() -> None:
    from src.recsys import dashboard

    dashboard.render(st)


def main() -> None:
    """Run the Streamlit dashboard."""
    st.set_page_config(
        page_title="KH4 Demand Intelligence",
        page_icon="👑",
        layout="wide",
    )
    render_header()
    st.caption(f"Model status: {model_status()}")

    pages = [
        ("Overview", render_overview_tab),
        ("Demand Intelligence", _render_demand_intelligence),
        ("Model Performance", render_model_performance_tab),
        ("Model Comparison", render_model_comparison_tab),
        ("Error Analysis", render_error_analysis_tab),
        ("Drift", render_drift_tab),
        ("Events", render_events_tab),
        ("Forecasting", render_forecasting_tab),
        ("Forecast Monitoring", render_forecast_monitoring_tab),
        ("Marketing Science Lab", render_marketing_lab_tab),
        ("Scenario Planner", render_scenario_planner_tab),
        ("Live Inference", render_live_inference_tab),
        ("Recommendation Intelligence", render_recommendation_tab),
    ]
    if not events_outputs_available():
        # Hidden only when the committed event-study aggregates are absent.
        pages = [page for page in pages if page[0] != "Events"]
    tabs = st.tabs([name for name, _ in pages])
    renderers = [renderer for _, renderer in pages]
    for tab, renderer in zip(tabs, renderers):
        with tab:
            try:
                renderer()
            except Exception as exc:  # noqa: BLE001 - one broken tab must not blank the app
                st.error(
                    f"This tab could not be rendered ({type(exc).__name__}: {exc}). "
                    "The other tabs are unaffected."
                )

    st.caption(
        "Unofficial portfolio project. Not affiliated with Square Enix, Disney, "
        "or the Kingdom Hearts franchise. Research summaries use public discussion. Dashboard demo rows are synthetic."
    )


if __name__ == "__main__":
    main()
