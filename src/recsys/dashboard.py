"""Streamlit "Recommendation Intelligence" tab. Reads committed aggregates in reports/recsys/.

Kept separate from the demand-intelligence tabs: nothing here uses YouTube/Reddit discussion,
and nothing on the other tabs uses these user-item interactions.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

REPORT_DIR = Path("reports/recsys")
MODEL_LABELS = {
    "popularity": "Global popularity",
    "recency_popularity": "Recency-weighted popularity",
    "item_knn": "Item-item CF",
    "content": "Content-based (metadata)",
    "als": "Implicit ALS",
    "hybrid_als_content": "Hybrid: ALS + content",
    "blend_als_recency": "Blend: ALS + recency popularity",
}


def artefacts_available(report_dir: Path = REPORT_DIR) -> bool:
    return all((report_dir / f).exists() for f in ("results.json", "test_results.csv"))


def load(report_dir: Path = REPORT_DIR) -> dict:
    out = {
        "results": json.loads((report_dir / "results.json").read_text()),
        "table": pd.read_csv(report_dir / "test_results.csv"),
        "paired": pd.read_csv(report_dir / "paired_vs_strongest_baseline.csv"),
        "segments": pd.read_csv(report_dir / "segment_results.csv"),
    }
    for name in ("demo.json", "eda.json"):
        p = report_dir / name
        out[name.split(".")[0]] = json.loads(p.read_text()) if p.exists() else {}
    return out


def comparison_frame(table: pd.DataFrame, metric: str = "ndcg@10") -> pd.DataFrame:
    """Model comparison with 95% user-bootstrap intervals, best first."""
    cols = ["model", metric, f"{metric}_ci_low", f"{metric}_ci_high", "recall@20", "hit@10",
            "mrr", "coverage@20", "avg_pop_percentile@20", "intra_list_diversity@20",
            "fit_seconds", "inference_ms_per_user"]
    df = table[[c for c in cols if c in table.columns]].copy()
    df["model"] = df["model"].map(MODEL_LABELS).fillna(df["model"])
    return df.sort_values(metric, ascending=False).reset_index(drop=True)


def render(st, report_dir: Path = REPORT_DIR) -> None:
    st.header("Recommendation Intelligence")
    st.error(
        "**SEPARATE DATA SOURCE.** This tab uses a public recommender benchmark: Steam "
        "reviews collected by the McAuley Lab (UCSD), 2010–2018. An *interaction* is a public "
        "review by a pseudonymous account. It is not a purchase, a play session, or Kingdom "
        "Hearts data, and it shares no inputs with the community-discussion tabs."
    )
    if not artefacts_available(report_dir):
        st.info("No recommender results found. Run "
                "`python -m src.recsys.experiment --config configs/recsys/steam.yaml`.")
        return
    a = load(report_dir)
    res, table = a["results"], a["table"]
    diag = res["test"]["diagnostics"]
    strongest = res["test"]["strongest_baseline"]
    st.caption(
        f"Labels: **Benchmark result** = measured offline on real public data · "
        f"**Item-level aggregate** = derived from many users, no individual shown · "
        f"**Synthetic profile** = invented history, for illustration only. Test window "
        f"{diag['cutoff']} → {diag['end']}, {diag['evaluated_users']:,} sampled warm users, "
        f"full-catalogue ranking over {diag['candidate_items']:,} games."
    )

    st.subheader("Model comparison · Benchmark result")
    metric = st.selectbox("Primary metric", ["ndcg@10", "ndcg@5", "ndcg@20", "recall@20",
                                             "hit@10", "mrr", "precision@10"], key="rec_metric")
    comp = comparison_frame(table, metric)
    st.dataframe(comp, width="stretch")
    st.bar_chart(comp.set_index("model")[metric])
    st.caption(f"Intervals: 95% percentile bootstrap over users. Strongest baseline "
               f"(chosen on validation, not test): **{MODEL_LABELS.get(strongest, strongest)}**.")

    paired = a["paired"]
    if not paired.empty:
        st.subheader("Difference from the strongest baseline · Benchmark result")
        view = paired[paired["metric"] == "ndcg@10"].copy()
        view["model"] = view["model"].map(MODEL_LABELS).fillna(view["model"])
        st.dataframe(view[["model", "diff", "ci_low", "ci_high", "rel_diff", "excludes_zero"]],
                     width="stretch")
        st.caption("Paired user-level bootstrap on identical users. `excludes_zero` means the "
                   "95% interval does not contain 0 for this one test window; it is not a "
                   "claim about other periods or about commercial outcomes.")

    st.subheader("Accuracy versus catalogue coverage and diversity · Benchmark result")
    tradeoff = table.assign(model=table["model"].map(MODEL_LABELS).fillna(table["model"]))
    st.scatter_chart(tradeoff, x="coverage@20", y="ndcg@10", color="model")
    st.dataframe(tradeoff[["model", "ndcg@10", "coverage@20", "exposure_gini@20",
                           "head_share@20", "avg_pop_percentile@20",
                           "intra_list_diversity@20"]], width="stretch")

    seg = a["segments"]
    if not seg.empty:
        st.subheader("Performance by segment · Benchmark result")
        kind = st.radio("Segment", ["user_history", "item_popularity"], horizontal=True,
                        key="rec_seg")
        s = seg[seg["segment_type"] == kind]
        pivot = s.pivot_table(index="segment", columns="model", values="ndcg@20")
        st.dataframe(pivot.rename(columns=MODEL_LABELS), width="stretch")
        st.caption("User segments count history reviews before the cutoff. Item segments "
                   "restrict relevance to short-head (items covering 80% of history reviews) or "
                   "long-tail targets, keeping the recommendation list unchanged.")

    st.subheader("Cold start · Benchmark result")
    cu = res["test"].get("cold_users", {})
    if cu:
        st.markdown(
            f"- **New players** (no history before the cutoff, {cu['users']:,} sampled): only "
            f"non-personalised ranking is possible. NDCG@10: popularity "
            f"{cu['popularity']['ndcg@10']:.4f}, recency-weighted "
            f"{cu['recency_popularity']['ndcg@10']:.4f}.")
    ci = res["test"].get("cold_items", {})
    for key, label in (("strict", "Strict: unreviewed games released before the cutoff"),
                       ("announced_catalogue", "Assumes upcoming releases are known at cutoff")):
        block = ci.get(key, {})
        if block.get("models"):
            st.markdown(f"**New games: {label}.** {block['cold_candidates']:,} candidates, "
                        f"{block['users']:,} users.")
            st.dataframe(pd.DataFrame(block["models"]).T[["ndcg@10", "recall@20"]],
                         width="stretch")

    demo = a.get("demo", {})
    if demo.get("similar_games"):
        st.subheader("Similar-game discovery · Item-level aggregate")
        titles = [g["title"] for g in demo["similar_games"]]
        pick = st.selectbox("Game", titles, key="rec_game")
        g = next(x for x in demo["similar_games"] if x["title"] == pick)
        cols = st.columns(3)
        for col, key in zip(cols, ("als", "item_knn", "content")):
            col.markdown(f"**{MODEL_LABELS[key]}**")
            col.dataframe(pd.DataFrame(g[key]), width="stretch")
        st.caption("ALS and item-item neighbours come from co-review patterns; content "
                   "neighbours from genres, specs, developer and publisher.")

    if demo.get("synthetic_profiles"):
        st.subheader("Personalised recommendations · Synthetic profile")
        prof = st.selectbox("Profile", list(demo["synthetic_profiles"]), key="rec_prof")
        p = demo["synthetic_profiles"][prof]
        st.markdown("Invented history: " + ", ".join(p["history"]))
        model = st.selectbox("Model", list(p["recommendations"]),
                             format_func=lambda m: MODEL_LABELS.get(m, m), key="rec_model")
        st.dataframe(pd.DataFrame(p["recommendations"][model]), width="stretch")
        st.caption("`because_you_played` is the history game closest in ALS factor space: a "
                   "post-hoc explanation, not the model's causal reason.")

    st.caption("Offline ranking metrics measure agreement with later public reviews. They are "
               "not evidence of revenue, retention or conversion; that requires an online "
               "experiment (see docs/RECOMMENDER_CASE_STUDY.md).")
