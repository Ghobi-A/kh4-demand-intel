"""Reproducible exploratory analysis of the interaction benchmark (aggregates only)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def _gini(x: np.ndarray) -> float:
    x = np.sort(x.astype(float))
    n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1) @ x / (n * x.sum())) if x.sum() else 0.0


def run_eda(df: pd.DataFrame, meta: pd.DataFrame, cfg: dict) -> dict:
    out_dir = Path(cfg["output"]["report_dir"]) / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    users = df.groupby("user_id").size()
    items = df.groupby("item_id").size().sort_values(ascending=False)
    share = items.cumsum() / items.sum()
    monthly = df.set_index("timestamp").resample("MS").agg(
        interactions=("item_id", "size"), users=("user_id", "nunique"))

    # Cold-start prevalence per month: share of a month's interactions from users / on items
    # never seen in any earlier month.
    first_user = df.groupby("user_id")["timestamp"].min().dt.to_period("M")
    first_item = df.groupby("item_id")["timestamp"].min().dt.to_period("M")
    period = df["timestamp"].dt.to_period("M")
    new_user = (first_user.reindex(df["user_id"]).to_numpy() == period.to_numpy())
    new_item = (first_item.reindex(df["item_id"]).to_numpy() == period.to_numpy())
    cold = pd.DataFrame({"period": period.astype(str), "new_user": new_user,
                         "new_item": new_item}).groupby("period").mean()

    in_meta = meta.set_index("item_id").reindex(items.index)
    completeness = {
        f: float(in_meta[f].apply(lambda v: isinstance(v, (list, np.ndarray)) and len(v) > 0
                                  if not isinstance(v, str) else bool(v)).mean())
        for f in ("genres", "tags", "specs", "developer", "publisher")
    }
    completeness["release_date"] = float(in_meta["release_date"].notna().mean())
    completeness["title"] = float(in_meta["title"].notna().mean())

    eda = {
        "interactions": len(df), "users": len(users), "items": len(items),
        "density": float(len(df) / (len(users) * len(items))),
        "date_min": str(df["timestamp"].min().date()), "date_max": str(df["timestamp"].max().date()),
        "identity_source_share": df["identity_source"].value_counts(normalize=True).to_dict()
        if "identity_source" in df else {},
        "user_activity_quantiles": users.quantile([.5, .75, .9, .99]).to_dict(),
        "share_users_single_interaction": float((users == 1).mean()),
        "share_users_5plus": float((users >= 5).mean()),
        "item_popularity_quantiles": items.quantile([.5, .75, .9, .99]).to_dict(),
        "items_for_50pct_interactions": int(np.searchsorted(share.to_numpy(), 0.5) + 1),
        "items_for_80pct_interactions": int(np.searchsorted(share.to_numpy(), 0.8) + 1),
        "item_gini": _gini(items.to_numpy()),
        "share_hours_missing": float(df["hours"].isna().mean()),
        "share_compensated_reviews": float(df["compensated"].mean()),
        "share_recommended": float(df["recommended"].mean()),
        "metadata_completeness_weighted_by_item": completeness,
        "share_interactions_with_metadata": float(df["item_id"].isin(meta["item_id"]).mean()),
        "monthly": monthly.reset_index().assign(timestamp=lambda d: d["timestamp"].astype(str))
        .to_dict(orient="records"),
        "monthly_cold_start_share": cold.reset_index().to_dict(orient="records"),
    }
    _figures(users, items, monthly, cold, out_dir)
    return eda


def _figures(users, items, monthly, cold, out_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    ranks = np.arange(1, len(items) + 1)
    ax[0].loglog(ranks, items.to_numpy(), color="#1d4ed8")
    ax[0].set(title="Item popularity (long tail)", xlabel="Item rank", ylabel="Reviews")
    vc = users.value_counts().sort_index()
    ax[1].loglog(vc.index, vc.to_numpy(), "o", ms=3, color="#b45309")
    ax[1].set(title="User activity", xlabel="Reviews per user", ylabel="Users")
    fig.tight_layout()
    fig.savefig(out_dir / "long_tail_and_activity.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    ax[0].plot(monthly.index, monthly["interactions"], color="#1d4ed8")
    ax[0].set(title="Monthly reviews", ylabel="Reviews")
    c = cold[cold.index >= "2013-01"]
    ax[1].plot(pd.PeriodIndex(c.index, freq="M").to_timestamp(), c["new_user"], label="first-time users")
    ax[1].plot(pd.PeriodIndex(c.index, freq="M").to_timestamp(), c["new_item"], label="first-seen items")
    ax[1].set(title="Cold-start share of monthly interactions", ylim=(0, 1))
    ax[1].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_dir / "temporal_and_cold_start.png", dpi=120)
    plt.close(fig)
