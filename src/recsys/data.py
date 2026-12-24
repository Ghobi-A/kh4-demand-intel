"""Ingestion, cleaning and chronological partitioning for the Steam review benchmark.

Source: Kang & McAuley (2018) / Wan & McAuley (2018) / Pathak et al. (2017) Steam datasets,
UCSD McAuley Lab. Each raw line is a Python dict literal (not JSON). We parse only the
fields we need with anchored regexes, which is ~20x faster than ``ast.literal_eval`` and
never loads review text into memory.

Privacy: usernames are replaced by a salted SHA-256 pseudonym at ingestion. The processed
interaction table lives under ``data/private/recsys/`` (git-ignored); only aggregates are
written to ``reports/recsys/``.
"""

from __future__ import annotations

import ast
import gzip
import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

RAW_DIR = Path("data/private/recsys/raw")
PROCESSED_DIR = Path("data/private/recsys/processed")

_STR = r"u?(?P<q{n}>['\"])(?P<{name}>.*?)(?<!\\)(?P=q{n})"
_USER_RE = re.compile(r"'username': " + _STR.format(n=1, name="v"))
_USERID_RE = re.compile(r"'user_id': u?['\"](\d+)['\"]")
_PRODUCT_RE = re.compile(r"'product_id': u?['\"](\d+)['\"]")
_DATE_RE = re.compile(r"'date': u?['\"](\d{4}-\d{2}-\d{2})['\"]")
_HOURS_RE = re.compile(r"'hours': ([0-9.]+)")
_REC_RE = re.compile(r"'recommended': (True|False)")
_COMP_RE = re.compile(r"'compensation': ")


def pseudonymise(value: str, salt: str) -> str:
    """Stable, non-reversible pseudonym; the salt is never written to outputs."""
    return hashlib.sha256((salt + value).encode("utf-8")).hexdigest()[:16]


def parse_review_line(line: str) -> dict | None:
    """Extract the fields used by the benchmark from one raw review line."""
    user = _USER_RE.search(line)
    product = _PRODUCT_RE.search(line)
    date = _DATE_RE.search(line)
    if not (user and product and date):
        return None
    hours = _HOURS_RE.search(line)
    rec = _REC_RE.search(line)
    uid = _USERID_RE.search(line)
    # Steam64 ids are unique; display names are not. Prefer the id when present.
    key = f"id:{uid.group(1)}" if uid else f"name:{user.group('v')}"
    return {
        "user_raw": key,
        "item_id": product.group(1),
        "date": date.group(1),
        "hours": float(hours.group(1)) if hours else np.nan,
        "recommended": (rec.group(1) == "True") if rec else None,
        "compensated": bool(_COMP_RE.search(line)),
    }


def load_reviews(path: Path, salt: str, limit: int | None = None) -> tuple[pd.DataFrame, dict]:
    """Stream the gzipped review file into a pseudonymised interaction frame."""
    rows, n_lines, n_bad = [], 0, 0
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            n_lines += 1
            rec = parse_review_line(line)
            if rec is None:
                n_bad += 1
            else:
                rows.append(rec)
            if limit and n_lines >= limit:
                break
    df = pd.DataFrame(rows)
    raw = df.pop("user_raw")
    df["identity_source"] = np.where(raw.str.startswith("id:"), "steam_id", "display_name")
    df["user_id"] = [pseudonymise(u, salt) for u in raw]
    df["timestamp"] = pd.to_datetime(df.pop("date"), errors="coerce")
    stats = {"raw_lines": n_lines, "unparseable_lines": n_bad}
    return df, stats


def clean_interactions(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Drop invalid timestamps and duplicate (user, item) pairs, keeping the earliest.

    Keeping the *earliest* review per pair matters for leakage: a later duplicate must not
    reappear as a "new" relevant item in a later evaluation window.
    """
    n0 = len(df)
    df = df.dropna(subset=["timestamp"])
    n_bad_ts = n0 - len(df)
    df = df.sort_values(["timestamp", "user_id", "item_id"], kind="mergesort")
    # A display-name key that reviews the same game twice is almost certainly several
    # accounts sharing a name. Drop those identities entirely rather than merge strangers.
    n_ambiguous = 0
    if "identity_source" in df:
        pair_dup = df.duplicated(["user_id", "item_id"], keep=False)
        ambiguous = df.loc[pair_dup & (df["identity_source"] == "display_name"), "user_id"].unique()
        drop = df["user_id"].isin(ambiguous)
        n_ambiguous = int(drop.sum())
        df = df.loc[~drop]
    dup_mask = df.duplicated(["user_id", "item_id"], keep="first")
    df = df.loc[~dup_mask].reset_index(drop=True)
    return df, {"rows_in": n0, "invalid_timestamp": int(n_bad_ts),
                "ambiguous_display_name_rows": n_ambiguous,
                         "duplicate_user_item": int(dup_mask.sum()), "rows_out": len(df)}


def _parse_literal(line: str) -> dict | None:
    try:
        return ast.literal_eval(line)
    except (ValueError, SyntaxError):
        return None


def load_game_metadata(path: Path) -> pd.DataFrame:
    """Parse ``steam_games.json.gz`` into one row per app id.

    Caveat recorded in the dataset card: tags and genres were scraped in early 2018 and may
    include information that post-dates an evaluation cutoff (tags accrue over time).
    """
    records = []
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            d = _parse_literal(line)
            if not d or "id" not in d:
                continue
            records.append({
                "item_id": str(d["id"]),
                "title": d.get("app_name") or d.get("title"),
                "developer": d.get("developer"),
                "publisher": d.get("publisher"),
                "genres": list(d.get("genres") or []),
                "tags": list(d.get("tags") or []),
                "specs": list(d.get("specs") or []),
                "release_date": pd.to_datetime(d.get("release_date"), errors="coerce"),
                "price": d.get("price") if isinstance(d.get("price"), (int, float)) else np.nan,
                "early_access": bool(d.get("early_access")),
            })
    meta = pd.DataFrame(records).drop_duplicates("item_id", keep="first")
    return meta.reset_index(drop=True)


@dataclass(frozen=True)
class TemporalSplit:
    """A global chronological split. Every row before ``cutoff`` is history; rows in
    ``[cutoff, end)`` are prediction targets."""

    history: pd.DataFrame
    targets: pd.DataFrame
    cutoff: pd.Timestamp
    end: pd.Timestamp


def temporal_split(df: pd.DataFrame, cutoff: str | pd.Timestamp,
                   end: str | pd.Timestamp) -> TemporalSplit:
    """Split at a global cutoff (no per-user leave-last-out, which leaks across users).

    Targets exclude (user, item) pairs already in history, so a model is never rewarded for
    re-recommending something the user already reviewed.
    """
    cutoff, end = pd.Timestamp(cutoff), pd.Timestamp(end)
    history = df[df["timestamp"] < cutoff]
    targets = df[(df["timestamp"] >= cutoff) & (df["timestamp"] < end)]
    seen = pd.MultiIndex.from_frame(history[["user_id", "item_id"]])
    tgt_idx = pd.MultiIndex.from_frame(targets[["user_id", "item_id"]])
    targets = targets[~tgt_idx.isin(seen)]
    return TemporalSplit(history.reset_index(drop=True), targets.reset_index(drop=True),
                         cutoff, end)


@dataclass
class Encoded:
    """Integer encodings built from *history only* (prevents future-item leakage)."""

    user_index: pd.Index
    item_index: pd.Index

    @classmethod
    def from_history(cls, history: pd.DataFrame) -> Encoded:
        return cls(pd.Index(sorted(history["user_id"].unique())),
                   pd.Index(sorted(history["item_id"].unique())))

    def users(self, ids) -> np.ndarray:
        return self.user_index.get_indexer(ids)

    def items(self, ids) -> np.ndarray:
        return self.item_index.get_indexer(ids)


def log_hours(hours: pd.Series) -> np.ndarray:
    """Per-interaction confidence signal ``log1p(hours)`` (Hu, Koren & Volinsky, 2008).

    ALS turns this into ``c = 1 + alpha * log1p(hours)``. Missing playtime gets the median of
    the *same partition*. A 1e-6 floor keeps zero-hour reviews as explicit sparse entries.
    """
    h = hours.fillna(hours.median() if hours.notna().any() else 0.0).clip(lower=0)
    return (np.log1p(h.to_numpy(dtype=float)) + 1e-6).astype(np.float32)


def interaction_matrix(history: pd.DataFrame, enc: Encoded,
                       weights: np.ndarray | None = None):
    """CSR user x item matrix with optional per-interaction weights."""
    from scipy import sparse

    u = enc.users(history["user_id"])
    i = enc.items(history["item_id"])
    w = np.ones(len(history), dtype=np.float32) if weights is None else weights
    mat = sparse.csr_matrix((w, (u, i)), shape=(len(enc.user_index), len(enc.item_index)),
                            dtype=np.float32)
    mat.sum_duplicates()
    return mat
