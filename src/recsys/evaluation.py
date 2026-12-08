"""Leakage-controlled, full-catalogue offline evaluation.

Protocol (per cutoff):
* History = interactions strictly before the cutoff; targets = interactions in the window.
* Encodings, feature vocabularies, popularity counts and confidence medians come from
  history only.
* Candidate catalogue = every item with at least one history interaction, identical for all
  models. Each user's own history items are masked. No negative sampling.
* Evaluated users = target-window users with at least one history interaction and at least
  one target in the candidate catalogue ("warm users"). Target items with no history are
  "cold items" and are evaluated separately (``cold_item_eval``).
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from . import metrics as M
from .data import Encoded, interaction_matrix, log_hours, temporal_split
from .models import TrainContext, build_item_features

USER_SEGMENTS = [(1, 1, "1 history item"), (2, 4, "2-4"), (5, 19, "5-19"), (20, 10**9, "20+")]


@dataclass
class EvalSet:
    ctx: TrainContext
    enc: Encoded
    split: object
    user_idx: np.ndarray            # history-row indices of evaluated users
    relevant: list                  # candidate-catalogue targets per evaluated user
    n_hist: np.ndarray              # history length per evaluated user
    item_pop: np.ndarray
    head_mask: np.ndarray
    diag: dict
    meta: pd.DataFrame | None


def build_eval_set(df: pd.DataFrame, cutoff, end, meta: pd.DataFrame | None,
                   max_users: int | None, seed: int,
                   feature_fields=("genres", "specs", "developer", "publisher")) -> EvalSet:
    split = temporal_split(df, cutoff, end)
    h = split.history
    enc = Encoded.from_history(h)
    X = interaction_matrix(h, enc)
    X.data[:] = 1.0
    conf = interaction_matrix(h, enc, log_hours(h["hours"]))
    age = (split.cutoff - h["timestamp"]).dt.days.to_numpy(dtype=np.float32) + 1e-3
    days = interaction_matrix(h, enc, age)
    feats = build_item_features(meta, enc.item_index, feature_fields) if meta is not None else None
    ctx = TrainContext(X=X, confidence=conf, days_before_cutoff=days, item_features=feats,
                       seed=seed)

    t = split.targets
    t_item = enc.items(t["item_id"])
    t_user = enc.users(t["user_id"])
    warm_user = t_user >= 0
    warm_item = t_item >= 0
    tw = pd.DataFrame({"u": t_user[warm_user & warm_item], "i": t_item[warm_user & warm_item]})
    groups = tw.groupby("u")["i"].apply(lambda s: np.unique(s.to_numpy()))
    users = groups.index.to_numpy()
    rng = np.random.default_rng(seed)
    if max_users and len(users) > max_users:
        users = np.sort(rng.choice(users, max_users, replace=False))
    relevant = [groups.loc[u] for u in users]
    n_hist = np.diff(X.indptr)[users]

    item_pop = np.asarray(X.sum(0)).ravel()
    order = np.argsort(-item_pop)
    share = np.cumsum(item_pop[order]) / item_pop.sum()
    head_mask = np.zeros(len(item_pop), bool)
    head_mask[order[: int(np.searchsorted(share, 0.8)) + 1]] = True   # short head: 80% of volume

    diag = {
        "cutoff": str(split.cutoff.date()), "end": str(split.end.date()),
        "history_interactions": len(h), "history_users": len(enc.user_index),
        "candidate_items": len(enc.item_index),
        "target_interactions": len(t), "target_users": int(t["user_id"].nunique()),
        "target_users_cold": int(t.loc[~warm_user, "user_id"].nunique()),
        "target_interactions_on_cold_items": int((~warm_item).sum()),
        "share_targets_on_cold_items": float((~warm_item).mean()) if len(t) else 0.0,
        "warm_users_eligible": len(groups), "evaluated_users": len(users),
        "head_items": int(head_mask.sum()),
        "head_share_of_catalogue": float(head_mask.mean()),
        "matrix_density": float(X.nnz / (X.shape[0] * X.shape[1])),
    }
    return EvalSet(ctx, enc, split, users, relevant, n_hist, item_pop, head_mask, diag, meta)


def recommend(model, es: EvalSet, users: np.ndarray, k: int = 20,
              batch: int = 2000) -> tuple[np.ndarray, float]:
    """Top-k over the full candidate catalogue with history masking. Returns (recs, sec/user)."""
    out = np.zeros((len(users), k), dtype=np.int64)
    X, C = es.ctx.X, es.ctx.confidence
    t0 = time.perf_counter()
    for s in range(0, len(users), batch):
        u = users[s: s + batch]
        rows, crow = X[u], C[u]
        sc = np.asarray(model.score(rows, crow), dtype=np.float32)
        sc[rows.nonzero()] = -np.inf
        top = np.argpartition(-sc, k, axis=1)[:, :k]
        part = np.take_along_axis(sc, top, 1)
        out[s: s + batch] = np.take_along_axis(top, np.argsort(-part, 1, kind="stable"), 1)
    return out, (time.perf_counter() - t0) / max(len(users), 1)


def evaluate(model, es: EvalSet, ks=(5, 10, 20), users_mask=None) -> dict:
    users = es.user_idx if users_mask is None else es.user_idx[users_mask]
    rel = es.relevant if users_mask is None else [r for r, m in zip(es.relevant, users_mask) if m]
    recs, sec = recommend(model, es, users, k=max(ks))
    per_user = M.per_user_metrics(recs, rel, ks)
    return {"recs": recs, "per_user": per_user, "sec_per_user": sec}


def beyond_accuracy(recs: np.ndarray, es: EvalSet, k: int = 20) -> dict:
    r = recs[:, :k]
    counts = np.bincount(r.ravel(), minlength=len(es.item_pop))
    out = {
        f"coverage@{k}": M.catalogue_coverage(r, len(es.item_pop)),
        f"exposure_gini@{k}": M.gini(counts),
        **{f"{key}@{k}": v for key, v in M.popularity_stats(r, es.item_pop, es.head_mask).items()},
    }
    if es.ctx.item_features is not None:
        out[f"intra_list_diversity@{k}"] = M.intra_list_diversity(r, es.ctx.item_features)
    return out


def segment_metrics(recs: np.ndarray, es: EvalSet, k: int = 20) -> list[dict]:
    """User-activity segments and head/tail item segments (recall restricted to segment items)."""
    rows = []
    per = M.per_user_metrics(recs, es.relevant, (k,))
    for lo, hi, label in USER_SEGMENTS:
        m = (es.n_hist >= lo) & (es.n_hist <= hi)
        if m.sum():
            rows.append({"segment_type": "user_history", "segment": label, "users": int(m.sum()),
                         f"ndcg@{k}": float(per[f"ndcg@{k}"][m].mean()),
                         f"recall@{k}": float(per[f"recall@{k}"][m].mean())})
    for label, mask in (("head items", es.head_mask), ("long-tail items", ~es.head_mask)):
        rel_seg = [r[mask[r]] for r in es.relevant]
        keep = np.array([len(r) > 0 for r in rel_seg])
        if keep.sum():
            sub = M.per_user_metrics(recs[keep][:, :k], [r for r, kk in zip(rel_seg, keep) if kk], (k,))
            rows.append({"segment_type": "item_popularity", "segment": label,
                         "users": int(keep.sum()), f"ndcg@{k}": float(sub[f"ndcg@{k}"].mean()),
                         f"recall@{k}": float(sub[f"recall@{k}"].mean())})
    return rows


def cold_item_eval(es: EvalSet, als, seed: int, strict: bool, k: int = 20) -> dict:
    """Rank items with no history interactions for warm users.

    ``strict=True``: only items whose release date is before the cutoff (known catalogue).
    ``strict=False``: also items released during the window, i.e. assuming pre-announced
    store pages make the upcoming catalogue known at the cutoff. That assumption is stated in
    the report because it is a form of future-availability information.
    """
    meta = es.meta
    if meta is None or es.ctx.item_features is None:
        return {}
    t = es.split.targets
    known = set(es.enc.item_index)
    m = meta[~meta["item_id"].isin(known) & meta["release_date"].notna()]
    limit = es.split.cutoff if strict else es.split.end
    m = m[m["release_date"] < limit]
    cold_ids = pd.Index(m["item_id"].unique())
    if len(cold_ids) < k + 1:
        return {"strict": strict, "cold_candidates": len(cold_ids), "status": "too_few"}

    # Feature space: refit the vectoriser on warm + cold items together is *not* done; we
    # reuse a vocabulary built from both catalogues' publisher metadata, which is available
    # for an item once its store page exists.
    all_ids = es.enc.item_index.append(cold_ids)
    F_all = build_item_features(meta, all_ids)
    Fw, Fc = F_all[: len(es.enc.item_index)], F_all[len(es.enc.item_index):]

    tu = es.enc.users(t["user_id"])
    sel = (tu >= 0) & t["item_id"].isin(cold_ids).to_numpy()
    tc = pd.DataFrame({"u": tu[sel], "i": cold_ids.get_indexer(t.loc[sel, "item_id"])})
    groups = tc.groupby("u")["i"].apply(lambda s: np.unique(s.to_numpy()))
    if groups.empty:
        return {"strict": strict, "cold_candidates": len(cold_ids), "status": "no_targets"}
    users = groups.index.to_numpy()
    rel = list(groups.values)
    from sklearn.preprocessing import normalize

    # Attribute-to-factor hybrid: ridge maps metadata -> ALS item factors (fit on warm items).
    ridge = Ridge(alpha=1.0).fit(Fw, als.item_factors)
    Yc = ridge.predict(Fc).astype(np.float32)
    FcT = Fc.T.tocsc()
    rng = np.random.default_rng(seed)
    tops = {"content": [], "random": [], "als_attribute_mapping": []}
    for s in range(0, len(users), 2000):   # batched: dense users x cold-items blocks only
        u = users[s: s + 2000]
        rows = es.ctx.X[u]
        profile = normalize(normalize(rows.astype(np.float32), norm="l1") @ Fw)
        U = als.user_factors_for(rows, es.ctx.confidence[u])
        block = {"content": np.asarray((profile @ FcT).todense(), dtype=np.float32),
                 "random": rng.random((len(u), len(cold_ids)), dtype=np.float32),
                 "als_attribute_mapping": U @ Yc.T}
        for name, sc in block.items():
            top = np.argpartition(-sc, k, axis=1)[:, :k]
            order = np.argsort(-np.take_along_axis(sc, top, 1), 1, kind="stable")
            tops[name].append(np.take_along_axis(top, order, 1))
    out = {"strict": strict, "cold_candidates": int(len(cold_ids)), "users": int(len(users)),
           "targets": int(sum(len(r) for r in rel)), "models": {}}
    for name, parts in tops.items():
        pu = M.per_user_metrics(np.vstack(parts), rel, (10, k))
        out["models"][name] = {key: float(v.mean()) for key, v in pu.items()}
        out["models"][name]["per_user"] = pu
    return out
