"""End-to-end recommender experiment: prepare -> EDA -> validation tuning -> test evaluation.

    python -m src.recsys.experiment --config configs/recsys/steam.yaml
    python -m src.recsys.experiment --config configs/recsys/ci_fixture.yaml   # CI-sized

Selection uses the validation window only. The chosen configurations are refitted on all
history before the test cutoff and evaluated exactly once on the test window.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from . import metrics as M
from .data import clean_interactions, load_game_metadata, load_reviews
from .eda import run_eda
from .evaluation import (
    beyond_accuracy,
    build_eval_set,
    cold_item_eval,
    evaluate,
    segment_metrics,
)
from .models import Blend, ContentBased, ImplicitALS, ItemKNN, Popularity, RecencyPopularity

DEFAULT_SALT = "kh4-recsys-v1"


def load_config(path: str | Path) -> dict:
    with open(path) as fh:
        return yaml.safe_load(fh)


def prepare(cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Parse raw files once into git-ignored parquet; return interactions and metadata."""
    out = Path(cfg["data"]["processed_dir"])
    out.mkdir(parents=True, exist_ok=True)
    inter_p, games_p, prov_p = out / "interactions.parquet", out / "games.parquet", out / "prep.json"
    if inter_p.exists() and games_p.exists() and prov_p.exists():
        return pd.read_parquet(inter_p), pd.read_parquet(games_p), json.loads(prov_p.read_text())
    salt = os.environ.get("RECSYS_SALT", DEFAULT_SALT)
    df, parse_stats = load_reviews(Path(cfg["data"]["reviews"]), salt)
    df, clean_stats = clean_interactions(df)
    meta = load_game_metadata(Path(cfg["data"]["games"]))
    df.to_parquet(inter_p)
    meta.to_parquet(games_p)
    prov = {"parse": parse_stats, "clean": clean_stats}
    prov_p.write_text(json.dumps(prov, indent=2))
    return df, meta, prov


def _mean(pu: dict) -> dict:
    return {k: float(v.mean()) for k, v in pu.items()}


def _fit_eval(model, es, ks):
    t0 = time.perf_counter()
    model.fit(es.ctx)
    fit_s = time.perf_counter() - t0
    r = evaluate(model, es, ks)
    return r, fit_s


def tune(cfg: dict, df, meta) -> tuple[dict, pd.DataFrame]:
    s, ev, seed = cfg["search"], cfg["evaluation"], cfg["seed"]
    ks, sel = tuple(ev["ks"]), ev["selection_metric"]
    es = build_eval_set(df, cfg["splits"]["val_cutoff"], cfg["splits"]["test_cutoff"], meta,
                        ev["val_users"], seed, tuple(cfg["content_fields"]))
    rows, best = [], {}

    def record(family, params, r, fit_s):
        m = _mean(r["per_user"])
        rows.append({"family": family, "params": json.dumps(params), **m, "fit_seconds": fit_s})
        if family not in best or m[sel] > best[family]["score"]:
            best[family] = {"params": params, "score": m[sel]}

    r, f = _fit_eval(Popularity(), es, ks)
    record("popularity", {}, r, f)
    for hl in s["recency_popularity"]["half_life_days"]:
        r, f = _fit_eval(RecencyPopularity(hl), es, ks)
        record("recency_popularity", {"half_life_days": hl}, r, f)
    for k, sh in itertools.product(s["item_knn"]["k"], s["item_knn"]["shrink"]):
        r, f = _fit_eval(ItemKNN(k, sh), es, ks)
        record("item_knn", {"k": k, "shrink": sh}, r, f)
    r, f = _fit_eval(ContentBased(), es, ks)
    record("content", {"fields": cfg["content_fields"]}, r, f)

    a = s["als"]
    grid = list(itertools.product(a["factors"], a["reg"], a["alpha"]))
    rng = np.random.default_rng(seed)
    trials = [grid[i] for i in rng.choice(len(grid), min(a["trials"], len(grid)), replace=False)]
    best_als_model = None
    for fac, reg, alpha in trials:
        model = ImplicitALS(fac, reg, alpha, a["iterations"], a["min_user_interactions"],
                            a["cg_steps"])
        r, f = _fit_eval(model, es, ks)
        params = {"factors": fac, "reg": reg, "alpha": alpha}
        prev = best.get("als", {}).get("score", -1)
        record("als", params, r, f)
        if best["als"]["score"] > prev:
            best_als_model = model

    # Blends reuse the validation-best components.
    content = ContentBased().fit(es.ctx)
    rp = RecencyPopularity(**best["recency_popularity"]["params"]).fit(es.ctx)
    for w in s["blend_weights"]:
        for name, other in (("hybrid_als_content", content), ("blend_als_recency", rp)):
            r = evaluate(Blend(best_als_model, other, w, name), es, ks)
            record(name, {"weight": w}, r, 0.0)
    return {"best": best, "diag": es.diag}, pd.DataFrame(rows)


def final(cfg: dict, df, meta, best: dict) -> dict:
    ev, seed, a = cfg["evaluation"], cfg["seed"], cfg["search"]["als"]
    ks = tuple(ev["ks"])
    es = build_eval_set(df, cfg["splits"]["test_cutoff"], cfg["splits"]["test_end"], meta,
                        ev["test_users"], seed, tuple(cfg["content_fields"]))
    p = {k: v["params"] for k, v in best.items()}
    models = {
        "popularity": Popularity(),
        "recency_popularity": RecencyPopularity(**p["recency_popularity"]),
        "item_knn": ItemKNN(**p["item_knn"]),
        "content": ContentBased(),
        "als": ImplicitALS(**p["als"], iterations=a["iterations"],
                           min_user_interactions=a["min_user_interactions"],
                           cg_steps=a["cg_steps"]),
    }
    results, per_user, recs, fit_s = {}, {}, {}, {}
    for name, m in models.items():
        r, f = _fit_eval(m, es, ks)
        results[name], per_user[name], recs[name], fit_s[name] = r, r["per_user"], r["recs"], f
    for name, other in (("hybrid_als_content", models["content"]),
                        ("blend_als_recency", models["recency_popularity"])):
        m = Blend(models["als"], other, p[name]["weight"], name)
        r = evaluate(m, es, ks)
        results[name], per_user[name], recs[name] = r, r["per_user"], r["recs"]
        fit_s[name] = fit_s["als"]

    baselines = ["popularity", "recency_popularity", "item_knn", "content"]
    # Strongest baseline is chosen by *validation* score, never test.
    strongest = max(baselines, key=lambda b: best[b]["score"])
    table, paired = [], []
    for name in results:
        row = {"model": name, "params": json.dumps(p.get(name, {}))}
        for metric, vals in per_user[name].items():
            lo, hi = M.bootstrap_ci(vals, ev["bootstrap"], seed)
            row[metric], row[f"{metric}_ci_low"], row[f"{metric}_ci_high"] = float(vals.mean()), lo, hi
        row.update(beyond_accuracy(recs[name], es))
        row["fit_seconds"] = fit_s[name]
        row["inference_ms_per_user"] = 1000 * results[name]["sec_per_user"]
        table.append(row)
        if name != strongest:
            for metric in ("ndcg@10", "recall@20", "hit@10", "mrr"):
                paired.append({"model": name, "reference": strongest, "metric": metric,
                               **M.paired_bootstrap(per_user[name][metric],
                                                    per_user[strongest][metric],
                                                    ev["bootstrap"], seed)})
    segments = []
    for name in results:
        for row in segment_metrics(recs[name], es):
            segments.append({"model": name, **row})

    # Users with no history: only non-personalised models can serve them.
    cold_users = _cold_user_eval(es, df, cfg, models)
    cold_items = {}
    for strict in (True, False):
        out = cold_item_eval(es, models["als"], seed, strict)
        if out.get("models"):
            base = out["models"]["random"]["per_user"]
            for mname, mm in out["models"].items():
                pu = mm.pop("per_user")
                if mname != "random":
                    mm["vs_random_ndcg@10"] = M.paired_bootstrap(pu["ndcg@10"], base["ndcg@10"],
                                                                 ev["bootstrap"], seed)
                for metric in ("ndcg@10", "recall@20"):
                    mm[f"{metric}_ci"] = M.bootstrap_ci(pu[metric], ev["bootstrap"], seed)
            out["models"]["random"].pop("per_user", None)
        cold_items["strict" if strict else "announced_catalogue"] = out

    # Tags sensitivity: content model with user-generated tags (possible post-cutoff info).
    es_tags = build_eval_set(df, cfg["splits"]["test_cutoff"], cfg["splits"]["test_end"], meta,
                             ev["test_users"], seed, tuple(cfg["tags_sensitivity_fields"]))
    r_tags, _ = _fit_eval(ContentBased(), es_tags, ks)

    return {"es": es, "models": models, "table": pd.DataFrame(table),
            "paired": pd.DataFrame(paired), "segments": pd.DataFrame(segments),
            "strongest_baseline": strongest, "cold_users": cold_users,
            "cold_items": cold_items, "content_with_tags": _mean(r_tags["per_user"]),
            "recs": recs}


def _cold_user_eval(es, df, cfg, models) -> dict:
    t = es.split.targets
    cold = t[es.enc.users(t["user_id"]) < 0]
    cold = cold[es.enc.items(cold["item_id"]) >= 0]
    groups = cold.groupby("user_id")["item_id"].apply(lambda s: np.unique(es.enc.items(s)))
    rng = np.random.default_rng(cfg["seed"])
    n = min(cfg["evaluation"]["cold_users"], len(groups))
    if n == 0:
        return {}
    pick = groups.iloc[np.sort(rng.choice(len(groups), n, replace=False))]
    rel = list(pick.values)
    out = {"users": int(n)}
    ref = None
    for name in ("popularity", "recency_popularity"):
        scores = models[name].pop
        top = np.argsort(-scores)[:20]
        pu = M.per_user_metrics(np.tile(top, (n, 1)), rel, (10, 20))
        out[name] = {**_mean(pu), "ndcg@10_ci": M.bootstrap_ci(pu["ndcg@10"],
                                                               cfg["evaluation"]["bootstrap"],
                                                               cfg["seed"])}
        if ref is None:
            ref = pu
        else:
            out[f"{name}_vs_popularity_ndcg@10"] = M.paired_bootstrap(
                pu["ndcg@10"], ref["ndcg@10"], cfg["evaluation"]["bootstrap"], cfg["seed"])
    return out


def build_demo(final_out: dict, meta: pd.DataFrame, n_similar_items: int = 150) -> dict:
    """Item-level and synthetic-profile demonstrations for the dashboard (no real users)."""
    es, models = final_out["es"], final_out["models"]
    idx = es.enc.item_index
    m = meta.set_index("item_id")
    title = m["title"].reindex(idx).fillna("(untitled)").to_numpy()
    genres = m["genres"].reindex(idx)
    pop = es.item_pop
    top_items = np.argsort(-pop)[:n_similar_items]

    als_Y = models["als"].item_factors
    als_n = als_Y / (np.linalg.norm(als_Y, axis=1, keepdims=True) + 1e-9)
    knn = models["item_knn"].sim
    F = es.ctx.item_features

    def neigh(i, kind, k=8):
        if kind == "als":
            s = als_n @ als_n[i]
        elif kind == "item_knn":
            s = np.asarray(knn[i].todense()).ravel()
        else:
            s = np.asarray((F @ F[i].T).todense()).ravel()
        s[i] = -np.inf
        return [{"title": str(title[j]), "score": round(float(s[j]), 4)}
                for j in np.argsort(-s)[:k] if np.isfinite(s[j]) and s[j] > 0]

    similar = [{"title": str(title[i]), "history_reviews": int(pop[i]),
                "als": neigh(i, "als"), "item_knn": neigh(i, "item_knn"),
                "content": neigh(i, "content")} for i in top_items]

    # Synthetic profiles: the five most-reviewed games carrying a given genre.
    profiles = {}
    for g in ("RPG", "Strategy", "Simulation", "Racing", "Free to Play"):
        has = np.array([isinstance(x, (list, np.ndarray)) and g in list(x) for x in genres])
        items = [i for i in np.argsort(-pop) if has[i]][:5]
        if len(items) < 3:
            continue
        from scipy import sparse
        row = sparse.csr_matrix((np.ones(len(items), np.float32), ([0] * len(items), items)),
                                shape=(1, len(idx)))
        recs = {}
        for name in ("popularity", "recency_popularity", "item_knn", "content", "als"):
            sc = np.asarray(models[name].score(row, None), dtype=float).ravel()
            sc[items] = -np.inf
            top = np.argsort(-sc)[:10]
            recs[name] = []
            for j in top:
                because = items[int(np.argmax(als_n[items] @ als_n[j]))]
                recs[name].append({"title": str(title[j]),
                                   "because_you_played": str(title[because]),
                                   "head_item": bool(es.head_mask[j])})
        profiles[f"Synthetic profile: {g} player"] = {
            "history": [str(title[i]) for i in items], "recommendations": recs}

    cold = []
    strict = final_out["cold_items"].get("announced_catalogue", {})
    return {"label": "Item-level aggregates from the public benchmark; profiles are synthetic.",
            "similar_games": similar, "synthetic_profiles": profiles,
            "cold_item_summary": strict.get("models", {}), "cold_examples": cold}


def write_reports(cfg, prov, eda, tuning, tune_out, fin, demo):
    out = Path(cfg["output"]["report_dir"])
    out.mkdir(parents=True, exist_ok=True)
    tuning.to_csv(out / "validation_tuning.csv", index=False)
    fin["table"].to_csv(out / "test_results.csv", index=False)
    fin["paired"].to_csv(out / "paired_vs_strongest_baseline.csv", index=False)
    fin["segments"].to_csv(out / "segment_results.csv", index=False)
    summary = {
        "data_type": "public_benchmark_aggregate",
        "dataset": "Steam reviews (McAuley Lab, UCSD) - interactions are public reviews",
        "config": cfg, "preparation": prov,
        "validation": {"diagnostics": tune_out["diag"],
                       "selected": {k: v["params"] for k, v in tune_out["best"].items()},
                       "selection_scores": {k: v["score"] for k, v in tune_out["best"].items()}},
        "test": {"diagnostics": fin["es"].diag, "strongest_baseline": fin["strongest_baseline"],
                 "cold_users": fin["cold_users"], "cold_items": fin["cold_items"],
                 "content_with_tags": fin["content_with_tags"]},
    }
    (out / "results.json").write_text(json.dumps(summary, indent=2, default=_json_default))
    (out / "eda.json").write_text(json.dumps(eda, indent=2, default=_json_default))
    (out / "demo.json").write_text(json.dumps(demo, indent=2, default=_json_default))


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.ndarray,)):
        return o.tolist()
    if isinstance(o, (pd.Timestamp,)):
        return str(o)
    if isinstance(o, tuple):
        return list(o)
    raise TypeError(type(o))


def persist_als(cfg, fin):
    """Save the test-time ALS model (factors + item index) outside git."""
    d = Path(cfg["output"]["artifact_dir"])
    d.mkdir(parents=True, exist_ok=True)
    als = fin["models"]["als"]
    np.savez_compressed(d / "als_item_factors.npz", item_factors=als.item_factors,
                        item_ids=fin["es"].enc.item_index.to_numpy().astype(str))
    (d / "als_config.json").write_text(json.dumps(
        {"factors": als.factors, "reg": als.reg, "alpha": als.alpha,
         "iterations": als.iterations, "fit_seconds": als.fit_seconds,
         "trained_users": als.n_train_users, "cutoff": fin["es"].diag["cutoff"]}, indent=2))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/recsys/steam.yaml")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    np.random.seed(cfg["seed"])
    t0 = time.perf_counter()
    df, meta, prov = prepare(cfg)
    eda = run_eda(df, meta, cfg)
    cache = Path(cfg["data"]["processed_dir"]) / "validation_cache.json"
    key = json.dumps({k: cfg[k] for k in ("seed", "splits", "evaluation", "search",
                                          "content_fields")}, sort_keys=True)
    if cache.exists() and json.loads(cache.read_text()).get("key") == key:
        c = json.loads(cache.read_text())
        tune_out, tuning = {"best": c["best"], "diag": c["diag"]}, pd.DataFrame(c["tuning"])
        print("reusing cached validation selection (same config)")
    else:
        tune_out, tuning = tune(cfg, df, meta)
        cache.write_text(json.dumps({"key": key, "best": tune_out["best"],
                                     "diag": tune_out["diag"],
                                     "tuning": tuning.to_dict(orient="records")},
                                    default=_json_default))
    print("validation selection:", {k: v for k, v in tune_out["best"].items()})
    fin = final(cfg, df, meta, tune_out["best"])
    demo = build_demo(fin, meta)
    write_reports(cfg, prov, eda, tuning, tune_out, fin, demo)
    persist_als(cfg, fin)
    print(fin["table"][["model", "ndcg@10", "recall@20", "hit@10", "mrr", "coverage@20"]])
    print(f"done in {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
