"""Unit, leakage and integration tests for src.recsys (synthetic data only)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from src.recsys import metrics as M
from src.recsys.data import (
    Encoded,
    clean_interactions,
    log_hours,
    parse_review_line,
    pseudonymise,
    temporal_split,
)
from src.recsys.evaluation import build_eval_set, cold_item_eval, evaluate
from src.recsys.models import (
    Blend,
    ContentBased,
    ImplicitALS,
    ItemKNN,
    Popularity,
    RecencyPopularity,
    TrainContext,
)

FIXTURE = Path("tests/fixtures/recsys")


def _frame(rows):
    df = pd.DataFrame(rows, columns=["user_id", "item_id", "timestamp", "hours"])
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["identity_source"] = "steam_id"
    return df


# ---------------------------------------------------------------- parsing / privacy
def test_parse_prefers_steam_id_and_reads_fields():
    line = ("{u'username': u'Some Name', u'user_id': u'7656', u'product_id': u'42', "
            "u'hours': 3.5, u'recommended': True, u'date': u'2017-01-02', "
            "u'compensation': u'Product received for free'}")
    rec = parse_review_line(line)
    assert rec["user_raw"] == "id:7656" and rec["item_id"] == "42"
    assert rec["hours"] == 3.5 and rec["compensated"] and rec["date"] == "2017-01-02"


def test_parse_handles_double_quoted_names_and_missing_fields():
    line = "{u'username': u\"O'Brien\", u'product_id': u'7', u'date': u'2016-05-05'}"
    rec = parse_review_line(line)
    assert rec["user_raw"] == "name:O'Brien" and np.isnan(rec["hours"])
    assert parse_review_line("{u'username': u'x'}") is None


def test_pseudonym_is_stable_and_does_not_contain_name():
    a, b = pseudonymise("name:alice", "s"), pseudonymise("name:alice", "s")
    assert a == b and "alice" not in a and pseudonymise("name:alice", "t") != a


def test_clean_drops_ambiguous_display_names_and_keeps_earliest_duplicate():
    df = _frame([("u1", "a", "2017-01-02", 1), ("u1", "a", "2017-01-01", 2),
                 ("n1", "b", "2017-01-01", 1), ("n1", "b", "2017-02-01", 1),
                 ("n1", "c", "2017-02-01", 1)])
    df.loc[df.user_id == "n1", "identity_source"] = "display_name"
    out, stats = clean_interactions(df)
    assert "n1" not in set(out.user_id)            # same name reviewing a game twice
    kept = out[(out.user_id == "u1") & (out.item_id == "a")]
    assert len(kept) == 1 and kept.timestamp.iloc[0] == pd.Timestamp("2017-01-01")
    assert stats["duplicate_user_item"] == 1 and stats["ambiguous_display_name_rows"] == 3


# ---------------------------------------------------------------- leakage
def test_temporal_split_has_no_future_history_and_excludes_seen_pairs():
    df = _frame([("u1", "a", "2017-01-01", 1), ("u1", "b", "2017-03-01", 1),
                 ("u2", "a", "2017-03-02", 1), ("u1", "a", "2017-03-05", 1)])
    s = temporal_split(df, "2017-02-01", "2017-04-01")
    assert s.history.timestamp.max() < pd.Timestamp("2017-02-01")
    assert s.targets.timestamp.min() >= pd.Timestamp("2017-02-01")
    assert not ((s.targets.user_id == "u1") & (s.targets.item_id == "a")).any()


def test_encoding_built_from_history_only():
    df = _frame([("u1", "a", "2017-01-01", 1), ("u2", "new_item", "2017-03-01", 1)])
    s = temporal_split(df, "2017-02-01", "2017-04-01")
    enc = Encoded.from_history(s.history)
    assert "new_item" not in enc.item_index and "u2" not in enc.user_index
    assert enc.items(["new_item"])[0] == -1


def test_confidence_median_imputation_uses_given_partition_only():
    w = log_hours(pd.Series([1.0, np.nan, 3.0]))
    assert np.isclose(w[1], np.log1p(2.0) + 1e-6, atol=1e-6)
    assert (log_hours(pd.Series([0.0])) > 0).all()   # zero-hour reviews stay explicit


@pytest.fixture(scope="module")
def fixture_frames():
    from src.recsys.data import load_game_metadata, load_reviews
    df, _ = load_reviews(FIXTURE / "reviews.json.gz", "test-salt")
    df, _ = clean_interactions(df)
    meta = load_game_metadata(FIXTURE / "games.json.gz")
    return df, meta


def test_eval_set_targets_and_candidates_respect_cutoff(fixture_frames):
    df, meta = fixture_frames
    es = build_eval_set(df, "2017-06-01", "2018-01-01", meta, None, 0)
    hist_pairs = set(zip(es.split.history.user_id, es.split.history.item_id))
    for u, rel in zip(es.user_idx, es.relevant):
        uid = es.enc.user_index[u]
        for i in rel:
            assert (uid, es.enc.item_index[i]) not in hist_pairs
    assert set(es.enc.item_index) == set(es.split.history.item_id)


def test_recommendations_exclude_history_and_are_identical_candidate_sets(fixture_frames):
    df, meta = fixture_frames
    es = build_eval_set(df, "2017-06-01", "2018-01-01", meta, None, 0)
    for model in (Popularity(), ItemKNN(20, 5), ContentBased(), ImplicitALS(4, 1.0, 5, 3)):
        model.fit(es.ctx)
        recs = evaluate(model, es)["recs"]
        assert recs.max() < len(es.enc.item_index)
        hist = es.ctx.X[es.user_idx]
        for row, r in zip(range(len(recs)), recs):
            assert not set(hist[row].indices) & set(r)


def test_strict_cold_item_candidates_released_before_cutoff(fixture_frames):
    df, meta = fixture_frames
    es = build_eval_set(df, "2017-06-01", "2018-01-01", meta, None, 0)
    als = ImplicitALS(4, 1.0, 5, 3).fit(es.ctx)
    out = cold_item_eval(es, als, 0, strict=True)
    known = set(es.enc.item_index)
    cold = meta[~meta.item_id.isin(known) & (meta.release_date < es.split.cutoff)]
    assert out["cold_candidates"] == len(cold)


# ---------------------------------------------------------------- metrics
def test_ranking_metrics_hand_computed():
    recs = np.array([[3, 1, 2], [0, 4, 5]])
    rel = [np.array([1]), np.array([7, 8])]
    m = M.per_user_metrics(recs, rel, ks=(3,))
    assert np.isclose(m["ndcg@3"][0], 1 / np.log2(3))
    assert m["recall@3"].tolist() == [1.0, 0.0] and m["hit@3"].tolist() == [1.0, 0.0]
    assert np.isclose(m["precision@3"][0], 1 / 3) and m["mrr"].tolist() == [0.5, 0.0]


def test_ndcg_ideal_is_one_and_requires_relevant():
    m = M.per_user_metrics(np.array([[5, 6]]), [np.array([5, 6])], ks=(2,))
    assert np.isclose(m["ndcg@2"][0], 1.0)
    with pytest.raises(ValueError):
        M.per_user_metrics(np.array([[1]]), [np.array([], dtype=int)], ks=(1,))


def test_coverage_gini_and_paired_bootstrap():
    assert M.catalogue_coverage(np.array([[0, 1], [1, 2]]), 10) == 0.3
    assert M.gini(np.ones(5)) == 0 and M.gini(np.array([0, 0, 0, 10])) > 0.7
    a, b = np.ones(200), np.zeros(200)
    res = M.paired_bootstrap(a, b, 100, 0)
    assert res["diff"] == 1 and res["excludes_zero"]
    same = M.paired_bootstrap(b, b, 100, 0)
    assert not same["excludes_zero"]


# ---------------------------------------------------------------- models
def _ctx(seed=0):
    rng = np.random.default_rng(seed)
    X = sparse.random(300, 40, density=0.08, format="csr", random_state=seed, dtype=np.float32)
    X.data[:] = 1
    C = X.copy()
    C.data = (rng.random(X.nnz) + 1e-6).astype(np.float32)
    D = X.copy()
    D.data = rng.integers(1, 400, X.nnz).astype(np.float32)
    return TrainContext(X=X, confidence=C, days_before_cutoff=D, seed=seed)


def test_als_cg_matches_exact_solver_objective():
    ctx = _ctx()
    exact = ImplicitALS(8, 0.5, 5, 10, cg_steps=None).fit(ctx)
    cg = ImplicitALS(8, 0.5, 5, 10, cg_steps=3).fit(ctx)
    s1 = exact.score(ctx.X[:50], ctx.confidence[:50])
    s2 = cg.score(ctx.X[:50], ctx.confidence[:50])
    assert np.corrcoef(s1.ravel(), s2.ravel())[0, 1] > 0.95


def test_als_is_deterministic_given_seed():
    a = ImplicitALS(6, 1.0, 5, 4).fit(_ctx()).item_factors
    b = ImplicitALS(6, 1.0, 5, 4).fit(_ctx()).item_factors
    assert np.array_equal(a, b)


def test_als_exact_fold_in_solves_normal_equations():
    ctx = _ctx()
    m = ImplicitALS(5, 0.3, 4, 3).fit(ctx)
    row, crow = ctx.X[7], ctx.confidence[7]
    u = m.user_factors_for(row, crow)[0]
    Y, items = m.item_factors, row.indices
    c = 1 + 4 * crow.data
    A = Y.T @ Y + Y[items].T @ np.diag(c - 1) @ Y[items] + 0.3 * np.eye(5)
    assert np.allclose(A @ u, Y[items].T @ c, atol=1e-3)


def test_recency_popularity_prefers_recent_items():
    X = sparse.csr_matrix(np.array([[1, 1], [1, 0], [0, 1]], dtype=np.float32))
    D = sparse.csr_matrix(np.array([[400, 1], [400, 0], [0, 2]], dtype=np.float32))
    ctx = TrainContext(X=X, confidence=X, days_before_cutoff=D)
    assert Popularity().fit(ctx).pop.tolist() == [2.0, 2.0]
    rp = RecencyPopularity(30).fit(ctx)
    assert rp.pop[1] > rp.pop[0]


def test_item_knn_is_symmetric_before_pruning_and_blend_shapes():
    ctx = _ctx()
    knn = ItemKNN(k=1000, shrink=0).fit(ctx)
    assert np.allclose(knn.sim.toarray(), knn.sim.toarray().T, atol=1e-6)
    pop = Popularity().fit(ctx)
    s = Blend(knn, pop, 0.5).score(ctx.X[:3])
    assert s.shape == (3, 40) and np.isfinite(s).all()


# ---------------------------------------------------------------- integration
def test_experiment_runs_end_to_end_on_synthetic_fixture(tmp_path):
    import yaml

    from src.recsys.experiment import main

    cfg = yaml.safe_load(Path("configs/recsys/ci_fixture.yaml").read_text())
    cfg["data"]["processed_dir"] = str(tmp_path / "proc")
    cfg["output"]["report_dir"] = str(tmp_path / "reports")
    cfg["output"]["artifact_dir"] = str(tmp_path / "art")
    p = tmp_path / "cfg.yaml"
    p.write_text(yaml.safe_dump(cfg))
    main(["--config", str(p)])
    res = json.loads((tmp_path / "reports" / "results.json").read_text())
    assert res["test"]["strongest_baseline"] in {"popularity", "recency_popularity",
                                                 "item_knn", "content"}
    table = pd.read_csv(tmp_path / "reports" / "test_results.csv")
    assert {"als", "item_knn", "hybrid_als_content"} <= set(table.model)
    assert (table["ndcg@10_ci_low"] <= table["ndcg@10"]).all()
    assert (tmp_path / "art" / "als_item_factors.npz").exists()
    # A second run with the same config reproduces the numbers exactly.
    shutil.rmtree(tmp_path / "reports")
    main(["--config", str(p)])
    again = pd.read_csv(tmp_path / "reports" / "test_results.csv")
    cols = [c for c in table.columns if "seconds" not in c and "_ms_" not in c]
    pd.testing.assert_frame_equal(table[cols], again[cols])


def test_dashboard_reads_fixture_reports_and_labels_models(tmp_path):
    import yaml

    from src.recsys import dashboard
    from src.recsys.experiment import main

    assert not dashboard.artefacts_available(tmp_path)
    cfg = yaml.safe_load(Path("configs/recsys/ci_fixture.yaml").read_text())
    cfg["data"]["processed_dir"] = str(tmp_path / "proc")
    cfg["output"]["report_dir"] = str(tmp_path / "reports")
    cfg["output"]["artifact_dir"] = str(tmp_path / "art")
    p = tmp_path / "cfg.yaml"
    p.write_text(yaml.safe_dump(cfg))
    main(["--config", str(p)])
    a = dashboard.load(tmp_path / "reports")
    comp = dashboard.comparison_frame(a["table"])
    assert comp["ndcg@10"].is_monotonic_decreasing
    assert "Implicit ALS" in set(comp["model"])
    demo = a["demo"]
    assert all(k.startswith("Synthetic profile") for k in demo["synthetic_profiles"])
