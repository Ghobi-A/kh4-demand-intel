"""Recommenders sharing one interface.

``fit(ctx)`` sees only the history partition. ``score(user_rows)`` takes a CSR block of
users' history rows (users x candidate items) and returns dense scores for the full
candidate catalogue. Already-seen items are masked by the evaluator, not the model, so every
model faces exactly the same candidate set.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize


@dataclass
class TrainContext:
    """Everything a model may legitimately see at a cutoff."""

    X: sparse.csr_matrix              # users x items, binary history interactions
    confidence: sparse.csr_matrix     # same pattern as X: log1p(hours) + 1e-6 (kept non-zero)
    days_before_cutoff: sparse.csr_matrix  # same pattern as X: age in days of each interaction
    item_features: sparse.csr_matrix | None = None  # L2-normalised content vectors
    seed: int = 42
    extra: dict = field(default_factory=dict)


class Recommender:
    name = "base"

    def fit(self, ctx: TrainContext) -> Recommender:
        raise NotImplementedError

    def score(self, user_rows: sparse.csr_matrix, conf_rows=None) -> np.ndarray:
        """``conf_rows`` mirrors ``user_rows`` with log-hours confidence; most models ignore it."""
        raise NotImplementedError


class Popularity(Recommender):
    """Global popularity: number of distinct users with a history interaction."""

    name = "popularity"

    def fit(self, ctx):
        self.pop = np.asarray(ctx.X.sum(0)).ravel().astype(np.float32)
        return self

    def score(self, user_rows, conf_rows=None):
        return np.broadcast_to(self.pop, (user_rows.shape[0], len(self.pop))).copy()


class RecencyPopularity(Recommender):
    """Popularity with exponential time decay: ``sum 0.5 ** (age_days / half_life)``."""

    name = "recency_popularity"

    def __init__(self, half_life_days: float = 30.0):
        self.half_life_days = half_life_days

    def fit(self, ctx):
        d = ctx.days_before_cutoff.tocsc(copy=True)
        d.data = np.power(0.5, d.data / self.half_life_days).astype(np.float32)
        self.pop = np.asarray(d.sum(0)).ravel().astype(np.float32)
        return self

    score = Popularity.score


class ItemKNN(Recommender):
    """Item-item cosine CF with shrinkage and top-k neighbour pruning.

    ``sim(i,j) = |U_i & U_j| / (sqrt(|U_i||U_j|) + shrink)``; user score = sum of
    similarities between a candidate and the user's history items.
    """

    name = "item_knn"

    def __init__(self, k: int = 100, shrink: float = 10.0):
        self.k, self.shrink = k, shrink

    def fit(self, ctx, block: int = 1024):
        X = ctx.X.tocsc().astype(np.float32)
        X.data[:] = 1.0
        Xt = X.T.tocsr()
        norms = np.sqrt(np.asarray(X.sum(0)).ravel())
        parts = []
        # Block-wise co-occurrence keeps peak memory at block x n_items instead of n_items^2.
        for s in range(0, X.shape[1], block):
            co = (Xt[s: s + block] @ X).tocoo()
            rows = co.row + s
            keep = rows != co.col
            r, c = rows[keep], co.col[keep]
            v = co.data[keep] / (norms[r] * norms[c] + self.shrink)
            m = sparse.csr_matrix((v.astype(np.float32), (r, c)), shape=(X.shape[1],) * 2)
            parts.append(_topk_rows(m, self.k))
        self.sim = sum(parts[1:], parts[0]).tocsr() if parts else None
        return self

    def score(self, user_rows, conf_rows=None):
        r = user_rows.copy().astype(np.float32)
        r.data[:] = 1.0
        return np.asarray((r @ self.sim.T).todense())


def _topk_rows(m: sparse.csr_matrix, k: int) -> sparse.csr_matrix:
    m = m.tocsr()
    rows, cols, vals = [], [], []
    for i in range(m.shape[0]):
        s, e = m.indptr[i], m.indptr[i + 1]
        if e == s:
            continue
        d, c = m.data[s:e], m.indices[s:e]
        if len(d) > k:
            keep = np.argpartition(-d, k)[:k]
            d, c = d[keep], c[keep]
        rows.append(np.full(len(d), i))
        cols.append(c)
        vals.append(d)
    if not rows:
        return sparse.csr_matrix(m.shape, dtype=np.float32)
    return sparse.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                             shape=m.shape, dtype=np.float32)


def build_item_features(meta: pd.DataFrame, item_index: pd.Index,
                        fields=("genres", "specs", "developer", "publisher")) -> sparse.csr_matrix:
    """TF-IDF over categorical metadata tokens, aligned to ``item_index``.

    Default fields are publisher-supplied at release. User-generated ``tags`` accrue after
    release (and were scraped in 2018), so they are opt-in and treated as a sensitivity
    analysis because they may carry post-cutoff information.
    """
    m = meta.set_index("item_id").reindex(item_index)
    docs = []
    for _, row in m.iterrows():
        toks = []
        for f in fields:
            v = row.get(f)
            if isinstance(v, (list, tuple, np.ndarray)):   # parquet round-trips lists as arrays
                toks += [f"{f}={t}" for t in v]
            elif isinstance(v, str) and v:
                toks.append(f"{f}={v}")
        docs.append("\x1f".join(toks))
    vec = TfidfVectorizer(tokenizer=lambda s: [t for t in s.split("\x1f") if t],
                          lowercase=False, token_pattern=None, min_df=2, sublinear_tf=True)
    if not any(docs):
        return sparse.csr_matrix((len(item_index), 1), dtype=np.float32)
    feats = vec.fit_transform(docs).astype(np.float32)
    return normalize(feats).tocsr()


class ContentBased(Recommender):
    """User profile = mean of history items' metadata vectors; score = cosine."""

    name = "content"

    def fit(self, ctx):
        if ctx.item_features is None:
            raise ValueError("content model needs item_features")
        self.F = ctx.item_features
        return self

    def score(self, user_rows, conf_rows=None):
        r = normalize(user_rows.astype(np.float32), norm="l1")
        profile = normalize(r @ self.F)
        return np.asarray((profile @ self.F.T).todense())


class ImplicitALS(Recommender):
    """Implicit-feedback ALS (Hu, Koren & Volinsky, 2008), exact batched solves.

    Preference p_ui = 1 for observed pairs; confidence c_ui = 1 + w_ui where
    w_ui = alpha * log1p(hours) is supplied by the context. Loss:
    ``sum c_ui (p_ui - x_u.y_i)^2 + reg (||X||^2 + ||Y||^2)``.
    Users with fewer than ``min_user_interactions`` history rows are excluded from fitting
    (a history-only filter) but are scored by folding in their history against Y.
    """

    name = "als"

    def __init__(self, factors: int = 64, reg: float = 0.1, alpha: float = 10.0,
                 iterations: int = 15, min_user_interactions: int = 2,
                 cg_steps: int | None = 3, batch_budget: int = 4_000_000, dtype=np.float32):
        self.factors, self.reg, self.alpha = factors, reg, alpha
        self.iterations, self.min_user_interactions = iterations, min_user_interactions
        self.batch_budget, self.dtype = batch_budget, dtype
        self.cg_steps = cg_steps   # None = exact batched solve; int = warm-started CG
        self.fit_seconds = None

    def _confidence(self, ctx) -> sparse.csr_matrix:
        C = ctx.confidence.copy().astype(self.dtype)
        C.data = 1.0 + self.alpha * C.data   # ctx.confidence holds log1p(hours) + 1e-6
        return C

    def fit(self, ctx):
        t0 = time.perf_counter()
        rng = np.random.default_rng(ctx.seed)
        C = self._confidence(ctx)
        keep = np.diff(C.indptr) >= self.min_user_interactions
        Cu = C[keep]
        Ci = Cu.T.tocsr()
        n_items = C.shape[1]
        k = self.factors
        self.item_factors = (rng.standard_normal((n_items, k)) * 0.01).astype(self.dtype)
        U = (rng.standard_normal((Cu.shape[0], k)) * 0.01).astype(self.dtype)
        for _ in range(self.iterations):
            U = self._solve(Cu, self.item_factors, U)
            self.item_factors = self._solve(Ci, U, self.item_factors)
        self.n_train_users = int(keep.sum())
        self.fit_seconds = time.perf_counter() - t0
        return self

    def _solve(self, C: sparse.csr_matrix, Y: np.ndarray, X0: np.ndarray | None = None,
               cg_steps: int | None | str = "default") -> np.ndarray:
        """Solve every row of C against fixed factors Y, batching rows of similar length.

        With ``cg_steps`` set, runs that many conjugate-gradient iterations warm-started from
        ``X0`` (Takacs et al., 2011), using matrix-free products
        ``A x = (YtY + reg I) x + Y_u^T (C_u - I) Y_u x``.
        """
        steps = self.cg_steps if cg_steps == "default" else cg_steps
        k = Y.shape[1]
        YtY = Y.T @ Y
        reg_eye = self.reg * np.eye(k, dtype=Y.dtype)
        YtY_reg = YtY + reg_eye
        out = np.zeros((C.shape[0], k), dtype=Y.dtype) if X0 is None else X0.copy()
        lengths = np.diff(C.indptr)
        order = np.argsort(lengths, kind="stable")
        order = order[lengths[order] > 0]           # empty rows keep a zero vector
        pos = 0
        while pos < len(order):
            # rows are sorted by length, so the batch's last row is its longest
            B = max(1, self.batch_budget // (int(lengths[order[pos]]) * k))
            batch = order[pos: pos + B]
            while len(batch) > 1 and int(lengths[batch[-1]]) * len(batch) * k > self.batch_budget:
                batch = batch[: len(batch) // 2]
            L = int(lengths[batch[-1]])
            pos += len(batch)
            idx = np.zeros((len(batch), L), dtype=np.int64)
            conf = np.zeros((len(batch), L), dtype=Y.dtype)   # c_ui; padding has c=0
            for j, r in enumerate(batch):
                s, e = C.indptr[r], C.indptr[r + 1]
                idx[j, : e - s] = C.indices[s:e]
                conf[j, : e - s] = C.data[s:e]
            Yb = Y[idx]                                    # (B, L, k)
            w = conf - (conf > 0).astype(Y.dtype)          # c - 1 on observed, 0 on padding
            b = np.einsum("blk,bl->bk", Yb, conf)          # p=1 on observed pairs
            if steps is None or X0 is None:
                A = YtY_reg + np.matmul((Yb * w[..., None]).transpose(0, 2, 1), Yb)
                out[batch] = np.linalg.solve(A, b[..., None])[..., 0]
                continue

            def matvec(x, Yb=Yb, w=w):
                return x @ YtY_reg + np.einsum("blk,bl->bk", Yb, w * np.einsum("blk,bk->bl", Yb, x))

            x = out[batch]
            r = b - matvec(x)
            p = r.copy()
            rs = (r * r).sum(1)
            for _ in range(steps):
                Ap = matvec(p)
                a = rs / np.maximum((p * Ap).sum(1), 1e-12)
                x = x + a[:, None] * p
                r = r - a[:, None] * Ap
                rs_new = (r * r).sum(1)
                p = r + (rs_new / np.maximum(rs, 1e-12))[:, None] * p
                rs = rs_new
            out[batch] = x
        return out

    def user_factors_for(self, user_rows: sparse.csr_matrix, conf_rows=None) -> np.ndarray:
        """Fold in users from their history rows (identical to one ALS half-step).

        Without ``conf_rows`` every observed pair gets the unweighted confidence c=1.
        """
        C = (user_rows if conf_rows is None else conf_rows).astype(self.dtype).tocsr(copy=True)
        C.data = 1.0 + self.alpha * (C.data if conf_rows is not None else 0.0 * C.data)
        return self._solve(C, self.item_factors, None, cg_steps=None)   # exact fold-in

    def score(self, user_rows, conf_rows=None):
        return self.user_factors_for(user_rows, conf_rows) @ self.item_factors.T


class Blend(Recommender):
    """Per-user z-score blend of two fitted recommenders (score-level hybrid).

    ``score = w * z(A) + (1 - w) * z(B)``. ``w`` is chosen on validation only. With
    A = ALS and B = content this is the collaborative/content hybrid.
    """

    def __init__(self, a: Recommender, b: Recommender, weight: float = 0.8, name: str = "blend"):
        self.a, self.b, self.weight, self.name = a, b, weight, name

    def fit(self, ctx):
        return self   # components are fitted by the caller and shared

    @staticmethod
    def _z(s):
        s = np.asarray(s, dtype=np.float32)
        return (s - s.mean(1, keepdims=True)) / (s.std(1, keepdims=True) + 1e-9)

    def score(self, user_rows, conf_rows=None):
        return (self.weight * self._z(self.a.score(user_rows, conf_rows))
                + (1 - self.weight) * self._z(self.b.score(user_rows, conf_rows)))
