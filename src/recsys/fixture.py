"""Generate a tiny *synthetic* Steam-format fixture for tests and CI.

Users have a latent preferred genre; games belong to genres; review dates span 2016-2017.
No real user, review or game is represented. Usage:
    python -m src.recsys.fixture --out tests/fixtures/recsys
"""

from __future__ import annotations

import argparse
import gzip
from pathlib import Path

import numpy as np
import pandas as pd

GENRES = ["RPG", "Strategy", "Action", "Simulation", "Racing"]


def generate(out: Path, n_users: int = 400, n_items: int = 80, seed: int = 7) -> None:
    rng = np.random.default_rng(seed)
    out.mkdir(parents=True, exist_ok=True)
    item_genre = rng.integers(0, len(GENRES), n_items)
    release = pd.Timestamp("2015-06-01") + pd.to_timedelta(rng.integers(0, 900, n_items), "D")
    quality = rng.gamma(1.0, 1.0, n_items)
    with gzip.open(out / "games.json.gz", "wt", encoding="utf-8") as fh:
        for i in range(n_items):
            g = GENRES[item_genre[i]]
            d = {"id": str(1000 + i), "app_name": f"Synthetic {g} Game {i}",
                 "genres": [g, "Indie"] if i % 3 == 0 else [g],
                 "tags": [g, "Singleplayer"], "specs": ["Single-player"],
                 "developer": f"Studio {i % 7}", "publisher": f"Publisher {i % 4}",
                 "release_date": str(release[i].date()), "price": 9.99, "early_access": False}
            fh.write(repr(d) + "\n")
    with gzip.open(out / "reviews.json.gz", "wt", encoding="utf-8") as fh:
        for u in range(n_users):
            pref = rng.integers(0, len(GENRES))
            n = int(rng.integers(1, 12))
            start = pd.Timestamp("2016-01-01") + pd.Timedelta(days=int(rng.integers(0, 500)))
            w = quality * np.where(item_genre == pref, 6.0, 1.0)
            for j, i in enumerate(rng.choice(n_items, size=min(n, n_items), replace=False,
                                             p=w / w.sum())):
                date = max(start + pd.Timedelta(days=int(30 * j + rng.integers(0, 30))), release[i])
                if date >= pd.Timestamp("2018-01-05"):
                    continue
                d = {"username": f"synthetic_user_{u}", "product_id": str(1000 + i),
                     "hours": round(float(rng.gamma(1.5, 10)), 1), "recommended": True,
                     "date": str(date.date()), "early_access": False}
                if u % 2 == 0:
                    d["user_id"] = str(76500000000000000 + u)
                fh.write(repr(d) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="tests/fixtures/recsys")
    generate(Path(ap.parse_args().out))
