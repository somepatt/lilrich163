"""One learned ranking over the union of two independent retrieval pipelines."""

import argparse
import pickle
from collections import defaultdict
from pathlib import Path

import duckdb
import numpy as np
from run import (
    DAY,
    PREVIOUS,
    Collaborative,
    ContactSegment,
    Ensemble,
    SessionMarket,
    best,
    read_shard,
    subset,
)
from threadpoolctl import threadpool_limits


def local(v, x):
    if not len(v):
        return v, x
    retrieve = x[:, -1]
    fresh = x[:, 1] + x[:, 23] + 0.5 * x[:, 24]
    chosen = np.unique(
        np.r_[best(v, retrieve, 165), best(v, fresh, 35), v[x[:, 30] > 0]]
    )
    return chosen, x[np.searchsorted(v, chosen)]


def assemble(o, x, v, y):
    v, y = local(v, y)
    ids = np.union1d(o, v)
    oi = np.searchsorted(ids, o)
    vi = np.searchsorted(ids, v)
    features = np.full((len(ids), 38 + 40 + 10), np.nan, dtype=np.float32)
    features[oi, :38] = x
    features[vi, 38:78] = y
    # Relative position distinguishes a strong match in a particular query from
    # ordinary values in large or very popular segments.
    for k, (rows, values) in enumerate(
        [
            (oi, x[:, 24]),
            (oi, x[:, 32]),
            (oi, x[:, 33]),
            (oi, x[:, 34]),
            (oi, x[:, 36]),
            (vi, y[:, 27]),
            (vi, y[:, 28]),
            (vi, y[:, 39]),
            (vi, y[:, 0]),
            (vi, y[:, 1]),
        ]
    ):
        if len(values):
            rank = len(values) - np.searchsorted(np.sort(values), values, side="right")
            features[rows, 78 + k] = np.log1p(rank)
    return ids, features, oi


def query_set(h, cut, valid):
    past = subset(h, h["t"] < cut)
    eligible = (past["t"] >= cut - DAY // 4) & (past["e"] == 0)
    if valid:
        eligible &= np.isin(past["u"] % 8, [0, 2, 6])
    ix = np.flatnonzero(eligible)
    if not len(ix):
        return past, [], 0
    ix = ix[np.lexsort((past["i"][ix], past["t"][ix], past["u"][ix]))]
    ix = ix[np.r_[past["u"][ix][1:] != past["u"][ix][:-1], True]]
    future = (h["t"] >= cut) & (h["t"] < cut + DAY) & (h["e"] == 2)
    labels = defaultdict(set)
    for u, j in zip(h["u"][future], h["i"][future]):
        labels[u].add(j)
    return (
        past,
        [
            (int(u), anchor, labels[u] - {anchor})
            for u, anchor in zip(past["u"][ix], past["i"][ix])
            if u in labels
        ],
        len(ix),
    )


def extract(a):
    db = duckdb.connect()
    db.sql("set threads=2")
    valid = a.mode == "valid"
    day = 1 if valid else a.day
    cut = -day * DAY
    geo_file = str(a.work / f"geo_{day}.parquet").replace("'", "''")
    prof = db.sql(f"select * from '{geo_file}' order by user_id").fetchnumpy()
    geo = tuple(prof[k] for k in ("user_id", "l1", "l2", "geo_share"))
    table = "valid_history" if valid else f"history_day_{day}"
    if valid:
        base = Ensemble(PREVIOUS, 0.5)
    for shard in range(a.first, a.stop):
        histories = read_shard(db, a.cache, shard, table, "u,i,t,e,l")
        rng = np.random.default_rng(42 + day * 64 + shard)
        xs = []
        ys = []
        groups = []
        cases = []
        query_count = 0
        for h in histories.values():
            past, queries, n = query_set(h, cut, valid)
            query_count += n
            if not queries:
                continue
            ids, idx = np.unique(past["i"], return_index=True)
            inv = {"i": ids, "l": past["l"][idx]}
            old = ContactSegment(past, inv, cut)
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                old.collaborative = Collaborative(old)
            market = SessionMarket(past, inv, cut, geo)
            for u, anchor, targets in queries:
                s = market.users[u]
                targets = targets - set(market.ids[market.i[s][market.e[s] == 2]])
                if not targets:
                    continue
                with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                    o, x = old.features(u, anchor)
                v, y = market.features(u, anchor)
                ids, features, oi = assemble(o, x, v, y)
                if valid:
                    prev = base.decision_function(x) if len(x) else np.array([])
                    cases.append((u, ids, features, oi, prev, targets))
                else:
                    positive = np.isin(ids, list(targets))
                    if not positive.any():
                        continue
                    keep = positive | (rng.random(len(ids)) < 0.17)
                    for col in (36, 77):
                        values = np.nan_to_num(features[:, col], nan=-1e9)
                        keep[np.argsort(-values, kind="stable")[:32]] = True
                    xs.append(features[keep])
                    ys.append(positive[keep])
                    groups.append(keep.sum())
            del old, market
        if valid:
            with (a.work / f"joint_val_{shard}.bin").open("wb") as f:
                pickle.dump((query_count, cases), f, protocol=4)
        elif xs:
            np.savez(
                a.work / f"joint_{day}_{shard}.npz",
                x=np.concatenate(xs),
                y=np.concatenate(ys),
                groups=groups,
            )
        if shard % 16 == 15:
            print(a.mode, day, shard + 1, flush=True)


def fit(work):
    import lightgbm as lgb

    files = [np.load(f) for f in sorted(work.glob("joint_*.npz"))]
    x = np.concatenate([f["x"] for f in files])
    y = np.concatenate([f["y"] for f in files]).astype("int32")
    groups = np.concatenate([f["groups"] for f in files])
    assert len(x) == groups.sum()
    ds = lgb.Dataset(x, label=y, group=groups, free_raw_data=False)
    params = {
        "num_leaves": 31,
        "min_data_in_leaf": 85,
        "learning_rate": 0.055,
        "lambda_l2": 8,
        "num_threads": 3,
        "verbosity": -1,
        "deterministic": True,
        "force_col_wise": True,
        "seed": 12,
    }
    for objective, iterations in [("binary", 220), ("lambdarank", 200)]:
        model = lgb.train(
            dict(params, objective=objective, lambdarank_truncation_level=15),
            ds,
            num_boost_round=iterations,
        )
        model.save_model(str(work / f"joint_{objective}.txt"))
    print("Joint rows, groups, labels:", len(y), len(groups), int(y.sum()), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["train", "valid", "fit"])
    p.add_argument("cache", type=Path)
    p.add_argument("work", type=Path)
    p.add_argument("--day", type=int, default=2)
    p.add_argument("--first", type=int, default=0)
    p.add_argument("--stop", type=int, default=64)
    a = p.parse_args()
    with threadpool_limits(limits=1):
        if a.mode == "fit":
            fit(a.work)
        else:
            extract(a)
