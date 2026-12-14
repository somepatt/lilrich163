"""Estimate next-day listing demand from strictly earlier activity."""

import argparse
from pathlib import Path

import duckdb
import numpy as np
from session_model import DAY, SessionMarket


def extract(a):
    import lightgbm as lgb
    from run import read_shard, subset

    db = duckdb.connect()
    db.sql("set threads=2")
    day = a.day
    cut = -day * DAY
    table = f"history_day_{day}" if day else "history"
    if not day:
        model = lgb.Booster(model_file=str(a.work / "demand.txt"))
    for shard in range(64):
        hs = read_shard(db, a.cache, shard, table, "u,i,t,e,l")
        if not day:
            cats = read_shard(db, a.cache, shard, "catalog", "i,l")
        rng = np.random.default_rng(814 + shard + day * 64)
        xs = []
        ys = []
        js = []
        for key, h in hs.items():
            past = subset(h, h["t"] < cut) if day else h
            if not len(past["i"]):
                continue
            if day:
                ids, idx = np.unique(past["i"], return_index=True)
                inv = {"i": ids, "l": past["l"][idx]}
            else:
                inv = cats[key]
            market = SessionMarket(past, inv, cut, None, stats_only=True)
            if day:
                target = (h["t"] >= cut) & (h["t"] < cut + DAY) & (h["e"] == 2)
                pairs = np.unique(
                    np.column_stack([h["u"][target], h["i"][target]]), axis=0
                )
                y = np.bincount(
                    np.searchsorted(market.ids, pairs[:, 1]), minlength=len(market.ids)
                )
                idx = np.flatnonzero((y > 0) | (rng.random(len(y)) < 0.035))
                xs.append(market.item_features(idx))
                ys.append(y[idx])
            else:
                x = market.item_features(np.arange(len(market.ids)))
                # Predict only previously observed IDs. The ranker already treats cold IDs separately.
                known = np.flatnonzero(x[:, 5] > 0)
                vals = np.zeros(len(x), dtype="f")
                if len(known):
                    vals[known] = correction(model, x[known])
                js.append(market.ids)
                ys.append(vals)
        if day:
            np.savez(
                a.work / f"demand_train_{day}_{shard}.npz",
                x=np.concatenate(xs),
                y=np.concatenate(ys),
            )
        else:
            ids = np.concatenate(js)
            order = np.argsort(ids)
            np.savez(
                a.work / f"demand_scores_{shard}.npz",
                ids=ids[order],
                v=np.concatenate(ys)[order],
            )
        if shard % 16 == 15:
            print("Demand", day, shard + 1, flush=True)


def correction(model, x):
    val = model.predict(x[:, :23], num_threads=2)
    past_rate = (x[:, 3] + 0.15) / (x[:, 7] + 2)
    return np.where(
        x[:, 5] > 0, np.clip(np.log(val + 0.001) - np.log(past_rate + 0.001), -3, 3), 0
    )


def fit(work):
    import lightgbm as lgb

    data = [np.load(f) for f in sorted(work.glob("demand_train_*.npz"))]
    x = np.concatenate([f["x"] for f in data])
    y = np.concatenate([f["y"] for f in data])
    ds = lgb.Dataset(x, label=y, weight=np.where(y == 0, 1 / 0.035, 1.0))
    model = lgb.train(
        {
            "objective": "poisson",
            "metric": "poisson",
            "learning_rate": 0.075,
            "num_leaves": 25,
            "min_data_in_leaf": 150,
            "num_threads": 3,
            "verbosity": -1,
            "deterministic": True,
            "force_col_wise": True,
            "seed": 42,
        },
        ds,
        num_boost_round=115,
    )
    model.save_model(str(work / "demand.txt"))
    print("Demand observations, positives", len(y), int((y > 0).sum()), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["extract", "fit"])
    p.add_argument("cache", type=Path)
    p.add_argument("work", type=Path)
    p.add_argument("--day", type=int, default=0)
    a = p.parse_args()
    if a.mode == "fit":
        fit(a.work)
    else:
        extract(a)
