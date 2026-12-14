"""Train and check a session-based challenger, then combine with the previous submission."""

import argparse
import csv
import json
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import duckdb
import numpy as np
from session_model import DAY, SessionMarket, best
from threadpoolctl import threadpool_limits

PREVIOUS = Path(__file__).resolve().parent / "previous"
sys.path.insert(0, str(PREVIOUS))
from ranker import Collaborative, ContactSegment, Ensemble, read_shard, subset


def make_queries(h, cut, validation):
    past = subset(h, h["t"] < cut)
    eligible = (past["t"] >= cut - DAY // 4) & (past["e"] == 0)
    if validation:
        eligible &= np.isin(past["u"] % 8, [0, 1, 5])
    ix = np.flatnonzero(eligible)
    if not len(ix):
        return past, [], 0
    ix = ix[np.lexsort((past["i"][ix], past["t"][ix], past["u"][ix]))]
    ix = ix[np.r_[past["u"][ix][1:] != past["u"][ix][:-1], True]]
    fut = (h["t"] >= cut) & (h["t"] < cut + DAY) & (h["e"] == 2)
    labels = defaultdict(set)
    for u, j in zip(h["u"][fut], h["i"][fut]):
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
    db.execute("set threads=2")
    day = a.day
    valid = a.mode == "validate-data"
    predict = a.mode == "test-data"
    if predict:
        day = 0
    elif valid:
        day = 1
    cut = -DAY * day
    geo_file = str(a.work / f"geo_{day}.parquet").replace("'", "''")
    profile = db.sql(f"select * from '{geo_file}' order by user_id").fetchnumpy()
    geo = tuple(profile[k] for k in ("user_id", "l1", "l2", "geo_share"))
    table = (
        "history" if predict else ("valid_history" if valid else f"history_day_{day}")
    )
    rng = np.random.default_rng(814 + day)
    if valid:
        reference = Ensemble(PREVIOUS, 0.5)
    if predict:
        previous_path = str(a.previous_csv).replace("'", "''")
        db.execute(
            f"create table previous as select * from read_csv('{previous_path}',header=true,all_varchar=true)"
        )
    for shard in range(a.first, a.stop):
        histories = read_shard(db, a.cache, shard, table, "u,i,t,e,l")
        xs = []
        ys = []
        groups = []
        cases = []
        query_count = 0
        if predict:
            invs = read_shard(db, a.cache, shard, "catalog", "i,l")
            requests = read_shard(
                db, a.cache, shard, "requests_extra", "request_id,u,i"
            )
            dest = (a.work / f"test_{shard}.bin").open("wb")
            reqpath = str(
                a.cache / "requests_extra" / f"shard={shard}" / "*.parquet"
            ).replace("'", "''")
            prev = dict(
                db.sql(
                    f"select request_id,item_ids from previous semi join '{reqpath}' using(request_id)"
                ).fetchall()
            )

        for key in requests if predict else histories:
            h = histories[key]
            if predict:
                past = h
                inv = invs[key]
                q = requests[key]
                queries = zip(q["u"], q["i"], q["request_id"])
            else:
                past, queries, count = make_queries(h, cut, valid)
                query_count += count
                if not queries:
                    continue
                ids, idx = np.unique(past["i"], return_index=True)
                inv = {"i": ids, "l": past["l"][idx]}
            market = SessionMarket(past, inv, cut, geo)
            if valid:
                old = ContactSegment(past, inv, cut)
                with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                    old.collaborative = Collaborative(old)
            for u, anchor, value in queries:
                prior = []
                if predict:
                    prior = (
                        np.fromstring(prev[value], sep=" ", dtype=np.int32)
                        if prev[value]
                        else []
                    )
                else:
                    s = market.users[u]
                    targets = value - set(market.ids[market.i[s][market.e[s] == 2]])
                    if not targets:
                        continue
                    if valid:
                        with np.errstate(
                            over="ignore", invalid="ignore", divide="ignore"
                        ):
                            oi, ox = old.features(u, anchor)
                        prior = (
                            best(oi, reference.decision_function(ox), 10)
                            if len(oi)
                            else []
                        )
                ids, x = market.features(u, anchor, prior)
                if predict:
                    xs.append(x)
                    cases.append((value, ids, prior))
                    if len(xs) >= 96:
                        pickle.dump((xs, cases), dest, protocol=4)
                        xs.clear()
                        cases.clear()
                elif valid:
                    cases.append((u, ids, x, prior, targets))
                else:
                    y = np.isin(ids, list(targets))
                    if not y.any():
                        continue
                    keep = y | (rng.random(len(y)) < 0.2)
                    keep[np.argsort(-x[:, -1], kind="stable")[:45]] = True
                    xs.append(x[keep])
                    ys.append(y[keep])
                    groups.append(keep.sum())
            if valid:
                del old
            del market
        if predict:
            if xs:
                pickle.dump((xs, cases), dest, protocol=4)
            dest.close()
        elif valid:
            with (a.work / f"valid_{shard}.pkl").open("wb") as f:
                pickle.dump((query_count, cases), f, protocol=4)
        elif xs:
            np.savez(
                a.work / f"train_{day}_{shard}.npz",
                x=np.concatenate(xs),
                y=np.concatenate(ys),
                groups=groups,
            )
        if shard % 8 == 7:
            print(a.mode, day, shard + 1, flush=True)


def fusion(ids, scores, prior, weight):
    order = {int(j): np.log(12 / (k + 1)) for k, j in enumerate(prior)}
    return scores + weight * np.fromiter(
        (order.get(int(j), 0.0) for j in ids), dtype=float, count=len(ids)
    )


def fit(work):
    import lightgbm as lgb

    files = [np.load(f) for f in sorted(work.glob("train_*.npz"))]
    x = np.concatenate([f["x"] for f in files])
    y = np.concatenate([f["y"] for f in files])
    groups = np.concatenate([f["groups"] for f in files])
    assert len(x) == sum(groups) and np.isfinite(x).all()
    data = lgb.Dataset(x, label=y.astype(np.int32), group=groups)
    model = lgb.train(
        {
            "objective": "lambdarank",
            "metric": "ndcg",
            "ndcg_at": [10],
            "num_leaves": 27,
            "min_data_in_leaf": 70,
            "lambda_l2": 6,
            "learning_rate": 0.055,
            "lambdarank_truncation_level": 15,
            "num_threads": 3,
            "verbosity": -1,
            "deterministic": True,
            "force_col_wise": True,
            "seed": 21,
        },
        data,
        num_boost_round=230,
    )
    model.save_model(str(work / "session.txt"))
    print(
        "Training rows, groups, positive labels",
        len(y),
        len(groups),
        int(y.sum()),
        flush=True,
    )


def ndcg10(rank, targets, ideal):
    return sum(1 / np.log2(2 + k) for k, j in enumerate(rank) if j in targets) / ideal


def staleness(x):
    # Compare observed silence with the listing's typical cadence.
    # Listings with no observed events have unknown cadence.
    return (x[:, 5] > 0) * np.clip(np.log1p(x[:, 10]) - np.log(2), 0, 3)


def shortlist(ids, raw, silence, prior):
    # The base-score top ten for either silence penalty plus every prior top-ten
    # candidate. A demand correction is applied only within this union.
    eligible_prior = np.intersect1d(ids, prior)
    return np.searchsorted(
        ids,
        np.unique(
            np.r_[
                best(ids, raw, 10), best(ids, raw - 0.3 * silence, 10), eligible_prior
            ]
        ),
    )


def evaluate(work):
    import lightgbm as lgb
    from demand import correction

    model = lgb.Booster(model_file=str(work / "session.txt"))
    demand_model = lgb.Booster(model_file=str(work / "demand.txt"))
    weights = (0.0, 0.35, 0.8, 1.4, 2.2, 3.5)
    calibration = defaultdict(float)
    all_cases = []
    tune_count = total = 0
    for f in sorted(work.glob("valid_*.pkl")):
        with f.open("rb") as stream:
            n, cases = pickle.load(stream)
        total += n
        batch = [x for _, ids, x, _, _ in cases if len(ids)]
        xall = np.concatenate(batch) if batch else np.empty((0, 40))
        scores = model.predict(xall, num_threads=2) if len(xall) else np.array([])
        demand = correction(demand_model, xall) if len(xall) else np.array([])
        offset = 0
        for u, ids, x, prior, targets in cases:
            end = offset + len(ids)
            raw = scores[offset:end]
            quality = demand[offset:end]
            offset = end
            ideal = sum(1 / np.log2(2 + k) for k in range(min(10, len(targets))))
            silent = staleness(x)
            z = shortlist(ids, raw, silent, prior)
            if u % 8 == 0:
                for w in weights:
                    combined = fusion(ids[z], raw[z], prior, w)
                    for penalty in (0.0, 0.3):
                        short = combined - penalty * silent[z]
                        for power in (0.0, 0.25, 0.6, 1.0):
                            calibration[w, penalty, power] += ndcg10(
                                best(ids[z], short + power * quality[z], 10),
                                targets,
                                ideal,
                            )
                tune_count += 1
            else:
                all_cases.append(
                    (
                        u,
                        ids,
                        x[:, 8],
                        silent,
                        x[:, -1],
                        raw,
                        quality,
                        prior,
                        targets,
                        ndcg10(prior, targets, ideal),
                        ideal,
                        z,
                    )
                )
    weight, penalty, power = max(calibration, key=calibration.get)
    paired = defaultdict(lambda: [0.0, 0])
    sums = defaultdict(float)
    for (
        u,
        ids,
        last,
        silent,
        ret,
        raw,
        quality,
        prior,
        targets,
        base,
        ideal,
        z,
    ) in all_cases:
        combo = fusion(ids, raw, prior, weight) - penalty * silent
        sums["without_demand"] += ndcg10(best(ids[z], combo[z], 10), targets, ideal)
        result = ndcg10(best(ids[z], combo[z] + power * quality[z], 10), targets, ideal)
        sums["previous"] += base
        sums["new"] += result
        sums["new_only"] += ndcg10(best(ids, raw, 10), targets, ideal)
        sums["recall100"] += len(set(best(ids, ret, 100)) & targets) / len(targets)
        for days in (2, 7):
            eligible = last <= days
            local_ids = ids[eligible]
            zz = shortlist(local_ids, raw[eligible], silent[eligible], prior)
            sums[f"filter_{days}d"] += ndcg10(
                best(
                    local_ids[zz], (combo[eligible] + power * quality[eligible])[zz], 10
                ),
                targets,
                ideal,
            )
        paired[u][0] += result - base
        paired[u][1] += 1
    paired = np.array(list(paired.values()))
    rng = np.random.default_rng(13)
    deltas = []
    for _ in range(1500):
        s = paired[rng.integers(len(paired), size=len(paired))].sum(axis=0)
        deltas.append(s[0] / s[1])
    out = {
        "weight": weight,
        "stale_penalty": penalty,
        "demand_weight": power,
        "all_queries": total,
        "tune_queries": tune_count,
        "holdout_positive": len(all_cases),
        "calibration_ndcg": calibration[weight, penalty, power] / tune_count,
        "holdout": {k: v / len(all_cases) for k, v in sums.items()},
        "delta_95": np.quantile(deltas, [0.025, 0.975]).tolist(),
    }
    (work / "config.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


def score(a):
    import lightgbm as lgb

    model = lgb.Booster(model_file=str(a.work / "session.txt"))
    config = json.loads((a.work / "config.json").read_text())
    weight = config["weight"]
    penalty = config["stale_penalty"]
    from demand import correction

    demand_model = lgb.Booster(model_file=str(a.work / "demand.txt"))
    for shard in range(a.first, a.stop):
        with (
            (a.work / f"test_{shard}.bin").open("rb") as source,
            (a.work / f"pred_{shard}.csv").open("w", newline="") as dest,
        ):
            writer = csv.writer(dest, lineterminator="\n")
            writer.writerow(["request_id", "item_ids"])
            while True:
                try:
                    xs, cases = pickle.load(source)
                except EOFError:
                    break
                x = np.concatenate(xs)
                if not np.isfinite(x).all():
                    raise ValueError("Nonfinite features")
                raw = model.predict(x, num_threads=2) if len(x) else np.array([])
                if not np.isfinite(raw).all():
                    raise ValueError("Nonfinite scores")
                offset = 0
                for rid, ids, prior in cases:
                    stop = offset + len(ids)
                    silent = staleness(x[offset:stop])
                    z = shortlist(ids, raw[offset:stop], silent, prior)
                    val = (
                        fusion(ids[z], raw[offset:stop][z], prior, weight)
                        - penalty * silent[z]
                    )
                    if config["demand_weight"] and len(z):
                        val += config["demand_weight"] * correction(
                            demand_model, x[offset:stop][z]
                        )
                    rank = best(ids[z], val, 10)
                    writer.writerow([rid, " ".join(map(str, rank))])
                    offset = stop


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "mode",
        choices=["train", "validate-data", "fit", "evaluate", "test-data", "score"],
    )
    p.add_argument("cache", type=Path)
    p.add_argument("work", type=Path)
    p.add_argument("--day", type=int, default=2)
    p.add_argument("--first", type=int, default=0)
    p.add_argument("--stop", type=int, default=64)
    p.add_argument("--previous-csv", type=Path)
    a = p.parse_args()
    with threadpool_limits(limits=1):
        if a.mode == "score":
            score(a)
        elif a.mode == "fit":
            fit(a.work)
        elif a.mode == "evaluate":
            evaluate(a.work)
        else:
            extract(a)
