"""Item-to-item retrieval and ranking for the Avito bootcamp dataset."""

import argparse
import csv
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import duckdb
import numpy as np
from scipy.sparse import csr_matrix

DAY = 86400 * 1000000
EMPTY = np.empty(0, dtype=np.int32)


def ranges(sorted_keys):
    bounds = np.r_[
        0, np.flatnonzero(sorted_keys[1:] != sorted_keys[:-1]) + 1, len(sorted_keys)
    ]
    return (
        (int(sorted_keys[a]), slice(a, b))
        for a, b in zip(bounds[:-1], bounds[1:])
        if b > a
    )


def best(items, scores, k):
    if len(items) > k:
        threshold = np.partition(scores, -k)[-k]
        keep = scores >= threshold
        items, scores = items[keep], scores[keep]
    return items[np.lexsort((items, -scores))[:k]]


def neighbors(u, i, t, e, n):
    # Events are ordered by buyer and time within the current catalog segment.
    g = csr_matrix((n, n), dtype=np.float32)
    weights = np.array([1.0, 2.0, 4.0], dtype=np.float32)
    for lag in (1, 2, 3, 5):
        a, b = i[:-lag], i[lag:]
        dt = t[lag:] - t[:-lag]
        mask = (u[:-lag] == u[lag:]) & (a != b) & (dt <= DAY)
        a, b = a[mask], b[mask]
        w = (np.exp(-dt[mask] / (DAY / 8)) / math.sqrt(lag)).astype(np.float32)
        direct = csr_matrix((w * weights[e[lag:][mask]], (a, b)), shape=g.shape)
        reverse = csr_matrix((0.7 * w * weights[e[:-lag][mask]], (b, a)), shape=g.shape)
        g = g + direct + reverse
    return g


class Segment:
    def __init__(self, history, catalog, cut):
        u, raw, t, e, l = (history[k] for k in ("u", "i", "t", "e", "l"))
        self.ids = np.union1d(raw, catalog["i"])
        i = np.searchsorted(self.ids, raw).astype(np.int32)
        c = np.searchsorted(self.ids, catalog["i"])
        n = len(self.ids)
        self.active = np.zeros(n, bool)
        self.active[c] = True
        self.loc = np.zeros(n, dtype=np.int32)
        self.loc[i] = l
        self.loc[c] = catalog["l"]
        order = np.lexsort((e, i, t, u))
        self.u, self.i, self.t, self.e = u[order], i[order], t[order], e[order]
        self.users = dict(ranges(self.u))
        ages = (cut - t) / DAY
        events = np.array([1.0, 3.0, 9.0])[e]
        heat = np.bincount(i, weights=events * np.exp(-ages / 2.5), minlength=n)
        self.pop = np.log1p(heat)
        self.norm = np.power(3 + np.bincount(i, minlength=n), -0.37)
        self.graph = neighbors(self.u, self.i, self.t, self.e, n)
        self.cache = {}
        self.global_top = best(c, self.pop[c], 180)
        loc_order = c[np.argsort(self.loc[c], kind="stable")]
        self.local = {
            key: best(loc_order[s], self.pop[loc_order[s]], 140)
            for key, s in ranges(self.loc[loc_order])
        }
        self.cut = cut

    def links(self, seed):
        if seed not in self.cache:
            a, b = self.graph.indptr[seed : seed + 2]
            ids = self.graph.indices[a:b]
            values = self.graph.data[a:b] * self.norm[ids]
            order = np.lexsort((ids, -values))[:100]
            self.cache[seed] = ids[order], values[order]
        return self.cache[seed]

    def predict(self, user, raw_anchor, evaluate=False):
        a = np.searchsorted(self.ids, raw_anchor)
        if a == len(self.ids) or self.ids[a] != raw_anchor:
            raise ValueError(f"Unknown anchor {raw_anchor}")
        s = self.users.get(user, slice(0, 0))
        seen, types, times = self.i[s], self.e[s], self.t[s]
        already = np.unique(seen[types == 2])
        local = self.local.get(self.loc[a], EMPTY)
        seeds = [a]
        for j in seen[-16:][::-1]:
            if j not in seeds:
                seeds.append(j)
            if len(seeds) == 3:
                break
        edges = [self.links(j) for j in seeds]
        pool = np.unique(
            np.concatenate(
                [self.global_top, local, seen[-150:]] + [x for x, _ in edges]
            )
        )
        pool = pool[self.active[pool] & (pool != a) & ~np.isin(pool, already)]
        if len(pool) < 100:
            remaining = np.setdiff1d(
                np.flatnonzero(self.active), np.r_[pool, already, a]
            )
            pool = np.union1d(
                pool, best(remaining, self.pop[remaining], 100 - len(pool))
            )
        loc_match = self.loc[pool] == self.loc[a]
        baseline = self.pop[pool] + 1.6 * loc_match
        graph = np.zeros(len(pool))
        for weight, (ids, val) in zip([1.0, 0.48, 0.30], edges):
            ix = np.searchsorted(pool, ids)
            ok = ix < len(pool)
            ix, ids, val = ix[ok], ids[ok], val[ok]
            ok = pool[ix] == ids
            graph[ix[ok]] += weight * np.log1p(val[ok])
        personal = np.zeros(len(pool))
        counts = np.zeros(len(pool))
        recent = seen[-150:]
        ix = np.searchsorted(pool, recent)
        ok = ix < len(pool)
        ix, recent = ix[ok], recent[ok]
        same = pool[ix] == recent
        affin = (1 + 1.4 * (types[-150:][ok] == 1)) * np.exp(
            -(self.cut - times[-150:][ok]) / (4 * DAY)
        )
        np.maximum.at(personal, ix[same], affin[same])
        np.add.at(counts, ix[same], 1)
        retrieval = 0.45 * baseline + 2.4 * graph + 3.2 * personal
        candidates = best(pool, retrieval, 100)
        ci = np.searchsorted(pool, candidates)
        score = (
            0.35 * self.pop[pool]
            + 1.55 * loc_match
            + 2.6 * graph
            + 4.1 * personal
            + 0.55 * np.log1p(counts)
        )
        ranked = best(candidates, score[ci], 10)
        if evaluate:
            return (
                self.ids[ranked],
                self.ids[candidates],
                self.ids[best(pool, baseline, 10)],
            )
        return self.ids[ranked]


def shard_tables(db, cache, shard, mode):
    for table in ("history", "catalog", "requests_extra"):
        source = "valid_history" if table == "history" and mode == "validate" else table
        path = str(cache / source / f"shard={shard}" / "*.parquet").replace("'", "''")
        db.execute(
            f"create or replace temp view {table} as select * from read_parquet('{path}')"
        )


def segments(db, table, columns):
    arrays = db.sql(
        f"select m,r,{columns} from {table} where m is not null and r is not null order by m,r"
    ).fetchnumpy()
    m, r = arrays.pop("m"), arrays.pop("r")
    bounds = np.r_[0, np.flatnonzero((m[1:] != m[:-1]) | (r[1:] != r[:-1])) + 1, len(m)]
    return {
        (m[a], r[a]): {k: v[a:b] for k, v in arrays.items()}
        for a, b in zip(bounds[:-1], bounds[1:])
        if b > a
    }


def subset(data, mask):
    return {k: v[mask] for k, v in data.items()}


def validation_queries(h, cut):
    mask = (
        (h["t"] < cut) & (h["t"] >= cut - DAY // 4) & (h["e"] == 0) & (h["u"] % 8 == 0)
    )
    return np.unique(np.column_stack((h["u"][mask], h["i"][mask])), axis=0)


def evaluate(h, cut, metrics):
    queries = validation_queries(h, cut)
    if not len(queries):
        return
    past = subset(h, h["t"] < cut)
    # Reconstruct the historical inventory from items already observed by cutoff.
    order = np.argsort(past["t"], kind="stable")[::-1]
    ids, idx = np.unique(past["i"][order], return_index=True)
    model = Segment(past, {"i": ids, "l": past["l"][order[idx]]}, cut)
    future = (h["t"] >= cut) & (h["t"] < cut + DAY) & (h["e"] == 2) & (h["u"] % 8 == 0)
    labels = defaultdict(set)
    for u, i in zip(h["u"][future], h["i"][future]):
        labels[u].add(i)
    for u, anchor in queries:
        metrics["queries"] += 1
        if u not in labels:
            continue
        s = model.users[u]
        blocked = set(model.ids[model.i[s][model.e[s] == 2]])
        relevant = labels[u] - blocked - {anchor}
        relevant = {
            j
            for j in relevant
            if (p := np.searchsorted(ids, j)) < len(ids) and ids[p] == j
        }
        if not relevant:
            continue
        top, pool, base = model.predict(u, anchor, True)
        ideal = sum(1 / math.log2(k + 2) for k in range(min(10, len(relevant))))
        for key, rank in [("ndcg", top), ("baseline", base)]:
            metrics[key] += (
                sum(1 / math.log2(k + 2) for k, i in enumerate(rank) if i in relevant)
                / ideal
            )
        metrics["recall"] += len(set(pool) & relevant) / len(relevant)
        metrics["positive"] += 1


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--mode", choices=["predict", "validate"], required=True)
    p.add_argument("--from-shard", type=int, default=0)
    p.add_argument("--to-shard", type=int, default=64)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    db = duckdb.connect()
    db.execute("set threads=2")
    start = time.monotonic()
    for shard in range(a.from_shard, a.to_shard):
        shard_tables(db, a.cache, shard, a.mode)
        histories = segments(db, "history", "u,i,t,e,l")
        metrics = defaultdict(float)
        if a.mode == "validate":
            for h in histories.values():
                evaluate(h, -DAY, metrics)
            (a.output / f"val_{shard}.json").write_text(json.dumps(metrics))
        else:
            cats = segments(db, "catalog", "i,l")
            requests = segments(db, "requests_extra", "request_id,u,i")
            with (a.output / f"pred_{shard}.csv").open(
                "w", newline="", encoding="utf-8"
            ) as f:
                writer = csv.writer(f, lineterminator="\n")
                writer.writerow(["request_id", "item_ids"])
                for key, q in requests.items():
                    model = Segment(histories[key], cats[key], 0)
                    for rid, u, anchor in zip(q["request_id"], q["u"], q["i"]):
                        writer.writerow(
                            [rid, " ".join(map(str, model.predict(u, anchor)))]
                        )
                    del model
        del histories
        print(a.mode, shard, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    main()
