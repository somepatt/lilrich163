"""Generate contact-aware candidates and train a time-split nonlinear reranker."""

import argparse
import csv
import json
import pickle
from collections import defaultdict
from pathlib import Path

import duckdb
import numpy as np
from collaborative import Collaborative
from recommend import DAY, EMPTY, Segment, best, ranges, segments, subset
from scipy.sparse import csr_matrix
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits


class ContactSegment(Segment):
    def __init__(self, past, inventory, cut):
        super().__init__(past, inventory, cut)
        i, u, t, e = self.i, self.u, self.t, self.e
        n = len(self.ids)
        age = (cut - t) / DAY
        count = lambda mask, weight=None: np.bincount(
            i[mask], weights=weight, minlength=n
        )
        msg = e == 2
        fav = e == 1
        self.views = count(e == 0)
        self.messages = count(msg)
        self.favorites = count(fav)
        self.dayviews = count((e == 0) & (age < 1))
        self.fast = count(age < 0.25)
        self.mheat = count(msg, np.exp(-age[msg] / 3))
        self.last = np.full(n, 30.0)
        self.first = np.zeros(n)
        np.minimum.at(self.last, i, age)
        np.maximum.at(self.first, i, age)
        self.rate = (self.messages + 0.6) / (self.views + 15)
        self.demand = (
            np.log1p(self.mheat)
            + 0.35 * np.log1p(self.views)
            + 0.65 * np.log(self.rate)
        )
        active = np.flatnonzero(self.active)
        self.hot = best(active, self.demand[active], 100)
        locorder = active[np.argsort(self.loc[active], kind="stable")]
        self.hot_local = {
            l: best(locorder[s], self.demand[locorder[s]], 90)
            for l, s in ranges(self.loc[locorder])
        }
        # Link each message to earlier interactions by the same buyer.
        dest = np.flatnonzero(msg)
        graph = csr_matrix((n, n), dtype=np.float32)
        for lag in (1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 24):
            b = dest[dest >= lag]
            a = b - lag
            valid = (u[a] == u[b]) & (i[a] != i[b]) & (t[b] - t[a] < 2 * DAY)
            a, b = a[valid], b[valid]
            w = (np.exp(-(t[b] - t[a]) / (DAY / 2)) / np.sqrt(lag)).astype(np.float32)
            graph += csr_matrix((w, (i[a], i[b])), shape=graph.shape)
        self.contact = graph
        self.contact_cache = {}

        # Shared audiences vote for the items they contacted. Cap the contribution
        # of buyers with very broad activity before sparse matrix multiplication.
        rows = np.cumsum(np.r_[True, u[1:] != u[:-1]]).astype(np.int32) - 1
        shape = (int(rows[-1]) + 1, n)
        interests = csr_matrix(
            ((np.exp(-age / 12) * (1 + fav)).astype(np.float32), (rows, i)), shape=shape
        )
        messages = csr_matrix(
            (np.exp(-age[msg] / 9).astype(np.float32), (rows[msg], i[msg])), shape=shape
        )
        width = np.diff(interests.indptr)
        dialogs = np.diff(messages.indptr)
        use = (width <= 240) & (dialogs > 0) & (dialogs <= 48)
        interests = interests[use]
        messages = messages[use]
        interests.data = np.log1p(interests.data)
        interests = interests.multiply((1 / np.sqrt(2 + width[use]))[:, None]).tocsr()
        self.audience = (interests.T @ messages).tocsr()
        self.audience_cache = {}
        self.recent_messages = count(msg & (age < 1))
        self.recent_favorites = count(fav & (age < 1))
        self.last_message = np.full(n, 32.0)
        np.minimum.at(self.last_message, i[msg], age[msg])

    def audience_links(self, j):
        if j not in self.audience_cache:
            start, end = self.audience.indptr[j : j + 2]
            ids = self.audience.indices[start:end]
            val = self.audience.data[start:end] / np.power(1 + self.messages[ids], 0.24)
            order = np.lexsort((ids, -val))[:100]
            self.audience_cache[j] = ids[order], val[order]
        return self.audience_cache[j]

    def contact_links(self, j):
        if j not in self.contact_cache:
            a, b = self.contact.indptr[j : j + 2]
            ids = self.contact.indices[a:b]
            vals = self.contact.data[a:b]
            order = np.lexsort((ids, -vals))[:70]
            self.contact_cache[j] = ids[order], vals[order]
        return self.contact_cache[j]

    def features(self, user, anchor, advanced=True):
        a = np.searchsorted(self.ids, anchor)
        s = self.users.get(user, slice(0, 0))
        seen, types, times = self.i[s], self.e[s], self.t[s]
        seeds = [a]
        for j in seen[-32:][::-1]:
            if j not in seeds:
                seeds.append(j)
            if len(seeds) == 5:
                break
        edges = [self.links(j) for j in seeds]
        contacts = [self.contact_links(j) for j in seeds]
        extra_seeds = list(seeds)
        for j in seen[-100:][::-1]:
            if j not in extra_seeds:
                extra_seeds.append(j)
            if len(extra_seeds) >= 10:
                break
        audiences = [self.audience_links(j) for j in extra_seeds]
        here = self.loc[a]
        recent = seen[-180:]
        sources = [
            self.global_top,
            self.hot,
            self.local.get(here, EMPTY),
            self.hot_local.get(here, EMPTY),
            recent,
        ]
        sources.extend(x for x, _ in edges + contacts + audiences)
        if advanced:
            additions, state = self.collaborative.query(
                user, extra_seeds, seen, types, times
            )
            sources.extend(additions)
        pool = np.unique(np.concatenate(sources))
        blocked = np.unique(seen[types == 2])
        pool = pool[self.active[pool] & (pool != a) & ~np.isin(pool, blocked)]
        if len(pool) < 100:
            remaining = np.setdiff1d(
                np.flatnonzero(self.active), np.r_[pool, blocked, a]
            )
            pool = np.union1d(
                pool, best(remaining, self.pop[remaining], 100 - len(pool))
            )
        loc = self.loc[pool]
        match = loc == here

        def align(ids):
            ix = np.searchsorted(pool, ids)
            pos = np.flatnonzero(ix < len(pool))
            pos = pos[pool[ix[pos]] == ids[pos]]
            return ix[pos], pos

        def signals(edges):
            first = np.zeros(len(pool))
            total = np.zeros(len(pool))
            for k, (ids, values) in enumerate(edges):
                ix, pos = align(ids)
                v = np.log1p(values[pos])
                if k == 0:
                    first[ix] = v
                total[ix] += v / (1 + k * 0.65)
            return first, total

        anchor_graph, graph = signals(edges)
        anchor_contact, cgraph = signals(contacts)
        audience_anchor, audience_sum = signals(audiences)
        ix, pos = align(recent)
        ages = (self.cut - times[-180:][pos]) / DAY
        kinds = types[-180:][pos]
        cnt = np.zeros(len(pool))
        favorites = cnt.copy()
        recency = np.full(len(pool), 32.0)
        favorite_age = recency.copy()
        distance = np.full(len(pool), 181)
        np.add.at(cnt, ix, 1)
        np.add.at(favorites, ix, kinds == 1)
        np.minimum.at(recency, ix, ages)
        np.minimum.at(favorite_age, ix[kinds == 1], ages[kinds == 1])
        np.minimum.at(distance, ix, len(recent) - pos)
        prior = np.maximum(np.exp(-recency / 4), 2.4 * np.exp(-favorite_age / 4))
        locs, counts = np.unique(self.loc[seen[-32:]], return_counts=True)
        li = np.searchsorted(locs, loc)
        freq = np.zeros(len(pool))
        valid = np.flatnonzero(li < len(locs))
        valid = valid[locs[li[valid]] == loc[valid]]
        freq[valid] = counts[li[valid]] / max(1, counts.sum())
        retrieve = (
            0.35 * self.pop[pool]
            + match
            + 2.6 * graph
            + 4 * prior
            + 0.5 * np.log1p(cnt)
            + 1.4 * cgraph
            + 0.8 * self.demand[pool]
            + freq
            + 4 * audience_sum
        )
        # Keep personal history and strong message candidates in the reranking pool.
        shortlist = np.unique(
            np.r_[
                best(pool, retrieve, 115),
                best(pool, self.demand[pool] + 1.7 * match + freq, 30),
                pool[cnt > 0],
                best(pool, audience_sum + 0.005 * retrieve, 55),
                best(pool, cgraph + 0.05 * retrieve, 20),
            ]
        )
        if advanced:
            neighbor, dialogue, latent, point = self.collaborative.values(
                pool, a, state
            )
            expanded = retrieve + 2.3 * neighbor + 2.8 * dialogue + 2.5 * latent
            shortlist = np.unique(
                np.r_[
                    shortlist,
                    best(pool, expanded, 120),
                    best(pool, latent + 0.025 * self.pop[pool], 65),
                    best(pool, neighbor + 0.01 * expanded, 45),
                    best(pool, dialogue + 0.01 * expanded, 40),
                ]
            )
        z = np.searchsorted(pool, shortlist)
        j = shortlist
        features = np.column_stack(
            [
                self.pop[j],
                self.views[j],
                self.messages[j],
                self.favorites[j],
                self.dayviews[j],
                self.fast[j],
                self.mheat[j],
                self.rate[j],
                self.last[j],
                self.first[j],
                match[z],
                freq[z],
                anchor_graph[z],
                graph[z],
                anchor_contact[z],
                cgraph[z],
                cnt[z],
                favorites[z],
                recency[z],
                favorite_age[z],
                distance[z],
                np.full(len(j), len(seen)),
                np.full(len(j), self.views[a]),
                audience_anchor[z],
                audience_sum[z],
                self.recent_messages[j],
                self.recent_favorites[j],
                self.last_message[j],
                self.dayviews[j] / (1 + self.views[j]),
                np.full(len(j), self.messages[a]),
                retrieve[z],
                np.full(len(j), len(self.ids)),
            ]
        ).astype(np.float32)
        if advanced:
            features = np.column_stack(
                [
                    features,
                    neighbor[z],
                    dialogue[z],
                    latent[z],
                    point[z],
                    expanded[z],
                    np.full(len(z), len(seeds)),
                ]
            ).astype(np.float32)
        return self.ids[j], features


def read_shard(db, cache, shard, name, cols):
    path = str(cache / name / f"shard={shard}" / "*.parquet").replace("'", "''")
    return segments(db, f"read_parquet('{path}')", cols)


class Ensemble:
    def __init__(self, work, blend):
        import lightgbm as lgb

        with (work / "model.pkl").open("rb") as f:
            self.probability = pickle.load(f)
        self.ranker = lgb.Booster(model_file=str(work / "lambdamart.txt"))
        self.blend = blend

    def decision_function(self, x):
        score = self.probability.decision_function(x)
        relevance = self.ranker.predict(x, num_threads=2)
        return (1 - self.blend) * score + self.blend * relevance


def score_batch(estimator, batch, infos, writer, totals, spool=None):
    if not batch:
        return
    if spool is not None:
        pickle.dump((batch, infos), spool, protocol=4)
        batch.clear()
        infos.clear()
        return
    features = np.concatenate(batch)
    if not np.isfinite(features).all():
        raise FloatingPointError("Nonfinite ranking features")
    scores = estimator.decision_function(features)
    if not np.isfinite(scores).all():
        raise FloatingPointError("Nonfinite prediction scores")
    offset = 0
    for ids, rid, targets, base in infos:
        local = scores[offset : offset + len(ids)]
        offset += len(ids)
        top = best(ids, local, 10)
        if writer is not None:
            writer.writerow([rid, " ".join(map(str, top))])
        else:
            ideal = sum(1 / np.log2(2 + k) for k in range(min(10, len(targets))))
            query_scores = []
            for key, rank in [("ndcg", top), ("baseline", base)]:
                value = (
                    sum(1 / np.log2(2 + k) for k, j in enumerate(rank) if j in targets)
                    / ideal
                )
                totals[key] += value
                if rid % 8 == 4:
                    totals["holdout_" + key] += value
                query_scores.append(value)
            if rid % 8 == 4:
                totals["holdout_count"] += 1
            pair = totals["users"][rid]
            pair[0] += query_scores[0] - query_scores[1]
            pair[1] += 1
            top100 = best(ids, local, 100)
            totals["recall"] += len(set(top100) & targets) / len(targets)
            totals["positive"] += 1
    infos.clear()
    batch.clear()


def process(args):
    db = duckdb.connect()
    db.execute("set threads=2")
    training = args.mode in ("train", "groups")
    predict = args.mode in ("predict", "cache-test")
    caching = args.mode in ("cache-valid", "cache-test")
    validating = args.mode in ("validate", "cache-valid")
    estimator = None
    day = args.day if training else 1
    cut = 0 if predict else -day * DAY
    table = (
        "history"
        if predict
        else (f"history_day_{day}" if training else "valid_history")
    )
    totals = defaultdict(float)
    if not training and not caching:
        estimator = Ensemble(args.work, args.blend)
    if validating:
        totals["users"] = defaultdict(lambda: [0.0, 0])
        with Path(__file__).with_name("reference.pkl").open("rb") as f:
            reference = pickle.load(f)
    shards = range(args.first, args.stop)
    for shard in shards:
        writer = None
        spool = (args.work / f"{args.mode}_{shard}.bin").open("wb") if caching else None
        histories = read_shard(db, args.cache, shard, table, "u,i,t,e,l")
        if predict:
            catalogs = read_shard(db, args.cache, shard, "catalog", "i,l")
            requests = read_shard(
                db, args.cache, shard, "requests_extra", "request_id,u,i"
            )
            if not caching:
                fout = (args.work / f"pred_{shard}.csv").open("w", newline="")
                writer = csv.writer(fout, lineterminator="\n")
                writer.writerow(["request_id", "item_ids"])
        batch = []
        infos = []
        xs = []
        ys = []
        group_sizes = []

        rng = np.random.default_rng(42 + shard)
        for key in requests if predict else histories:
            h = histories[key]
            if predict:
                past = h
                inv = catalogs[key]
                q = requests[key]
                queries = zip(q["request_id"], q["u"], q["i"])
            else:
                past = subset(h, h["t"] < cut)
                mask = (past["t"] >= cut - DAY // 4) & (past["e"] == 0)
                if not training:
                    mask &= past["u"] % 4 == 0
                ix = np.flatnonzero(mask)
                order = np.lexsort((past["i"][ix], past["t"][ix], past["u"][ix]))
                ix = ix[order]
                ix = (
                    ix[np.r_[past["u"][ix][1:] != past["u"][ix][:-1], True]]
                    if len(ix)
                    else ix
                )
                pairs = zip(past["u"][ix], past["i"][ix])
                totals["queries"] += len(ix)
                future = (h["t"] >= cut) & (h["t"] < cut + DAY) & (h["e"] == 2)
                labels = defaultdict(set)
                for u, j in zip(h["u"][future], h["i"][future]):
                    labels[u].add(j)
                queries = [(int(u), u, i) for u, i in pairs if u in labels]
                if not queries:
                    continue
                ids, idx = np.unique(past["i"], return_index=True)
                inv = {"i": ids, "l": past["l"][idx]}
            model = ContactSegment(past, inv, cut)
            # Some Accelerate builds raise floating-point flags for finite BLAS results.
            # Check the factor table and every feature batch at their boundaries.
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                model.collaborative = Collaborative(model)
            if (
                model.collaborative.latent is not None
                and not np.isfinite(model.collaborative.latent).all()
            ):
                raise FloatingPointError("Nonfinite latent factors")
            for rid, u, anchor in queries:
                targets = set()
                base = ()
                if not predict:
                    s = model.users[u]
                    blocked = set(model.ids[model.i[s][model.e[s] == 2]])
                    targets = labels[u] - blocked - {anchor}
                    if not targets:
                        continue
                    if not training:
                        ref_ids, ref_features = model.features(
                            u, anchor, advanced=False
                        )
                        base = (
                            best(ref_ids, reference.decision_function(ref_features), 10)
                            if len(ref_ids)
                            else []
                        )
                        seen_set = set(model.ids[model.i[s]])
                        totals["unseen_targets"] += len(targets - seen_set)
                        totals["target_count"] += len(targets)
                        totals["baseline_pool_misses"] += len(targets - set(ref_ids))

                with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                    ids, x = model.features(u, anchor)
                if not np.isfinite(x).all():
                    raise FloatingPointError("Nonfinite candidate features")
                if not training and not predict:
                    retrieval100 = best(ids, x[:, -2], 100)
                    totals["retrieval100"] += len(set(retrieval100) & targets) / len(
                        targets
                    )
                    totals["pool_recall"] += len(set(ids) & targets) / len(targets)
                if training:
                    y = np.isin(ids, list(targets))
                    if args.mode == "groups" and not np.any(y):
                        continue
                    keep = y | (rng.random(len(y)) < 0.16)
                    if args.mode == "groups":
                        # Preserve the strongest noncontacts to train head-to-head comparisons.
                        hard = np.argsort(-x[:, -2], kind="stable")[:52]
                        keep[hard] = True
                        group_sizes.append(int(keep.sum()))
                    xs.append(x[keep])
                    ys.append(y[keep])
                elif len(ids):
                    batch.append(x)
                    infos.append((ids, rid, targets, base))
                    if len(batch) >= 128:
                        score_batch(estimator, batch, infos, writer, totals, spool)
                elif predict:
                    if caching:
                        pickle.dump(
                            ([], [(ids, rid, targets, base)]), spool, protocol=4
                        )
                    else:
                        writer.writerow([rid, ""])
                else:
                    totals["positive"] += 1
            del model
        if training and xs:
            np.savez(
                args.work / f"{args.mode}_{day}_{shard}.npz",
                x=np.concatenate(xs),
                y=np.concatenate(ys),
                groups=np.asarray(group_sizes, dtype=np.int32),
            )
        if not training:
            score_batch(estimator, batch, infos, writer, totals, spool)
        if spool is not None:
            spool.close()
        if predict and not caching:
            fout.close()
        if shard % 8 == 7:
            print(args.mode, shard + 1, flush=True)
    if validating:
        if caching:
            totals.pop("users")
            (args.work / "counter.json").write_text(json.dumps(totals))
        else:
            report(args.work, totals)


def report(work, totals):
    users = totals.pop("users")
    paired = np.array(list(users.values()))
    holdout = np.array([v for u, v in users.items() if u % 8 == 4])
    rng = np.random.default_rng(42)
    delta = []
    for _ in range(1000):
        samples = paired[rng.integers(len(paired), size=len(paired))].sum(axis=0)
        delta.append(samples[0] / samples[1])
    totals["paired_delta_95"] = np.quantile(delta, [0.025, 0.975]).tolist()
    holdout_delta = []
    for _ in range(1000):
        sample = holdout[rng.integers(len(holdout), size=len(holdout))].sum(axis=0)
        holdout_delta.append(sample[0] / sample[1])
    totals["holdout_delta_95"] = np.quantile(holdout_delta, [0.025, 0.975]).tolist()
    (work / "evaluation.json").write_text(json.dumps(totals, indent=2))
    print(dict(totals), flush=True)


def fit(args):
    arrays = [np.load(f) for f in sorted(args.work.glob("train_*.npz"))]
    x = np.concatenate([a["x"] for a in arrays])
    y = np.concatenate([a["y"] for a in arrays])
    model = HistGradientBoostingClassifier(
        max_iter=155,
        learning_rate=0.085,
        max_leaf_nodes=23,
        min_samples_leaf=85,
        l2_regularization=7,
        early_stopping=False,
        random_state=42,
    )
    model.fit(x, y)
    with (args.work / "model.pkl").open("wb") as f:
        pickle.dump(model, f)
    print("training rows and positives", len(y), sum(y), flush=True)


def score_cache(args):
    model = Ensemble(args.work, args.blend)
    predict = args.mode == "score-test"
    tag = "cache-test" if predict else "cache-valid"
    totals = defaultdict(float)
    if not predict:
        totals.update(json.loads((args.work / "counter.json").read_text()))
        totals["users"] = defaultdict(lambda: [0.0, 0])
    for shard in range(args.first, args.stop):
        fout = None
        writer = None
        if predict:
            fout = (args.work / f"pred_{shard}.csv").open("w", newline="")
            writer = csv.writer(fout, lineterminator="\n")
            writer.writerow(["request_id", "item_ids"])
        with (args.work / f"{tag}_{shard}.bin").open("rb") as f:
            while True:
                try:
                    batch, infos = pickle.load(f)
                except EOFError:
                    break
                if not batch and predict:
                    writer.writerow([infos[0][1], ""])
                else:
                    score_batch(model, batch, infos, writer, totals)
        if fout:
            fout.close()
    if not predict:
        report(args.work, totals)


def fit_rank(work):
    import lightgbm as lgb

    files = sorted(work.glob("groups_*.npz"))
    data = [np.load(f) for f in files]
    x = np.concatenate([a["x"] for a in data])
    y = np.concatenate([a["y"] for a in data]).astype("int32")
    groups = np.concatenate([a["groups"] for a in data])
    assert groups.sum() == len(x)
    ds = lgb.Dataset(x, label=y, group=groups)
    model = lgb.train(
        {
            "objective": "lambdarank",
            "metric": "ndcg",
            "ndcg_at": [10],
            "lambdarank_truncation_level": 15,
            "num_leaves": 25,
            "min_data_in_leaf": 70,
            "learning_rate": 0.055,
            "lambda_l2": 5,
            "num_threads": 3,
            "verbosity": -1,
            "deterministic": True,
            "force_col_wise": True,
            "seed": 42,
        },
        ds,
        num_boost_round=210,
    )
    model.save_model(str(work / "lambdamart.txt"))
    print(
        "Ranking examples, groups, positives:",
        len(x),
        len(groups),
        int(y.sum()),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "mode",
        choices=[
            "train",
            "groups",
            "fit",
            "fit-rank",
            "validate",
            "predict",
            "cache-valid",
            "cache-test",
            "score-valid",
            "score-test",
        ],
    )
    p.add_argument("cache", type=Path)
    p.add_argument("work", type=Path)
    p.add_argument("--first", type=int, default=0, help="first prediction shard")
    p.add_argument(
        "--stop", type=int, default=64, help="exclusive last prediction shard"
    )
    p.add_argument("--day", type=int, default=2)
    p.add_argument("--blend", type=float)
    args = p.parse_args()
    if args.blend is None:
        blend = args.work / "blend.json"
        args.blend = json.loads(blend.read_text())["weight"] if blend.exists() else 0.5
    args.work.mkdir(exist_ok=True, parents=True)
    with threadpool_limits(limits=1):
        if args.mode.startswith("score-"):
            score_cache(args)
        elif args.mode == "fit-rank":
            fit_rank(args.work)
        elif args.mode == "fit":
            fit(args)
        else:
            process(args)
