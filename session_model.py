"""Burst-cleaned session retrieval, demand and buyer/location features."""

import numpy as np
from scipy.sparse import csr_matrix

DAY = 86_400_000_000
EMPTY = np.empty(0, np.int32)


def best(ids, values, k):
    if len(ids) > k:
        good = values >= np.partition(values, -k)[-k]
        ids, values = ids[good], values[good]
    return ids[np.lexsort((ids, -values))[:k]]


def blocks(keys):
    bounds = np.r_[0, np.flatnonzero(keys[1:] != keys[:-1]) + 1, len(keys)]
    return ((keys[a], slice(a, b)) for a, b in zip(bounds[:-1], bounds[1:]) if b > a)


class SessionMarket:
    def __init__(self, h, inventory, cut, geo, stats_only=False):
        self.cut = cut
        self.geo = geo
        self.ids = np.sort(inventory["i"])
        n = len(self.ids)
        loc = np.empty(n, np.int32)
        loc[np.searchsorted(self.ids, inventory["i"])] = inventory["l"]
        self.loc = loc
        u, i, t, e = (h[c] for c in ("u", "i", "t", "e"))
        i = np.searchsorted(self.ids, i).astype(np.int32)
        # Within a (buyer,item,action) sequence collapse identical events and
        # successive views no more than five minutes apart.
        z = np.lexsort((t, e, i, u))
        u, i, t, e = u[z], i[z], t[z], e[z]
        dt = np.diff(t)
        keep = np.r_[
            True,
            (u[1:] != u[:-1])
            | (i[1:] != i[:-1])
            | (e[1:] != e[:-1])
            | (dt > np.where(e[1:] == 0, 300_000_000, 0)),
        ]
        u, i, t, e = u[keep], i[keep], t[keep], e[keep]
        first_pair = np.r_[True, (u[1:] != u[:-1]) | (i[1:] != i[:-1])]
        self.reach = np.bincount(i[first_pair], minlength=n)
        z = np.lexsort((e, i, t, u))
        self.u, self.i, self.t, self.e = u[z], i[z], t[z], e[z]
        self.users = dict(blocks(self.u))
        age = (cut - t) / DAY
        count = lambda mask: np.bincount(i[mask], minlength=n)
        views = e == 0
        msg = e == 2
        fav = e == 1
        self.view = count(views)
        self.msg = count(msg)
        self.fav = count(fav)
        self.v2h = count(views & (age < 2 / 24))
        self.v6h = count(views & (age < 0.25))
        self.v1 = count(views & (age < 1))
        self.v3 = count(views & (age < 3))
        self.v7 = count(views & (age < 7))
        self.m1 = count(msg & (age < 1))
        self.m3 = count(msg & (age < 3))
        self.m7 = count(msg & (age < 7))
        self.f1 = count(fav & (age < 1))
        self.last = np.full(n, 32.0)
        self.first = np.zeros(n)
        self.lastmsg = np.full(n, 32.0)
        np.minimum.at(self.last, i, age)
        np.maximum.at(self.first, i, age)
        np.minimum.at(self.lastmsg, i[msg], age[msg])
        # Number of distinct active days. Use relative day bins aligned to cutoff.
        day = age.astype(np.int32)
        ui = np.unique(i.astype(np.int64) * 64 + day)
        self.days = np.bincount(ui // 64, minlength=n)
        self.tempo = self.last * (1 + self.days) / (1 + self.first)
        rate = (self.m7 + 0.3) / (self.v7 + 7)
        self.heat = (
            np.log1p(self.v1)
            + 0.7 * np.log1p(self.v6h)
            + 1.4 * np.log1p(self.m3)
            + 0.45 * np.log1p(self.reach)
            + 0.55 * np.log(rate)
            - 0.25 * np.log1p(self.tempo)
        )
        self.fresh = (
            np.log1p(self.v6h)
            + 0.7 * np.log1p(self.v2h)
            + 0.6 * np.log1p(self.m1)
            + 0.35 * np.log1p(self.f1)
            - 0.4 * np.log1p(self.last)
        )
        if stats_only:
            return
        ids = np.arange(n, dtype=np.int32)
        self.pop = best(ids, self.heat, 170)
        order = np.argsort(loc, kind="stable")
        self.by_loc = {
            key: best(order[s], self.heat[order[s]], 90)
            for key, s in blocks(loc[order])
        }
        self.by_new = {
            key: best(order[s], self.fresh[order[s]], 60)
            for key, s in blocks(loc[order])
        }
        u, i, t, e = self.u, self.i, self.t, self.e
        start = np.r_[True, (u[1:] != u[:-1]) | (np.diff(t) > 45 * 60 * 1_000_000)]
        session = np.cumsum(start, dtype=np.int32) - 1
        z = np.lexsort((i, session))
        ss, j = session[z], i[z]
        bounds = np.flatnonzero(np.r_[True, (ss[1:] != ss[:-1]) | (j[1:] != j[:-1])])
        strength = np.maximum.reduceat(
            np.array([1.0, 1.45, 1.8], np.float32)[e[z]], bounds
        )
        mat = csr_matrix(
            (strength, (ss[bounds], j[bounds])), shape=(int(session[-1]) + 1, n)
        )
        length = np.diff(mat.indptr)
        end = np.r_[start[1:], True]
        weight = np.exp(-(cut - t[end]) / (12 * DAY)) / np.sqrt(2 + length)
        ok = (length > 1) & (length <= 65)
        mat = mat[ok]
        weight = weight[ok].astype(np.float32)
        mat = mat.multiply(np.sqrt(weight[:, None])).tocsr()
        g = (mat.T @ mat).tocsr()
        self.degree = g.diagonal()
        self.g = g
        self.link_cache = {}

    def item_features(self, j):
        return np.column_stack(
            [
                self.heat[j],
                self.fresh[j],
                self.view[j],
                self.msg[j],
                self.fav[j],
                self.reach[j],
                self.days[j],
                self.first[j],
                self.last[j],
                self.lastmsg[j],
                self.tempo[j],
                self.v2h[j],
                self.v6h[j],
                self.v1[j],
                self.v3[j],
                self.v7[j],
                self.m1[j],
                self.m3[j],
                self.m7[j],
                self.f1[j],
                (self.v1[j] + 1) / (2 + self.v7[j] / 7),
                (self.m3[j] + 0.5) / (self.v3[j] + 9),
                (self.msg[j] + 0.5) / (self.reach[j] + 8),
            ]
        ).astype("f")

    def links(self, j):
        if j not in self.link_cache:
            a, b = self.g.indptr[j : j + 2]
            ids = self.g.indices[a:b]
            v = self.g.data[a:b]
            ok = ids != j
            ids, v = ids[ok], v[ok]
            val = v / (
                (1.5 + self.degree[j]) ** 0.42 * (1.5 + self.degree[ids]) ** 0.48
            )
            order = np.lexsort((ids, -val))[:125]
            self.link_cache[j] = (ids[order], val[order])
        return self.link_cache[j]

    def features(self, u, anchor, previous=()):
        a = np.searchsorted(self.ids, anchor)
        s = self.users.get(u, slice(0, 0))
        seen, types, times = self.i[s], self.e[s], self.t[s]
        recent = seen[-180:]
        ty = types[-180:]
        age = (self.cut - times[-180:]) / DAY
        seeds = [a]
        weights = [1.0]
        for k in range(len(recent) - 1, -1, -1):
            j = recent[k]
            if j not in seeds:
                seeds.append(j)
                weights.append(
                    np.exp(-age[k] / 2)
                    * (1 + 0.4 * (ty[k] > 0))
                    / (1 + 0.13 * (len(seeds) - 1))
                )
                if len(seeds) >= 14:
                    break
        ids = []
        vals = []
        for j, w in zip(seeds, weights):
            ix, v = self.links(j)
            ids.append(ix)
            vals.append(v * w)
        first_ix, first_sim = self.links(a)

        def aggregate(arrays, values):
            ids, back = np.unique(np.concatenate(arrays), return_inverse=True)
            return ids, np.bincount(
                back, weights=np.concatenate(values), minlength=len(ids)
            )

        direct, sim = aggregate(ids, vals)
        # An extra hop reaches listings that were never seen together with the anchor.
        ii = [EMPTY]
        vv = [np.empty(0)]
        bridge = best(direct, sim, 10)
        for j in bridge:
            ix, v = self.links(j)
            ii.append(ix[:55])
            vv.append(v[:55] * sim[np.searchsorted(direct, j)])
        second, walk = aggregate(ii, vv)
        uid, l1, l2, share = self.geo
        useridx = np.searchsorted(uid, u)
        here = self.loc[a]
        l, other, geo_strength = (
            (l1[useridx], l2[useridx], share[useridx])
            if useridx < len(uid) and uid[useridx] == u
            else (here, here, 0.0)
        )
        extra = (
            np.searchsorted(self.ids, previous).astype(np.int32)
            if len(previous)
            else EMPTY
        )
        parts = [
            self.pop,
            self.by_loc.get(here, EMPTY),
            self.by_new.get(here, EMPTY),
            self.by_loc.get(l, EMPTY),
            self.by_loc.get(other, EMPTY)[:35],
            recent,
            best(direct, sim, 210),
            best(second, walk, 110),
            extra,
        ]
        pool = np.unique(np.concatenate(parts))
        pool = pool[(pool != a) & ~np.isin(pool, seen[types == 2])]
        if len(pool) < 100:
            rest = np.setdiff1d(
                np.arange(len(self.ids)), np.r_[pool, a, seen[types == 2]]
            )
            pool = np.union1d(pool, best(rest, self.heat[rest], 100 - len(pool)))

        def value(keys, values):
            out = np.zeros(len(pool))
            ind = np.searchsorted(keys, pool)
            ok = np.flatnonzero(ind < len(keys))
            ok = ok[keys[ind[ok]] == pool[ok]]
            out[ok] = values[ind[ok]]
            return out

        graph = value(direct, sim)
        path = value(second, walk)
        z = np.argsort(first_ix)
        anchor_sim = value(first_ix[z], first_sim[z])
        seen_n = np.zeros(len(pool))
        favs = seen_n.copy()
        last = np.full(len(pool), 32.0)
        lastfav = last.copy()
        idx = np.searchsorted(pool, recent)
        ok = np.flatnonzero(idx < len(pool))
        ok = ok[pool[idx[ok]] == recent[ok]]
        np.add.at(seen_n, idx[ok], 1)
        np.add.at(favs, idx[ok], ty[ok] == 1)
        np.minimum.at(last, idx[ok], age[ok])
        f = ok[ty[ok] == 1]
        np.minimum.at(lastfav, idx[f], age[f])
        pers = np.maximum(np.exp(-last / 3), 2 * np.exp(-lastfav / 4))
        extra = np.intersect1d(extra, pool)
        loc = self.loc[pool]
        same_location = loc == here
        home = loc == l
        retrieval = (
            0.45 * self.heat[pool]
            + same_location
            + 0.8 * home
            + 3 * pers
            + 3 * np.log1p(15 * graph)
            + 2 * np.log1p(30 * path)
        )
        selected = np.unique(
            np.r_[
                best(pool, retrieval, 165),
                best(pool, self.fresh[pool] + same_location + 0.5 * home, 35),
                pool[seen_n > 0],
                extra,
            ]
        )
        z = np.searchsorted(pool, selected)
        j = selected
        ts = self.t[s]
        ee = self.e[s]
        fts = ts[ee == 2]
        gap = (self.cut - ts[-1]) / DAY if len(ts) else 32.0
        features = np.column_stack(
            [
                self.item_features(j),
                same_location[z],
                home[z],
                loc[z] == other,
                np.full(len(j), geo_strength),
                graph[z],
                path[z],
                anchor_sim[z],
                seen_n[z],
                favs[z],
                last[z],
                lastfav[z],
                np.full(len(j), gap),
                np.full(len(j), len(fts)),
                np.full(len(j), len(seen)),
                self.degree[j],
                np.full(len(j), len(self.ids)),
                retrieval[z],
            ]
        ).astype("f")
        return self.ids[j], features
