"""User-neighbor voting and latent item retrieval inside a market segment."""

import numpy as np
from recommend import DAY, best, ranges
from scipy.sparse import csr_matrix
from sklearn.utils.extmath import randomized_svd


def normalize(matrix):
    return matrix / np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-8)


class Collaborative:
    def __init__(self, segment):
        self.model = segment
        users, row = np.unique(segment.u, return_inverse=True)
        self.users = users
        n = len(segment.ids)
        age = (segment.cut - segment.t) / DAY
        val = (
            (1 + 1.2 * (segment.e == 1) + 1.8 * (segment.e == 2)) * np.exp(-age / 15)
        ).astype("f")
        self.activity = csr_matrix((val, (row, segment.i)), shape=(len(users), n))
        self.activity.data = np.log1p(self.activity.data)
        self.dialogs = csr_matrix(
            ((segment.e == 2).astype("f"), (row, segment.i)), shape=self.activity.shape
        )
        self.dialogs.eliminate_zeros()
        self.inverse = self.activity.T.tocsr()
        degree = np.diff(self.activity.indptr)
        self.user_weight = (2 + degree.astype("f")) ** -0.52
        self.user_weight[degree > 300] = 0
        self.item_weight = (2 + np.diff(self.inverse.indptr).astype("f")) ** -0.43
        self.vote_cache = {}
        self.latent = None
        active = np.flatnonzero(np.diff(self.inverse.indptr) >= 2)
        usable = np.flatnonzero((degree >= 2) & (degree <= 240))
        dim = min(40, len(active) // 5, len(usable) // 5)
        if dim < 4:
            return
        mat = (
            self.activity[usable][:, active]
            .multiply(self.user_weight[usable, None])
            .multiply(self.item_weight[None, active])
            .tocsr()
        )
        _, singular, right = randomized_svd(
            mat, n_components=dim, n_iter=3, random_state=136
        )
        vec = normalize((right.T * np.sqrt(singular)).astype("f"))
        self.latent = np.zeros((n, dim), dtype="f")
        self.latent[active] = vec
        # Coarse cosine index. Learn spherical centroids on a deterministic sample.
        rng = np.random.default_rng(42)
        k = min(192, max(1, int(np.sqrt(len(active)) / 2)))
        sample = vec[rng.choice(len(vec), min(len(vec), 10000), replace=False)]
        centers = sample[rng.choice(len(sample), k, replace=False)].copy()
        for _ in range(3):
            nearest = (sample @ centers.T).argmax(axis=1)
            sums = np.zeros_like(centers)
            np.add.at(sums, nearest, sample)
            centers = normalize(sums)
        self.centers = centers
        nearest = np.concatenate(
            [
                (vec[i : i + 4096] @ centers.T).argmax(axis=1)
                for i in range(0, len(vec), 4096)
            ]
        )
        order = np.argsort(nearest, kind="stable")
        self.groups = {c: active[order[s]] for c, s in ranges(nearest[order])}

    def voters(self, j):
        if j not in self.vote_cache:
            a, b = self.inverse.indptr[j : j + 2]
            ids = self.inverse.indices[a:b]
            val = self.inverse.data[a:b] * self.user_weight[ids]
            keep = np.argsort(-val, kind="stable")[:256]
            self.vote_cache[j] = ids[keep], val[keep] * self.item_weight[j]
        return self.vote_cache[j]

    def query(self, user, seeds, seen, types, times):
        lists = [self.voters(j) for j in seeds]
        buyers, idx = np.unique(
            np.concatenate([x for x, _ in lists]), return_inverse=True
        )
        weights = np.concatenate([v / (1 + 0.18 * k) for k, (_, v) in enumerate(lists)])
        values = np.bincount(idx, weights=weights, minlength=len(buyers))
        own = np.searchsorted(self.users, user)
        if own < len(self.users) and self.users[own] == user:
            values[buyers == own] = 0
        neighbors = np.argsort(-values, kind="stable")[:42]

        def vote(matrix):
            js = []
            vs = []
            for u, w in zip(buyers[neighbors], values[neighbors]):
                a, b = matrix.indptr[u : u + 2]
                if w > 0 and b > a:
                    js.append(matrix.indices[a:b])
                    vs.append(matrix.data[a:b] * w * w)
            if not js:
                return np.empty(0, dtype=int), np.empty(0, dtype="f")
            items, inverse = np.unique(np.concatenate(js), return_inverse=True)
            score = (
                np.bincount(inverse, weights=np.concatenate(vs))
                * self.item_weight[items] ** 0.45
            )
            score /= max(score.max(), 1e-9)
            return items, score

        votes, affinity = vote(self.activity)
        hits, intent = vote(self.dialogs)
        add = [best(votes, affinity, 75), best(hits, intent, 60)]
        vector = None
        if self.latent is not None:
            v = self.latent[seeds[0]] * 0.7
            if len(seen):
                idx = seen[-32:]
                weights = np.exp(-(self.model.cut - times[-32:]) / (2 * DAY)) / (
                    1 + 0.13 * np.arange(len(idx))[::-1]
                )
                weights *= 1 + 0.6 * (types[-32:] > 0)
                v = v + (weights @ self.latent[idx]) / max(weights.sum(), 1e-8) * 1.6
            vector = (v / max(np.linalg.norm(v), 1e-8)).astype("f")
            if np.any(vector):
                centers = np.argsort(-(self.centers @ vector))[:4]
                ix = np.concatenate([self.groups.get(c, []) for c in centers]).astype(
                    int
                )
                sim = self.latent[ix] @ vector
                # Combine topic with demand so that popular relevant offers survive retrieval.
                add.append(
                    best(ix, sim + 0.035 * np.minimum(self.model.pop[ix], 7), 100)
                )
        return add, (votes, affinity, hits, intent, vector)

    def values(self, pool, anchor, state):
        votes, affinity, hits, intent, vec = state

        def lookup(ids, vals):
            out = np.zeros(len(pool))
            pos = np.searchsorted(ids, pool)
            ok = np.flatnonzero(pos < len(ids))
            ok = ok[ids[pos[ok]] == pool[ok]]
            out[ok] = vals[pos[ok]]
            return out

        latent = np.zeros(len(pool)) if vec is None else self.latent[pool] @ vec
        anchor_sim = (
            np.zeros(len(pool))
            if vec is None
            else self.latent[pool] @ self.latent[anchor]
        )
        return lookup(votes, affinity), lookup(hits, intent), latent, anchor_sim
