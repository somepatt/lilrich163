"""Score V3 and session candidates with joint models, with buyer-disjoint selection."""

import argparse
import csv
import json
import pickle
from collections import defaultdict
from pathlib import Path

import duckdb
import lightgbm as lgb
import numpy as np
from joint import PREVIOUS, Ensemble, assemble, best
from run import ndcg10
from threadpoolctl import threadpool_limits


class Scorer:
    def __init__(self, work):
        self.binary = lgb.Booster(model_file=str(work / "joint_binary.txt"))
        self.rank = lgb.Booster(model_file=str(work / "joint_lambdarank.txt"))
        self.previous = Ensemble(PREVIOUS, 0.5)

    def scores(self, batch, validation):
        output = []
        if not batch:
            return output
        lengths = [len(x[2]) for x in batch]
        full = np.concatenate([x[2] for x in batch])
        assert not np.isinf(full).any()
        b = (
            self.binary.predict(full, raw_score=True, num_threads=2)
            if len(full)
            else np.array([])
        )
        compact = []
        metadata = []
        off = 0
        for (rid, ids, x, prior, targets, old_scores), n in zip(batch, lengths):
            logit = b[off : off + n]
            off += n
            keys = np.union1d(best(ids, logit, 90), np.intersect1d(ids, prior))
            ix = np.searchsorted(ids, keys)
            compact.append(x[ix])
            metadata.append(
                (
                    rid,
                    keys,
                    logit[ix],
                    prior,
                    targets,
                    old_scores[ix] if validation else None,
                )
            )
        xx = np.concatenate(compact)
        rank = self.rank.predict(xx, num_threads=2) if len(xx) else np.array([])
        if not validation:
            observed = np.isfinite(xx[:, 0])
            old = np.full(len(xx), np.nan)
            if np.any(observed):
                old[observed] = self.previous.decision_function(xx[observed, :38])
        off = 0
        for rid, ids, binary, prior, targets, ref in metadata:
            end = off + len(ids)
            r = rank[off:end]
            old_score = ref if validation else old[off:end]
            off = end
            if len(ids):
                binary = binary - np.max(binary)
                r = r - np.max(r)
                mask = np.isfinite(old_score)
                if mask.any():
                    old_score = old_score - np.max(old_score[mask])
                    old_score = np.where(
                        mask, old_score, min(-1.8, np.quantile(old_score[mask], 0.25))
                    )
                else:
                    old_score = np.zeros(len(ids))
            output.append((rid, ids, binary, r, old_score, prior, targets))
        return output


def combined(binary, rank, prior, rank_weight, old_weight):
    return (1 - old_weight) * (
        (1 - rank_weight) * binary + rank_weight * rank
    ) + old_weight * prior


def evaluate(work):
    scorer = Scorer(work)
    weights = [(r, o) for r in (0.25, 0.5, 0.75) for o in (0.0, 0.2, 0.4, 0.6, 0.8)]
    tune = defaultdict(float)
    count = queries = 0
    holdout = []
    for shard in range(64):
        with (work / f"joint_val_{shard}.bin").open("rb") as f:
            n, cases = pickle.load(f)
        queries += n
        batch = []
        for u, ids, x, oi, prev, targets in cases:
            old = np.full(len(ids), np.nan)
            old[oi] = prev
            prior = best(ids[oi], prev, 10)
            batch.append((u, ids, x, prior, targets, old))
        for u, ids, b, r, old, prior, targets in scorer.scores(batch, True):
            ideal = sum(1 / np.log2(2 + k) for k in range(min(10, len(targets))))
            if u % 8 == 0:
                for wr, wo in weights:
                    tune[wr, wo] += ndcg10(
                        best(ids, combined(b, r, old, wr, wo), 10), targets, ideal
                    )
                count += 1
            else:
                holdout.append((u, ids, b, r, old, prior, targets, ideal))
    wr, wo = max(weights, key=tune.get)
    paired = defaultdict(lambda: [0.0, 0])
    sums = defaultdict(float)
    for u, ids, b, r, old, prior, targets, ideal in holdout:
        new = ndcg10(best(ids, combined(b, r, old, wr, wo), 10), targets, ideal)
        base = ndcg10(prior, targets, ideal)
        sums["new"] += new
        sums["previous"] += base
        sums["recall100"] += len(set(ids) & targets) / len(targets)
        sums["joint_only"] += ndcg10(
            best(ids, combined(b, r, old, wr, 0), 10), targets, ideal
        )
        paired[u][0] += new - base
        paired[u][1] += 1
    arr = np.array(list(paired.values()))
    rng = np.random.default_rng(814)
    delta = []
    for _ in range(1500):
        s = arr[rng.integers(len(arr), size=len(arr))].sum(axis=0)
        delta.append(s[0] / s[1])
    out = {
        "rank_weight": wr,
        "previous_weight": wo,
        "all_queries": queries,
        "tune_queries": count,
        "holdout_positive": len(holdout),
        "calibration_ndcg": tune[wr, wo] / count,
        "holdout": {k: v / len(holdout) for k, v in sums.items()},
        "delta_95": np.quantile(delta, [0.025, 0.975]).tolist(),
    }
    (work / "joint_config.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2), flush=True)


def old_records(file, required):
    by_id = {}
    with file.open("rb") as f:
        while True:
            try:
                xs, infos = pickle.load(f)
            except EOFError:
                break
            for k, (ids, rid, _, _) in enumerate(infos):
                if required is None or rid in required:
                    by_id[rid] = (
                        ids,
                        xs[k] if len(ids) else np.empty((0, 38), dtype="f"),
                    )
    return by_id


def write_batch(scorer, batch, writer, wr, wo):
    for rid, ids, b, r, prior, _, _ in scorer.scores(batch, False):
        top = best(ids, combined(b, r, prior, wr, wo), 10)
        writer.writerow([rid, " ".join(map(str, top))])
    batch.clear()


def predict(a):
    scorer = Scorer(a.work)
    cfg = json.loads((a.work / "joint_config.json").read_text())
    wr = cfg["rank_weight"]
    wo = cfg["previous_weight"]
    tag = "pred"
    required = None
    if a.requests:
        p = str(a.requests).replace("'", "''")
        required = {
            r[0] for r in duckdb.sql(f"select request_id from '{p}'").fetchall()
        }
        tag = "primary"
    for shard in range(a.first, a.stop):
        old = old_records(a.previous_cache / f"cache-test_{shard}.bin", required)
        with (
            (a.work / f"test_{shard}.bin").open("rb") as f,
            (a.work / f"{tag}_{shard}.csv").open("w", newline="") as dest,
        ):
            writer = csv.writer(dest, lineterminator="\n")
            writer.writerow(["request_id", "item_ids"])
            batch = []

            while True:
                try:
                    ys, cases = pickle.load(f)
                except EOFError:
                    break
                for y, (rid, v, prior) in zip(ys, cases):
                    if required is not None and rid not in required:
                        continue
                    o, x = old.pop(rid)
                    ids, features, _ = assemble(o, x, v, y)
                    batch.append((rid, ids, features, prior, None, None))
                    if len(batch) >= 96:
                        write_batch(scorer, batch, writer, wr, wo)
            write_batch(scorer, batch, writer, wr, wo)
            assert not old
        if shard % 8 == 7:
            print(tag, shard + 1, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["evaluate", "predict"])
    p.add_argument("work", type=Path)
    p.add_argument("--previous-cache", type=Path)
    p.add_argument("--requests", type=Path)
    p.add_argument("--first", type=int, default=0)
    p.add_argument("--stop", type=int, default=64)
    a = p.parse_args()
    with threadpool_limits(limits=1):
        if a.mode == "evaluate":
            evaluate(a.work)
        else:
            predict(a)
