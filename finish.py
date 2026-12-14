"""Combine predictions, verify submission constraints and summarize validation."""

import argparse
import json
import tempfile
from pathlib import Path

import duckdb


def sql_path(path):
    return "'" + str(path).replace("'", "''") + "'"


def finish(data, parts, out):
    out.mkdir(parents=True, exist_ok=True)
    db = duckdb.connect()
    db.execute("set threads=4")
    db.execute("set memory_limit='3GB'")
    for name in ("history", "catalog", "requests", "requests_extra"):
        db.execute(
            f"create view {name} as select * from {sql_path(data / (name + '.parquet'))}"
        )
    if db.sql("""select count(*) from requests q join requests_extra x using(request_id)
                 where q.user_id is distinct from x.user_id
                 or q.anchor_item_id is distinct from x.anchor_item_id
                 or q.anchor_view_offset_us is distinct from x.anchor_view_offset_us""").fetchone()[
        0
    ]:
        raise ValueError("Request metadata differs between the two files")
    for k in range(64):
        if not (parts / f"pred_{k}.csv").is_file():
            raise ValueError(f"Missing shard {k}")
    with tempfile.TemporaryDirectory(dir=out) as folder:
        folder = Path(folder)
        db.execute(f"""create table pred as select request_id,coalesce(item_ids,'') item_ids
            from read_csv({sql_path(parts / "pred_*.csv")}, header=true,all_varchar=true)""")
        if db.sql(
            """select count(*)-count(distinct request_id) from pred"""
        ).fetchone()[0]:
            raise ValueError("Duplicate request IDs")
        for left, right in [
            ("requests_extra", "pred"),
            ("pred", "requests_extra"),
            ("requests", "pred"),
        ]:
            if db.sql(
                f"select count(*) from {left} anti join {right} using(request_id)"
            ).fetchone()[0]:
                raise ValueError(f"Request mismatch: {left} vs {right}")
        db.execute("""create table lists as select request_id,
            case when item_ids='' then []::int[] else string_split(item_ids,' ')::int[] end ids
            from pred""")
        if db.sql(
            "select count(*) from lists where len(ids)>10 or list_unique(ids)<>len(ids)"
        ).fetchone()[0]:
            raise ValueError("Invalid list lengths or repeated candidates")
        bad = db.sql("""with pairs as (select request_id,unnest(ids) item_id from lists),
            contacts as (select distinct user_id,item_id from history where event_type='first_text_message')
            select count(*) from pairs p join requests_extra q using(request_id)
            left join catalog a on a.item_id=q.anchor_item_id
            left join catalog c on c.item_id=p.item_id
            left join contacts h on h.user_id=q.user_id and h.item_id=p.item_id
            where p.item_id=q.anchor_item_id or c.item_id is null or a.item_id is null
            or a.microcat_id is distinct from c.microcat_id or a.region_id is distinct from c.region_id
            or h.item_id is not null""").fetchone()[0]
        if bad:
            raise ValueError(f"Ineligible recommendations: {bad}")
        audit = {}
        for name, src in [("answer", "requests"), ("answer_extra", "requests_extra")]:
            path = folder / (name + ".csv")
            db.execute(f"""copy (select q.request_id,nullif(p.item_ids,'') as item_ids from {src} q
                    join pred p using(request_id) order by q.request_id)
                    to {sql_path(path)} (format csv, header true, null '')""")
            with path.open(encoding="utf-8") as csv_file:
                if csv_file.readline().rstrip("\r\n") != "request_id,item_ids":
                    raise ValueError("Invalid submission header")
            mismatch = db.sql(f"""with output as (select request_id,coalesce(item_ids,'') item_ids
                from read_csv({sql_path(path)},header=true,all_varchar=true)),
                expected as (select q.request_id,p.item_ids from {src} q join pred p using(request_id))
                select count(*) from ((from output except all from expected) union all
                                       (from expected except all from output))""").fetchone()[
                0
            ]
            if mismatch:
                raise ValueError("CSV round-trip mismatch")
            lengths = dict(
                db.sql(
                    f"select len(ids),count(*) from lists join {src} using(request_id) group by 1"
                ).fetchall()
            )
            # Short lists must exhaust the entire eligible segment.
            if any(k < 10 for k in lengths):
                wrong = db.sql(f"""with small as (select q.*,len(l.ids) n from {src} q
                    join lists l using(request_id) where len(l.ids)<10),
                    contacts as (select distinct user_id,item_id from history where event_type='first_text_message')
                    select count(*) from (select s.request_id,s.n,count(c.item_id) filter (
                    where c.item_id<>s.anchor_item_id and h.item_id is null) available
                    from small s join catalog a on s.anchor_item_id=a.item_id
                    join catalog c on a.microcat_id=c.microcat_id and a.region_id=c.region_id
                    left join contacts h on h.user_id=s.user_id and h.item_id=c.item_id
                    group by 1,2 having available<>n)""").fetchone()[0]
                if wrong:
                    raise ValueError(f"{wrong} unnecessarily short lists")
            audit[name] = {
                "rows": sum(lengths.values()),
                "lengths": lengths,
                "bytes": path.stat().st_size,
            }
        if audit["answer"]["bytes"] > 5000000:
            raise ValueError("Stepik size limit exceeded")
        for name in audit:
            (folder / (name + ".csv")).replace(out / (name + ".csv"))
    report = {
        "submission": audit,
        "validation": json.loads((parts / "config.json").read_text()),
    }
    joint = parts / "joint_config.json"
    if joint.exists():
        report["joint_experiment"] = json.loads(joint.read_text())
    (out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("data", "parts", "output"):
        p.add_argument(arg, type=Path)
    a = p.parse_args()
    finish(a.data, a.parts, a.output)
