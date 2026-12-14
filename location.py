"""Estimate two preferred locations from all past categories, per buyer."""

import argparse
from pathlib import Path

import duckdb

DAY = 86_400_000_000


def prepare(data, work):
    work.mkdir(parents=True, exist_ok=True)
    db = duckdb.connect()
    db.execute("set threads=4")
    db.execute("set memory_limit='3GB'")
    source = str(data / "history.parquet").replace("'", "''")
    for day in (0, 1, 2, 3):
        cut = -day * DAY
        out = str(work / f"geo_{day}.parquet").replace("'", "''")
        db.execute(f"""copy (with visits as (
              select user_id,location_id,floor(event_time_offset_us/{DAY}) d,
                     count(distinct item_id) breadth,
                     count(distinct item_id) filter (where event_type<>'view') intent
              from '{source}' where event_time_offset_us<{cut} and location_id is not null
              group by all), scores as (
              select user_id,location_id,sum(exp((d+{day})/7)*(1+ln(1+breadth)+ln(1+intent))) w
              from visits group by all), ranked as (
              select *,row_number() over(partition by user_id order by w desc,location_id) r,
                     sum(w) over(partition by user_id) total from scores)
              select user_id, max(location_id) filter(where r=1) l1,
                     coalesce(max(location_id) filter(where r=2),max(location_id) filter(where r=1)) l2,
                     max(w/total) filter(where r=1) geo_share
              from ranked where r<=2 group by user_id order by user_id) to '{out}' (format parquet)""")
        print("Location profile", day, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("work", type=Path)
    a = p.parse_args()
    prepare(a.data, a.work)
