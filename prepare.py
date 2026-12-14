"""Разбить parquet по микрокатегории и региону для обработки частями."""

import argparse
import tempfile
from pathlib import Path

import duckdb


def prepare(data, cache, validation_only=False, days=1):
    cache.mkdir(parents=True, exist_ok=True)
    db = duckdb.connect()
    db.execute("SET threads=4")
    db.execute("SET memory_limit='3GB'")
    db.execute("SET partitioned_write_max_open_files=32")

    def path(p):
        return "'" + str(p).replace("'", "''") + "'"

    history = path(data / "history.parquet")
    catalog = path(data / "catalog.parquet")
    requests = path(data / "requests_extra.parquet")
    cutoff = -days * 86400 * 1000000

    # A contact follows its item even when region or category changes.
    def write(table, sql):
        dest = path(cache / table)
        db.execute(f"""copy (select *,hash(m,r)%64 shard from ({sql})
                       where m is not null and r is not null)
                       to {dest} (format parquet, partition_by(shard),overwrite_or_ignore)""")
        print("Prepared", table, flush=True)

    def events(inventory, time_filter):
        return f"""select h.user_id u,h.item_id i,h.event_time_offset_us t,
                (case h.event_type when 'view' then 0 when 'favorite' then 1
                 when 'first_text_message' then 2 end)::tinyint e,
                 c.m,c.r,c.l
                 from {history} h join ({inventory}) c using(item_id)
                 where {time_filter}"""

    active = f"select item_id,microcat_id m,region_id r,location_id l from {catalog}"
    if not validation_only:
        write("catalog", f"select item_id i,m,r,l from ({active})")
        write(
            "requests_extra",
            f"""select request_id,user_id u,anchor_item_id i,m,r
              from {requests} join ({active}) on item_id=anchor_item_id""",
        )
        write("history", events(active, "h.event_time_offset_us < 0"))

    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        tmp = Path(tmp)
        db.execute(f"""copy (select item_id,microcat_id,region_id,location_id,
                   event_time_offset_us,hash(item_id)%32 bucket from {history}
                   where event_time_offset_us < {cutoff}) to {path(tmp / "raw")}
                   (format parquet, partition_by(bucket))""")
        for bucket in range(32):
            source = path(tmp / "raw" / f"bucket={bucket}" / "*.parquet")
            dest = path(tmp / f"inventory_{bucket}.parquet")
            db.execute(f"""copy (select item_id, arg_max(struct_pack(m := microcat_id,
                       r := region_id, l := location_id),struct_pack(t := event_time_offset_us,
                       m := microcat_id,r := region_id,l := location_id)) meta
                       from {source} group by item_id) to {dest} (format parquet)""")
        past_inventory = f"select item_id,meta.m m,meta.r r,meta.l l from {path(tmp / 'inventory_*.parquet')}"
        write(
            "valid_history" if days == 1 else f"history_day_{days}",
            events(past_inventory, "h.event_time_offset_us < 0"),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("--validation-only", action="store_true")
    p.add_argument("--days", type=int, default=1)
    a = p.parse_args()
    prepare(a.data, a.cache, a.validation_only, a.days)
