"""Reference results for the SQL tab's DuckDB-WASM compatibility check (tests/e2e.mjs sqlcompat).

Runs reference SQL in Python DuckDB on harness.con() (the views the model was trained and scored on) and writes the
first 2,000 rows of each, every value cast to VARCHAR, to tests/fixtures/sql_compat.json. The browser runs the same
wrapped query on each DuckDB-WASM build and compares (3 significant figures, rows and columns unordered, as
consistency.compare_results does).

Queries: all of dev/dev_v3.jsonl, 60 of gold/gold_v1.jsonl and 40 of gold/gold_v2.jsonl (seed 0).
Also writes tests/fixtures/sql_errors.json: broken queries (the mistakes repair.py trains on) with Python's error in
the harness.exec_one shape, which the page must reproduce for the repair retry (`--errors`: only this part).

    dataset/generative/.venv/bin/python web/scripts/sql_compat.py [GEN_DIR] [--errors]

GEN_DIR is a dataset/generative checkout of branch feat/data-v3 with lake/ built (default: this repo's).
"""

import json
import multiprocessing as mp
import random
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
GEN = Path(ARGS[0]) if ARGS else REPO / "dataset/generative"
OUT = REPO / "web/tests/fixtures/sql_compat.json"
LIMIT, RSS_MB, SECONDS = 2000, 1500, 120


def wrap(sql):
    return f"SELECT CAST(COLUMNS(*) AS VARCHAR) FROM (\n{sql}\n) q"


def worker(conn):
    sys.path.insert(0, str(GEN))
    import harness

    c = harness.con()
    c.execute("SET threads=2")
    c.execute("SET memory_limit='1GB'")
    while True:
        sql = conn.recv()
        try:
            cur = c.execute(wrap(sql))
            rows = cur.fetchmany(LIMIT)
            conn.send(dict(rows=[list(r) for r in rows], ncols=len(cur.description)))
        except Exception as e:
            conn.send(dict(error=f"{type(e).__name__}: {str(e).splitlines()[0][:200]}"))


def rss_mb(pid):
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024
    except OSError:
        pass
    return 0


# The kinds of mistakes repair.py corrupts queries with, each on a lake table.
ERROR_PROBES = [
    ("countries", "SELECT nme FROM countries"),
    ("countries", "SELECT name FROM countrie"),
    ("countries", "SELECT name FORM countries"),
    ("airports", "SELECT ST_DistanceSphere(a.geometry, b.geometry) FROM airports a, airports b LIMIT 1"),
    ("airports", "SELECT ST_Transform(geometry, 4326, 3857) FROM airports LIMIT 1"),
    ("airports", "SELECT ST_Distance_Spheroid(geometry, ST_Point(0, 0)) FROM airports LIMIT 1"),
    ("countries", "SELECT list_transform([1, 2], x -> x + 1)"),
    ("countries", 'SELECT name FROM countries WHERE continent = "Africa"'),
    ("countries", "SELECT continent, name, count(*) FROM countries GROUP BY continent"),
    ("us_counties", "SELECT ST_Area_Spheroid(geom) FROM us_counties LIMIT 1"),
    ("sg_parks", "SELECT ST_Intersects(geometry, ST_GeomFromText('POINT(1 2)', 4326)) FROM sg_parks"),
    ("countries", "SELECT ST_Buffer(geometry::GEOGRAPHY, 10) FROM countries LIMIT 1"),
]


def errors():
    sys.path.insert(0, str(GEN))
    import harness

    c = harness.con()
    out = []
    for table, sql in ERROR_PROBES:
        try:
            c.execute(sql).fetchall()
            err = None
        except Exception as e:
            err = f"{type(e).__name__}: {str(e).splitlines()[0][:200]}"
        out.append(dict(tables=[table], sql=sql, error=err))
        print(err)
    path = REPO / "web/tests/fixtures/sql_errors.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1))


def main():
    import duckdb

    errors()
    if "--errors" in sys.argv:
        return

    pairs = [dict(r, set="dev_v3") for r in map(json.loads, (GEN / "dev/dev_v3.jsonl").open())]
    for name, n in (("gold_v1", 60), ("gold_v2", 40)):
        rows = [json.loads(line) for line in (GEN / f"gold/{name}.jsonl").open()]
        pairs += [dict(r, set=name) for r in random.Random(0).sample(rows, n)]
    proc = parent = None
    out = []
    for i, p in enumerate(pairs):
        if proc is None or not proc.is_alive():
            parent, child = mp.Pipe()
            proc = mp.Process(target=worker, args=(child,), daemon=True)
            proc.start()
        parent.send(p["sql"])
        t0, res = time.time(), None
        while res is None:
            if parent.poll(0.2):
                res = parent.recv()
            elif rss_mb(proc.pid) > RSS_MB or time.time() - t0 > SECONDS:
                proc.kill()
                proc.join()
                proc = None
                res = dict(error="killed (memory or time)")
        out.append(dict(id=p["id"], set=p["set"], tables=p["tables"], sql=p["sql"], ref=res))
        print(f"{i + 1}/{len(pairs)} {p['id']} {'ERR ' + res['error'][:80] if 'error' in res else len(res['rows'])}", flush=True)
    OUT.write_text(json.dumps(dict(duckdb=duckdb.__version__, pairs=out), ensure_ascii=False))
    print(f"{len(out)} pairs, {sum('error' in o['ref'] for o in out)} reference errors, "
          f"{OUT.stat().st_size / 1e6:.1f} MB -> {OUT}")


if __name__ == "__main__":
    main()
