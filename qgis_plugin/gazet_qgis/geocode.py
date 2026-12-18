"""gazet's natural-language geocoder in QGIS: a Python port of the browser demo's pipeline (web/src/pipeline.ts, db.ts).

    query -> plan model: place names -> fuzzy search on the place index -> plan model: JSON plan (constrained to
    the plan schema, IDs limited to the candidates) -> plan compiled to SQL (vendor/plan.py)
    -> geometry fetched for just the features the plan can touch -> DuckDB runs the SQL -> AOI layer

Data, downloaded on first use: the place index (10 MB: names, attributes, bbox, area, file and row of each feature,
no geometry) and the Natural Earth file (40 MB) from developmentseed/gazet-sql-data. Division geometry stays on
Overture's S3 bucket; DuckDB's httpfs reads only the row groups that hold the needed rows.
"""
from __future__ import annotations

import csv
import io
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .deps import download
from .vendor import plan as planlang
from .vendor.prompts import PLACES_SYSTEM_PROMPT, PLAN_SYSTEM_PROMPT, USER_PROMPT_TEMPLATE

RELEASE = "2026-11-18.0"
DATA_URL = f"https://huggingface.co/datasets/developmentseed/gazet-sql-data/resolve/main/web-demo/overture-{RELEASE}"
CANDIDATE_COLUMNS = ["source", "id", "name", "subtype", "country", "region", "admin_level"]
MAX_FEATURES = 20_000


def lit(s: Any) -> str:
    return "'" + str(s).replace("'", "''") + "'"


@dataclass
class Box:
    xmin: float
    ymin: float
    xmax: float
    ymax: float


def _union(boxes: list[Box]) -> Box | None:
    if not boxes:
        return None
    return Box(min(b.xmin for b in boxes), min(b.ymin for b in boxes), max(b.xmax for b in boxes), max(b.ymax for b in boxes))


def _intersect(a: Box, b: Box) -> Box | None:
    r = Box(max(a.xmin, b.xmin), max(a.ymin, b.ymin), min(a.xmax, b.xmax), min(a.ymax, b.ymax))
    return r if r.xmin <= r.xmax and r.ymin <= r.ymax else None


def _overlaps(b: Box) -> str:
    return f"bbox.xmin <= {b.xmax} AND bbox.xmax >= {b.xmin} AND bbox.ymin <= {b.ymax} AND bbox.ymax >= {b.ymin}"


# ── text the model reads and writes (web/src/format.ts = src/gazet/lm.py) ──────


def candidates_csv(rows: list[dict]) -> str:
    """The candidates table as pandas' to_csv wrote it in training (QUOTE_MINIMAL, missing values empty)."""
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(CANDIDATE_COLUMNS)
    for r in rows:
        w.writerow(["" if r.get(c) is None else r[c] for c in CANDIDATE_COLUMNS])
    return buf.getvalue().strip()


def plan_user_prompt(question: str, candidates: list[dict]) -> str:
    return USER_PROMPT_TEMPLATE.replace("{candidates_csv}", candidates_csv(candidates)).replace("{question}", question.strip())


def parse_places(raw: str, query: str) -> list[str]:
    s = raw.strip()
    if s.startswith("```"):
        s = s.split("```")[1].removeprefix("json").strip()
    try:
        data = json.loads(s)
        places = [p.get("place") for p in data.get("places", [])]
        if isinstance(data.get("places"), list) and all(isinstance(p, str) for p in places):
            return places
    except (ValueError, AttributeError, TypeError):
        pass
    return [query]


def per_source_limit(n_places: int) -> int:
    return 5 if n_places <= 1 else 4 if n_places <= 2 else 3


def merge_candidates(lists: list[list[dict]]) -> list[dict]:
    seen, out = set(), []
    for r in (r for lst in lists for r in lst):
        if (r["source"], r["id"]) not in seen:
            seen.add((r["source"], r["id"]))
            out.append(r)
    lvl = lambda r: r["admin_level"] if r.get("admin_level") is not None else float("inf")  # noqa: E731
    return sorted(out, key=lambda r: (-int(bool(r.get("is_substring_match"))), -(r.get("similarity") or 0), lvl(r)))


# ── the pipeline ──────────────────────────────────────────────────────────────


@dataclass
class GeoResult:
    query: str
    places: list[str]
    candidates: list[dict]
    plan: dict
    sql: str
    columns: list[str]  # attribute columns; each row ends with the geometry as WKB
    rows: list[tuple]
    timings: dict[str, float] = field(default_factory=dict)
    log: list[str] = field(default_factory=list)


class Geocoder:
    def __init__(self, con, base: Path, log: Callable[[str], None] = print):
        self.con = con
        self.log = log
        data = base / f"overture-{RELEASE}"
        data.mkdir(parents=True, exist_ok=True)
        for name in ("manifest.json", "index.parquet", "natural_earth.parquet"):
            if not (data / name).exists():
                self.log(f"Downloading {name} (one time)")
                download(f"{DATA_URL}/{name}", data / name, log)
        self.manifest = json.loads((data / "manifest.json").read_text())
        self.ne_path = str(data / "natural_earth.parquet")
        for stmt in ("INSTALL httpfs", "LOAD httpfs", "SET enable_http_metadata_cache = true",
                     "SET parquet_metadata_cache = true"):
            con.execute(stmt)
        con.execute(f"CREATE OR REPLACE TABLE gz_idx AS SELECT * FROM read_parquet({lit(data / 'index.parquet')})")

    def rows(self, sql: str) -> list[dict]:
        cur = self.con.execute(sql)
        cols = [d[0] for d in cur.description]
        return [dict(zip(cols, r)) for r in cur.fetchall()]

    def search(self, place: str, source: str, limit: int) -> list[dict]:
        """Fuzzy search on one source, as gazet.search.simple_fuzzy_search does (web/src/db.ts)."""
        q = f"lower(strip_accents({lit(place)}))"
        return self.rows(f"""
          WITH scored AS (
            SELECT *, list_max(list_transform(search_names, lambda s, i: {{
                'substring': contains(s.folded, {q}),
                'similarity': jaro_winkler_similarity(s.folded, {q}),
                'rank': -i,
                'name': s.name
              }})) AS best
            FROM gz_idx WHERE source = {lit(source)} AND len(search_names) > 0
          )
          SELECT source, id, name, subtype, country, region, admin_level, population, bbox,
                 best.name AS matched_name, best.similarity AS similarity, best.substring AS is_substring_match
          FROM scored
          ORDER BY best.substring DESC, best.similarity DESC, population DESC NULLS LAST, admin_level ASC, id
          LIMIT {int(limit)}""")

    def candidates(self, places: list[str]) -> list[dict]:
        limit = per_source_limit(len(places))
        return merge_candidates([self.search(p, s, limit) for p in places for s in ("divisions_area", "natural_earth")])

    def places(self, server, query: str) -> tuple[list[str], float]:
        a = server.chat(PLACES_SYSTEM_PROMPT, query)
        return parse_places(a.text, query), a.seconds

    def make_plan(self, server, query: str, candidates: list[dict]) -> tuple[dict, float]:
        a = server.chat(PLAN_SYSTEM_PROMPT, plan_user_prompt(query, candidates),
                        json_schema=planlang.plan_schema([c["id"] for c in candidates]))
        return planlang.parse_plan(a.text), a.seconds

    def run(self, server, query: str, candidates: list[dict] | None = None, plan: dict | None = None) -> GeoResult:
        """The whole pipeline. Pass `candidates` to skip place extraction and search (the user picked them), and
        `plan` to skip the plan model too (the user edited it)."""
        timings, places = {}, []
        if candidates is None:
            places, timings["places"] = self.places(server, query)
            t = time.monotonic()
            candidates = self.candidates(places)
            timings["search"] = time.monotonic() - t
            if not candidates:
                raise ValueError(f"No candidates found for {places}")
        if plan is None:
            plan, timings["plan"] = self.make_plan(server, query, candidates)
        sources = {c["id"]: c["source"] for c in candidates}
        sql = planlang.compile_plan(plan, sources)
        log: list[str] = []
        t = time.monotonic()
        need = self.resolve(plan, sources)
        self.fetch_geometry(need, log.append)
        timings["geometry"] = time.monotonic() - t
        t = time.monotonic()
        local = sql.replace("read_parquet('divisions_area')", "gz_divisions_area").replace(
            "read_parquet('natural_earth')", "gz_natural_earth")
        cur = self.con.cursor()
        types = {d[0]: d[1] for d in cur.execute(f"DESCRIBE SELECT * FROM ({local}) q").fetchall()}
        attrs = [c for c in types if c != "geometry"]
        # The compiled SQL returns GeoJSON text (gazet's API format); back to WKB for QGIS.
        geom = "geometry" if types["geometry"].startswith("GEOMETRY") else "ST_GeomFromGeoJSON(geometry)"
        sel = ", ".join([f'"{c}"' for c in attrs] + [f"ST_AsWKB({geom})"])
        rows = cur.execute(f"SELECT {sel} FROM ({local}) q").fetchall()
        timings["sql"] = time.monotonic() - t
        return GeoResult(query, places, candidates, plan, sql, attrs, rows, timings, log)

    # ── geometry for just the features a plan can touch (web/src/db.ts resolve + fetchGeometry) ──

    def resolve(self, plan: dict, sources: dict[str, str]) -> dict[str, set[str]]:
        need: dict[str, set[str]] = {"divisions_area": set(), "natural_earth": set()}

        def box_of(ids: list[str]) -> Box | None:
            if not ids:
                return None
            r = self.rows("SELECT min(bbox.xmin) xmin, min(bbox.ymin) ymin, max(bbox.xmax) xmax, max(bbox.ymax) ymax "
                          f"FROM gz_idx WHERE id IN ({', '.join(map(lit, ids))})")[0]
            return Box(**r) if r["xmin"] is not None else None

        def walk(e: dict) -> Box | None:
            kind = planlang.op_of(e)
            if kind == "ids":
                ids = e["ids"] if isinstance(e["ids"], list) else [e["ids"]]
                for i in ids:
                    need[planlang._source_of_id(i, sources)].add(i)
                return box_of(ids)
            if kind == "find":
                source = planlang.SOURCES[e["find"]]
                conds = [f"source = {lit(source)}"]
                for k in ("subtype", "country"):
                    if e.get(k):
                        vals = e[k] if isinstance(e[k], list) else [e[k]]
                        conds.append(f"{k} IN ({', '.join(map(lit, vals))})")
                for k in ("is_land", "is_territorial"):
                    if k in e:
                        conds.append(f"{k} = {'TRUE' if e[k] else 'FALSE'}")
                spatial = False
                for p in planlang.PREDICATES:
                    subs = e.get(p, [])
                    for sub in subs if isinstance(subs, list) else [subs]:
                        box = walk(sub)
                        if p == "not_intersects":
                            continue
                        spatial = True
                        if not box:
                            return None
                        conds.append(_overlaps(box))
                top = "largest" if "largest" in e else "smallest" if "smallest" in e else None
                where = " AND ".join(conds)
                sql = f"SELECT id, bbox FROM gz_idx WHERE {where}"
                if top and not spatial:
                    order = "DESC" if top == "largest" else "ASC"
                    part = f"PARTITION BY {e['per']} " if e.get("per") else ""
                    sql = (f"SELECT id, bbox FROM (SELECT id, bbox, ROW_NUMBER() OVER ({part}ORDER BY area {order}) rn "
                           f"FROM gz_idx WHERE {where}) WHERE rn <= {max(1, int(e[top]))}")
                found = self.rows(sql)
                if len(found) + len(need[source]) > MAX_FEATURES:
                    raise ValueError(f"This query needs geometry for {len(found):,} features (limit {MAX_FEATURES:,}). "
                                     "Try a smaller area.")
                for f in found:
                    need[source].add(f["id"])
                return _union([Box(**f["bbox"]) for f in found])
            if kind == "buffer":
                box = walk(e["buffer"])
                d = abs(e["m"]) / float(planlang.DEG_PER_M)
                return box and Box(box.xmin - d, box.ymin - d, box.xmax + d, box.ymax + d)
            if kind in ("union", "half"):
                return walk(e[kind])
            a, b = walk(e[kind][0]), walk(e[kind][1])
            if kind == "difference":
                return a
            return _intersect(a, b) if a and b else None

        walk(plan)
        return need

    def fetch_geometry(self, need: dict[str, set[str]], log: Callable[[str], None]) -> None:
        """Tables gz_divisions_area and gz_natural_earth with the plan's features, in the columns the compiled SQL
        reads. Divisions: only the rows the index points at, read from Overture's S3 by file and row number."""
        ids = lambda src: ", ".join(map(lit, need[src])) or "NULL"  # noqa: E731
        located = self.rows(f"SELECT file, list(\"row\") AS rows, count(*) n FROM gz_idx "
                            f"WHERE source = 'divisions_area' AND id IN ({ids('divisions_area')}) GROUP BY file")
        parts = []
        for r in located:
            url = self.manifest["division_area"][r["file"]]
            t = time.monotonic()
            self.con.execute(
                f"CREATE OR REPLACE TABLE gz_fetch_{r['file']} AS SELECT id, geometry FROM "
                f"read_parquet({lit(url)}, file_row_number = true) "
                f"WHERE file_row_number IN ({', '.join(map(str, r['rows']))})")
            log(f"read {r['n']} division geometries from Overture file {r['file']} in {time.monotonic() - t:.1f} s")
            parts.append(f"SELECT * FROM gz_fetch_{r['file']}")
        fetched = " UNION ALL ".join(parts) or "SELECT NULL::VARCHAR AS id, NULL::GEOMETRY AS geometry WHERE false"
        self.con.execute(f"""CREATE OR REPLACE TABLE gz_divisions_area AS
            SELECT i.id, {{'primary': i.primary_name}} AS names, i.subtype, i.country, i.region, i.is_land,
                   i.is_territorial, f.geometry::GEOMETRY AS geometry
            FROM ({fetched}) f JOIN gz_idx i ON i.source = 'divisions_area' AND i.id = f.id""")
        self.con.execute(f"""CREATE OR REPLACE TABLE gz_natural_earth AS
            SELECT id, names, subtype, country, region, is_land, is_territorial, geometry::GEOMETRY AS geometry
            FROM read_parquet({lit(self.ne_path)}) WHERE id IN ({ids('natural_earth')})""")
        for r in located:
            self.con.execute(f"DROP TABLE gz_fetch_{r['file']}")
