"""Text to SQL over the user's layers: layers as DuckDB tables, schema cards in the training format, the SQL model,
DuckDB's error back to the model for a repair (as gazet's demo does), and read-only execution.

No QGIS imports: qgis_io.py turns layers into files and results into layers.
"""
from __future__ import annotations

import re
import threading
import time
from dataclasses import dataclass, field
from typing import Callable

from .vendor import cards, hints, student

QUERY_SECONDS = 60
MAX_ROWS = 100_000
REPAIR_TRIES = 2  # repair pairs fix one error each; a query can have two
# Over this many rows, cards and hints are built from a sample (as the demo does for remote files).
CARD_SAMPLE = 200_000
BLOCKED = re.compile(
    r"\b(COPY|ATTACH|DETACH|INSTALL|LOAD|PRAGMA|SET|RESET|CREATE|DROP|ALTER|INSERT|UPDATE|DELETE|EXPORT|IMPORT|"
    r"CALL|read_\w+|glob|getenv|ST_Read)\b",
    re.IGNORECASE,
)


def safe_name(name: str, taken: set[str]) -> str:
    n = re.sub(r"[^a-z0-9_]+", "_", name.lower()).strip("_") or "layer"
    if n[0].isdigit():
        n = "t_" + n
    base, i = n, 2
    while n in taken:
        n, i = f"{base}_{i}", i + 1
    return n


def snake(col: str) -> str:
    return re.sub(r"[^a-z0-9_]+", "_", col.lower()).strip("_") or "col"


@dataclass
class Table:
    name: str  # DuckDB name the model sees
    layer_id: str
    layer_name: str
    crs: str  # authid, e.g. EPSG:4326
    geographic: bool
    columns: dict[str, str] = field(default_factory=dict)  # model column -> layer field
    geom_col: str | None = None


@dataclass
class Step:
    kind: str  # prompt, sql, error, repair, result
    text: str
    seconds: float = 0.0


@dataclass
class Result:
    sql: str
    columns: list[tuple[str, str]]  # (name, DuckDB type), geometry columns as WKB
    rows: list[tuple]
    geom_col: str | None
    crs: str | None
    steps: list[Step]
    truncated: bool = False


class SqlEngine:
    def __init__(self, con):
        self.con = con
        self.tables: dict[str, Table] = {}
        self.cards: dict[str, str] = {}

    def register(self, path: str, layer_id: str, layer_name: str, crs: str, geographic: bool) -> Table:
        """Register an exported layer file (GeoPackage with a qgis_fid field) as `<name>` for the model and
        `<name>__src` (with qgis_fid) for selections."""
        for t in list(self.tables.values()):
            if t.layer_id == layer_id:
                self.drop(t.name)
        name = safe_name(layer_name, set(self.tables))
        p = path.replace("'", "''")
        self.con.execute(f'CREATE OR REPLACE TABLE "{name}__raw" AS SELECT * FROM ST_Read(\'{p}\')')
        t = Table(name, layer_id, layer_name, crs, geographic)
        items, seen = [], set()
        for col, typ, *_ in self.con.execute(f'DESCRIBE "{name}__raw"').fetchall():
            if col in ("qgis_fid", "ogc_fid", "fid"):  # row ids of the file formats, not data
                continue
            if typ.startswith("GEOMETRY"):
                new = "geom" if "geom" not in seen else "geom_2"
                # lon/lat as EPSG:4326 like the training tables, so joins across layers work; projected CRS kept,
                # which the v3 training data covers (GEOMETRY('EPSG:27700') and the like).
                label = "EPSG:4326" if geographic else crs
                items.append(f'"{col}"::GEOMETRY::GEOMETRY(\'{label}\') AS "{new}"')
                t.geom_col = t.geom_col or new
            else:
                new = snake(col)
                while new in seen:
                    new += "_"
                items.append(f'"{col}" AS "{new}"')
                t.columns[new] = col
            seen.add(new)
        sel = ", ".join(items)
        self.con.execute(f'CREATE OR REPLACE TABLE "{name}__src" AS SELECT qgis_fid, {sel} FROM "{name}__raw"')
        self.con.execute(f'DROP TABLE "{name}__raw"')
        self.con.execute(f'CREATE OR REPLACE VIEW "{name}" AS SELECT * EXCLUDE (qgis_fid) FROM "{name}__src"')
        n = self.con.execute(f'SELECT count(*) FROM "{name}"').fetchone()[0]
        cards.TABLE_DOCS[name] = f"QGIS layer {layer_name}."
        hints._INDEX.pop(name, None)
        if n > CARD_SAMPLE:
            sample = f"{name}__sample"
            self.con.execute(f'CREATE OR REPLACE TABLE "{sample}" AS SELECT * FROM "{name}" USING SAMPLE {CARD_SAMPLE} ROWS')
            cards.TABLE_DOCS[sample] = cards.TABLE_DOCS[name]
            card = cards.schema_card(self.con, sample)
            card = card.replace(f"TABLE {sample}  --", f"TABLE {name}  --", 1).replace(
                f"rows={CARD_SAMPLE}", f"rows={n} (value lists from a sample of {CARD_SAMPLE})", 1)
            hints._INDEX[name] = hints.TableIndex(self.con, sample)
        else:
            card = cards.schema_card(self.con, name)
        self.cards[name] = card
        self.tables[name] = t
        return t

    def drop(self, name: str) -> None:
        for suffix, kind in (("", "VIEW"), ("__src", "TABLE"), ("__sample", "TABLE")):
            self.con.execute(f'DROP {kind} IF EXISTS "{name}{suffix}"')
        self.tables.pop(name, None)
        self.cards.pop(name, None)
        hints._INDEX.pop(name, None)

    def prompt(self, tables: list[str], question: str, use_hints: bool = True) -> str:
        h = hints.value_hints(self.con, tables, question) if use_hints else None
        return student.user_prompt(self.cards, tables, question, h)

    def ask(self, server, tables: list[str], question: str, use_hints: bool = True,
            on_step: Callable[[str, str], None] | None = None) -> Result:
        """Write SQL with the model and run it, repairing up to REPAIR_TRIES times on a DuckDB error.
        `on_step(kind, text)` reports each step as it happens (kinds: sql, error, repair, result)."""
        step = on_step or (lambda kind, text: None)
        prompt = self.prompt(tables, question, use_hints)
        steps = [Step("prompt", prompt)]
        a = server.chat(student.SYSTEM_MINIMAL, prompt)
        sql = clean_sql(a.text)
        steps.append(Step("sql", sql, a.seconds))
        step("sql", sql)
        for attempt in range(1 + REPAIR_TRIES):
            try:
                t = time.monotonic()
                res = self.run(sql)
                res.steps = steps + [Step("result", f"{len(res.rows)} rows", time.monotonic() - t)]
                return res
            except Exception as e:
                err = repair_error(e)
                steps.append(Step("error", str(e).splitlines()[0][:300]))
                if err is None or attempt == REPAIR_TRIES:
                    raise QueryFailed(sql, steps) from e
                step("error", str(e).splitlines()[0][:200])
                a = server.chat(student.SYSTEM_MINIMAL, student.repair_prompt(prompt, sql, err))
                sql = clean_sql(a.text)
                steps.append(Step("repair", sql, a.seconds))
                step("repair", sql)
        raise AssertionError("unreachable")

    def run(self, sql: str) -> Result:
        if not re.match(r"^\s*(WITH|SELECT|FROM)\b", sql, re.IGNORECASE) or ";" in sql or BLOCKED.search(sql):
            raise ValueError("only a single read-only SELECT is run")
        cur = self.con.cursor()
        cur.execute("SET geometry_always_xy = true")
        cols = [(n, t) for n, t, *_ in cur.execute(f"DESCRIBE SELECT * FROM ({sql}) q").fetchall()]
        geo = [n for n, t in cols if t.startswith("GEOMETRY")]
        # The model returns shapes as ST_AsGeoJSON text (as trained); turn such columns back into geometry.
        geojson = []
        for n, t in cols:
            if t in ("VARCHAR", "JSON") and n not in geo:
                v = cur.execute(f'SELECT "{n}"::VARCHAR FROM ({sql}) q WHERE "{n}" IS NOT NULL LIMIT 1').fetchone()
                if v and v[0].lstrip().startswith('{"type"'):
                    geojson.append(n)
        geo += geojson
        cols = [(n, "GEOMETRY" if n in geojson else t) for n, t in cols]
        sel = ", ".join(
            f'ST_AsWKB(ST_GeomFromGeoJSON("{n}")) AS "{n}"' if n in geojson
            else f'ST_AsWKB("{n}") AS "{n}"' if n in geo else f'"{n}"' for n, _ in cols)
        timer = threading.Timer(QUERY_SECONDS, cur.interrupt)
        timer.start()
        try:
            rows = cur.execute(f"SELECT {sel} FROM ({sql}) q LIMIT {MAX_ROWS + 1}").fetchall()
        finally:
            timer.cancel()
        geom_col = geo[0] if geo else None
        crs = None
        if geom_col:
            typ = dict(cols)[geom_col]
            m = re.search(r"GEOMETRY\('([^']+)'\)", typ)
            crs = m.group(1) if m else None
        return Result(sql, cols, rows[:MAX_ROWS], geom_col, crs, [], truncated=len(rows) > MAX_ROWS)

    def matching_fids(self, sql: str, table: str) -> list[int]:
        """Features of `table` whose geometry is returned unchanged by `sql`: how a query becomes a selection."""
        t = self.tables[table]
        if not t.geom_col:
            raise ValueError(f"{table} has no geometry")
        cols = [(n, ty) for n, ty, *_ in self.con.execute(f"DESCRIBE SELECT * FROM ({sql}) q").fetchall()]
        geo = [n for n, ty in cols if ty.startswith("GEOMETRY")]
        if geo:  # the query returns the layer's own geometry: match on it
            g = geo[0]
            return [r[0] for r in self.con.execute(
                f'SELECT DISTINCT s.qgis_fid FROM "{table}__src" s JOIN (SELECT ST_AsWKB("{g}") AS w FROM ({sql}) q) r '
                f'ON ST_AsWKB(s."{t.geom_col}") = r.w ORDER BY 1').fetchall()]
        # No geometry: match on the result columns the layer also has, with the same type (name, code, ...).
        src = {n: ty for n, ty, *_ in self.con.execute(f'DESCRIBE "{table}"').fetchall()}
        keys = [n for n, ty in cols if src.get(n) == ty]
        if not keys:
            raise ValueError(f"the result has no geometry and no column of {table} to match the features by")
        on = " AND ".join(f's."{k}" IS NOT DISTINCT FROM r."{k}"' for k in keys)
        return [r[0] for r in self.con.execute(
            f'SELECT DISTINCT s.qgis_fid FROM "{table}__src" s JOIN ({sql}) r ON {on} ORDER BY 1').fetchall()]


class QueryFailed(Exception):
    def __init__(self, sql: str, steps: list[Step]):
        super().__init__(steps[-1].text if steps else "query failed")
        self.sql = sql
        self.steps = steps


def clean_sql(text: str) -> str:
    m = re.search(r"```(?:sql)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    return (m.group(1) if m else text).strip().rstrip(";").strip()


def repair_error(e: Exception) -> str | None:
    """DuckDB's error as the repair training pairs show it ('Type: first line'), or None when a retry cannot help:
    the read-only guard and timeouts, which repair.py never trained on."""
    if isinstance(e, ValueError) or "INTERRUPT" in type(e).__name__.upper():
        return None
    return f"{type(e).__name__}: {str(e).splitlines()[0][:200]}"
