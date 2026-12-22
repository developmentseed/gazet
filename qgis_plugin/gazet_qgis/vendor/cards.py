"""Schema cards and CRS helpers copied from dataset/generative/harness.py (see tests).

TABLE_DOCS is filled by the plugin with one line per QGIS layer."""
import re

TABLE_DOCS = {}
LONLAT_CRS = ("EPSG:4326", "OGC:CRS84", "EPSG:4979")


def _projected(geometry_type):
    """True for a GEOMETRY('<crs>') type whose CRS is not a lon/lat one (us_counties, fr_departements, *_bng, *_utm)."""
    m = re.search(r"GEOMETRY\('([^']+)'\)", geometry_type)
    return bool(m) and m.group(1) not in LONLAT_CRS



def _short(v, n=60):
    s = str(v)
    return s if len(s) <= n else s[: n - 3] + "..."



def schema_card(c, table):
    """Compact, model-readable description of one table, derived from the data."""
    n = c.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
    lines = [f"TABLE {table}  -- {TABLE_DOCS[table]} rows={n}"]
    for name, typ, *_ in c.execute(f"DESCRIBE {table}").fetchall():
        hint = ""
        if typ.startswith("GEOMETRY"):
            gt = c.execute(f'SELECT list(DISTINCT ST_GeometryType("{name}")::VARCHAR ORDER BY ST_GeometryType("{name}")::VARCHAR) FROM {table}').fetchone()[0]
            ext = c.execute(f'SELECT [round(ST_XMin(e),3), round(ST_YMin(e),3), round(ST_XMax(e),3), round(ST_YMax(e),3)] FROM (SELECT ST_Extent_Agg("{name}") e FROM {table})').fetchone()[0]
            hint = f"types={gt} extent={_short(ext, 90)}"
        elif typ.startswith(("STRUCT", "MAP")) or typ.endswith("[]"):
            ex = c.execute(f'SELECT "{name}" FROM {table} WHERE "{name}" IS NOT NULL LIMIT 1').fetchone()
            hint = f"example={_short(ex[0] if ex else None, 160)}"
            typ = _short(typ, 600)
        elif typ in ("VARCHAR",):
            top = c.execute(
                f'SELECT "{name}", count(*) k FROM {table} WHERE "{name}" IS NOT NULL '
                f"GROUP BY 1 ORDER BY k DESC, 1 LIMIT 6"  # tie-break so the card is the same on every run
            ).fetchall()
            distinct = c.execute(f'SELECT approx_count_distinct("{name}") FROM {table}').fetchone()[0]
            if distinct > 0.5 * n:  # id-like / free text: a couple of examples is enough
                hint = f"distinct~{distinct} e.g. {[_short(t[0], 40) for t in top[:2]]}"
            else:
                hint = f"distinct~{distinct} top={[_short(t[0], 30) for t in top]}"
        elif typ in ("BIGINT", "INTEGER", "DOUBLE", "FLOAT", "DECIMAL", "TIMESTAMP", "TIMESTAMP_NS") or typ.startswith("DECIMAL"):
            lo, hi = c.execute(f'SELECT min("{name}"), max("{name}") FROM {table}').fetchone()
            hint = f"range=[{lo}, {hi}]"
        elif typ == "BOOLEAN":
            hint = "true/false"
        lines.append(f"  {name} {typ}  -- {hint}")
    return "\n".join(lines)
