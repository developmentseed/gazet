"""Headless QGIS spike: layers -> plugin export -> DuckDB -> SQL model -> layer / selection.

    python3 qgis_plugin/scripts/sql_spike.py      # after make_testdata.py; Debian python3 with python3-qgis
"""
import os
import sys
import time
from pathlib import Path

os.environ["QT_QPA_PLATFORM"] = "offscreen"
sys.path.insert(0, str(Path.home() / "repos/gazet-qgis/qgis_plugin"))
from qgis.core import QgsApplication, QgsVectorLayer  # noqa: E402

app = QgsApplication([], False)
app.initQgis()

from gazet_qgis import deps, qgis_io, runtime, sqlmode  # noqa: E402

B = Path.home() / ".cache/gazet-qgis"
duckdb = deps.ensure_duckdb(B)
con = duckdb.connect(config={"memory_limit": "1GB", "threads": 2})
con.execute("LOAD spatial")
con.execute("SET geometry_always_xy = true")
eng = sqlmode.SqlEngine(con)
T = B / "testdata"
layers = {n: QgsVectorLayer(str(T / f"{n}.gpkg"), n.replace("_", " ").title(), "ogr")
          for n in ["countries", "power_plants", "uk_districts_bng", "rivers"]}
tables = {}
for n, lyr in layers.items():
    assert lyr.isValid(), n
    t0 = time.monotonic()
    path = qgis_io.export_layer(lyr, B / "layers")
    t = eng.register(str(path), lyr.id(), lyr.name(), lyr.crs().authid(), lyr.crs().isGeographic())
    tables[n] = t.name
    print(f"{n}: {lyr.featureCount()} features, {lyr.crs().authid()}, registered as {t.name} in {time.monotonic() - t0:.1f} s")
print(eng.cards[tables["uk_districts_bng"]][:600])

QUESTIONS = [
    (["countries", "power_plants"], "Total solar capacity in MW per country in Africa"),
    (["uk_districts_bng"], "The 5 largest districts by area in square kilometres"),
    (["countries", "rivers"], "Countries crossed by the Danube"),
    (["countries"], "Shapes of the countries that border Germany"),
]
rt = runtime.Runtime(B)
try:
    s = rt.server(os.environ.get("MODEL", "rl2-v3-q3-06b"))
    for names, q in QUESTIONS:
        ts = [tables[n] for n in names]
        try:
            r = eng.ask(s, ts, q)
        except sqlmode.QueryFailed as e:
            print("FAILED", q, [(st.kind, st.text[:200]) for st in e.steps if st.kind != "prompt"])
            continue
        print("\nQ:", q)
        for st in r.steps:
            if st.kind != "prompt":
                print(f"  {st.kind} ({st.seconds:.1f} s): {st.text[:400]}")
        lyr = qgis_io.result_layer(q[:40], r.columns, r.rows, r.geom_col, r.crs)
        print("  layer:", lyr.isValid(), lyr.featureCount(), lyr.crs().authid(), [f.name() for f in lyr.fields()],
              "geometry" if r.geom_col else "no geometry", [[str(a)[:30] for a in list(f.attributes())[:3]] + [f.geometry().asWkt(1)[:40]] for f in list(lyr.getFeatures())[:3]])
        if names[0] == "countries":
            try:
                fids = eng.matching_fids(r.sql, tables["countries"])
            except ValueError as e:
                print("  no selection:", e)
                continue
            layers["countries"].selectByIds(fids)
            print("  selection in countries:", layers["countries"].selectedFeatureCount(),
                  [f["name"] for f in layers["countries"].selectedFeatures()][:8])
finally:
    rt.stop()
    con.close()
    del layers
    app.exitQgis()
    print("clean exit")
