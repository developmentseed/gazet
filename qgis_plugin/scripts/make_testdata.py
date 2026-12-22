"""Test layers for the spikes: four lake tables as GeoPackages in ~/.cache/gazet-qgis/testdata.

    python3 -I qgis_plugin/scripts/make_testdata.py LAKE_DIR   # LAKE_DIR holds the lake parquet files (gazet-sql-data/lake)
"""
import sys
from pathlib import Path

base = Path.home() / ".cache/gazet-qgis"
sys.path.insert(0, str(base / "duckdb-2.0.0"))  # installed by the plugin (deps.ensure_duckdb)
import duckdb  # noqa: E402

lake, out = Path(sys.argv[1]), base / "testdata"
out.mkdir(parents=True, exist_ok=True)
c = duckdb.connect(config={"memory_limit": "1GB", "threads": 2})
c.execute("LOAD spatial")
c.execute("SET geometry_always_xy = true")  # DuckDB 2.0 refuses GDAL writes with a CRS without it
for t in ["countries", "power_plants", "uk_districts_bng", "rivers"]:
    c.execute(f"COPY (SELECT * FROM '{lake / t}.parquet') TO '{out / t}.gpkg' (FORMAT GDAL, DRIVER 'GPKG')")
    print(out / f"{t}.gpkg")
