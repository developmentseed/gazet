# Gazet for QGIS (spike)

A QGIS plugin that runs gazet's small models locally, in a "zap" style: one prompt, every decision shown, every
result a new layer, undo. No chat and no agent; the parts are plain functions, so an orchestrator can call them later.

- **Find an area**: `plan-v5-smol135` (135M, 145 MB) turns "regions of Peru that touch the Pacific Ocean" into an
  AOI layer. It is a Python port of the browser demo (`web/`): place extraction, fuzzy search on the 10 MB place
  index, a JSON plan constrained to the plan language and the candidates, compiled to SQL by `src/gazet/plan.py`,
  geometry read from Overture's S3 for just the rows the plan can touch. The candidate table lets you untick wrong
  places and run again.
- **Query layers**: `rl2-v3-q3-06b` (Qwen3-0.6B, 640 MB, or q4_k_m 400 MB) writes DuckDB spatial SQL over the
  layers you tick. Schema cards, value hints and the repair prompt are gazet's own code (`vendor/`, checked by
  `tests/test_vendor.py`). The SQL is shown and can be edited. Results become a memory layer (GeoJSON text from
  the model becomes geometry), or a **selection** in a layer, matched by geometry or by shared columns such as
  `name`, so the features can then be edited with normal QGIS tools. Read-only: the same guard as the demo.

| Find an area | Query layers |
|---|---|
| ![Dock, geocoder](docs/dock_geocode.png) | ![Dock, SQL](docs/dock_sql.png) |
| ![Regions of Peru that touch the Pacific Ocean](docs/map_geocode.png) | ![Countries crossed by the Danube, selected](docs/map_sql_selection.png) |

Screenshots from `scripts/screenshots.py` (offscreen QGIS, models on a laptop CPU).

Linux and macOS. Everything is downloaded on first use into `<QGIS profile>/gazet/`:

| What | Size | From |
|---|---|---|
| DuckDB 2.0.0 wheel | ~20 MB | PyPI, unpacked without pip (Debian's QGIS Python has no pip) |
| llama.cpp b11935 `llama-server` | ~30 MB | GitHub release (the build gazet's GGUFs were checked with) |
| models | 145 MB + 640 MB | `developmentseed/gazet-models` |
| place index, Natural Earth | 10 MB + 40 MB | `developmentseed/gazet-sql-data/web-demo/overture-2026-11-18.0/` |
| DuckDB `spatial`, `httpfs` | | extensions.duckdb.org |

## Install (development)

```bash
ln -s "$PWD/qgis_plugin/gazet_qgis" ~/.local/share/QGIS/QGIS3/profiles/default/python/plugins/gazet_qgis
# macOS: ~/Library/Application Support/QGIS/QGIS3/profiles/default/python/plugins/
```

Then enable "Gazet" in Plugins > Manage and Install Plugins. `GAZET_LLAMA_SERVER=/path/to/llama-server` uses your
own binary.

## Spike results (2026-12-18, Debian 13 arm64, QGIS 3.40.6, Python 3.13, 8-core laptop CPU)

Tests: `scripts/make_testdata.py` (four lake tables as GeoPackages), `scripts/sql_spike.py` (headless QGIS: layers to
model to layer and selection), `scripts/ui_spike.py` (the dock offscreen with a mock iface, one request per mode, undo,
unload; writes screenshots), `scripts/features_spike.py` (plan editing, selection undo, warnings, Processing).

| Check | Result |
|---|---|
| DuckDB without pip | wheel from PyPI unpacked into the profile; cp312 abi3 wheel covers Python 3.12+ |
| llama-server download, start, stop | works; one process per model on 127.0.0.1, stopped on unload |
| Geocoder | "Loja, Ecuador", "regions of Peru that touch the Pacific Ocean": right. "10 km buffer around Odisha": search ranks Odisha first, but the model picks *Oishida* (JP) and an "intersects the buffer" plan. Prompt checked against training (`admin_level` as integer, like the training data): a model miss. Places 1.7 s, plan 2.6 s, Overture geometry 3-7 s |
| SQL | 4 of 4 test questions right through real layers (solar MW per African country; 5 largest BNG districts in km², on EPSG:27700; countries crossed by the Danube; shapes of Germany's neighbours). 1-5 s per query, 34 s for the first (cold prompt cache, long cards). One earlier run used `ST_Area_Spheroid` on BNG coordinates (NaN): the projected-CRS weakness of the model |
| Selection | "countries crossed by the Danube" selected 7 countries, matched by `name` |
| Through the dock (QgsTask) | geocode 13 s and SQL 8 s including model start; undo removes both; clean unload |

Found and fixed during the spike:

- Layers declare LineString but hold MultiLineStrings: export writes multi types (FlatGeobuf/GPKG refused them).
- One NULL geometry made DuckDB's FlatGeobuf reader fail ("Skipping beyond end of binary data"): export is GeoPackage.
- `fid` / `ogc_fid` row ids leaked into the schema cards (training tables never have them): dropped.
- DuckDB 2.0 refuses GDAL writes with a CRS unless `geometry_always_xy` is set; the plugin sets it on every cursor.
- Temp tables are per connection in DuckDB, so cursors did not see them: plain tables.
- Do not put the plugin data in `/tmp` (RAM-backed on many machines): it lives in the QGIS profile.

Added after the first spike (`scripts/features_spike.py`):

| Check | Result |
|---|---|
| Plan editing | the model's Odisha plan replaced by hand with `{"buffer": {"ids": [<Odisha>]}, "m": 10000}`: right shape in 5.9 s, no model call |
| Selection undo | restores the selection from before the request |
| Result warnings | all-NaN number columns (spheroid functions on a projected layer) and empty results get a "Check this" note; empty results add no layer |
| Processing | `gazet:geocodeaoi` ("the part of Ecuador in the Amazon basin": 1 feature, 15 s) and `gazet:texttosql` (Rhine countries as polygons, 14 s; the model found 2 of the 6, a model or data miss) |
| Help text | one line per mode with a "More" toggle |

Processing use, from the Python console or a script:

```python
processing.run("gazet:geocodeaoi", {"QUERY": "10 km buffer around Odisha", "OUTPUT": "memory:"})
processing.run("gazet:texttosql", {"LAYERS": [layer], "QUESTION": "...", "OUTPUT": "memory:"})  # SQL_IN runs given SQL
```

## Next

- Cache layer exports per layer (now: re-exported when the feature count, extent, filter or edit state changes).
- Test on macOS (Gatekeeper quarantine is cleared after the llama.cpp download, untested) and on x86_64.
- The place index is tied to Overture 2026-11-18.0; read the release from a manifest on the Hub instead.
