# Gazet for QGIS (spike)

A QGIS plugin that runs gazet's small models locally, in a "zap" style: one prompt, then the model's decisions appear
step by step while it works, and the result is a new layer or a selection. Undo takes it back. Nothing to tune and
nothing to edit: when the model cannot do a request, doing it by hand in QGIS is the better path. No chat and no
agent yet; both modes are plain functions and Processing algorithms, so an orchestrator can call them later.

![Demo: find an area, then query layers](docs/demo.gif)

- **Find an area**: "regions of Peru that touch the Pacific Ocean" becomes an AOI layer. A Python port of the
  browser demo (`web/`) with its defaults: place extraction, fuzzy search on the 10 MB place index, a JSON plan
  constrained to the plan language and the candidates, compiled to SQL by `src/gazet/plan.py`, geometry read from
  Overture's S3 for just the rows the plan can touch. The panel shows the places it read and the plan in words
  ("Regions in PE that intersect Pacific Ocean (ocean)").
- **Query layers**: a question about the layers ticked below the prompt. The model writes DuckDB spatial SQL with
  gazet's own schema cards, value hints and repair prompt (`vendor/`, checked by `tests/test_vendor.py`); when
  DuckDB rejects a query, the model sees the error and tries again (twice). The answer is a memory layer, or a
  **selection** in a layer (matched by geometry or by shared columns such as `name`) to edit with normal QGIS tools.
  Read-only. Empty results, and number columns that are empty in every row, get a warning.

The latest model for each task is always used (`runtime.LATEST`): `plan-v5-smol135` (135M, 145 MB) for areas and
`rl2-v3-q3-06b` (Qwen3-0.6B, 640 MB) for SQL, from `developmentseed/gazet-models`.

| 1. Open the plugin | 2. Write the request | 3. The area |
|---|---|---|
| ![Open the plugin](docs/1_open_plugin.png) | ![Write the request](docs/2_write_query.png) | ![Result](docs/3_area_result.png) |

| 4. Query layers: tick the layers, answer as a selection | 5. The selection, with the SQL the model wrote |
|---|---|
| ![Query layers](docs/4_query_layers.png) | ![Selection](docs/5_selection_result.png) |

Recorded with `scripts/record_demo.sh`: real QGIS 3.40 in a virtual display, driven by `scripts/demo_driver.py`,
models on a laptop CPU (arm64).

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

Processing, from the Python console or a script:

```python
processing.run("gazet:geocodeaoi", {"QUERY": "10 km buffer around Odisha", "OUTPUT": "memory:"})
processing.run("gazet:texttosql", {"LAYERS": [layer], "QUESTION": "...", "OUTPUT": "memory:"})
```

## Spike results (2026-12-18, Debian 13 arm64, QGIS 3.40.6, Python 3.13, 8-core laptop CPU)

Scripts: `scripts/make_testdata.py` (four lake tables as GeoPackages), `scripts/sql_spike.py` (headless QGIS: layers to
model to layer and selection), `scripts/record_demo.sh` (the whole UI in a real QGIS window).

| Check | Result |
|---|---|
| DuckDB without pip | wheel from PyPI unpacked into the profile; cp312 abi3 wheel covers Python 3.12+ |
| llama-server download, start, stop | works; one process per model on 127.0.0.1, stopped on unload |
| Geocoder | "Loja, Ecuador", "regions of Peru that touch the Pacific Ocean", "the part of Ecuador in the Amazon basin": right. "10 km buffer around Odisha": search ranks Odisha first, but the model picks *Oishida* (JP). Prompt checked against training (`admin_level` as integer, like the training data): a model miss. Places 1.7 s, plan 2.6 s, Overture geometry 3-7 s |
| SQL | 4 of 4 test questions right through real layers (solar MW per African country; 5 largest BNG districts in km², on EPSG:27700; countries crossed by the Danube; shapes of Germany's neighbours). 1-5 s per query, ~30 s for the first (cold prompt cache, long cards). One run used `ST_Area_Spheroid` on BNG coordinates (NaN): the projected-CRS weakness of the model, now flagged in the panel |
| Selection | "countries crossed by the Danube" selected 7 countries, matched by `name`; undo restores the previous selection |
| Processing | `gazet:geocodeaoi` (15 s) and `gazet:texttosql` (14 s; "the countries the Rhine flows through" found 2 of 6, a model or data miss) |

Found and fixed during the spike:

- Layers declare LineString but hold MultiLineStrings: export writes multi types (FlatGeobuf/GPKG refused them).
- One NULL geometry made DuckDB's FlatGeobuf reader fail ("Skipping beyond end of binary data"): export is GeoPackage.
- `fid` / `ogc_fid` row ids leaked into the schema cards (training tables never have them): dropped.
- DuckDB 2.0 refuses GDAL writes with a CRS unless `geometry_always_xy` is set; the plugin sets it on every cursor.
- Temp tables are per connection in DuckDB, so cursors did not see them: plain tables.
- The layer list refreshed while QGIS was deleting layers; it now refreshes after the event.
- Do not put the plugin data in `/tmp` (RAM-backed on many machines): it lives in the QGIS profile.
- Not ours: QGIS 3.40 crashes on `quit()` from a startup script when the script added layers, with or without the
  plugin. The demo driver removes its layers first.

## Next

- Cache layer exports per layer (now: re-exported when the feature count, extent, filter or edit state changes).
- Test on macOS (Gatekeeper quarantine is cleared after the llama.cpp download, untested) and on x86_64.
- The place index is tied to Overture 2026-11-18.0; read the release from a manifest on the Hub instead.
