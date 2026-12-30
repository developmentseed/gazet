---
title: Gazet
emoji: "\U0001F5FA"
colorFrom: green
colorTo: blue
sdk: docker
app_port: 7860
---

# [Gazet](https://gazet.ds.io)

<img src="assets/gazet-logo.svg" alt="Gazet logo" width="64" />

Small, open models for geospatial work, and a lean natural-language geocoder with GIS operations over Overture and Natural Earth parquet datasets.

Gazet is built to be easily packagable and minimal in setup, trying to push the boundaries on how small we can go in setup for LLM driven data applications. It is built for working with small language models and parquet files.

The name inspired by [Gazetteer](https://en.wikipedia.org/wiki/Gazetteer). A gazetteer is a geographical dictionary or directory used in conjunction with a map or atlas.

**Try it in the browser, no server needed:** https://developmentseed.org/gazet/

## What is in this repository

| Folder | What |
| --- | --- |
| `src/gazet/`, `gazet_demo.py` | the geocoder: FastAPI service and Streamlit demo (this page) |
| [`web/`](web/README.md) | browser demo: places and text-to-SQL, with the models running in the page |
| [`dataset/`](dataset/README.md) | template pipeline that makes the geocoder's training data |
| [`dataset/generative/`](dataset/generative/README.md) | text-to-SQL and plan models: data generation, evaluation and results. Start with [HANDOFF.md](dataset/generative/HANDOFF.md) |
| [`finetune/`](finetune/README.md) | training scripts (Modal and Hugging Face Jobs) |
| [`modal_serve/`](modal_serve/README.md), [`DEPLOY_TO_HF.md`](DEPLOY_TO_HF.md) | deploying the geocoder to Modal or a Hugging Face Space |

## Models and data

| Hugging Face repo | What | Used by |
| --- | --- | --- |
| [gazet-models](https://huggingface.co/developmentseed/gazet-models) | current models, one folder per run. `plan-v5-smol135` (135M): places and plans. `rl2-v31-q3-06b` (0.6B): text to DuckDB spatial SQL | `web/`, `dataset/generative/demo/` |
| [gazet-sql-data](https://huggingface.co/datasets/developmentseed/gazet-sql-data) | their training data, the public tables and the browser demo's place index | `web/`, `finetune/`, `dataset/generative/` |
| [gazet-model](https://huggingface.co/developmentseed/gazet-model) | the first geocoder model (Qwen3.5-0.8B) | the API below, `Dockerfile` |
| [gazet-dataset](https://huggingface.co/datasets/developmentseed/gazet-dataset) | its training data; the plan models' labels are derived from it | `dataset/generative/` |
| [gazet-geodata](https://huggingface.co/datasets/developmentseed/gazet-geodata) | normalized Overture, Natural Earth and urban centres | `Dockerfile` |

## Local setup

### Python setup

Install python dependencies using [uv](https://docs.astral.sh/uv/)

```bash
uv sync --extra dev --extra demo
```

### Data preparation

1. Download Overture divisions data: the areas, and the division records that carry each place's population
2. Download the 10m physical layer from [Natural Earth](https://www.naturalearthdata.com/downloads/10m-physical-vectors/)
3. Unzip the data
4. Convert natural earth data to parquet
5. Download the [GHSL Urban Centre Database](https://human-settlement.emergency.copernicus.eu/ghs_ucdb_2024.php) (GHS-UCDB R2024A): named city polygons for places Overture has only as a point, such as London
6. Normalize everything: `python -m dataset.scripts.normalize_geodata`

Example for downloading overture. S3 keeps only the last few releases, so set a current one ([list](https://docs.overturemaps.org/release/latest/)); the first model was trained on 2026-02-18.0.

```bash
RELEASE=2026-11-18.0
aws s3 sync s3://overturemaps-us-west-2/release/$RELEASE/theme=divisions/type=division_area/ data/overture/divisions_area
aws s3 sync s3://overturemaps-us-west-2/release/$RELEASE/theme=divisions/type=division/ data/overture/division
```

Example for running conversion script for natural earth

```bash
unzip ~/Downloads/10m_physical.zip -d data/natural_earth
python -m ingest.convert_natural_earth data/natural_earth
```

Example for downloading the GHSL urban centres

```bash
curl -LO https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GHSL/GHS_UCDB_GLOBE_R2024A/GHS_UCDB_GLOBE_R2024A/V1-1/GHS_UCDB_GLOBE_R2024A_V1_1.zip
unzip GHS_UCDB_GLOBE_R2024A_V1_1.zip GHS_UCDB_GLOBE_R2024A.gpkg -d data/ghsl
```

### Model

By default the API uses the fine-tuned model, served by [llama.cpp](https://github.com/ggml-org/llama.cpp)'s
`llama-server` on port 9000 (`LLAMA_SERVER_URL`):

```bash
hf download developmentseed/gazet-model models/ckpt-q8_0.gguf --local-dir .
llama-server -m models/ckpt-q8_0.gguf --port 9000 --ctx-size 2048
```

With `backend=dspy`, requests go to a general model through [Ollama](https://ollama.com/) instead (`gpt-oss:20b-cloud`,
set in `config.py`; cloud models need an Ollama login).

## Usage

```bash
python -m gazet
# then GET http://localhost:8000/search?q=Border%20between%20Loja%20and%20Piura
# pure fuzzy match, no LLM, raw geometry only:
# GET http://localhost:8000/search/fuzzy?q=Loja&limit=5
# cheap ID-only search, then fetch geometry for just the one you want:
# GET http://localhost:8000/search/fuzzy?q=Loja&limit=5&ids_only=true
# GET http://localhost:8000/geometry/25f85439-e054-44e3-9ad4-9fbf755e3183
```

### API + Streamlit demo

```bash
uv run uvicorn gazet.api:app --reload   # API on :8000
uv run streamlit run gazet_demo.py   # demo UI
```



## Modules

| Module | Contents |
| --- | --- |
| `config.py` | data paths, model settings, SQL schema description |
| `schemas.py` | request, candidate and response types |
| `prompts.py` | prompts shared by training data and inference |
| `lm.py` | model calls: llama-server (default) and DSPy/Ollama |
| `plan.py` | plan language and its compiler to SQL (`GAZET_SQL_MODE=plan`) |
| `search.py` | fuzzy search and ID lookup in the place tables |
| `geometry.py` | geometry simplification / GeoJSON normalization (no LLM dependency) |
| `sql.py` | runs the generated SQL |
| `export.py` | GeoJSON FeatureCollection writer |
| `api.py` | FastAPI app: `/search` (LLM or fuzzy), `/search/stream`, `/search/fuzzy`, `/geometry/{id}`, `/health` |

## Design notes

- `api.py` exposes GET `/search?q=<query>`; returns GeoJSON FeatureCollection and logs intermediate output. This path runs two LLM calls (place extraction, then SQL generation for candidate selection/disambiguation and GIS ops).
- `api.py` also exposes GET `/search/fuzzy?q=<place name>&limit=5&simplify=true&sources=divisions_area,natural_earth,urban_centres` — pure Jaro-Winkler fuzzy match with no LLM involved. `q` is a place-name string, not a natural-language query (there's no place-extraction step). Returns the combined top-`limit` matches across sources as a GeoJSON FeatureCollection with raw (or simplified, if `simplify=true`) geometry attached. Pass `ids_only=true` to skip full geometry and get back `{"ids": [{"source", "id", "name", "matched_name", "country", "subtype", "admin_level", "bbox", "similarity", "is_substring_match"}, ...]}` — `country`/`subtype`/`admin_level` disambiguate same-named places (e.g. multiple real "Loja"s across Ecuador and Spain, or Ecuador's "Loja" region vs. its nested "Loja" county), `bbox` is `[minx, miny, maxx, maxy]`, a much smaller payload than full geometry, for picking a candidate before fetching its full geometry, and `similarity` is the score the list was ranked on — Jaro-Winkler always returns a best row, so without it a caller cannot tell a hit from the closest thing to a miss.
- Fuzzy search (`mode=fuzzy`) also searches cities and towns (Overture `locality` and `localadmin`), stored apart in `overture_normalized/localities/`, and GHSL urban centres (`urban_centres_normalized/`, ids prefixed `ghsl_`): named city polygons for places Overture has only as a point, such as London. The natural-language mode never sees either, because its model was not trained on them.
- Among equal scores, fuzzy search puts the more populous place first, so "London" returns the UK's before a same-named town. Population comes from Overture's `division` records and from GHSL; a place without one sorts last.
- Fuzzy matching (`search.py`) ranks exact-substring matches (query literally contained in the name, e.g. "Loja" in "Loja Province") ahead of pure edit-distance near-misses (e.g. "Lodja"), even when the near-miss scores a slightly higher raw Jaro-Winkler similarity. Each record is matched under two names and keeps the better score: its own (`names.primary`) and its English one (`names.common.en` for `divisions_area`, `names.en` for `natural_earth`). Neither works alone — `names.common.en` is null for 77% of `divisions_area` rows, which matching on English alone would drop, while matching on `names.primary` alone leaves a place unreachable by the English name it is usually asked for ("Copenhagen" for `Københavns Kommune`). `matched_name` reports which of the two the query hit; `name` is the English one where the record has one, the same expression `/geometry/{id}` uses, so a candidate and a later lookup of it agree on what the place is called.
- `api.py` also exposes GET `/geometry/{id}?source=divisions_area&simplify=true` — fetch a single feature's geometry directly by ID, no fuzzy matching or LLM involved. `source` is inferred from the ID if omitted (Natural Earth IDs are prefixed `ne_`). Returns a single GeoJSON Feature, 404 if not found.
- The spatial extension is loaded once at API startup (FastAPI `lifespan`) onto a shared DuckDB connection stored on `app.state`; each request gets a cheap `cursor()` off it instead of paying DuckDB's ~90ms `LOAD spatial` cost per call.
- LM is initialised at import time in `lm.py`, suitable for a long-lived server process.
- Data lives in `data/` (not tracked in git, apart from two small test files). Normalized copies are used when present.

## Attributions

Logo icon: search globe by popcornarts from <a href="https://thenounproject.com/browse/icons/term/search-globe/" target="_blank" title="search globe Icons">Noun Project</a> (CC BY 3.0)
