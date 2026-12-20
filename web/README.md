# Gazet in the browser

gazet's natural-language geocoder as a static web page: no server, no API. A 135M-parameter model and DuckDB run in
the browser tab, and division geometry is read straight from Overture's public S3 bucket.

```
query ──► model: place names ──► DuckDB: fuzzy search on the index ──► model: JSON plan ──► plan compiled to SQL
      ──► geometry fetched for just the features the plan can touch ──► DuckDB runs the SQL ──► map
```

- **Model:** `plan-v5-smol135`, SmolLM2-135M fine-tuned on gazet's place extraction and plans (the plan language in
  `src/gazet/plan.py`) plus multi-place questions ("regions of Peru that touch the Pacific Ocean"; see
  `dataset/generative/eval/gazet_multi/report.txt`). q8_0 GGUF, 145 MB, run by [wllama](https://github.com/ngxson/wllama)
  (llama.cpp's server core in WebAssembly). Plans are decoded under the plan JSON schema with IDs limited to the
  candidates, as gazet does with llama-server. Laptop CPU, q8_0, constrained: held-out multi-place questions 89.2%
  same features (`plan-v1-smol135`: 8.6%); gazet_compat 82.0% same geometry with corrected references (v1: 74.9%).
- **Compiler:** `src/plan.ts`, a port of `src/gazet/plan.py`. Tests check it writes the same SQL as Python.
- **Data:** `scripts/build_data.py` builds a 10 MB index (names, attributes, bbox, area, and the file and row of
  each of the 43k divisions and 32k Natural Earth features; no geometry) and a 40 MB Natural Earth geometry file.
  Division geometry stays on Overture's S3. Before a plan runs, the page works out from the index which features it
  can touch (`Db.resolve`), reads just their `id` and `geometry` column chunks with HTTP range requests
  ([hyparquet](https://github.com/hyparam/hyparquet)), and loads them into DuckDB as WKB. The compiled SQL then runs
  unchanged on those rows. DuckDB-WASM is not used for the remote reads: in every mode tried it downloaded whole
  files from S3 (200-800 MB each), and the 1.33 dev build failed on them outright.
- **DuckDB-WASM 1.32.0** (DuckDB 1.4.3, the version line gazet runs), pinned.

The page has two tabs: **Places** (the geocoder above, the default) and **SQL**, a text-to-SQL model
on public tables (see [SQL tab](#sql-tab) below).

## SQL tab

The browser version of `dataset/generative/demo/app.py`: pick lake tables, ask a question,
and a 0.6B model writes DuckDB spatial SQL that DuckDB-WASM runs on this page. Results show as a table (first 500
rows) and on the map (geometry columns, or lon/lat columns); the SQL can be edited and run again without the model.

- **Model:** `rl2-v31-q3-06b` (Qwen3-0.6B, SFT on gazet's SQL data v3.1 + two GRPO rounds), q4_k_m GGUF, 397 MB, from
  `developmentseed/gazet-models` (`VITE_SQL_MODEL_URL`). Context 4096, greedy, at most 512 new tokens. The prompt is
  built in `src/sqlprompt.ts`, byte-identical to training (`student.SYSTEM_MINIMAL`, `student.user_prompt` without
  value hints, the Qwen3 chat text as rendered in training, ending in `<think>\n\n</think>\n\n`) and sent as a raw
  completion, so the GGUF's chat template plays no part. All 40 test prompts equal the evaluation prompts
  (`chatml/v3_pub/eval/*_plain.jsonl`).
- **Repair retry:** on a DuckDB error the failed query and the error go back as one new user turn
  (`student.repair_prompt`), up to 2 times; the error is shaped as `harness.exec_one` does
  (`BinderException: Binder Error: ...`, first line, 200 characters; DuckDB-WASM's "Binder Error: ..." mapped to the
  Python class name). The read-only guard (one SELECT/WITH/FROM statement, demo/app.py's `BLOCKED` list) and timeouts
  (60 s) are not retried.
- **Data:** lake tables from `developmentseed/gazet-sql-data/lake/` and their schema cards from `schema_cards.json`
  (`VITE_SQL_DATA_URL`, default the dataset's `resolve/main/`). A table is fetched whole (34 MB at most) when it is
  first used. Tables marked "(new)" are held out of training. Views are set up as `harness.con()` does: lon/lat
  geometry cast to `GEOMETRY('EPSG:4326')`, projected columns keep their CRS, `SET geometry_always_xy = true`.
  DuckDB-WASM 2.0 fails on GeoParquet columns without a `crs` entry (`stoi: no conversion`; most lake tables), so the
  page reads geometry as WKB (`enable_geoparquet_conversion = false`) and labels it from the file's `geo` metadata.
  Projected geometry is transformed to lon/lat for the map only.
- **Download confirmation:** nothing of the model loads until the user confirms a dialog (model, 397 MB, runs on the
  CPU, not for phones; stronger warning on phones and tablets, from the same check as the Places tab). Cancel leaves
  the tab usable without the model (run your own SQL). The model goes into wllama's cache (OPFS): on a later visit it
  loads from there without the dialog (3.4-4 s here).
- **DuckDB build:** the SQL tab loads its own DuckDB-WASM, **1.33.1-dev136.0, which bundles DuckDB 2.0.1** (npm alias
  `duckdb-wasm-v2`, `src/sqlbuild.ts`), lazily with the tab's code; the Places tab stays on 1.32.0. The model was
  trained and scored on Python DuckDB 2.0.0, and 1.4.3 (1.32.0) has no CRS-typed GEOMETRY and no
  `geometry_always_xy` (its spheroid functions then read lat/lon: London-Paris 400 km instead of 343 km).

DuckDB compatibility: reference SQL run in headless Chromium on each build vs Python DuckDB 2.0.0 on `harness.con()`
(all 246 dev v3 pairs, 60 gold v1 and 40 gold v2 sampled with seed 0; every column cast to VARCHAR, numbers to 3
significant figures, rows and columns unordered as `consistency.compare_results`):

| DuckDB-WASM | DuckDB | `spatial` | CRS types, `geometry_always_xy` | runs | same result | lenient |
|---|---|---|---|---|---|---|
| 1.32.0 (Places tab) | 1.4.3 | loads | no | 344/346 | 305/346 | 309/346 |
| 1.33.1-dev57.0 (`latest`) | 1.5.4 | loads | yes | 345/346 | 344/346 | 345/346 |
| **1.33.1-dev136.0** (`next`, SQL tab) | **2.0.1** | loads | yes | **346/346** | **345/346** | **346/346** |

Per set on 1.33.1-dev136.0: dev v3 245/246 (the other one differs in the last digits of `ST_Transform` output),
gold v1 60/60, gold v2 40/40. On 1.32.0: dev v3 225/246, gold v1 48/60, gold v2 32/40, one out-of-memory error.
Broken queries (the mistakes `repair.py` trains on): the error text sent to the model equals Python's for
11 of 12 (`tests/fixtures/sql_errors.json`); the twelfth, `ST_Distance_Spheroid` on a CRS-typed column
without a `::GEOMETRY` cast, fails in Python 2.0.0 but runs in 2.0.1.

Results of the model in the page (`node tests/e2e.mjs sql`, 2026-12-18, same machine as above; 20 dev v3 + 20 gold v1
questions, plain prompts, seed 0), execution match against the reference SQL, both run in the page:

| | browser, q4_k_m, with repair | GPU answers of the same model (`predictions/*_plain.jsonl`), same ids |
|---|---|---|
| dev v3 | 16/20 (lenient 17) | 14/20 (lenient 15) |
| gold v1 | 8/20 (lenient 10) | 10/20 (lenient 12) |
| all | **24/40** (lenient 27) | **24/40** (lenient 27) |

`rl2-v31-q3-06b`. The SQL text is identical to the GPU answer for 17/40; 3/40 were retried. Median 24.3 s per answer.
Earlier models in the tab on the same 40 questions: `rl-v31-q3-06b` 26/40 (GPU 26/40), `rl2-v3-q3-06b` 24/40 (GPU
26/40). 40 questions are too few to rank models (about +-15 points); the full GPU evaluation does that
(`dataset/generative/eval/*/report.txt`).

Speed and memory (headless Chromium, CPU, 4 threads by default: 6 were no faster, 2 half as fast, flash attention
slower). On a quiet machine (load ~3; a first run at load ~40 gave the same answers, median 34 s): **median 21 s per
answer, mean 28 s, 7-101 s** (rl2-v3-q3-06b; rl2-v31-q3-06b, same size: median 24.3 s, mean 27.5 s), about 35 prompt tokens/s overall; the time is mostly reading the prompt (schema cards,
median 777 tokens, up to 2,000), so one-table questions take 7-15 s and multi-table ones longer. Native llama.cpp
did q8_0 in 4.9 s per query. Model load 4.4-5.4 s from a local file, 14-25 s downloading from the Hub (curl: 10 s),
3.4-4 s from the browser cache. Memory (RSS): renderer 1.1 GB with the Places tab loaded, 2.2-2.5 GB with the SQL
model too (Chromium total 3.2-3.5 GB); the 40-question run, which loads 20 tables into DuckDB, peaked at 3.9 GB
renderer (4.6 GB Chromium total): DuckDB-WASM memory grows with the tables and queries and is not given back. Both
tabs' models stay loaded: the Places side is the smaller part (~1 GB with its DuckDB and index) and fits beside the
SQL model on a desktop; on phones the dialog advises against the SQL tab anyway.

Places tab after these changes: `npm test` passes, `node tests/e2e.mjs model` gives plans 47/56 same SQL as the GPU,
places 42/42, and the same 47/56 on an export of `origin/main` run the same day (so not a regression of this branch;
the 55/56 under Results below is from 2026-11-18), and `search "counties that border Loja"` returns the 17 counties.

Limits: accuracy is the model's (`eval/rl2-v31-q3-06b/report.txt`: gold v1 58.4% lenient on the GPU, over 291
questions), a little lower at q4_k_m; wrong answers usually run and look plausible, so the page shows the SQL and the
prompt. Each table is fetched whole. No value hints (the Gradio demo's hints need the full lake in Python).

## Run it locally

```bash
cd web
npm install

# Model: public on the Hub (developmentseed/gazet-models). Either serve a local copy ...
mkdir -p public/models
curl -L -o public/models/gazet-plan-v5-smol135-q8_0.gguf \
  https://huggingface.co/developmentseed/gazet-models/resolve/main/plan-v5-smol135/gguf/gazet-plan-v5-smol135-q8_0.gguf
# ... or point the page at the Hub directly (it sends CORS headers):
#   VITE_MODEL_URL=https://huggingface.co/developmentseed/gazet-models/resolve/main/plan-v5-smol135/gguf/gazet-plan-v5-smol135-q8_0.gguf

# Data: index and Natural Earth file for an Overture release still on S3 (they keep the latest few).
# --local reads a downloaded copy of the release's division_area/ and division/ files (5 GB), much faster
# than reading S3 through DuckDB.
cd .. && uv run python web/scripts/build_data.py --release 2026-11-18.0 [--local DIR] && cd web

npm run dev        # http://localhost:5173
```

SQL tab: `VITE_SQL_MODEL_URL` (default: the q4_k_m GGUF on the Hub) and `VITE_SQL_DATA_URL` (default:
`https://huggingface.co/datasets/developmentseed/gazet-sql-data/resolve/main/`, holding `schema_cards.json` and
`lake/`). `?tab=sql` opens the SQL tab.

Where the page finds the model and data: `VITE_MODEL_URL` (default `./models/gazet-plan-v5-smol135-q8_0.gguf`) and
`VITE_DATA_URL` (default `./data/`), at build time. Both hosts must send CORS headers; Hugging Face does.

The page must be cross-origin isolated (COOP `same-origin`, COEP `require-corp`) for wllama to run multithreaded.
`vite.config.ts` sets the headers for `dev` and `preview`; a static host must set them too (GitHub Pages cannot; an
HF static Space, Netlify or Cloudflare Pages can).

## Hosting (GitHub Pages)

`.github/workflows/pages.yml` builds `web/` on pushes to `main` and `feat/browser-demo` and publishes it to GitHub
Pages (https://developmentseed.org/gazet/). The site holds only the page: the model and the place index load from the
Hugging Face Hub (`developmentseed/gazet-models`, `developmentseed/gazet-sql-data/web-demo/`), which serve CORS and
range requests. GitHub Pages cannot send COOP/COEP headers, so `public/coi-serviceworker.min.js` (MIT) adds them
through a service worker; the first visit reloads once. To move to a newer Overture release, rebuild the index with
`scripts/build_data.py`, upload it to a new `web-demo/overture-<release>/` folder and update `VITE_DATA_URL` in the
workflow.

## Tests

```bash
npm test                          # compiler, schema and prompts equal the Python ones (fixtures from scripts/)
node tests/e2e.mjs model          # in headless Chromium: replay 56 plan + 42 place prompts from gazet_compat
node tests/e2e.mjs search "counties that border Loja" "northern half of Ecuador"   # full searches, live S3
PREVIEW=1 node tests/e2e.mjs search "..."   # the same against the production build
BASE_URL=http://localhost:8765/gazet/ node tests/e2e.mjs search "..."   # a build served elsewhere (static server, Pages)
```

SQL tab (headless Chromium; `public/lake` -> a local lake directory for `sqlcompat`, e.g.
`ln -s ~/repos/gazet/dataset/generative/lake public/lake`):

```bash
node tests/e2e.mjs sqlcompat                 # reference SQL on DuckDB-WASM 1.32.0 and 1.33.1-dev136.0 vs Python DuckDB 2.0
CHECK_QUERY='?model=/models/gazet-rl2-v31-q3-06b-q4_k_m.gguf' node tests/e2e.mjs sql   # 40 questions, model in the page
node tests/e2e.mjs sqlui                     # dialog -> Download -> a question -> map (test-results-sql*.png), then a
                                             # second visit from the cache
```

`npm test` includes `tests/sqlprompt.test.mjs` (prompt, chat text, repair prompt, error shape, guard, formatter).
Fixtures: `uv run --no-project --with transformers --with jinja2 --with huggingface_hub python
web/scripts/make_sql_fixtures.py DIR` (prompts from `student.py` and the Qwen3 tokenizer template; the 40 test
questions with GPU answers) and `dataset/generative/.venv/bin/python web/scripts/sql_compat.py DIR` (Python DuckDB 2.0
reference results; DIR is a `dataset/generative` directory with `lake/` built, default this repo's).

Fixtures: `uv run python web/scripts/make_plan_fixtures.py` (plans), `tests/fixtures/prompts.json` (prompts and 40
evaluation prompts, from `gazet.lm` and `dataset/generative/runs/gazet_compat/prompts_plan.jsonl`),
`tests/fixtures/compat_sample.json` (prompts and the GPU answers of `plan-v1-smol135`).

## Results (2026-11-18, ChromeOS Linux container, 8-core ARM, 13 GB RAM, headless Chromium, CPU only)

- Model in the browser vs the same model on a GPU, same prompts: plans give the same SQL for 55 of 56 (the other is
  a valid, different plan), none invalid; places identical for 42 of 42.
- Speed: model load 2.5 s from a local file; places 1.2 s (the system prompt stays cached); plan 5-6 s, almost all
  of it reading the ~500 new prompt tokens of the candidates table at about 110 tokens/s. The default thread count
  is best here; 8 threads were 13x slower on this machine. wllama uses WebGPU where the browser has it, which should
  cut the prompt time substantially (not measured: headless Chromium here has no GPU).

- Same answers as gazet: for six searches run in the browser, the same plans run by `gazet.plan` on the full local
  dataset returned exactly the same feature IDs (counties bordering Loja, northern half of Ecuador, three largest
  counties in Albania, provinces within 50 km of Quito, 10 km around Lake Titicaca, counties in the Galapagos).
- End to end: 8-27 s per search here. Data: 8-37 MB from S3 for county- and region-scale questions (3-10 s);
  Peru's regions 171 MB.

## Limits

- Accuracy is the model's: 79% same geometry on gazet's test questions; it is weakest on disambiguation and
  buffers. The page shows the places, candidates, plan and SQL so a wrong pick is visible.
- A plan that needs geometry for more than 3,000 features, or more than 1.2 GB of it, stops with a message
  (`MAX_FEATURES`, `MAX_DOWNLOAD` in `src/db.ts`). Overture geometry is full resolution, and a read fetches whole
  row-group column chunks (Overture has no page index), so one feature costs 5-15 MB and country-scale questions
  download hundreds of MB.
- Some operations on full-resolution geometry run out of memory, such as a 50 km buffer around the Loja-Piura border
  (it also ran out of memory natively on the test machine). The page reports it and restarts DuckDB.
- The index pins one Overture release. S3 keeps releases for about 60 days (2026-11-18.0, the current one, leaves around 2027-01-17), so the
  data must be rebuilt for a newer release before then (`build_data.py`, then upload and `VITE_DATA_URL`; no
  retraining). IDs are stable: 99.9% of the 2026-02-18 IDs gazet was trained with are in 2026-10-21, and from
  2026-10-21 to 2026-11-18 only 8 index IDs were added and 11 removed (72,886 of about 72.9k unchanged).
- Same scope as gazet's natural-language mode: countries, regions and counties (no cities), plus Natural Earth.

## Not done yet

- Publishing: the model is public (`developmentseed/gazet-models`); the index and geometry data are still local. A public deployment needs `public/data/` on a public host with CORS
  (e.g. an HF model and dataset repo) and a static host that can send COOP/COEP headers.
- The production build passed the e2e test from a plain static server (no COOP/COEP headers), as on Pages.
- Speed in a real browser with WebGPU is not measured.
