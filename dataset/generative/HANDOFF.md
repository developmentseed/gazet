# Handoff: small spatial text-to-SQL and plan models

State as of 2026-12-30. Read this first. The full log is in [HISTORY.md](HISTORY.md), with the evidence in `REVIEW.md`,
`FINDINGS.md` and `eval/*/report.txt`.

## Goal and decisions (made by Daniel)

- Train the **smallest LLM** that writes good **DuckDB spatial SQL** fast on a **laptop CPU** (llama.cpp / Ollama).
  It will be used as a tool in agentic geospatial workflows. "Type-ahead" was only a speed analogy;
  the task is `question + schema -> full SQL`.
- Spatial-first, over **any schema**, not gazet's two tables. Callers are both LLM agents and humans.
- **Pairs only** (free-form question/SQL pairs), no LLM-authored templates, even if more costly.
- **Open-weight generators only**, via OpenRouter. Haiku was used once as a quality reference.
- Publish data and models as they are made; no pairs served by Z.ai (GLM) and no EU NUTS data. Ask before opening or
  merging pull requests.

## Current models (public, in `developmentseed/gazet-models`)

| Model | Task | Scores | Used by |
|---|---|---|---|
| `plan-v5-smol135` (SmolLM2-135M) | places and JSON plans for the geocoder | multi-place 89.2%, gazet_compat 82.0% same geometry | browser demo, Places tab |
| `rl2-v31-q3-06b` (Qwen3-0.6B) | question + schema -> DuckDB spatial SQL | lenient: gold v1 58.4 (hints 63.9), gold v2 61.3 (70.1), dev v1 82.5 | browser demo SQL tab, `demo/` |
| `joint-v1-q3-06b` (Qwen3-0.6B) | both tasks in one model | gazet 83% same geometry, gold v1 52, gold v2 48 (original run, `eval/joint_v1/report.txt`) | not deployed |

Data is in `developmentseed/gazet-sql-data`: lake tables, `chatml/*_pub` training sets, `rl/*_pub` RL questions and the
browser demo's index (`web-demo/`).

**Keep policies (from calibration on 215 hand labels):**
- **training data:** keep pairs the judge calls `correct` (~93% clean);
- **gold eval set:** judge `correct` AND solver agreement (96% clean, 0 wrong in calibration), then hand review.

## Next

1. **Before 2027-01-17:** rebuild the browser demo's index for a newer Overture release (`web/README.md`, Hosting). The
   release it reads leaves S3 around then.
2. **RL on the joint model** (GRPO, `finetune/modal_grpo.py`) from `joint-v1-q3-06b`. Target: rl2's 58% / 58% on gold
   while gazet stays around 83%.
3. Ideas: harder and newer RL questions; coded and non-English column names are still the main failure on gold v1.

## Local environment (Daniel's ChromeOS Linux container)

- Work folder: `~/repos/gazet/dataset/generative`. Gitignored there: `lake/` (137 MB), `raw/`, `.venv/`,
  `llama/` (llama.cpp ARM build), `runs/` (working output), and `models`, a symlink to
  `~/.cache/gazet-exp/models` (3.4 GB of GGUFs; delete when done).
- OpenRouter key: `~/.config/openrouter/key` (chmod 600). Never put it in files or commits.
- Rebuild from scratch:
  ```bash
  uv venv .venv && uv pip install --python .venv duckdb pandas pyarrow sqlglot tiktoken requests
  .venv/bin/python build_lake.py
  .venv/bin/python build_lake_world.py
  ```
- Git has no global identity on this machine. Commit with
  `git -c user.name="Daniel Wiesmann" -c user.email="yellowcap@users.noreply.github.com" commit ...`.

### Gotchas that cost time

- `/tmp` is RAM (tmpfs). Never put models or data there; it starved llama.cpp.
- llama.cpp: use `-t 6`, not all 8 threads; with 8, decode collapses about tenfold.
- DuckDB 2.0 needs `SET geometry_always_xy = true` (done in `harness.con()`).
- DuckDB 2.0: `ST_Distance_Spheroid` / `ST_DWithin_Spheroid` reject CRS-typed columns; cast with `::GEOMETRY`.
- DuckDB 2.0: an ordered aggregate plus `ST_Extent_Agg` in one query segfaults. The per-process validator contains it.
- DuckDB 2.0 rejects `x -> x + 1` lambdas; mixed CRS labels block joins (both handled now).
- Generated pairs have no `source` field; `consistency.py run` takes the generator from the filename
  (`out_<model>__<tag>...`) to pick a cross-family solver, so keep that naming.
- Reasoning models use 5-15k reasoning tokens per call; keep `max_tokens` at 32k.
- Background shell loops: don't `pgrep -f` a pattern that appears in your own command line (it loops forever).
- The VM has ~6 GB free and no swap. DuckDB's `memory_limit` does not cap GEOS allocations: one generated query reached
  13.5 GB and the OOM killer took the whole session down (twice, 2026-11-12/13). `harness.validate` now kills any
  query process above `GAZET_QUERY_RSS_MB` (default 1200). Launch long jobs with `setsid nohup ... < /dev/null &`.

## Repo map (`dataset/generative/`)

| File / folder | What it is |
|---|---|
| `harness.py` | schema cards, grounding, scenario prompts (`prompts N SEED DIR [train|eval]`), isolated validation |
| `or_generate.py` | OpenRouter generation, fp8/bf16 providers only; records provider, tokens, cost |
| `collect.py`, `summarize.py`, `blind_sample.py` | parse outputs, per-model table, blind grading sheets |
| `judge.py` | MiniMax-M3 judge (`calibrate`, `run`) |
| `consistency.py` | cross-family solver + result comparison + `LIMIT` tie check (`calibrate`, `run`) |
| `gold.py`, `gold/` | blind review sheet + export; `gold_v1.jsonl` and its grading files |
| `eval_small.py`, `run_evals.sh` | small-model CPU eval; also holds the Haiku pilot hand labels |
| `student.py`, `hints.py` | student prompt format; value-hint lookup (`show`, `coverage`) |
| `evaluate.py`, `eval/` | execution-match eval on gold or dev (`run`, `report`); committed reference runs |
| `gazet_compat.py` | gazet drop-in test: a model through gazet's production prompts and parsing, scored by returned geometry |
| `gazet_multi.py`, `eval/gazet_multi/` | multi-place plan data: per-country relations, question generation with gazet's search, paraphrases, short names, label fixes, held-out scoring |
| `gazet_plan.py`, `eval/gazet_plan/` | gazet plan prototype: SQL -> plan labels, compiler check, training exports, CPU bench; plan language itself in `src/gazet/plan.py` |
| `dsl_coverage.py` | how much SQL a plan language could express |
| `dev_split.py`, `dev/` | dev split on training tables: scenario list and `dev_v1.jsonl` |
| `export.py`, `to_gguf.sh` | ChatML training export with test prompts; GGUF conversion and upload of a training run |
| `demo/` | Gradio demo: question -> SQL -> result table and map; `deploy.sh` for a Space |
| `build_lake.py`, `build_lake_world.py`, `build_lake_more.py`, `build_lake_v3.py` | data lake builders (licences in `LICENSES`) |
| `augment.py`, `repair.py`, `export_v3.py`, `rl_data.py` | v3 augmentation, repair pairs, v3 export, RL question sets |
| `passk.py`, `score_run.sh` | pass@k from samples; score a training run |
| `train_*.sh` | the paid generation runs, v1 to v3.1 |
| `publish_generated.py` | generated pairs as Parquet for the Hub |
| `HISTORY.md`, `REVIEW.md`, `FINDINGS.md` | the full log: what was done, the critique, the experiments |
