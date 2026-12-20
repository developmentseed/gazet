# Handoff: generative spatial text-to-SQL data

State as of 2026-11-20. Read this first, then `REVIEW.md` (critique and the current plan) and `FINDINGS.md` for the full evidence.
PR #17 was squash-merged into `main` on 2026-11-21 (`0f959c3`). Research snapshots are on the Hub (`README.md`, "Research snapshots").

## Goal and decisions (made by Daniel)

- Train the **smallest LLM** that writes good **DuckDB spatial SQL** fast on a **laptop CPU** (llama.cpp / Ollama).
  It will be used as a tool in agentic geospatial workflows. "Type-ahead" was only a speed analogy;
  the task is `question + schema -> full SQL`.
- Spatial-first, over **any schema**, not gazet's two tables. Callers are both LLM agents and humans.
- **Pairs only** (free-form question/SQL pairs), no LLM-authored templates, even if more costly.
- **Open-weight generators only**, via OpenRouter. Haiku was used once as a quality reference.

## Where things stand

| Step | Status | Result |
|---|---|---|
| Data lake | done | 31 tables: pilot set + 20 regionally diverse ones (`build_lake.py`, `build_lake_world.py`) |
| Generator choice | done | DeepSeek-V4.1-Flash primary, GLM-5.3-Flash secondary (9-model bake-off) |
| Prompt | done | grounding with real rows and values + DuckDB-not-PostGIS rules: 96% correct (DeepSeek, blind) |
| Execution check | done | each query in its own process, 30 s timeout (`harness.py validate`) |
| LLM judge | done | MiniMax-M3: catches 19/20 wrong pairs, keeps 90% of good ones (`judge.py`) |
| Self-consistency | done | cross-family solver + result comparison (`consistency.py`) |
| Held-out split | done | 8 eval-only tables in `harness.HELD_OUT`; training bundles assert they are excluded |
| Gold eval set | done | 342 pairs in `gold/gold_v1.jsonl` (held-out tables only, hand-reviewed) |
| Training set v1 | done | 21,218 judge-correct pairs in `runs/train/` (local only, see FINDINGS Exp. 8) |
| Storage | done | private HF dataset `developmentseed/gazet-generative-sql`: training set v1, gold v1, lake snapshot, raw run archive |
| Review | done | `REVIEW.md`: critique and an 8-step plan that replaces the order below |
| Eval harness, dev split, value hints | done | `evaluate.py`, `dev/dev_v1.jsonl` (755 pairs), `hints.py`; best outside model 83% lenient on gold (`REVIEW.md`, step 2 results) |
| ChatML export | done | `export.py`: 19,419 train + 755 val (dev) pairs, a third with value hints; 612 pairs dropped that need unseen info. On HF at `chatml/v1/` (train, val and the test prompts in `eval/`) |
| First fine-tune | done | 0.8B LoRA, 20 min on HF Jobs: dev 69%, gold 44% (48% with hints) lenient; GGUF in `developmentseed/gazet-sql-qwen35/sql-v1-r16/gguf` (`REVIEW.md`) |
| Demo app | done, not hosted | `demo/` (Gradio + llama-server + DuckDB, runs locally); Docker Spaces need a paid HF plan |
| Schema variety (v2) | done | 15 new tables (`build_lake_more.py`), 8 chunks via `train_v2.sh` (~$92 key total); gold v2 (158 pairs, 2 held-out tables), dev v2 (`dev/dev_new_v1.jsonl`, 313 pairs); export `chatml/v2` 30,660 train + 1,068 val, `chatml/v2_cap250` 18,528 |
| Size sweep (v2) | done | 9 models, results in `REVIEW.md` ("Size sweep v2") and `eval/sweep_v2/`: Qwen2.5-Coder-0.5B best speed/quality (gold v1 48%, 2.5 s/query on the laptop), Qwen3-0.6B best small on gold v2 (46%), 2B best overall (59/63%); below 0.5B unusable |
| RL headroom | done | pass@8 (`passk.py`, `REVIEW.md`): Coder-0.5B 48->67 gold v1, Qwen3-0.6B 48->69 / gold v2 46->72; both reach 2B greedy |
| RL (GRPO) run 1 | done | `rl-q3-06b` (lr 5e-6): gold v1 48->55% (+6.7, paired CI +3.5..+10.2), dev +4, gold v2 unchanged; GGUF in the model repo. Questions: `rl_data.py` -> dataset `rl/v1` (3,046); launcher `runs/rl/launch_full.sh` |
| RL run 2 | done | `rl-q3-06b-lr2e5` (lr 2e-5): gold v1 57% (+8.8 vs SFT), gold v2 49%, dev 80%; best small model, near the 2B (59%) at a third of its laptop latency |
| RL Coder-0.5B | done | `rl-coder05-lr2e5`: gold v1 48->55%, gold v2 35->40%, at 2.5 s/query |
| RL round 2 | done | `rl2-q3-06b`: gold v1 58%, gold v2 49->58% (+8.9 paired), dev 80%; best small model, served by the demo. 58% of RL questions now always right: next RL needs harder/newer questions |
| Gazet drop-in test | done | `gazet_compat.py`: old gazet model 59% same geometry / 99.7% places vs rl2-q3-06b 5% / 61%: not a drop-in; needs joint training on gazet-dataset |
| Plan-language coverage | done | `dsl_coverage.py`, `eval/dsl_coverage/report.txt`: gazet 100% expressible (95% core + rank-within-group), generative 88%, gold 92-97% with ~25-30 operations |
| Gazet plan prototype | done | `src/gazet/plan.py` (plan language + compiler, `GAZET_SQL_MODE=plan`), `gazet_plan.py` (labels, verify, export, bench), `eval/gazet_plan/report.txt`: compiler 256/256 same geometry; LFM2.5-350M plans 83% same geometry / 99.7% places vs old model 59% / 99.7%, 2.5x faster per request on the laptop; GGUF `developmentseed/gazet-sql-qwen35/plan-v1-lfm350/gguf` (`REVIEW.md`) |
| Joint model | done | `chatml/joint_v1` (gazet plans + places + generative SQL): joint Qwen3-0.6B keeps gazet (83% same geometry, 100% places) and matches or beats SQL-only SFT on generative (gold v1 52%, gold v2 48%) (`REVIEW.md`, `eval/joint_v1/report.txt`). No general plan language: generative failures are mostly valid-but-wrong SQL |
| Browser demo | done | `web/`: gazet's geocoder with the 135M plan model in the page (`web/README.md`, `BROWSER_DEMO_PLAN.md`) |
| Multi-place questions | done | `gazet_multi.py`, `eval/gazet_multi/report.txt`: 17k new questions where a second named place filters the set ("regions of Peru that touch the Pacific Ocean"), DeepSeek paraphrases ($1.08), short-name variants; fixes two label bugs (ST_Within country containers drop coastal regions: 31% of regions; same-name Natural Earth candidates). `plan-v5-smol135`: held-out multi-place 8.6% -> 89.2%, gazet_compat 74.9% -> 82.0% (corrected references); demo now loads it |
| Public release | done | Licence review (sources, generators, base models): public `developmentseed/gazet-models` (plan-v1..v5, sql-v1-r16; Apache-2.0, LFM licence for plan-v1-lfm350) and dataset `developmentseed/gazet-sql-data` (lake without eu_nuts_regions, v1 pairs, gold v1, plan data v1/v5, per-source licences and attribution in the card). Left private: Gemma runs (dropped), runs trained on v2/joint/RL data (about 210 pairs served by Z.ai's API, whose terms forbid training other models on outputs), EU NUTS (EuroGeographics: non-commercial only), raw archives. `gazet-sql-qwen35` and `gazet-generative-sql` stay private and unchanged |
| Retrain for release | done except RL2 | `eval/public_release/report.txt`: sql-v1-r16, sql-v2 (2B, 0.6B, Coder-0.5B), joint-v1-q3-06b and RL round 1 retrained on `*_pub` data (no EU NUTS, no Z.ai-served pairs) and published in `gazet-models`; mostly within noise of the originals (RL1 -4.8 on dev v1). RL round 2 trained but was canceled at save when HF Jobs credits ran out. Rerun after a top-up: `hf jobs uv run --detach --flavor a100-large --timeout 12h --secrets HF_TOKEN finetune/train_grpo_hf_jobs.py --run-name rl2-q3-06b-pub --init-run rl-q3-06b-lr2e5-pub --rl-data rl/v2_pub --eval-data chatml/v2_pub --lr 2e-5 --prefilter`, then `score_run.sh` + `to_gguf.sh` and point `demo/app.py` back at it. All code now defaults to the public repos. **After that, delete the private repos `gazet-sql-qwen35` and `gazet-generative-sql`** (decided; they hold only content that cannot be published, incl. the original rl2-q3-06b) |
| RL2 public rerun | done | First rerun (lr 2e-5) collapsed: `eval/rl2-q3-06b-pub/report.txt`. Second, `rl2-q3-06b-pub-lr1e5` (lr 1e-5, keep-best adapter from step 70, KL max 0.026): gold v1 56.4 / gold v2 53.3 / dev v1 77.7 (`eval/rl2-q3-06b-pub-lr1e5/report.txt`), the best public small SQL model and the Gradio demo's model. `train_grpo_hf_jobs.py` keeps the best adapter, stops at KL > 0.1 (`--kl-stop`), saves `<run>/prefilter.jsonl` and reuses one with `--prefilter-from` (a rerun from the same start can skip the 3 h prefilter: `--prefilter-from rl2-q3-06b-pub-lr1e5`). On 2026-11-21 the collapsed `rl2-q3-06b-pub/` folder and the private repos `gazet-sql-qwen35` and `gazet-generative-sql` were deleted (decided). The original `rl2-q3-06b` is gone with them. The one-off launchers in `runs/` still name `gazet-generative-sql`: point them at `gazet-sql-data` (`rl/v1_pub`, `rl/v2_pub`) before reusing them |
| Browser demo hosting | done | GitHub Pages at https://developmentseed.org/gazet/ (`.github/workflows/pages.yml`); model and index from the Hub; mobile warning before the ~200 MB download. Overture release 2026-10-21.0 leaves S3 around 2026-12-21: rebuild the index before then (`web/README.md`) |
| Data v3 / v3.1 + Modal | done | `chatml/v3_pub`, `chatml/v31_pub` (output-column choice, coded/foreign column names); Modal SFT/GRPO with vLLM. `rl2-v31-q3-06b`: gold v1 58.4, gold v2 61.3, dev v1 82.5, ahead of the old demo model on every set; demo default. PRs #23 (browser SQL tab), #24 |
| **RL on the joint model** | **next** | Round 2 recipe (`runs/rl2/launch.sh`) from `joint-v1-q3-06b`; target rl2's 58% / 58% on gold while gazet stays ~83% |
| Fine-tune sweep | after that | |

**Keep policies (from calibration on 215 hand labels):**
- **training data:** keep pairs the judge calls `correct` (~93% clean);
- **gold eval set:** judge `correct` AND solver agreement (96% clean, 0 wrong in calibration), then hand review.

**Spend:** $57.83 of the $90 OpenRouter key (gold set $1.92, training set v1 ~$52).
**Cost estimate:** ~$3 per 1k accepted training pairs (generation + judge), so ~$60 for 20k pairs.

## Data v3 (started 2026-12-16, branch `feat/data-v3`)

Plan (decided with Daniel): Overture index update first (branch `chore/overture-2026-11-18`, upload pending), then
training data v3, then training on Modal. Budget for v3 generation: **$15** of the shared OpenRouter key, which had
$25.01 left ($104.99 of $130 used): `train_v3.sh 120` stops once key usage passes $120.

Targets come from the gold breakdown of `rl2-q3-06b-pub-lr1e5` (`evaluate.py report --detail`): nested Overture
fields 30% (gold v1), distance 18% and measurement 33% on projected-CRS tables (gold v2), window functions 21%
(gold v2). Plus a bug in the demo model (details on branch `docs/handoff-after-merge`): on tables with projected
x/y number columns beside a lon/lat geometry (`sg_parks`, `uk_naptan_stops`) it returns X/Y when asked for lon/lat,
and compares a point given as easting/northing with the lon/lat geometry (0 rows, no error). Prompt notes did not
fix it; training data on that layout should. Training has ~80 easting/northing pairs, all on `uk_naptan_stops`.

Done (not yet run through generation):
- `build_lake_v3.py`: 12 training tables (built locally in 20 s; Overture from 2026-11-18.0).
  Projected x/y number columns beside a lon/lat geometry: `lisbon_pois_pt` (EPSG:3763 x_pt/y_pt), `paris_velib_l93`
  (2154), `us_airports_albers` (5070 easting_m/northing_m), `de_cities_utm` (25832 rechtswert/hochwert, German
  names), `ch_cities_lv95` (2056 E/N). Geometry stored in a projected CRS: `uk_districts_bng` (27700, geom_bng),
  `in_districts_utm` (32643, shape), `nairobi_roads_utm` (32737, the_geom), `jp_prefectures_jgd` (6677).
  Nested Overture: `berlin_places`, `lagos_places`, `lagos_land_use`. Derived tables come from lake tables and keep
  their licences (`LICENSES` in the builder).
- `harness.py`: docs for the new tables; `_projected()` replaces the hard-coded EPSG:5070/2154 check in `con()`;
  prompt splits `v3cols`, `v3proj`, `v3nested`, `v3hard` with their own bundles and focus skills (`COLS_SKILLS`,
  `PROJ_SKILLS`, `NESTED_SKILLS`, `HARD_SKILLS`; `v3hard` is hard-only on all training bundles). Dry run checked:
  every prompt gets a skill that fits its tables.
- `train_v3.sh BUDGET`: DeepSeek-V4.1-Flash only (keeps the data publishable; no GLM, whose Z.ai-served pairs had
  to be dropped), 7 chunks, 640 prompts (~3.8k raw pairs), generate -> collect -> validate -> MiniMax judge.

Progress 2026-12-16 (afternoon, on the laptop; HF CLI login as yellowcap works, OpenRouter key in ~/.config/openrouter/key):
- Overture 2026-11-18.0 index is on the Hub (`web-demo/overture-2026-11-18.0/`, 43,082 divisions, index 10.5 MB, 200 +
  CORS checked). `chore/overture-2026-11-18` still unmerged.
- `v3hard` had 4 bundles with `eu_nuts_regions` (BUNDLES + NEW_BUNDLES); dropped before generation.
- `train_v3.sh 120` done (DeepSeek only): key usage $104.99 -> $115.44 ($10.45 incl. the dev v3 solver, $0.44).
  Judge-correct per chunk: cols0 465/477, proj0 434/471, nested0 649/680, hard0 649/703, cols1 351/359,
  proj1 313/353, hard1 620/675 (3,481 total). Projected-CRS chunks have the most `wrong` (proj1 26/353).
- Dev v3 (`dev/dev_v3.jsonl`, 246 pairs): 75 scenarios from 25 bundles on the 12 new tables, 409 judge-correct, 246
  where MiniMax-M3 agrees (60%; GLM agreed more often on v2, MiniMax is the weaker solver). Scenarios in
  `dev/dev_v3_scenarios.json` are left out of training.
- `chatml/v3_pub` exported locally to `runs/export/v3_pub/` (`export_v3.py`, `stats.json`), **not uploaded yet**:
  51,747 train = v2_pub 28,730 + v3 2,986 + rename 6,158 + distract 7,209 + repair 2,834 + v3 rename 1,171 + v3
  distract 1,208 + v3 repair 1,451; val 1,245 (v2_pub val + dev v3 246); eval prompts of v2_pub + `devv3_{plain,hints}`.
  All under 3,000 tokens; no eu_nuts; no dev v3 question in train (3 short dev v1 / gold v1 questions already
  overlapped in v2_pub, on other tables or bundles). Augmentation is 37% of train and the new v3 pairs only 6%:
  consider upsampling v3 or capping rename/distract when training.
- `augment.py` on v2_pub train (free): 6,158 renamed pairs (camel / PascalCase+camel / prefixed tables, other geometry
  names), each verified by running original vs renamed SQL on renamed views (27 dropped: 21 mismatches, mostly LIMIT
  ties; 6 binder errors); 7,209 distractor pairs (1-2 extra cards, half from the same city/country). No UPPER_SNAKE:
  DuckDB folds unquoted identifiers, so it changes nothing. Length cap 3,000 tokens (Qwen3 tokenizer; `tokenizers<1`,
  1.0 changed its API). Output in `runs/aug/v2_pub/`.
- `repair.py`: 2,834 repair pairs from 3,000 v2_pub pairs (wrong column/table, PostGIS names, integer SRIDs, arrow
  lambdas, missing ::GEOMETRY, double-quoted strings, GROUP BY item dropped), each with the real DuckDB error (first
  line). One-turn format (`student.repair_prompt`: prompt + failed query + error -> fix), because
  `train_on_responses_only` would otherwise train on the failed query. The demo's retry step should send the same text.
- Dev v3: `dev_split.py pick3/write3`, 3 scenarios per bundle on the 12 new tables; solver MiniMax-M3 via
  `GAZET_SOLVER` (GLM may be Z.ai-served, so not even as a filter). `export_v3.py` builds `chatml/v3_pub`.
- v3 pairs augmented the same way (`runs/aug/v2_pub/v3/`, rename share 0.5, distract 0.4, repairs from 1,500).
- Modal (2026-12-17): tokens in the repo's `.env` (gitignored; `set -a; . ./.env; set +a`), Modal secret `huggingface`
  (HF_TOKEN), volume `gazet-runs` (runs, HF cache, unpublished data under `data/`). `finetune/modal_sft.py` runs
  `train_hf_jobs_qwen35.main()` unchanged on an A100-80GB (new flags: `--no-upload`; env `GAZET_RUN_ROOT`,
  `GAZET_DATA_ROOT`). Score locally with `PRED_ROOT=runs/modal ./score_run.sh RUN` after
  `modal volume get gazet-runs RUN/predictions runs/modal/RUN/`. Reproduction of `sql-v2-q3-06b-pub`
  (`modal-repro-sql-v2-q3-06b-pub`, same settings): eval loss within 0.001 of the original at every step, 19.9 min
  training (HF Jobs 18.5); plain lenient gold v1 45.4 (orig 44.7), gold v2 46.0 (43.1), dev v1 74.9 (74.2),
  dev new 66.8 (68.7): within noise. ~$2 incl. image build and predictions.
- `sql-v3-q3-06b` (SFT on v3_pub, same recipe; `eval/sql-v3-q3-06b/report.txt`, in gazet-models): plain lenient
  gold v1 48.5 (+3.1 vs the repro), **gold v2 59.1 (+13.1)**, dev v1 78.1 (+3.2), dev new 68.7, dev v3 82.5 (+35.8).
  Beats rl2-q3-06b-pub-lr1e5 on gold v2 (53.3) and dev v1 (77.7); below it on gold v1 (56.4). Next: GRPO from it.
- `rl-v3-q3-06b` (GRPO from sql-v3-q3-06b on `rl/v3_pub` = rl/v2_pub + 601 v3 questions; `eval/rl-v3-q3-06b/report.txt`,
  in gazet-models): plain lenient gold v1 50.5 (+2.0 vs SFT), gold v2 58.4, dev v1 81.9 (+3.8), dev new 73.8 (+5.1),
  dev v3 81.3. Prefilter 46 min (vLLM 7 min of it), 167 steps 47 min. vs the demo model rl2-q3-06b-pub-lr1e5: better
  on gold v2 (+5) and dev v1 (+4), worse on gold v1 (-6). Not swapped into the demo yet (gold v1 is the main metric).
  Options: a second GRPO round from rl-v3 (`--prefilter-from` is not reusable: new start model), or SFT with the v3
  pairs upsampled.
- `sql-v3up3-q3-06b` (v3 pairs x3, `chatml/v3_up3_pub`; `eval/sql-v3up3-q3-06b/report.txt`): no gain over sql-v3
  (gold v1 45.7, -2.8, within noise), so no GRPO from it. The gold v1 gap to rl2 is mostly output columns: v3 models
  return CD_MUN (code) where the question asks for NM_MUN (name) on br_sp_municipalities; rl2 learned over two RL
  rounds to add identifying columns (name omitted in 9/98 gold v1 answers vs 21 for rl-v3). Next: second GRPO round
  from rl-v3-q3-06b.
- **`rl2-v3-q3-06b`** (second GRPO round from rl-v3; `eval/rl2-v3-q3-06b/report.txt`, in gazet-models with GGUF
  q8_0/q4_k_m): plain lenient gold v1 52.9, **gold v2 65.0**, dev v1 81.3, dev new 74.4, dev v3 81.7. vs the old demo
  model rl2-q3-06b-pub-lr1e5 (paired 95%): gold v2 +11.7 [+3.6, +19.7], dev v1 +3.6 [+0.9, +6.4], gold v1 -3.4
  [-8.6, +2.1] (n.s.). Name column omitted 13/98 (rl-v3 21). GGUF q8_0 checked under llama.cpp: 20/40 gold v1 =
  GPU answers, 4.9 s/query on the laptop. `demo/app.py` now defaults to it (on feat/data-v3, not merged).
  Modal spend for all of this: see `modal billing summary` (~$27 after round 2).
- Demo retry (2026-12-18): `demo/app.py` sends a failed query back with `student.repair_prompt` (prompt + failed query +
  DuckDB error, first line as in `harness.exec_one`), up to `REPAIR_TRIES` (default 2: repair pairs fix one error
  each). Not retried: the read-only guard and timeouts. Tested with a query holding two mistakes (wrong table name +
  ST_DistanceSphere): both fixed, under 1 s each, 5 rows.
- PR #21 (feat/data-v3 -> main) opened 2026-12-18, not merged. The Overture 2026-11-18.0 switch was already merged as
  PR #20 on 2026-12-16.
- pass@8 (`eval/passk_v3/report.txt`): rl2-v3 gold v1 greedy 52.9 -> pass@8 66.7 (33% never solved), gold v2
  65.0 -> 80.3; demo model rl2 gold v1 56.4 -> 71.5. Never-solved gold v1: 43/97 right rows but wrong columns or
  values, on coded/non-English schemas. Decision (Daniel, 2026-12-18): option A, targeted data v3.1, then SFT + GRPO.
- Data v3.1: `v31names` split (`harness.V31_NAMES_BUNDLES`, `NAMES_SKILLS`: name vs code columns, official vs computed
  values) via `train_v31.sh` ($1.73, 1,147 judge-correct, 1,114 after filters); `augment.py --styles abbrev,foreign`
  (columns as NM_MUN / CAP_MW or pt/es/fr words, table names kept; renamed views in schema `aug`), 6,784 checked
  pairs. `chatml/v31_pub` (59,645 train) on the Hub.
- `sql-v31-q3-06b` (`eval/sql-v31-q3-06b/report.txt`): gold v1 51.9 (+3.4 vs sql-v3, n.s.), name column omitted 4/98
  (sql-v3 27, rl2-v3 13), br_sp_municipalities 37/57 (best of any model); gold v2 57.7 (hinted -6.6, borderline).
  PR #21 was merged 2026-12-18; the later commits are on `feat/data-v31`.
- **`rl-v31-q3-06b`** (GRPO from sql-v31; `eval/rl-v31-q3-06b/report.txt`, in gazet-models with GGUF): plain lenient
  gold v1 55.3, gold v2 61.3, dev v1 81.3, dev new 74.4, dev v3 85.4; name column omitted 3/98. vs the old demo model:
  gold v1 -1.0 (n.s.), gold v2 +8.0, dev v1 +3.6 (paired): the first v3 model not worse anywhere. vs rl2-v3: gold v1
  +2.4, gold v2 -3.6 (both n.s.).
- **`rl2-v31-q3-06b`** (short second round: rl-v31's prefilter questions, 100 steps, ~$2.5;
  `eval/rl2-v31-q3-06b/report.txt`, in gazet-models with GGUF): plain lenient **gold v1 58.4** (hints 63.9), gold v2
  61.3 (70.1), dev v1 82.5, dev new 73.5, dev v3 82.9. vs the old demo model: gold v1 +2.1 (n.s.), gold v2 +8.0, dev
  v1 +4.8 (paired, beyond noise). Best public small SQL model; default of the Gradio demo (feat/data-v31) and the
  browser SQL tab (feat/browser-sql-tab). Modal spent: $39.85 of ~$42 ($30 credits + $9.85 billed).
  Browser SQL tab: PR #23 (`feat/browser-sql-tab`).
- Published 2026-12-20 (after merging #23 and #24): `data/train_v3.parquet` (4,628 judge-correct v3 / v3.1 pairs,
  `in_dev_v3` flag) and `data/generated_v3_all.parquet` (all 5,040) in gazet-sql-data (`publish_generated.py`; judge
  reasons left out, as for v1); per-question eval results, pass@8 and GGUF checks under `<run>/eval/` in gazet-models
  for every v3 / v3.1 run. Nothing of this work is local-only any more except `runs/` working files.
- `modal_grpo.py::sample`: pass@8 samples via Unsloth's vLLM (plain `vllm.LLM` needs nvcc, missing in the image),
  uploaded to `<run>/samples/` for `passk.py`.
- GRPO on Modal: `finetune/modal_grpo.py` (`--vllm`: Unsloth fast_inference, vLLM rollouts and prefilter; pinned
  unsloth 2026.12.10 / vllm 0.33.0 / torch 2.14.0 / transformers 5.18.0 / trl 1.20.0). Probe 512 samples in 3 s;
  smoke run 3 steps in 2.2 min. Start models, data and the lake can come from the volume (`/runs`, `/runs/data`).
- Published 2026-12-17: `chatml/v3_pub`, 12 new lake tables, schema_cards.json and the card in gazet-sql-data;
  `modal-repro-sql-v2-q3-06b-pub` and `sql-v3-q3-06b` in gazet-models. Daniel: always publish data and models and
  push the branch (PRs and merges still need asking).

Next, in order:
1. `setsid nohup bash train_v3.sh 120 > runs/v3/train.log 2>&1 < /dev/null &` (needs the lake including the v3
   tables: the public lake is in `developmentseed/gazet-sql-data/lake/`, without eu_nuts_regions; then
   `build_lake_v3.py`).
2. Free augmentation of `chatml/v2_pub` (on the Hub, 28,730 pairs): renamed tables and columns in other naming
   styles, and 1-2 distractor tables in the prompt (schema selection), each checked by running the renamed SQL
   against renamed views and comparing results with the original. Keep prompts under the 3,072-token training
   length (v2_pub max is ~6.6k characters).
3. Repair pairs (failed SQL + DuckDB error -> correct SQL): from sampled model failures on training questions, plus
   mechanical corruptions of correct SQL (wrong column, PostGIS-isms, arrow lambdas, missing ::GEOMETRY casts)
   with the real error message. Needs a repair prompt format in `student.py` (and the demo's retry step). The RL
   prefilter file on the Hub holds question IDs only, not the sampled answers.
4. Export `chatml/v3_pub` = v2_pub + v3 pairs + augmentation + repairs; fresh dev pairs on the v3 tables.
5. Train on Modal (port `finetune/train_hf_jobs_qwen35.py` / `train_grpo_hf_jobs.py`; sample with vLLM).

Environment notes (2026-12-16): the laptop has no valid HF token (expired OAuth) and no Modal credentials. The cloud
environment `credentials-enabled` has both and reaches HF and Overture S3, but blocked `extensions.duckdb.org`, so
DuckDB cannot load `spatial` / `httpfs` there until that host is allowed. `web/public/models/*.gguf` are dangling
symlinks on the laptop; run the web e2e tests with `VITE_MODEL_URL` pointing at the Hub.

## Browser SQL tab (2026-12-18, branch `feat/browser-sql-tab`, not merged, no PR)

`web/` got a second tab, "SQL": `rl2-v31-q3-06b` q4_k_m (397 MB; earlier rl2-v3-q3-06b, rl-v31-q3-06b) in wllama plus DuckDB-WASM on the
public lake tables, with demo/app.py's repair retry. Details and numbers in `web/README.md` ("SQL tab").
- DuckDB: the tab loads its own DuckDB-WASM **1.33.1-dev136.0 = DuckDB 2.0.1** (npm alias `duckdb-wasm-v2`); Places
  stays on 1.32.0 (1.4.3). Reference SQL vs Python 2.0.0, same result: 1.32.0 305/346, 1.33.1-dev57.0 (1.5.4)
  344/346, dev136 345/346. DuckDB-WASM 2.0 cannot read GeoParquet columns without `crs` (`stoi: no conversion`),
  so the page reads WKB and labels the CRS from the `geo` metadata, matching `harness.con()`.
- Prompts are byte-identical to training (unit test against `student.py` and the Qwen3 tokenizer template; all 40
  e2e prompts equal `chatml/v3_pub/eval/*_plain.jsonl`). q4_k_m in the browser (rl2-v31-q3-06b): 24/40 execution match =
  24/40 for the GPU answers on the same ids (20 dev v3 + 20 gold v1); 24.3 s median per answer on the laptop (CPU, 4
  threads). Earlier: rl-v31 26/40 (= GPU), rl2-v3 24/40 (GPU 26/40).
- Model downloads only after a confirmation dialog; cached in OPFS afterwards. Memory: renderer ~2.3 GB with both
  tabs' models loaded, up to 3.9 GB after 20 tables.
- If `student.py` prompts change, update `web/src/sqlprompt.ts` and rerun `web/scripts/make_sql_fixtures.py`.

## Gold set: how it was built (done 2026-10-29)

`harness.py prompts` (eval split) -> `or_generate.py` -> `collect.py` -> `harness.py validate` ->
`judge.py run` -> `consistency.py run` (solver agreement + `LIMIT` tie check) -> `gold.py sheet` ->
blind review -> `gold.py write`. Numbers are in FINDINGS Experiment 7. The review was done by Claude,
blind to judge and solver. Grades are in `gold/grading/grades.json` and reasons for every rejection
in `notes.json`, so Daniel can audit or override and then rerun `gold.py write`.

Gold record: `id, question, tables, sql, difficulty, skill, n_rows, cols, source`. Score a model by
executing `sql` and its prediction on the lake and comparing with `consistency.compare_results`
(row/column-order-insensitive, numbers to 3 / 2 significant figures, and now nested lists too).

## Next step: eval harness on the gold set

- `eval_small.py` still reads the pilot pairs. Switch it to `gold/gold_v1.jsonl`, reuse
  `consistency.compare_results` (or `_compare_isolated`, for crash safety) instead of its own `match`, and
  report exact / lenient execution match by difficulty and skill. Give the model the same prompt as
  the solver (`consistency.SYSTEM` + schema cards of `tables` + question).
- Run a strong open model through it first (DeepSeek or GLM) to get a reference ceiling before the small models.

## After that

1. Training set: ~20k pairs from `BUNDLES` (training tables only). Generation now has the CRS
   relabelling and the lambda rule, which pushed execution to 99% in the last gold round. Mix agent-style and human-style
   questions, and add repair examples (failed SQL + error -> fixed SQL) from the retry step.
2. Fine-tune a size sweep with `finetune/` (Qwen2.5-Coder-0.5B, Qwen3-0.6B, Qwen2.5-Coder-1.5B). Plot
   execution match against laptop latency with `run_evals.sh` + `eval_small.py`. All are at 0% before
   fine-tuning.
3. Later: reinforcement learning with an execution-match reward (Microsoft FrogNano-style), and a full-width
   Dutch table as a schema-selection test.

## Open questions for Daniel

- Confirm or adjust the held-out tables: uk_police_crimes, nl_municipalities, br_fire_hotspots,
  br_sp_municipalities, sg_parks, zm_health_facilities, power_plants, tokyo_places.
- Licences to check before publishing derived data: INPE fire data, GBFS feeds, DataMeet India
  districts. Paris data is ODbL. If Muse Spark Open were ever used, derived models must say
  "Built with Muse Spark Open".
- Whether to report the DuckDB 2.0 segfault upstream (ordered aggregate + `ST_Extent_Agg` in one query).
- CRS labels: the lake views now relabel all lon/lat to `EPSG:4326`. Real user files will mix
  `OGC:CRS84` and `EPSG:4326`. Decide whether training should also include some mixed-label tables, so the
  model learns the `::GEOMETRY` cast for cross-source joins.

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
| `build_lake.py`, `build_lake_world.py` | data lake builders (licences in `LICENSES`) |
| `pilot/`, `round_v3/`, `judge_calibration/` | committed snapshots, including all hand grades |
| `FINDINGS.md` | full experiment log with numbers |
