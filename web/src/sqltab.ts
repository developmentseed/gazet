/**
 * The "SQL" tab: question + lake tables -> DuckDB spatial SQL from the fine-tuned model -> result table
 * and map. The browser port of dataset/generative/demo/app.py, without value hints and uploads.
 *
 * Nothing of the model is downloaded until the user confirms the dialog; a cached model loads without asking.
 */

import { mapReady, showResult } from './map.ts';
import { SQL_DUCKDB } from './sqlbuild.ts';
import { type QueryResult, SqlDb } from './sqldb.ts';
import { formatSql } from './sqlformat.ts';
import { cachedBytes, SqlModel } from './sqlmodel.ts';
import { answer, MAX_FEATURES, MAX_ROWS, runSql, type SqlAnswerRun } from './sqlrun.ts';

const MODEL_URL =
  import.meta.env.VITE_SQL_MODEL_URL ??
  'https://huggingface.co/developmentseed/gazet-models/resolve/main/rl2-v31-q3-06b/gguf/gazet-rl2-v31-q3-06b-q4_k_m.gguf';
const DATA_URL = import.meta.env.VITE_SQL_DATA_URL ?? 'https://huggingface.co/datasets/developmentseed/gazet-sql-data/resolve/main/';
const MODEL_NAME = 'rl2-v31-q3-06b';
const MODEL_MB = 397;
const SKIP = new Set(['divisions_area', 'eu_nuts_regions']); // not SQL tables / not in the public lake

// From demo/app.py: tables seen in training, then tables never seen in training.
// Each example was asked to the model in the page and its answer checked against reference SQL in Python DuckDB
// (2026-12-20): right answer, and something on the map. Dropped then: solar plants over 100 MW (model wrote 100000),
// bicycle thefts ('bicycle_theft' vs 'bicycle-theft' in the data), top 20 fire hotspots (model kept 2), Berlin
// museums (taxonomy.primary: 145 of 254). Keep only examples that pass such a check.
const EXAMPLES: [string[], string][] = [
  [['paris_velib_stations'], "Vélib' stations within 500 m of the Eiffel Tower (longitude 2.2945, latitude 48.8584), nearest first, with their capacity and lon and lat"],
  [['countries'], 'Countries in South America with their population, and their shapes as GeoJSON'],
  [['us_counties'], 'The 10 largest counties in California by land area, with their shapes as GeoJSON in longitude/latitude'],
  [['uk_districts_bng'], 'The 10 largest districts in the UK by area in km2, with their shapes as GeoJSON in longitude/latitude'],
  [['ch_cities_lv95'], 'Swiss cities with more than 100,000 inhabitants, with their population and lon and lat'],
  [['ports', 'countries'], 'Ports in Japan, with lon and lat'],
  [['lisbon_places'], 'Cafes within 300 m of longitude -9.1393, latitude 38.7139, nearest first, with lon and lat'],
  [['volcano_eruptions'], 'Volcanic eruptions since 1900 with an explosivity index (VEI) of 4 or more, with lon and lat'],
  [['tsunami_events'], 'Tsunamis with waves higher than 20 m, with the year, the country and lon and lat'],
];

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;

interface Cards {
  duckdb_version: string;
  held_out: string[];
  cards: Record<string, string>;
}

let cards: Cards | null = null;
let model: SqlModel | null = null;
let modelLoading: Promise<SqlModel | null> | null = null;
let db: Promise<SqlDb> | null = null;
let selected: string[] = ['power_plants', 'countries'];
let busy = false;
let started = false;
let constrained = () => false;

const label = (t: string) => (cards?.held_out.includes(t) ? `${t} (new)` : t);
const secs = (s: number) => `${s.toFixed(1)} s`;

function setStatus(text: string, error = false): void {
  const el = $('sql-status');
  el.textContent = text;
  el.classList.toggle('error', error);
}

function openDb(): Promise<SqlDb> {
  db ??= SqlDb.open(SQL_DUCKDB, new URL('lake/', new URL(DATA_URL, location.href)).href);
  return db;
}

function renderTables(): void {
  const box = $('sql-tables');
  box.replaceChildren();
  for (const t of selected) {
    const chip = document.createElement('span');
    chip.className = 'chip';
    chip.dataset.table = t;
    const x = document.createElement('button');
    x.type = 'button';
    x.className = 'chip-x';
    x.textContent = '×';
    x.title = `Remove ${t}`;
    x.addEventListener('click', () => {
      selected = selected.filter((s) => s !== t);
      renderTables();
    });
    chip.append(label(t), x);
    box.append(chip);
  }
  const add = $<HTMLSelectElement>('sql-add');
  for (const o of add.options) if (o.value) o.disabled = selected.includes(o.value);
}

function setModelRow(...nodes: (Node | string)[]): void {
  $('sql-model').replaceChildren(...nodes);
}

function notLoadedRow(): void {
  const b = document.createElement('button');
  b.type = 'button';
  b.textContent = `Download the model (~${Math.round(MODEL_MB / 10) * 10} MB)`;
  b.addEventListener('click', () => askDownload());
  setModelRow('Model not loaded. You can still run your own SQL below. ', b);
  document.body.dataset.sqlModel = 'none';
}

/** Load the model (from the cache, or downloading it); progress in the model row. */
function loadModel(cached: boolean): Promise<SqlModel | null> {
  modelLoading ??= (async () => {
    const progress = document.createElement('progress');
    progress.max = 1;
    progress.value = 0;
    const text = document.createElement('span');
    text.textContent = cached ? 'Loading the model from this browser’s cache…' : `Downloading ${MODEL_NAME}…`;
    setModelRow(text, progress);
    document.body.dataset.sqlModel = 'loading';
    openDb().catch(() => {});
    const t0 = performance.now();
    try {
      model = await SqlModel.load(MODEL_URL, (loaded, total) => {
        progress.value = total ? loaded / total : 0;
        if (!cached && total) text.textContent = `Downloading ${MODEL_NAME}: ${(loaded / 1e6).toFixed(0)} / ${(total / 1e6).toFixed(0)} MB`;
      });
      const s = (performance.now() - t0) / 1000;
      setModelRow(`${MODEL_NAME} (q4_k_m) ready${cached ? ', from the browser cache' : ''} · loaded in ${secs(s)} · ${model.threads()} threads`);
      document.body.dataset.sqlModel = 'ready';
      document.body.dataset.sqlModelSeconds = String(s);
      return model;
    } catch (e) {
      modelLoading = null;
      notLoadedRow();
      setStatus(`Could not load the model: ${(e as Error).message}`, true);
      console.error(e);
      return null;
    }
  })();
  return modelLoading;
}

/** The download dialog; resolves once the user chose. */
function askDownload(): Promise<boolean> {
  const dialog = $<HTMLDialogElement>('sql-download');
  const mobile = $('sql-mobile');
  mobile.classList.toggle('warn', constrained());
  if (constrained()) mobile.textContent = 'This looks like a phone or tablet: not recommended here. The model needs about 1.5 GB of memory and the tab may crash.';
  return new Promise((resolve) => {
    const done = (ok: boolean) => {
      $('sql-ok').removeEventListener('click', onOk);
      $('sql-cancel').removeEventListener('click', onCancel);
      dialog.removeEventListener('cancel', onCancel);
      if (dialog.open) dialog.close();
      if (ok) loadModel(false);
      else if (!model) notLoadedRow();
      resolve(ok);
    };
    const onOk = () => done(true);
    const onCancel = (e?: Event) => {
      e?.preventDefault();
      done(false);
    };
    $('sql-ok').addEventListener('click', onOk);
    $('sql-cancel').addEventListener('click', onCancel);
    dialog.addEventListener('cancel', onCancel); // Escape key
    dialog.showModal();
  });
}

function cell(v: unknown, geometry: boolean): string {
  if (v === null || v === undefined) return '';
  if (geometry && typeof v === 'string') {
    const type = /"type":"(\w+)"/.exec(v)?.[1] ?? 'geometry';
    return `${type} (${v.length > 2000 ? `${(v.length / 1000).toFixed(0)} kB` : `${v.length} chars`})`;
  }
  const s = typeof v === 'object' ? JSON.stringify(v) : String(v);
  return s.length > 120 ? `${s.slice(0, 117)}...` : s;
}

function renderTable(r: QueryResult & { geometry: string[] }): void {
  const t = $<HTMLTableElement>('sql-table');
  t.replaceChildren();
  const head = t.createTHead().insertRow();
  for (const c of r.columns) {
    const th = document.createElement('th');
    th.textContent = c.name;
    head.append(th);
  }
  const body = t.createTBody();
  const geo = r.columns.map((c) => r.geometry.includes(c.name));
  for (const row of r.rows.slice(0, MAX_ROWS)) {
    const tr = body.insertRow();
    row.forEach((v, i) => {
      const td = tr.insertCell();
      td.textContent = cell(v, geo[i]);
      if (!geo[i] && v !== null && String(v).length > 40) td.title = String(typeof v === 'object' ? JSON.stringify(v) : v);
    });
  }
  const n = r.rows.length;
  $('sql-result-meta').textContent =
    `${n === MAX_FEATURES ? `first ${n}` : n} row${n === 1 ? '' : 's'}${n > MAX_ROWS ? `, table shows ${MAX_ROWS}` : ''} · ${r.seconds.toFixed(2)} s`;
  $('sql-result-box').hidden = false;
}

const LON = ['lon', 'lng', 'longitude', 'x', 'centre_lon', 'center_lon'];
const LAT = ['lat', 'latitude', 'y', 'centre_lat', 'center_lat'];

/** A GeoJSON geometry from a cell (JSON text or an already parsed object) whose first coordinate is lon/lat, else null. */
export function geojsonLonLat(v: unknown): GeoJSON.Geometry | null {
  let g: any = v;
  if (typeof v === 'string') {
    if (!v.startsWith('{"type"')) return null;
    try { g = JSON.parse(v); } catch { return null; }
  }
  if (!g || typeof g !== 'object' || typeof g.type !== 'string' || !('coordinates' in g || 'geometries' in g)) return null;
  let c: any = g.coordinates ?? g.geometries?.[0]?.coordinates;
  while (Array.isArray(c) && Array.isArray(c[0])) c = c[0];
  return Array.isArray(c) && Math.abs(c[0]) <= 180 && Math.abs(c[1]) <= 90 ? g : null;
}

/** Map features: GeoJSON geometry columns, or else lon/lat columns (as demo/app.py `features`). */
export function features(r: QueryResult & { geometry: string[] }): GeoJSON.Feature[] {
  const names = r.columns.map((c) => c.name);
  // GEOMETRY columns (sent as GeoJSON by display()), plus text columns holding GeoJSON the query made itself
  // (ST_AsGeoJSON: "with their shapes as GeoJSON"); those count only with lon/lat coordinates, as nothing reprojects them.
  const geoIdx = r.geometry.map((g) => names.indexOf(g));
  names.forEach((_, i) => {
    if (!geoIdx.includes(i) && r.rows.some((row) => geojsonLonLat(row[i]))) geoIdx.push(i);
  });
  const lon = names.findIndex((n) => LON.includes(n.toLowerCase()));
  const lat = names.findIndex((n) => LAT.includes(n.toLowerCase()));
  const out: GeoJSON.Feature[] = [];
  for (const row of r.rows) {
    const props: Record<string, string> = {};
    row.forEach((v, i) => {
      if (!geoIdx.includes(i) && v !== null) props[names[i]] = cell(v, false).slice(0, 80);
    });
    if (geoIdx.length) {
      for (const i of geoIdx) {
        const g = geojsonLonLat(row[i]);
        if (g) out.push({ type: 'Feature', geometry: g, properties: props });
      }
    } else if (lon >= 0 && lat >= 0) {
      const x = Number(row[lon]);
      const y = Number(row[lat]);
      if (row[lon] !== null && row[lat] !== null && Math.abs(x) <= 180 && Math.abs(y) <= 90) {
        out.push({ type: 'Feature', properties: props, geometry: { type: 'Point', coordinates: [x, y] } });
      }
    }
  }
  return out;
}

function showSql(sql: string, meta = ''): void {
  $<HTMLTextAreaElement>('sql-sql').value = formatSql(sql);
  $('sql-sql-meta').textContent = meta;
  $('sql-sql-box').hidden = false;
}

function clearOutput(): void {
  for (const id of ['sql-result-box', 'sql-sql-box', 'sql-prompt-box']) $(id).hidden = true;
  mapReady.then(() => showResult({ type: 'FeatureCollection', features: [] }, 'sql'));
}

async function showRows(r: QueryResult & { geometry: string[] }): Promise<number> {
  renderTable(r);
  const feats = features(r);
  await mapReady;
  showResult({ type: 'FeatureCollection', features: feats }, 'sql');
  return feats.length;
}

function statusOf(run: SqlAnswerRun, nFeatures: number): string {
  const [first, ...retries] = run.attempts;
  let s = `Model: ${secs(first.modelSeconds)} (${first.promptTokens} prompt tokens, ${first.outputTokens} answer tokens).`;
  run.attempts.forEach((a, i) => {
    if (a.error && i < run.attempts.length - 1) s += ` Attempt ${i + 1} failed (${a.error.slice(0, 120)}); retried in ${secs(retries[i].modelSeconds)}.`;
  });
  if (run.result) {
    const n = run.result.rows.length;
    s += ` Query: ${n} row${n === 1 ? '' : 's'} in ${run.result.seconds.toFixed(2)} s${n === MAX_FEATURES ? ` (first ${MAX_FEATURES})` : ''}.`;
    s += nFeatures ? ` ${nFeatures} on the map.` : ' No geometry or lon/lat columns, so nothing to map.';
  } else s += ` Query failed: ${run.error}`;
  return s;
}

/** Ask the model and run its SQL (the Run button). Returns the run, for scripted use. */
async function ask(tables: string[], question: string): Promise<SqlAnswerRun | null> {
  if (busy) return null;
  if (!tables.length || !question.trim()) {
    setStatus('Pick at least one table and ask a question.', true);
    return null;
  }
  if (!model) {
    const ok = modelLoading ? true : await askDownload();
    if (!ok) return null;
    setStatus('Waiting for the model…');
    if (!(await modelLoading)) return null;
  }
  busy = true;
  $<HTMLButtonElement>('sql-go').disabled = true;
  clearOutput();
  const t0 = performance.now();
  try {
    const run = await answer(model!, await openDb(), cards!.cards, tables, question, (m) => setStatus(`${m[0].toUpperCase()}${m.slice(1)}…`));
    showSql(run.sql, `${run.attempts.length} attempt${run.attempts.length === 1 ? '' : 's'}`);
    $('sql-prompt').textContent = run.shownPrompt;
    $('sql-prompt-meta').textContent = run.attempts.length > 1 ? 'repair prompt of the last retry' : `${run.attempts[0].promptTokens} tokens`;
    $('sql-prompt-box').hidden = false;
    const n = run.result ? await showRows(run.result) : 0;
    setStatus(statusOf(run, n), !run.result);
    document.body.dataset.sqlRuns = String(Number(document.body.dataset.sqlRuns ?? 0) + 1);
    console.info(`SQL tab: ${((performance.now() - t0) / 1000).toFixed(1)} s`);
    return run;
  } catch (e) {
    setStatus(`Failed: ${(e as Error).message}`, true);
    console.error(e);
    return null;
  } finally {
    busy = false;
    $<HTMLButtonElement>('sql-go').disabled = false;
  }
}

/** Run the SQL in the box as it is (no model needed). */
async function runEdited(): Promise<void> {
  if (busy) return;
  const sql = $<HTMLTextAreaElement>('sql-sql').value;
  busy = true;
  try {
    const conn = await openDb();
    setStatus('Loading tables…');
    await conn.ensureTables(selected);
    setStatus('Running the query…');
    const r = await runSql(conn, sql);
    const n = await showRows(r);
    setStatus(`Query: ${r.rows.length} rows in ${r.seconds.toFixed(2)} s.${n ? ` ${n} on the map.` : ''}`);
  } catch (e) {
    setStatus(`Query failed: ${String((e as Error).message).split('\n')[0].slice(0, 300)}`, true);
  } finally {
    busy = false;
  }
}

function setup(): void {
  const add = $<HTMLSelectElement>('sql-add');
  for (const t of Object.keys(cards!.cards).filter((t) => !SKIP.has(t)).sort()) {
    const o = document.createElement('option');
    o.value = t;
    o.textContent = label(t);
    add.append(o);
  }
  add.addEventListener('change', () => {
    if (add.value && !selected.includes(add.value)) selected = [...selected, add.value];
    add.value = '';
    renderTables();
  });
  renderTables();
  const q = $<HTMLTextAreaElement>('sql-question');
  const go = () => ask(selected, q.value);
  $('sql-go').addEventListener('click', go);
  q.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      go();
    }
  });
  $('sql-run').addEventListener('click', runEdited);
  for (const [tables, question] of EXAMPLES) {
    const b = document.createElement('button');
    b.type = 'button';
    b.textContent = question;
    b.title = tables.map(label).join(', ');
    b.addEventListener('click', () => {
      selected = tables.filter((t) => t in cards!.cards);
      renderTables();
      q.value = question;
      go();
    });
    $('sql-examples').append(b);
  }
  $('sql-model-name').textContent = MODEL_NAME;
  $('sql-model-size').textContent = `${MODEL_MB} MB`;
}

/** Called on every switch to the SQL tab. */
export async function activate(opts: { isConstrainedDevice: () => boolean }): Promise<void> {
  constrained = opts.isConstrainedDevice;
  if (started) return;
  started = true;
  setStatus('Loading table list…');
  cards = await (await fetch(new URL('schema_cards.json', new URL(DATA_URL, location.href)))).json();
  setup();
  setStatus('');
  document.body.dataset.sqlReady = 'true';
  if (await cachedBytes(MODEL_URL)) loadModel(true);
  else await askDownload();
}

// For scripted runs (tests/e2e.mjs sqlui).
Object.assign(window, {
  gazetSql: {
    ask: (tables: string[], question: string) => {
      selected = [...tables];
      renderTables();
      $<HTMLTextAreaElement>('sql-question').value = question;
      return ask(tables, question);
    },
    unload: async () => {
      await model?.unload();
      model = null;
      modelLoading = null;
      notLoadedRow();
    },
  },
});
