import './style.css';
import { Db } from './db.ts';
import type { Candidate } from './format.ts';
import { Llm } from './llm.ts';
import { mapReady, showLayers, showResult } from './map.ts';
import { type Event, search } from './pipeline.ts';

const MODEL_URL = import.meta.env.VITE_MODEL_URL ?? './models/gazet-plan-v5-smol135-q8_0.gguf';
const DATA_URL = import.meta.env.VITE_DATA_URL ?? './data/';
// Each one checked end to end in the browser (tests/e2e.mjs search) with the right answer; mixed continents and plan operations.
const EXAMPLES = [
  'regions of Italy that touch the Adriatic Sea',
  'prefectures of Japan that border Tokyo',
  'regions of Kenya that border Somalia',
  'states of Mexico that touch both the Pacific Ocean and the United States',
  'regions of Morocco that do not touch the Atlantic Ocean',
  '10 km buffer along the border between Spain and France',
  'southern half of Norway',
  'the three largest regions of Brazil',
  'counties that border Loja',
];

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const form = $<HTMLFormElement>('form');
const input = $<HTMLInputElement>('query');
const button = $<HTMLButtonElement>('go');
const steps = $('steps');
const status = $('status');

function step(title: string, body: HTMLElement | string, meta = ''): void {
  const el = document.createElement('details');
  el.open = true;
  el.innerHTML = `<summary><span>${title}</span><span class="meta">${meta}</span></summary>`;
  if (typeof body === 'string') {
    const pre = document.createElement('pre');
    pre.textContent = body;
    el.append(pre);
  } else el.append(body);
  steps.append(el);
}

function candidatesTable(rows: Candidate[]): HTMLElement {
  const t = document.createElement('table');
  t.innerHTML = '<thead><tr><th>name</th><th>subtype</th><th>country</th><th>region</th><th>score</th></tr></thead>';
  const tb = document.createElement('tbody');
  for (const r of rows) {
    const tr = document.createElement('tr');
    tr.title = `${r.source} ${r.id}`;
    for (const v of [r.name, r.subtype, r.country, r.region, r.similarity?.toFixed(2)]) {
      const td = document.createElement('td');
      td.textContent = v ?? '';
      tr.append(td);
    }
    tb.append(tr);
  }
  t.append(tb);
  return t;
}

const secs = (s: number) => `${s.toFixed(1)} s`;

function render(ev: Event): void {
  switch (ev.type) {
    case 'places':
      step('Places', ev.places.join(' · '), `${secs(ev.answer.seconds)} · ${ev.answer.promptTokens} → ${ev.answer.outputTokens} tok`);
      break;
    case 'candidates':
      step('Candidates', candidatesTable(ev.candidates), secs(ev.seconds));
      break;
    case 'plan':
      step('Plan', JSON.stringify(ev.plan, null, 2), `${secs(ev.answer.seconds)} · ${ev.answer.promptTokens} → ${ev.answer.outputTokens} tok`);
      break;
    case 'sql': {
      step('SQL', ev.sql);
      (steps.lastElementChild as HTMLDetailsElement).open = false;
      break;
    }
    case 'status':
      status.textContent = ev.message;
      break;
    case 'result': {
      const n = ev.geojson.features.length;
      const a = document.createElement('a');
      a.textContent = 'Download GeoJSON';
      a.href = URL.createObjectURL(new Blob([JSON.stringify(ev.geojson)], { type: 'application/geo+json' }));
      a.download = 'gazet.geojson';
      step('Result', a, `${n} feature${n === 1 ? '' : 's'} · ${secs(ev.seconds)}`);
      showResult(ev.geojson);
      break;
    }
    case 'error':
      step('Error', ev.message);
      steps.lastElementChild?.classList.add('error');
      break;
  }
}

let llm: Llm;
let db: Db;
let busy = false;

async function run(query: string) {
  if (busy || !query.trim()) return;
  busy = true;
  button.disabled = true;
  steps.replaceChildren();
  status.textContent = 'Running…';
  const t = performance.now();
  try {
    for await (const ev of search(query, llm, db)) render(ev);
    status.textContent = `Done in ${secs((performance.now() - t) / 1000)}`;
  } catch (e) {
    render({ type: 'error', message: (e as Error).message });
    status.textContent = '';
    console.error(e);
  } finally {
    busy = false;
    button.disabled = false;
  }
}

form.addEventListener('submit', (e) => {
  e.preventDefault();
  run(input.value);
});
for (const q of EXAMPLES) {
  const b = document.createElement('button');
  b.type = 'button';
  b.textContent = q;
  b.addEventListener('click', () => {
    input.value = q;
    run(q);
  });
  $('examples').append(b);
}

async function init() {
  const progress = $<HTMLProgressElement>('model-progress');
  const dataStatus = $('data-status');
  try {
    [llm, db] = await Promise.all([
      Llm.load(MODEL_URL, (loaded, total) => {
        progress.value = total ? loaded / total : 0;
      }),
      Db.open(DATA_URL, (m) => {
        dataStatus.textContent = m;
      }),
      mapReady,
    ]).then(([l, d]) => [l, d] as const);
  } catch (e) {
    status.textContent = `Could not start: ${(e as Error).message}`;
    console.error(e);
    return;
  }
  $('loading').hidden = true;
  $('release').textContent = `Overture ${db.manifest.release}`;
  input.disabled = false;
  button.disabled = false;
  document.body.dataset.ready = 'true';
  input.focus();
  const q = new URLSearchParams(location.search).get('q');
  if (q) {
    input.value = q;
    run(q);
  }
}

/** Phones, tablets and low-memory devices, where ~200 MB of downloads and the in-page model can exhaust memory. */
function isConstrainedDevice(): boolean {
  const nav = navigator as Navigator & { userAgentData?: { mobile?: boolean }; deviceMemory?: number };
  if (nav.userAgentData?.mobile) return true;
  if (/Android|iPhone|iPad|iPod|Mobile|Silk|Kindle/i.test(navigator.userAgent)) return true;
  // iPadOS reports a desktop user agent; a touch-only screen this small is a tablet or phone.
  if (matchMedia('(pointer: coarse)').matches && !matchMedia('(pointer: fine)').matches && Math.min(screen.width, screen.height) <= 1024) return true;
  return nav.deviceMemory !== undefined && nav.deviceMemory <= 4;
}

const LOAD_OK = 'gazet-heavy-load-ok';

function start() {
  if (!isConstrainedDevice() || localStorage.getItem(LOAD_OK)) {
    init();
    return;
  }
  const dialog = $<HTMLDialogElement>('heavy-warning');
  const notLoaded = () => {
    status.innerHTML = '';
    const b = document.createElement('button');
    b.type = 'button';
    b.className = 'load-anyway';
    b.textContent = 'Load the model and data (~200 MB)';
    b.addEventListener('click', () => {
      b.remove();
      localStorage.setItem(LOAD_OK, '1');
      init();
    });
    status.append('Not loaded: this page is heavy on phones and tablets. ', b);
  };
  $('heavy-ok').addEventListener('click', () => {
    localStorage.setItem(LOAD_OK, '1');
    dialog.close();
    init();
  });
  $('heavy-cancel').addEventListener('click', () => dialog.close('cancel'));
  dialog.addEventListener('cancel', () => notLoaded());  // Escape key
  dialog.addEventListener('close', () => {
    if (dialog.returnValue === 'cancel') notLoaded();
  });
  dialog.showModal();
}

start();

// Tabs: Places (default) and SQL (experimental). The SQL tab's code, model and DuckDB build load on first use.
const SUBTITLES = {
  places: $('subtitle').textContent ?? '',
  sql: 'Text to SQL. A 0.6B model writes DuckDB spatial SQL for your question about public tables; DuckDB runs it on this page.',
};
let sqlTab: Promise<typeof import('./sqltab.ts')> | null = null;

function selectTab(tab: 'places' | 'sql'): void {
  for (const b of document.querySelectorAll<HTMLButtonElement>('#tabs [role=tab]')) {
    b.setAttribute('aria-selected', String(b.dataset.tab === tab));
  }
  $('places-pane').hidden = tab !== 'places';
  $('sql-pane').hidden = tab !== 'sql';
  $('subtitle').textContent = SUBTITLES[tab];
  document.body.dataset.tab = tab;
  mapReady.then(() => showLayers(tab === 'sql' ? 'sql' : 'result'));
  if (tab === 'sql') {
    sqlTab ??= import('./sqltab.ts');
    sqlTab.then((m) => m.activate({ isConstrainedDevice })).catch((e) => {
      $('sql-status').textContent = `Could not start the SQL tab: ${(e as Error).message}`;
      console.error(e);
    });
  }
}
for (const b of document.querySelectorAll<HTMLButtonElement>('#tabs [role=tab]')) {
  b.addEventListener('click', () => selectTab(b.dataset.tab as 'places' | 'sql'));
}
if (new URLSearchParams(location.search).get('tab') === 'sql') selectTab('sql');

// For scripted runs (tests/e2e.mjs).
Object.assign(window, {
  gazet: {
    run: async (query: string) => {
      const events: Event[] = [];
      for await (const ev of search(query, llm, db)) events.push(ev);
      return events;
    },
    plan: (query: string, candidates: Candidate[]) => llm.plan(query, candidates),
  },
});
