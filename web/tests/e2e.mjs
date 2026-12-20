// Browser checks in headless Chromium against the Vite dev server.
//
//   node tests/e2e.mjs model          replay gazet_compat prompts through the browser model (tests/model-check.html)
//   node tests/e2e.mjs search [q...]  run full searches on the demo page (model, index, Overture S3)
//   node tests/e2e.mjs sqlcompat [build...]  reference SQL on DuckDB-WASM builds vs Python DuckDB 2.0 (tests/sql-compat.html)
//   node tests/e2e.mjs sql            40 questions through the in-page SQL model (tests/sql-check.html)
//   node tests/e2e.mjs sqlui          the SQL tab end to end: dialog, download, a question, the map (screenshots)
//   PREVIEW=1 node tests/e2e.mjs ...  the same against the production build in dist/
//
// Needs public/models/ and public/data/ (see README.md).
import { execSync } from 'node:child_process';
import { writeFileSync } from 'node:fs';
import { chromium } from 'playwright';
import { createServer, preview } from 'vite';

const [mode = 'model', ...queries] = process.argv.slice(2);
// PREVIEW=1 tests the production build (npm run build first) instead of the dev server; BASE_URL=<url> tests a page
// served elsewhere (e.g. dist/ from a plain static server, as on GitHub Pages, or the deployed site).
const server = process.env.BASE_URL ? null : process.env.PREVIEW
  ? await preview({ preview: { port: 5199 }, logLevel: 'warn' })
  : await createServer({ server: { port: 5199 }, logLevel: 'warn' });
if (server && !process.env.PREVIEW) await server.listen();
const base = process.env.BASE_URL ?? 'http://localhost:5199';
const browser = await chromium.launch();
const page = await browser.newPage();
page.on('console', (m) => m.type() === 'error' && console.error('[page]', m.text()));
page.on('pageerror', (e) => console.error('[page error]', e.message));

/** RSS of this process's children (Chromium), MB: the sum and the largest process (the page's renderer). */
function browserRss() {
  const procs = execSync('ps -e -o pid=,ppid=,rss=').toString().trim().split('\n').map((l) => l.trim().split(/\s+/).map(Number));
  const kids = new Set([process.pid]);
  let grew = true;
  while (grew) {
    grew = false;
    for (const [pid, ppid] of procs) if (kids.has(ppid) && !kids.has(pid)) { kids.add(pid); grew = true; }
  }
  const rss = procs.filter(([pid]) => kids.has(pid) && pid !== process.pid).map(([, , r]) => r / 1024);
  return { total: rss.reduce((a, b) => a + b, 0), max: Math.max(0, ...rss) };
}
let peak = { total: 0, max: 0 };
const sampler = setInterval(() => {
  const r = browserRss();
  peak = { total: Math.max(peak.total, r.total), max: Math.max(peak.max, r.max) };
}, 1000);

try {
  if (mode === 'model') {
    await page.goto(`${base}/tests/model-check.html${process.env.CHECK_QUERY ?? ''}`);
    const r = await page.waitForFunction(() => window.result, null, { timeout: 30 * 60_000, polling: 1000 }).then((h) => h.jsonValue());
    writeFileSync('test-results-model.json', JSON.stringify(r, null, 1));
    const pct = (xs, f) => `${xs.filter(f).length}/${xs.length}`;
    const med = (xs) => xs.map((x) => x).sort((a, b) => a - b)[Math.floor(xs.length / 2)].toFixed(2);
    console.log(`isolated=${r.isolated} threads=${r.threads} model load ${r.loadSeconds.toFixed(1)} s`);
    console.log(`plans: same SQL as GPU ${pct(r.plans, (p) => p.same)}, invalid ${pct(r.plans, (p) => p.error)}, ` +
      `median ${med(r.plans.map((p) => p.seconds))} s, prompt ~${med(r.plans.map((p) => p.promptTokens))} tok`);
    console.log(`places: same as GPU ${pct(r.places, (p) => p.same)}, correct ${pct(r.places, (p) => p.correct)}, ` +
      `median ${med(r.places.map((p) => p.seconds))} s`);
    for (const p of r.plans.filter((p) => !p.same)) console.log('  plan differs', p.idx, p.family, p.text, p.error ?? '');
  } else if (mode === 'sqlcompat') {
    // Reference SQL on each DuckDB-WASM build vs Python DuckDB 2.0 (fixtures/sql_compat.json, scripts/sql_compat.py).
    const builds = queries.length ? queries : ['1.32.0', '1.33.1-dev136.0'];
    for (const b of builds) {
      const p = await browser.newPage();
      p.on('pageerror', (e) => console.error('[page error]', e.message));
      await p.goto(`${base}/tests/sql-compat.html?build=${b}${process.env.CHECK_QUERY ?? ''}`);
      const r = await p.waitForFunction(() => window.result, null, { timeout: 60 * 60_000, polling: 1000 }).then((h) => h.jsonValue());
      writeFileSync(`test-results-sqlcompat-${b}.json`, JSON.stringify(r, null, 1));
      console.log(`\n${b}: DuckDB ${r.version}${r.crsTypes ? '' : ' (no CRS types, no geometry_always_xy)'}`);
      for (const set of ['dev_v3', 'gold_v1', 'gold_v2', 'all']) {
        const xs = r.results.filter((x) => set === 'all' || x.set === set);
        const ok = xs.filter((x) => !x.refError);
        console.log(`  ${set.padEnd(8)} runs ${xs.filter((x) => x.runs).length}/${xs.length}, same result ${ok.filter((x) => x.exact).length}/${ok.length}` +
          ` (lenient ${ok.filter((x) => x.lenient).length})`);
      }
      console.log(`  broken queries: error text as Python's ${r.errors.filter((e) => e.same).length}/${r.errors.length}`);
      for (const e of r.errors.filter((e) => !e.same)) console.log(`    python: ${e.python}\n    wasm:   ${e.wasm}`);
      const errs = {};
      for (const x of r.results.filter((x) => !x.runs && !x.refError)) errs[x.error.slice(0, 70)] = (errs[x.error.slice(0, 70)] ?? 0) + 1;
      for (const [e, n] of Object.entries(errs).sort((a, b) => b[1] - a[1]).slice(0, 8)) console.log(`    ${n}x ${e}`);
      await p.close();
    }
  } else if (mode === 'sql') {
    const t = Date.now();
    await page.goto(`${base}/tests/sql-check.html${process.env.CHECK_QUERY ?? ''}`);
    const r = await page.waitForFunction(() => window.result, null, { timeout: 120 * 60_000, polling: 1000 }).then((h) => h.jsonValue());
    r.peakRssMb = peak;
    writeFileSync('test-results-sql.json', JSON.stringify(r, null, 1));
    const xs = r.results;
    const n = (f, ys = xs) => `${ys.filter(f).length}/${ys.length}`;
    const med = (ys) => [...ys].sort((a, b) => a - b)[Math.floor(ys.length / 2)];
    console.log(`isolated=${r.isolated} threads=${r.threads} DuckDB ${r.duckdb}; model ${(r.bytes / 1e6).toFixed(0)} MB, load ${r.loadSeconds.toFixed(1)} s`);
    console.log(`prompts identical to the evaluation prompts: ${n((x) => x.samePrompt)}; reference errors: ${xs.filter((x) => x.refError).length}`);
    for (const set of ['devv3', 'gold', 'all']) {
      const ys = xs.filter((x) => set === 'all' || x.set === set);
      console.log(`  ${set.padEnd(6)} browser q4_k_m: exec match ${n((x) => x.final.exact, ys)} (lenient ${n((x) => x.final.lenient, ys)}), ` +
        `first attempt ${n((x) => x.first.exact, ys)}; GPU answers ${n((x) => x.gpu.exact, ys)} (lenient ${n((x) => x.gpu.lenient, ys)}); ` +
        `same SQL text as GPU ${n((x) => x.sameText, ys)}; retried ${n((x) => x.attempts.length > 1, ys)}`);
    }
    console.log(`  seconds per answer: median ${med(xs.map((x) => x.seconds)).toFixed(1)}, mean ${(xs.reduce((a, x) => a + x.seconds, 0) / xs.length).toFixed(1)}; ` +
      `prompt tokens median ${med(xs.map((x) => x.attempts[0].promptTokens))}; total ${((Date.now() - t) / 1000).toFixed(0)} s`);
    console.log(`  peak RSS: Chromium total ${peak.total.toFixed(0)} MB, largest process ${peak.max.toFixed(0)} MB`);
    for (const x of xs.filter((x) => x.final.exact !== x.gpu.exact)) console.log(`  differs from GPU: ${x.id} browser=${x.final.exact} gpu=${x.gpu.exact}`);
  } else if (mode === 'sqlui') {
    // The SQL tab as a user meets it: dialog, Download, a question, the result on the map.
    const ctx = await browser.newContext({ viewport: { width: 1280, height: 860 } });
    const p = await ctx.newPage();
    p.on('console', (m) => m.type() === 'error' && console.error('[page]', m.text()));
    p.on('pageerror', (e) => console.error('[page error]', e.message));
    await p.goto(base);
    await p.waitForFunction(() => window.crossOriginIsolated, null, { timeout: 60_000 });
    await p.waitForFunction(() => document.body.dataset.ready === 'true', null, { timeout: 10 * 60_000 });
    const before = browserRss();
    await p.click('#tabs [data-tab=sql]');
    await p.waitForSelector('#sql-download[open]', { timeout: 60_000 });
    await p.screenshot({ path: 'test-results-sql-dialog.png' });
    const t0 = Date.now();
    await p.click('#sql-ok');
    await p.waitForFunction(() => document.body.dataset.sqlModel === 'ready', null, { timeout: 30 * 60_000 });
    const download = (Date.now() - t0) / 1000;
    const loaded = browserRss();
    // SQL_TABLES=a,b node tests/e2e.mjs sqlui "question"
    const question = queries[0] ?? 'Earthquakes of magnitude 5 or more, with lon and lat';
    const tables = (process.env.SQL_TABLES ?? 'usgs_earthquakes').split(',');
    const t1 = Date.now();
    const run = await p.evaluate(([t, q]) => window.gazetSql.ask(t, q), [tables, question]);
    const after = browserRss();
    console.log(`download + load ${download.toFixed(1)} s; answer ${((Date.now() - t1) / 1000).toFixed(1)} s`);
    console.log('SQL:', run?.sql);
    console.log('status:', await p.textContent('#sql-status'));
    console.log(`RSS MB (total/renderer): places loaded ${before.total.toFixed(0)}/${before.max.toFixed(0)}, + SQL model ` +
      `${loaded.total.toFixed(0)}/${loaded.max.toFixed(0)}, after a query ${after.total.toFixed(0)}/${after.max.toFixed(0)}, peak ${peak.total.toFixed(0)}/${peak.max.toFixed(0)}`);
    await p.waitForTimeout(1500);
    await p.screenshot({ path: 'test-results-sql.png' });
    // A second visit: the model comes from the cache, no dialog.
    await p.reload();
    await p.waitForFunction(() => document.body.dataset.ready === 'true', null, { timeout: 10 * 60_000 });
    await p.click('#tabs [data-tab=sql]');
    const t2 = Date.now();
    await p.waitForFunction(() => document.body.dataset.sqlModel === 'ready' || document.querySelector('#sql-download[open]'), null, { timeout: 10 * 60_000 });
    const dialog = await p.$('#sql-download[open]');
    console.log(`second visit: ${dialog ? 'dialog shown again (not cached!)' : `loaded from cache in ${((Date.now() - t2) / 1000).toFixed(1)} s, no dialog`}`);
    console.log('model row:', await p.textContent('#sql-model'));
    await ctx.close();
  } else {
    await page.goto(base);
    // coi-serviceworker reloads the page once to become cross-origin isolated; wait for that before using it.
    await page.waitForFunction(() => window.crossOriginIsolated, null, { timeout: 60_000 });
    console.log(`crossOriginIsolated=${await page.evaluate(() => window.crossOriginIsolated)}`);
    await page.waitForFunction(() => document.body.dataset.ready === 'true', null, { timeout: 10 * 60_000 });
    const all = [];
    for (const q of queries.length ? queries : ['counties that border Loja']) {
      const t = Date.now();
      const events = await page.evaluate((q) => window.gazet.run(q), q);
      const get = (type) => events.find((e) => e.type === type);
      console.log(`\n${q}  (${((Date.now() - t) / 1000).toFixed(1)} s)`);
      console.log('  places', JSON.stringify(get('places')?.places), get('places')?.answer.seconds.toFixed(2), 's');
      console.log('  candidates', get('candidates')?.candidates.slice(0, 4).map((c) => `${c.name}/${c.subtype}/${c.country}`).join(', '));
      console.log('  plan', JSON.stringify(get('plan')?.plan), get('plan')?.answer.seconds.toFixed(2), 's');
      for (const e of events.filter((e) => e.type === 'status')) console.log('  ', e.message);
      const res = get('result');
      console.log(res ? `  result: ${res.geojson.features.length} features, ${res.seconds.toFixed(1)} s data` : `  ERROR ${get('error')?.message}`);
      if (res) console.log('  names', res.geojson.features.map((f) => f.properties.name).slice(0, 25).join(', '));
      all.push({ query: q, plan: get('plan')?.plan, sql: get('sql')?.sql,
                 ids: res?.geojson.features.map((f) => f.properties.id) ?? [],
                 areas: res?.geojson.features.map((f) => f.geometry) ? undefined : undefined });
    }
    writeFileSync('test-results-search.json', JSON.stringify(all, null, 1));
    await page.screenshot({ path: 'test-results-search.png' });
  }
} finally {
  clearInterval(sampler);
  await browser.close();
  if (server) await (server.close?.() ?? server.httpServer.close());
}
