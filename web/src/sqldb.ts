/**
 * DuckDB-WASM for the SQL tab: lake tables from the Hub, set up as harness.con() (dataset/generative, branch
 * feat/data-v3) does in Python, so the model's SQL meets the same views it was trained and evaluated on.
 *
 * - one view per table; lon/lat geometry columns cast to GEOMETRY('EPSG:4326'), projected ones keep their CRS;
 * - SET geometry_always_xy = true (DuckDB 2.0: lon/lat order for the spheroid functions).
 *
 * The lake's GeoParquet files are read with geometry as WKB (enable_geoparquet_conversion = false) and labelled from
 * their `geo` metadata here: DuckDB-WASM 2.0 fails on GeoParquet columns without a `crs` entry ("stoi: no
 * conversion"), which most lake tables are. A table is loaded (fetched whole; 34 MB at most) only when it is used.
 *
 * Generic over the DuckDB-WASM build, so tests/sql-compat.html can run the same code on other builds.
 */

export interface DuckBuild {
  name: string;
  /** The @duckdb/duckdb-wasm module. */
  lib: any;
  module: string;
  worker: string;
}

export interface Column {
  name: string;
  type: string;
}

export interface QueryResult {
  columns: Column[];
  rows: any[][];
  seconds: number;
}

/** Raised when a query does not finish in time; the DuckDB instance was restarted. */
export class QueryTimeout extends Error {}

const LONLAT_CRS = new Set(['EPSG:4326', 'OGC:CRS84', 'EPSG:4979']);
export const QUERY_SECONDS = 60;

export class SqlDb {
  private db: any;
  private conn: any;
  /** Tables loaded so far, set up again after a restart (re-fetched, normally from the HTTP cache). */
  private loaded: string[] = [];
  private views = new Set<string>();
  version = '';
  /** False on DuckDB < 1.5 (no CRS-typed GEOMETRY, no geometry_always_xy): plain views of the files. */
  crsTypes = true;

  private constructor(
    private readonly build: DuckBuild,
    private readonly lakeUrl: string,
  ) {}

  static async open(build: DuckBuild, lakeUrl: string): Promise<SqlDb> {
    const s = new SqlDb(build, lakeUrl);
    await s.start();
    return s;
  }

  private async start(): Promise<void> {
    const { lib, module, worker } = this.build;
    this.db = new lib.AsyncDuckDB(new lib.VoidLogger(), new Worker(worker));
    await this.db.instantiate(module, null);
    this.conn = await this.db.connect();
    this.version = await this.db.getVersion();
    await this.conn.query('INSTALL spatial; LOAD spatial;');
    try {
      await this.conn.query('SET geometry_always_xy = true');
      await this.conn.query('SET enable_geoparquet_conversion = false');
    } catch {
      this.crsTypes = false;
    }
    this.views.clear();
    const again = this.loaded;
    this.loaded = [];
    await this.ensureTables(again);
  }

  /** After running out of memory or a timeout the WebAssembly instance cannot be reused; start a fresh one. */
  async restart(): Promise<void> {
    await this.db?.terminate().catch(() => {});
    await this.start();
  }

  async terminate(): Promise<void> {
    await this.db?.terminate().catch(() => {});
  }

  has(table: string): boolean {
    return this.views.has(table);
  }

  /** Fetch and register the tables not loaded yet. */
  async ensureTables(tables: string[], log: (msg: string) => void = () => {}): Promise<void> {
    for (const t of tables) {
      if (this.views.has(t)) continue;
      if (!/^[a-z0-9_]+$/.test(t)) throw new Error(`bad table name ${t}`);
      log(`loading table ${t}`);
      const res = await fetch(new URL(`${t}.parquet`, this.lakeUrl));
      if (!res.ok) throw new Error(`could not load ${t}: HTTP ${res.status}`);
      // The buffer moves to DuckDB's worker; the page keeps no copy.
      await this.createView(t, new Uint8Array(await res.arrayBuffer()));
      this.loaded.push(t);
    }
  }

  private async createView(t: string, buf: Uint8Array): Promise<void> {
    const file = `${t}.parquet`;
    await this.db.registerFileBuffer(file, buf);
    let star = '*';
    if (this.crsTypes) {
      const geo = await this.geoMetadata(file);
      const items = Object.entries(geo).map(([col, meta]: [string, any]) => {
        const id = meta?.crs?.id;
        const crs = meta?.crs == null ? 'OGC:CRS84' : id ? `${id.authority}:${id.code}` : null;
        const type = crs === null ? 'GEOMETRY' : LONLAT_CRS.has(crs) ? "GEOMETRY('EPSG:4326')" : `GEOMETRY('${crs}')`;
        return `ST_GeomFromWKB(${ident(col)})::${type} AS ${ident(col)}`;
      });
      if (items.length) star = `* REPLACE (${items.join(', ')})`;
    }
    await this.conn.query(`CREATE OR REPLACE VIEW ${ident(t)} AS SELECT ${star} FROM read_parquet('${file}')`);
    this.views.add(t);
  }

  private async geoMetadata(file: string): Promise<Record<string, unknown>> {
    const t = await this.conn.query(
      `SELECT decode(value) AS v FROM parquet_kv_metadata('${file}') WHERE decode(key) = 'geo'`,
    );
    const v = t.toArray()[0]?.toJSON().v;
    return v ? (JSON.parse(v).columns ?? {}) : {};
  }

  /** Run one statement with a time limit; on timeout the instance is restarted (tables are kept). */
  async query(sql: string, seconds = QUERY_SECONDS): Promise<QueryResult> {
    const t0 = performance.now();
    let timer: ReturnType<typeof setTimeout> | undefined;
    const timeout = new Promise<never>((_, reject) => {
      timer = setTimeout(() => reject(new QueryTimeout(`the query took longer than ${seconds} s`)), seconds * 1000);
    });
    try {
      const table = await Promise.race([this.conn.query(sql), timeout]);
      const columns: Column[] = table.schema.fields.map((f: any) => ({ name: f.name, type: String(f.type) }));
      const vecs = columns.map((_, i) => table.getChildAt(i));
      const rows: any[][] = [];
      for (let r = 0; r < table.numRows; r++) rows.push(vecs.map((v: any) => plain(v.get(r))));
      return { columns, rows, seconds: (performance.now() - t0) / 1000 };
    } catch (e) {
      if (e instanceof QueryTimeout || /memory|RuntimeError|unreachable/i.test(String((e as Error).message))) {
        await this.restart();
      }
      throw e;
    } finally {
      clearTimeout(timer);
    }
  }

  /** Column names and DuckDB types of a query's result, without running it. */
  async describe(sql: string): Promise<Column[]> {
    const r = await this.query(`DESCRIBE SELECT * FROM (\n${sql}\n) q`);
    return r.rows.map((row) => ({ name: row[0], type: row[1] }));
  }

  /**
   * Run the model's query for display: at most `limit` rows; geometry columns come back as GeoJSON in lon/lat
   * (projected ones transformed to EPSG:4326), every other value as JSON-friendly JS.
   */
  async display(sql: string, limit: number): Promise<QueryResult & { geometry: string[] }> {
    const cols = await this.describe(sql);
    const geometry: string[] = [];
    const sel = cols.map((c) => {
      if (!c.type.startsWith('GEOMETRY')) return ident(c.name);
      geometry.push(c.name);
      const crs = /GEOMETRY\('([^']+)'\)/.exec(c.type)?.[1];
      const g = crs && !LONLAT_CRS.has(crs) ? `ST_Transform(${ident(c.name)}, '${crs}', 'EPSG:4326', always_xy := true)` : ident(c.name);
      return `ST_AsGeoJSON(${g}) AS ${ident(c.name)}`;
    });
    const r = await this.query(`SELECT ${sel.join(', ')} FROM (\n${sql}\n) q LIMIT ${limit}`);
    return { ...r, geometry };
  }
}

export function ident(name: string): string {
  return `"${name.replaceAll('"', '""')}"`;
}

/** Arrow values as plain JS: BigInt to number (or string past 2^53), structs and lists to objects and arrays. */
export function plain(v: any): any {
  if (typeof v === 'bigint') return Number.isSafeInteger(Number(v)) ? Number(v) : v.toString();
  if (v === null || v === undefined || typeof v !== 'object') return v ?? null;
  if (v instanceof Date) return v.toISOString();
  if (ArrayBuffer.isView(v) && !(v instanceof DataView)) return Array.from(v as any, plain);
  if (typeof v.toArray === 'function' && !Array.isArray(v)) return [...v.toArray()].map(plain);
  if (Array.isArray(v)) return v.map(plain);
  if (typeof v.toJSON === 'function') v = v.toJSON();
  return Object.fromEntries(Object.entries(v).map(([k, x]) => [k, plain(x)]));
}
