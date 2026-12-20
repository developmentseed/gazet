// DuckDB-WASM builds for the SQL tab compatibility check (tests/e2e.mjs sqlcompat): the Places tab's 1.32.0 and the
// SQL tab's build (src/sqlbuild.ts). To check another build, install it under an alias
// (npm install --no-save ddbX@npm:@duckdb/duckdb-wasm@VERSION) and add it here; 1.33.1-dev57.0 (DuckDB 1.5.4) was
// checked that way (README.md).
import * as duckdb132 from '@duckdb/duckdb-wasm';
import eh132w from '@duckdb/duckdb-wasm/dist/duckdb-browser-eh.worker.js?url';
import eh132m from '@duckdb/duckdb-wasm/dist/duckdb-eh.wasm?url';
import { SQL_DUCKDB } from '../src/sqlbuild.ts';
import type { DuckBuild } from '../src/sqldb.ts';

export const BUILDS: Record<string, DuckBuild> = {
  '1.32.0': { name: '1.32.0', lib: duckdb132, module: eh132m, worker: eh132w },
  [SQL_DUCKDB.name]: SQL_DUCKDB,
};
