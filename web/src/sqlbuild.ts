/**
 * The DuckDB-WASM build of the SQL tab: 1.33.1-dev136.0, which bundles DuckDB 2.0.1, the version line the SQL model
 * was trained and scored on (Python DuckDB 2.0.0). The Places tab stays on 1.32.0 (DuckDB 1.4.3): on 1.32.0, 1.4.3
 * has no CRS-typed GEOMETRY and no geometry_always_xy, and reference SQL returned other results (README.md).
 * Imported only by the SQL tab, so the Places tab never loads it.
 */

import * as duckdb from 'duckdb-wasm-v2';
import worker from 'duckdb-wasm-v2/dist/duckdb-browser-base.worker.js?url';
import module from 'duckdb-wasm-v2/dist/duckdb-base.wasm?url';
import type { DuckBuild } from './sqldb.ts';

export const SQL_DUCKDB: DuckBuild = { name: '1.33.1-dev136.0', lib: duckdb, module, worker };
