/**
 * Question -> SQL -> result, with the repair retry of demo/app.py (feat/data-v3): when DuckDB rejects the query, the
 * failed query and DuckDB's error (first line, as in training) go back to the model as one new user turn
 * (student.repair_prompt), up to REPAIR_TRIES times. The read-only guard and timeouts are not retried.
 */

import { QueryTimeout, type QueryResult, type SqlDb } from './sqldb.ts';
import type { SqlModel } from './sqlmodel.ts';
import { readOnly, repairError, repairPrompt, sqlUserPrompt } from './sqlprompt.ts';

export const REPAIR_TRIES = 2;
/** Rows fetched for the map; the table shows the first MAX_ROWS. */
export const MAX_FEATURES = 2000;
export const MAX_ROWS = 500;

export class GuardError extends Error {}

export interface Attempt {
  sql: string;
  modelSeconds: number;
  promptTokens: number;
  outputTokens: number;
  /** DuckDB's error for this attempt, as sent to the model (or the guard/timeout message). */
  error?: string;
}

export interface SqlAnswerRun {
  prompt: string;
  /** The last prompt the model got (the repair prompt after a retry). */
  shownPrompt: string;
  sql: string;
  attempts: Attempt[];
  result?: QueryResult & { geometry: string[] };
  error?: string;
}

/** Run one query for display; refuses anything but a single read-only SELECT. */
export async function runSql(db: SqlDb, sql: string, limit = MAX_FEATURES) {
  if (!readOnly(sql)) throw new GuardError('only a single read-only SELECT is run on this page');
  return db.display(sql, limit);
}

export async function answer(
  model: SqlModel,
  db: SqlDb,
  cards: Record<string, string>,
  tables: string[],
  question: string,
  onStep: (msg: string) => void = () => {},
  tries = REPAIR_TRIES,
): Promise<SqlAnswerRun> {
  const prompt = sqlUserPrompt(cards, tables, question);
  const run: SqlAnswerRun = { prompt, shownPrompt: prompt, sql: '', attempts: [] };
  const loading = db.ensureTables(tables, onStep);
  onStep('writing SQL');
  let a = await model.ask(prompt);
  await loading;
  for (let attempt = 0; ; attempt++) {
    const at: Attempt = { sql: a.sql, modelSeconds: a.seconds, promptTokens: a.promptTokens, outputTokens: a.outputTokens };
    run.attempts.push(at);
    run.sql = a.sql;
    try {
      onStep('running the query');
      run.result = await runSql(db, a.sql);
      return run;
    } catch (e) {
      const msg = String((e as Error).message ?? e);
      const retry = !(e instanceof GuardError || e instanceof QueryTimeout) && attempt < tries;
      at.error = e instanceof GuardError || e instanceof QueryTimeout ? msg : repairError(msg);
      if (!retry) {
        run.error = msg.split('\n')[0].slice(0, 300);
        return run;
      }
      run.shownPrompt = repairPrompt(prompt, a.sql, at.error);
      onStep(`attempt ${attempt + 1} failed; asking the model to fix it`);
      a = await model.ask(run.shownPrompt);
    }
  }
}
