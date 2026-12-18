// The SQL tab's prompts must be byte-identical to what rl2-v3-q3-06b saw in training and evaluation.
// Fixture: scripts/make_sql_fixtures.py (student.py on feat/data-v3, the Qwen3 tokenizer's chat template).
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { formatSql } from '../src/sqlformat.ts';
import { chatText, extractSql, readOnly, repairError, repairPrompt, SQL_SYSTEM_PROMPT, sqlUserPrompt } from '../src/sqlprompt.ts';

const fx = JSON.parse(readFileSync(new URL('./fixtures/sql_prompts.json', import.meta.url), 'utf8'));

test('system prompt equals student.SYSTEM_MINIMAL', () => {
  assert.equal(SQL_SYSTEM_PROMPT, fx.system);
});

test('user prompt, chat template and repair prompt equal Python', () => {
  for (const f of fx.fixtures) {
    const user = sqlUserPrompt(fx.cards, f.tables, f.question);
    assert.equal(user, f.user, f.id);
    assert.equal(chatText(SQL_SYSTEM_PROMPT, user), f.text, f.id);
    const repair = repairPrompt(user, f.failed_sql, f.error);
    assert.equal(repair, f.repair, f.id);
    assert.equal(chatText(SQL_SYSTEM_PROMPT, repair), f.repair_text, f.id);
  }
});

test('answer to SQL as demo/app.py', () => {
  assert.equal(extractSql('```sql\nSELECT 1;\n```'), 'SELECT 1');
  assert.equal(extractSql('<think>\nhm\n</think>\n\nSELECT a FROM t;;  '), 'SELECT a FROM t');
  assert.equal(extractSql('  SELECT 2 ;'), 'SELECT 2');
});

test('read-only guard', () => {
  assert.ok(readOnly('SELECT * FROM t'));
  assert.ok(readOnly('  with a AS (SELECT 1) SELECT * FROM a'));
  assert.ok(!readOnly('SELECT 1; DROP TABLE t'));
  assert.ok(!readOnly("SELECT * FROM read_parquet('x')"));
  assert.ok(!readOnly('COPY t TO x'));
  assert.ok(!readOnly("SELECT getenv('HOME')"));
  assert.ok(readOnly("SELECT offset_name FROM t"));
});

test('DuckDB-WASM errors in the shape of harness.exec_one', () => {
  assert.equal(repairError('Binder Error: Referenced column "x" not found in FROM clause!\nCandidate bindings: "y"\n\nLINE 1: ...'),
    'BinderException: Binder Error: Referenced column "x" not found in FROM clause!');
  assert.equal(repairError('Catalog Error: Table with name countrie does not exist!\nDid you mean "countries"?'),
    'CatalogException: Catalog Error: Table with name countrie does not exist!');
  assert.equal(repairError('Parser Error: syntax error at or near "FORM"'), 'ParserException: Parser Error: syntax error at or near "FORM"');
  assert.equal(repairError('Invalid Input Error: x'), 'InvalidInputException: Invalid Input Error: x');
  assert.equal(repairError('x'.repeat(300)).length, 'Error: '.length + 200);
});

test('SQL formatting changes only whitespace', () => {
  const strip = (s) => s.replace(/\s+/g, '');
  const sql = "WITH a AS (SELECT x, list(y ORDER BY z) l FROM t LEFT JOIN u ON t.id = u.id WHERE n = 'select from where' -- from\n) " +
    'SELECT * FROM a WHERE x IS DISTINCT FROM 1 GROUP BY 1 ORDER BY 1 LIMIT 5';
  const f = formatSql(sql);
  assert.equal(strip(f), strip(sql));
  assert.ok(f.includes("'select from where' -- from\n"));
  assert.match(f, /\n {2}LEFT JOIN u/);
  assert.match(f, /list\(y ORDER BY z\)/);
  assert.match(f, /IS DISTINCT FROM 1\nGROUP BY 1\nORDER BY 1\nLIMIT 5$/);
});
