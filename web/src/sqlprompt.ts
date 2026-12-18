/**
 * Prompt format of the text-to-SQL model (rl2-v3-q3-06b), a port of dataset/generative/student.py (branch
 * feat/data-v3) and of the Qwen3 chat template as rendered in training (finetune/train_hf_jobs_qwen35.py `prompt_text`).
 * tests/sqlprompt.test.mjs checks every string here against Python (fixtures from scripts/make_sql_fixtures.py).
 *
 * No imports, so node can test it directly.
 */

export const SQL_SYSTEM_PROMPT =
  'You write DuckDB spatial SQL. Answer with a single read-only SELECT statement and nothing else.';

/** student.user_prompt without value hints: schema cards, a blank line, then the question. */
export function sqlUserPrompt(cards: Record<string, string>, tables: string[], question: string): string {
  return [tables.map((t) => cards[t]).join('\n\n'), `Question: ${question}`].join('\n\n');
}

/** student.repair_prompt: the retry after a failed query is one new user turn. */
export function repairPrompt(prompt: string, failedSql: string, error: string): string {
  return `${prompt}\n\nThis query failed:\n${pyStrip(failedSql)}\n\nDuckDB error:\n${pyStrip(error)}\n\nWrite a corrected query.`;
}

/**
 * The Qwen3 chat template text up to the answer, as in training: `apply_chat_template(messages + [answer])` cut at the
 * answer, which keeps the empty think block (add_generation_prompt alone would drop it).
 */
export function chatText(system: string, user: string): string {
  return `<|im_start|>system\n${system}<|im_end|>\n<|im_start|>user\n${user}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n`;
}

/** The model's answer as SQL, as demo/app.py `ask_model` does: drop think blocks, unwrap a ```sql fence, strip ';'. */
export function extractSql(text: string): string {
  const t = text.replace(/<think>[\s\S]*?<\/think>/g, '');
  const m = /```(?:sql)?\s*([\s\S]*?)```/i.exec(t);
  return pyStrip(pyStrip(m ? m[1] : t).replace(/;+$/, ''));
}

/** Python's str.strip() (ASCII whitespace and the Unicode spaces JavaScript's trim() also covers). */
function pyStrip(s: string): string {
  return s.trim();
}

/** demo/app.py BLOCKED: anything that writes, reads files or changes settings. */
const BLOCKED = new RegExp(
  '\\b(COPY|ATTACH|DETACH|INSTALL|LOAD|PRAGMA|SET|RESET|CREATE|DROP|ALTER|INSERT|UPDATE|DELETE|EXPORT|IMPORT|' +
    'CALL|read_\\w+|glob|getenv|ST_Read)\\b',
  'i',
);

/** The read-only guard of demo/app.py run_sql: a single SELECT (WITH / SELECT / FROM first), nothing blocked. */
export function readOnly(sql: string): boolean {
  return /^\s*(WITH|SELECT|FROM)\b/i.test(sql) && !sql.includes(';') && !BLOCKED.test(sql);
}

/** DuckDB error types as the Python client names its exception classes ("Binder Error" -> BinderException). */
const PY_EXCEPTIONS: Record<string, string> = {
  binder: 'BinderException',
  catalog: 'CatalogException',
  parser: 'ParserException',
  conversion: 'ConversionException',
  'invalid input': 'InvalidInputException',
  'out of range': 'OutOfRangeException',
  'not implemented': 'NotImplementedException',
  internal: 'InternalException',
  io: 'IOException',
  http: 'HTTPException',
  constraint: 'ConstraintException',
  'type mismatch': 'TypeMismatchException',
  'mismatch type': 'TypeMismatchException',
  'invalid type': 'InvalidTypeException',
  syntax: 'SyntaxException',
  'out of memory': 'OutOfMemoryException',
  permission: 'PermissionException',
  interrupt: 'InterruptException',
  sequence: 'SequenceException',
  transaction: 'TransactionException',
  serialization: 'SerializationException',
  dependency: 'DependencyException',
  fatal: 'FatalException',
  invalid: 'InvalidInputException',
};

/**
 * DuckDB-WASM's error message in the shape harness.exec_one gives the repair training pairs:
 * "<ExceptionType>: <first line of the message, at most 200 characters>".
 */
export function repairError(message: string): string {
  const first = message.split(/\r\n|[\n\r\v\f\x1c\x1d\x1e\x85\u2028\u2029]/)[0]; // Python's splitlines()
  const m = /^([A-Za-z ]+?) Error: /.exec(first);
  const type = (m && PY_EXCEPTIONS[m[1].toLowerCase()]) || 'Error';
  return `${type}: ${[...first].slice(0, 200).join('')}`;
}
