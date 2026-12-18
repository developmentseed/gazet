// Result comparison for the SQL tab tests, after consistency.compare_results (dataset/generative, feat/data-v3):
// numbers to 3 significant figures, rows and columns unordered; "lenient" = same row count and every reference column
// (2 significant figures) found among the predicted columns. Values are compared as text (the queries are wrapped to
// cast every column to VARCHAR), with each number inside the text rounded, so Python and the browser compare alike.

/** Python's f"{x:.{sig}g}". */
export function fmtG(x: number, sig: number): string {
  if (!Number.isFinite(x)) return Number.isNaN(x) ? 'nan' : x > 0 ? 'inf' : '-inf';
  if (x === 0) return Object.is(x, -0) ? '-0' : '0';
  const [m, e] = x.toExponential(sig - 1).split('e');
  const exp = Number(e);
  const strip = (s: string) => (s.includes('.') ? s.replace(/0+$/, '').replace(/\.$/, '') : s);
  if (exp < -4 || exp >= sig) return `${strip(m)}e${exp < 0 ? '-' : '+'}${String(Math.abs(exp)).padStart(2, '0')}`;
  return strip(x.toFixed(Math.max(0, sig - 1 - exp)));
}

export function normText(v: unknown, sig: number): string {
  if (v === null || v === undefined) return 'None';
  return String(v).replace(/-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?/g, (t) => fmtG(Number(t), sig));
}

function counter(keys: string[]): Map<string, number> {
  const m = new Map<string, number>();
  for (const k of keys) m.set(k, (m.get(k) ?? 0) + 1);
  return m;
}

function sameCounter(a: Map<string, number>, b: Map<string, number>): boolean {
  if (a.size !== b.size) return false;
  for (const [k, n] of a) if (b.get(k) !== n) return false;
  return true;
}

export function compareRows(ref: unknown[][], pred: unknown[][], refCols: number, predCols: number) {
  const rows = (data: unknown[][]) => counter(data.map((r) => JSON.stringify(r.map((v) => normText(v, 3)).sort())));
  const exact = sameCounter(rows(ref), rows(pred));
  const cols = (data: unknown[][], n: number) =>
    Array.from({ length: n }, (_, i) => counter(data.map((r) => normText(r[i], 2))));
  const p = cols(pred, predCols);
  const lenient = exact || (ref.length === pred.length && cols(ref, refCols).every((g) => p.some((c) => sameCounter(g, c))));
  return { exact, lenient };
}

export const wrapVarchar = (sql: string) => `SELECT CAST(COLUMNS(*) AS VARCHAR) FROM (\n${sql}\n) q`;
