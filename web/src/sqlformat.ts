/**
 * A small SQL pretty-printer for display: a line break before each clause (SELECT, FROM, WHERE, JOIN, GROUP BY, ...)
 * at the top level and inside subqueries, indented by subquery depth. Only whitespace outside strings, quoted names
 * and comments changes, so the formatted query means the same.
 */

const CLAUSES = new Set(['SELECT', 'FROM', 'WHERE', 'HAVING', 'LIMIT', 'QUALIFY', 'WINDOW', 'UNION', 'EXCEPT', 'INTERSECT', 'WITH']);
const JOIN_MODS = new Set(['LEFT', 'RIGHT', 'INNER', 'FULL', 'CROSS', 'POSITIONAL', 'ASOF', 'ANTI', 'SEMI', 'NATURAL']);
const TOKEN = /'(?:[^']|'')*'?|"(?:[^"]|"")*"?|--[^\n]*|\/\*[\s\S]*?(?:\*\/|$)|\s+|[A-Za-z_][A-Za-z0-9_]*|./g;

export function formatSql(sql: string): string {
  const toks = sql.match(TOKEN) ?? [];
  const words = (i: number, n: number): string[] => {
    const out: string[] = [];
    for (let j = i; j < toks.length && out.length < n; j++) {
      if (/^[A-Za-z_]/.test(toks[j])) out.push(toks[j].toUpperCase());
      else if (!/^\s+$/.test(toks[j])) break;
    }
    return out;
  };
  const stack: boolean[] = []; // per open paren: is it a subquery?
  let prevWord = '';
  let out = '';
  for (let i = 0; i < toks.length; i++) {
    const t = toks[i];
    if (t === '(') {
      const next = words(i + 1, 1)[0];
      stack.push(next === 'SELECT' || next === 'WITH' || next === 'FROM');
    } else if (t === ')') stack.pop();
    if (/^[A-Za-z_]/.test(t)) {
      const w = t.toUpperCase();
      const [, n1, n2] = words(i, 3);
      const isBreak =
        (CLAUSES.has(w) && !(w === 'FROM' && prevWord === 'DISTINCT')) ||
        ((w === 'GROUP' || w === 'ORDER') && n1 === 'BY') ||
        (JOIN_MODS.has(w) && (n1 === 'JOIN' || n2 === 'JOIN') && !JOIN_MODS.has(prevWord)) ||
        (w === 'JOIN' && !JOIN_MODS.has(prevWord) && prevWord !== 'OUTER');
      const inSub = stack.length === 0 || stack[stack.length - 1];
      if (isBreak && inSub && out.trim()) {
        const indent = '  '.repeat(stack.filter(Boolean).length);
        out = out.replace(/[ \t]*\n?[ \t]*$/, '');
        // A subquery's first clause goes on a new line after its opening paren.
        out += `\n${indent}`;
      }
      prevWord = w;
    }
    if (/^\s+$/.test(t) && /\n\s*$/.test(out)) continue;
    out += t;
  }
  return out.trim();
}
