"""Repair pairs (no API calls): a correct query with one typical mistake, the real DuckDB error, then the fix.

Source: ChatML pairs whose SQL is verified (v2_pub, v3). One corruption per sampled pair, picked at random among
those that apply:
  wrong_column   a schema column replaced by a near miss that is not in the schema (stationid, station, names)
  wrong_table    a table name made singular/plural
  postgis_fn     PostGIS names: ST_DistanceSphere, ST_SetSRID(ST_MakePoint(..), 4326), ST_Distance(a::geography, ..)
  srid_int       ST_Transform(g, 'EPSG:a', 'EPSG:b'[, always_xy := true]) -> ST_Transform(g, b)
  arrow_lambda   lambda x: ... -> x -> ...
  no_cast        ::GEOMETRY casts removed (DuckDB 2.0 spheroid functions reject CRS-typed columns)
  dquote_string  a string literal in double quotes (DuckDB reads it as a column)
  group_by       one GROUP BY item dropped
The corrupted query runs in its own process (harness._validate_row); the pair is kept only if DuckDB raises an
error (not a timeout, a crash or an empty result). Output: ChatML [system, user=student.repair_prompt(prompt,
bad SQL, error), assistant=correct SQL], one turn so SFT never trains on the failed query.

Usage: python repair.py IN.jsonl OUT.jsonl [--n 3000] [--seed 11] [--workers 2]
"""
import argparse
import json
import random
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from sqlglot.dialects.duckdb import DuckDB
from sqlglot.tokens import TokenType

sys.path.insert(0, str(Path(__file__).parent))
import augment
import harness
import student


WEIGHTS = {"wrong_table": 0.5, "wrong_column": 1, "dquote_string": 1.5}


def _ident_tokens(sql, names):
    """Identifier tokens whose lowercased text is in `names` (not types after ::, not function names)."""
    toks = DuckDB().tokenize(sql)
    out = []
    for i, tk in enumerate(toks):
        if tk.token_type not in (TokenType.VAR, TokenType.IDENTIFIER) and tk.text.lower() not in names:
            continue
        if tk.text.lower() not in names or tk.token_type in (TokenType.STRING, TokenType.NUMBER):
            continue
        prev = toks[i - 1].token_type if i else None
        nxt = toks[i + 1].token_type if i + 1 < len(toks) else None
        if prev == TokenType.DCOLON or nxt == TokenType.L_PAREN:
            continue
        out.append(tk)
    return out


def _replace_token(sql, tk, new):
    return sql[:tk.start] + new + sql[tk.end + 1:]


def _near_miss(name, taken, rng):
    c = []
    if "_" in name:
        c += [name.replace("_", ""), name.split("_")[0], name.split("_")[-1]]
    c += [name + "s", name[:-1]] if not name.endswith("s") else [name[:-1]]
    c += [name + "_name", name + "_id"]
    c = [x for x in c if len(x) > 1 and x.lower() not in taken]
    return rng.choice(c) if c else None


def _call_spans(sql, fn):
    """(start, args_start, end) of each `fn(` call: end is the index of its closing paren."""
    for m in re.finditer(rf"\b{fn}\s*\(", sql, re.I):
        depth, q = 1, False
        for i in range(m.end(), len(sql)):
            ch = sql[i]
            if ch == "'":
                q = not q
            elif not q:
                depth += {"(": 1, ")": -1}.get(ch, 0)
                if depth == 0:
                    yield m.start(), m.end(), i
                    break


def _split_args(s):
    out, depth, cur, q = [], 0, "", False
    for ch in s:
        if ch == "'":
            q = not q
        if not q:
            depth += {"(": 1, ")": -1}.get(ch, 0)
            if ch == "," and depth == 0:
                out.append(cur)
                cur = ""
                continue
        cur += ch
    return out + [cur]


def corruptions(sql, tables, cols, rng):
    out = {}
    lowcols = {c.lower() for c in cols}
    tk = _ident_tokens(sql, lowcols)
    if tk:
        t = rng.choice(tk)
        new = _near_miss(t.text.strip('"'), lowcols | {x.lower() for x in tables}, rng)
        if new:
            out["wrong_column"] = _replace_token(sql, t, new)
    tt = _ident_tokens(sql, {x.lower() for x in tables})
    if tt:
        t = rng.choice(tt)
        name = t.text.strip('"')
        out["wrong_table"] = _replace_token(sql, t, name[:-1] if name.endswith("s") else name + "s")
    pg = []
    if re.search(r"\bST_Distance_Sphere\s*\(", sql, re.I):
        pg.append(re.sub(r"\bST_Distance_Sphere\s*\(", "ST_DistanceSphere(", sql, count=1, flags=re.I))
        for s, a, e in _call_spans(sql, "ST_Distance_Sphere"):
            args = _split_args(sql[a:e])
            if len(args) == 2:
                pg.append(sql[:s] + f"ST_Distance({args[0].strip()}::geography, {args[1].strip()}::geography)" + sql[e + 1:])
            break
    for s, a, e in _call_spans(sql, "ST_Point"):
        pg.append(sql[:s] + f"ST_SetSRID(ST_MakePoint({sql[a:e]}), 4326)" + sql[e + 1:])
        break
    if pg:
        out["postgis_fn"] = rng.choice(pg)
    m = re.search(r"'EPSG:\d+'\s*,\s*'EPSG:(\d+)'(\s*,\s*always_xy\s*:=\s*true)?", sql, re.I)
    if m:
        out["srid_int"] = sql[:m.start()] + m.group(1) + sql[m.end():]
    if re.search(r"\blambda\s+\w+\s*:", sql):
        out["arrow_lambda"] = re.sub(r"\blambda\s+(\w+)\s*:", r"\1 ->", sql)
    if re.search(r"::GEOMETRY\b(?!\s*\()", sql, re.I):
        out["no_cast"] = re.sub(r"::GEOMETRY\b(?!\s*\()", "", sql, flags=re.I)
    lits = [m for m in re.finditer(r"(?<![\w'])'([A-Za-z][^'\n]{1,40})'", sql) if not re.match(r"EPSG:|\d", m.group(1))]
    lits = [m for m in lits if not re.search(r"(INTERVAL|::|ST_GeomFromText\(|DATE|TIMESTAMP)\s*$", sql[:m.start()], re.I)]
    if lits:
        m = rng.choice(lits)
        out["dquote_string"] = sql[:m.start()] + f'"{m.group(1)}"' + sql[m.end():]
    g = re.search(r"\bGROUP BY\s+(.+?)(?=\s+(HAVING|ORDER|LIMIT|QUALIFY|WINDOW)\b|\)|$)", sql, re.I | re.S)
    if g and not re.match(r"\s*ALL\b", g.group(1), re.I):
        items = _split_args(g.group(1))
        if len(items) >= 2:
            items.pop(rng.randrange(len(items)))
            out["group_by"] = sql[:g.start(1)] + ",".join(items).strip() + sql[g.end(1):]
    return {k: v for k, v in out.items() if v != sql}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp")
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    rows = [json.loads(l) for l in Path(a.inp).read_text().splitlines() if l.strip()]
    rng = random.Random(a.seed)
    rows = rng.sample(rows, min(a.n, len(rows)))
    jobs, stats = [], Counter()
    for r in rows:
        sysm, user, ans = r["messages"][:3]
        cards, order, *_ = augment.parse_prompt(user["content"])
        cols = [c for t in order for c, _ in augment.columns(cards[t])]
        cs = corruptions(ans["content"], order, cols, rng)
        if not cs:
            stats["no corruption applies"] += 1
            continue
        kinds = sorted(cs)  # rarer, DuckDB-specific mistakes weigh more than misspelt names
        kind = rng.choices(kinds, [WEIGHTS.get(k, 3) for k in kinds])[0]
        jobs.append((r, kind, cs[kind]))

    def one(j):
        return j, harness._validate_row({"sql": j[2]})

    kept = []
    with ThreadPoolExecutor(a.workers) as ex:
        for (r, kind, bad), res in ex.map(one, jobs):
            err = res.get("error") or ""
            real = res.get("n_rows") is None and err and not err.startswith(("timeout", "memory", "crash", "forbidden"))
            stats[f"{kind}: {'kept' if real else 'no error' if res.get('n_rows') is not None else 'dropped (' + err.split(' ')[0] + ')'}"] += 1
            if real:
                sysm, user, ans = r["messages"][:3]
                kept.append({"messages": [sysm, {"role": "user", "content": student.repair_prompt(user["content"], bad, err)}, ans],
                             "aug": f"repair:{kind}", "error": err})
    Path(a.out).write_text("".join(json.dumps(k, ensure_ascii=False) + "\n" for k in kept))
    print(f"{len(kept)} repair pairs -> {a.out}")
    for k, v in sorted(stats.items()):
        print(f"  {k}: {v}")


def convert(path):
    """Rewrite an older multi-turn repair file [sys, user, bad, error turn, fix] to the one-turn format."""
    rows = [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
    out = []
    for r in rows:
        m = r["messages"]
        if len(m) == 5:
            err = m[3]["content"].split("\n", 1)[1].rsplit("\n", 1)[0]
            r = dict(r, messages=[m[0], {"role": "user", "content": student.repair_prompt(m[1]["content"], m[2]["content"], err)}, m[4]], error=err)
        out.append(r)
    Path(path).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out))
    print(f"{len(out)} rows in one-turn format -> {path}")


if __name__ == "__main__":
    convert(sys.argv[2]) if sys.argv[1] == "convert" else main()
