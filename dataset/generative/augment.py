"""Free augmentation of ChatML SQL pairs (no API calls): renamed schemas and distractor tables.

- rename: one naming style per pair (camelCase, PascalCase tables + camelCase columns, UPPER_SNAKE, prefixed
  tables), sometimes another geometry column name (geom, the_geom, shape, wkb_geometry). Identifiers are replaced
  token by token in the original SQL text, so its formatting stays as it was; casts (`::GEOMETRY`), function names
  and string literals are left alone. The prompt's schema cards, card descriptions and value hints get the same
  names; the question is left as it was (mapping its words to the schema is part of the task). Every renamed pair
  is checked in its own process: views with the new names over the lake, original SQL on the original tables vs
  renamed SQL on the views, kept only if the result sets match exactly (consistency._norm, 3 significant figures).
- distract: 1-2 schema cards of other tables added to the prompt in a random position (half of the time one from
  the same city/country prefix as a table in the prompt). The SQL is unchanged: it is the verified original, and
  the distractor tables are real lake tables, so the schema in the prompt is still true.
Pairs longer than MAX_TOKENS (Qwen3 tokenizer, whole conversation) are skipped.

Usage: python augment.py IN.jsonl OUT_DIR [--rename-share 0.3] [--distract-share 0.25] [--seed 7] [--workers 3]
       python augment.py verify1 < {"sql", "new_sql", "views"}     # one check (internal)
Writes OUT_DIR/rename.jsonl, OUT_DIR/distract.jsonl and OUT_DIR/augment_report.txt.
"""
import argparse
import json
import random
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from sqlglot.tokens import TokenType
from sqlglot.dialects.duckdb import DuckDB

sys.path.insert(0, str(Path(__file__).parent))
import harness

MAX_TOKENS = 3000  # system + user + assistant, Qwen3 tokenizer; SFT runs use 3,072 with the chat template
TOKENIZER = next(Path.home().glob(".cache/huggingface/hub/models--unsloth--Qwen3-0.6B/snapshots/*/tokenizer.json"), None)
GEOM_NAMES = ["geom", "the_geom", "shape", "wkb_geometry", "geo"]
TABLE_PREFIXES = ["tbl_", "t_", "dim_", "raw_", "src_"]
STYLES = ["camel", "pascal_camel", "prefix"]  # no UPPER_SNAKE: DuckDB folds unquoted identifiers, so it changes nothing
# v3.1: column names as on many held-out tables: coded abbreviations (NM_MUN, CD_MUN, POP_EST) or another language.
# Tables keep their names; the schema card still shows each column's values, which is how the model has to tell
# a name column from a code column on an unseen table.
ABBR = {"name": "NM", "names": "NMS", "code": "CD", "id": "ID", "number": "NR", "num": "NR", "area": "AREA", "population": "POP",
        "pop": "POP", "country": "CNTRY", "state": "ST", "type": "TP", "category": "CAT", "date": "DT", "year": "YR",
        "capacity": "CAP", "length": "LEN", "station": "STN", "city": "CTY", "region": "RGN", "district": "DIST",
        "count": "CNT", "total": "TOT", "primary": "PRI", "elevation": "ELEV", "height": "HGT", "status": "STAT",
        "local": "LOC", "long": "LNG", "short": "SHRT", "street": "STR", "address": "ADDR", "zone": "ZN", "level": "LVL"}
FOREIGN = [  # (language, word map); words not in the map stay as they are
    ("pt", {"name": "nome", "code": "codigo", "id": "id", "area": "area", "population": "populacao", "country": "pais",
            "state": "estado", "type": "tipo", "city": "cidade", "region": "regiao", "year": "ano", "date": "data",
            "capacity": "capacidade", "length": "comprimento", "number": "numero", "elevation": "altitude", "total": "total"}),
    ("es", {"name": "nombre", "code": "codigo", "area": "superficie", "population": "poblacion", "country": "pais",
            "state": "estado", "type": "tipo", "city": "ciudad", "region": "region", "year": "anio", "date": "fecha",
            "capacity": "capacidad", "length": "longitud", "number": "numero", "elevation": "altitud"}),
    ("fr", {"name": "nom", "code": "code", "area": "superficie", "population": "population", "country": "pays",
            "state": "etat", "type": "type", "city": "ville", "region": "region", "year": "annee", "date": "date",
            "capacity": "capacite", "length": "longueur", "number": "numero", "elevation": "altitude"}),
]


def abbrev(col, table):
    """capacity_mw -> CAP_MW; a bare name/code/id gets a table suffix like NM_MUN (NM_ARPT for airports)."""
    words = col.lower().split("_")
    out = [ABBR.get(w, w[:4]).upper() for w in words if w]
    if len(out) == 1 and words[0] in ("name", "code", "id", "names"):
        last = table.split("_")[-1]
        out.append(re.sub(r"[aeiou]", "", last)[:4].upper() or last[:4].upper())
    return "_".join(out)


def foreign(col, lang_map):
    return "_".join(lang_map.get(w, w) for w in col.lower().split("_"))
TABLE_LINE = re.compile(r"^TABLE (\S+)  -- ")
COL_LINE = re.compile(r"^  (\S+) (.+?)  -- ")
HINT_LINE = re.compile(r"^  ([A-Za-z0-9_]+)\.([A-Za-z0-9_]+): ")
HINTS_HEADER = "VALUES matching the question:"


def camel(s):
    head, *rest = s.split("_")
    return head + "".join(w[:1].upper() + w[1:] for w in rest)


def pascal(s):
    return "".join(w[:1].upper() + w[1:] for w in s.split("_"))


def parse_prompt(user):
    """-> (cards {table: card text}, table order, hint lines or None, question)."""
    blocks = user.split("\n\n")
    cards, order, hints, question = {}, [], None, None
    for b in blocks:
        m = TABLE_LINE.match(b)
        if m:
            cards[m.group(1)] = b
            order.append(m.group(1))
        elif b.startswith(HINTS_HEADER):
            hints = b.split("\n")[1:]
        elif b.startswith("Question: "):
            question = b
    return cards, order, hints, question


def columns(card):
    """[(name, type)] of a schema card."""
    return [(m.group(1), m.group(2)) for line in card.split("\n")[1:] if (m := COL_LINE.match(line))]


def build(cards, order, hints, question):
    parts = ["\n\n".join(cards[t] for t in order)]
    if hints:
        parts.append(HINTS_HEADER + "\n" + "\n".join(hints))
    parts.append(question)
    return "\n\n".join(parts)


def rename_maps(cards, order, rng, styles=None):
    style = rng.choice(styles or STYLES)
    if style in ("abbrev", "foreign"):
        lang = rng.choice(FOREIGN)
        tmap, cmap = {t: t for t in order}, {}
        for t in order:
            for c, typ in columns(cards[t]):
                if not typ.startswith("GEOMETRY"):  # geometry columns keep their names here
                    cmap.setdefault(c, abbrev(c, t) if style == "abbrev" else foreign(c, lang[1]))
        return (style if style == "abbrev" else f"foreign_{lang[0]}"), tmap, cmap
    geom = rng.choice(GEOM_NAMES) if rng.random() < 0.6 else None
    prefix = rng.choice(TABLE_PREFIXES)
    tmap, cmap = {}, {}
    for t in order:
        tmap[t] = {"camel": camel, "pascal_camel": pascal, "prefix": lambda s: prefix + s}[style](t)
        for c, typ in columns(cards[t]):
            if typ.startswith("GEOMETRY") and geom:
                new = geom
            elif style in ("camel", "pascal_camel"):
                new = camel(c)
            else:
                new = c
            cmap.setdefault(c, new)  # same column name in two tables -> same new name (joins USING stay valid)
    return style, tmap, cmap


def rename_sql(sql, idmap):
    """Replace identifier tokens (case-insensitive) by position; None if a new name collides with another identifier."""
    toks = DuckDB().tokenize(sql)
    low = {k.lower(): v for k, v in idmap.items()}
    out, pos, others = [], 0, set()
    for i, tk in enumerate(toks):
        if tk.token_type in (TokenType.STRING, TokenType.NATIONAL_STRING, TokenType.NUMBER):
            continue
        name = tk.text.lower()
        prev = toks[i - 1].token_type if i else None
        nxt = toks[i + 1].token_type if i + 1 < len(toks) else None
        if name not in low:
            if tk.token_type in (TokenType.VAR, TokenType.IDENTIFIER):
                others.add(name)
            continue
        if prev == TokenType.DCOLON or nxt == TokenType.L_PAREN:  # a type (::GEOMETRY) or a function call
            continue
        if prev == TokenType.ALIAS and nxt in (TokenType.R_PAREN, TokenType.L_PAREN):  # CAST(x AS type)
            continue
        quoted = tk.token_type == TokenType.IDENTIFIER
        start, end = tk.start, tk.end + 1  # a quoted identifier's span includes its quotes
        if sql[start:end].strip('"').lower() != name:
            return None  # position bookkeeping off: do not guess
        out += [sql[pos:start], f'"{low[name]}"' if quoted else low[name]]
        pos = end
    if {v.lower() for v in low.values()} & (others - set(low)):
        return None
    return "".join(out) + sql[pos:]


def rename_pair(user, sql, rng, styles=None):
    cards, order, hints, question = parse_prompt(user)
    if not order or question is None:
        return None
    style, tmap, cmap = rename_maps(cards, order, rng, styles)
    tables_renamed = any(k != v for k, v in tmap.items())
    lake = set(harness.TABLE_DOCS)
    if any(v.lower() in {t.lower() for t in lake} for k, v in tmap.items() if k != v):
        return None
    cmap = {k: v for k, v in cmap.items() if k.lower() != v.lower()}  # unchanged up to case: nothing to rename
    idmap = {**cmap, **tmap}
    if len({v.lower() for v in idmap.values()}) < len({k.lower() for k in idmap}):
        return None  # two old names would get one new name
    new_sql = rename_sql(sql, idmap)
    if new_sql is None or new_sql == sql:
        return None
    new_cards = {}
    for t in order:
        lines = cards[t].split("\n")
        doc = TABLE_LINE.sub(f"TABLE {tmap[t]}  -- ", lines[0])
        for c, _ in columns(cards[t]):  # column names mentioned in the description
            if c in cmap:
                doc = re.sub(rf"\b{re.escape(c)}\b", cmap[c], doc)
        body = [COL_LINE.sub(lambda m: f"  {cmap.get(m.group(1), m.group(1))} {m.group(2)}  -- ", l) for l in lines[1:]]
        new_cards[tmap[t]] = "\n".join([doc] + body)
    new_hints = [HINT_LINE.sub(lambda m: f"  {tmap.get(m.group(1), m.group(1))}.{cmap.get(m.group(2), m.group(2))}: ", h)
                 for h in hints] if hints else None
    views = {t: (tmap[t], [(c, cmap.get(c, c)) for c, _ in columns(cards[t])]) for t in order}
    return dict(user=build(new_cards, [tmap[t] for t in order], new_hints, question), sql=new_sql, views=views, style=style)


def verify1(job):
    c = harness.con()
    c.execute("SET threads=2")
    c.execute("SET memory_limit='1GB'")
    import consistency
    try:
        g = c.execute(job["sql"]).fetchmany(2000)
        c.execute("CREATE SCHEMA aug")  # renamed views live here, so a kept table name does not clash with main
        for t, (new, cols) in job["views"].items():
            c.execute(f'CREATE VIEW aug."{new}" AS SELECT ' + ", ".join(f'"{o}" AS "{n}"' for o, n in cols) + f" FROM main.{t}")
        c.execute("SET search_path = 'aug,main'")
        p = c.execute(job["new_sql"]).fetchmany(2000)
    except Exception as e:
        return dict(ok=False, error=f"{type(e).__name__}: {str(e).splitlines()[0][:150]}")
    rows = lambda d: Counter(tuple(sorted(consistency._norm(v, 3) for v in r)) for r in d)
    if not g:
        return dict(ok=False, error="original returns no rows")
    return dict(ok=rows(g) == rows(p), error=None if rows(g) == rows(p) else "result mismatch")


def verify(job):
    rc, out, err, killed = harness.run_capped([sys.executable, "-I", __file__, "verify1"],
                                              json.dumps(job), 90, 2 * harness.QUERY_RSS_CAP_MB)
    if killed:
        return dict(ok=False, error=killed)
    if rc != 0 or not out.strip():
        return dict(ok=False, error=f"crash (exit {rc})")
    return json.loads(out)


def city_prefix(t):
    return t.split("_")[0]


def distract_pair(user, pool, rng):
    cards, order, hints, question = parse_prompt(user)
    if not order or question is None:
        return None
    present = set(order)
    cands = [t for t in pool if t not in present]
    near = [t for t in cands if city_prefix(t) in {city_prefix(o) for o in order}]
    k = rng.choice([1, 1, 2])
    if len(cands) < k:
        return None
    picks = []
    if near and rng.random() < 0.5:
        picks.append(rng.choice(near))
    while len(picks) < k:
        t = rng.choice(cands)
        if t not in picks:
            picks.append(t)
    new_order = order[:]
    for t in picks:
        new_order.insert(rng.randrange(len(new_order) + 1), t)
    allc = {**cards, **{t: pool[t] for t in picks}}
    return dict(user=build(allc, new_order, hints, question), distractors=picks)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp")
    ap.add_argument("out_dir")
    ap.add_argument("--rename-share", type=float, default=0.3)
    ap.add_argument("--distract-share", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--styles", help="comma-separated subset of rename styles (camel,pascal_camel,prefix,abbrev,foreign)")
    ap.add_argument("--no-distract", action="store_true")
    a = ap.parse_args()
    rows = [json.loads(l) for l in Path(a.inp).read_text().splitlines() if l.strip()][:a.limit]
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pool = {}
    for r in rows:
        cards, *_ = parse_prompt(r["messages"][1]["content"])
        for t, card in cards.items():
            pool.setdefault(t, card)
    assert not set(pool) & {"eu_nuts_regions"} and not set(pool) & harness.HELD_OUT, "non-publishable or held-out table in input"
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(TOKENIZER))
    too_long = lambda sysm, user, ans: len(tok.encode(sysm + user + ans).ids) + 20 > MAX_TOKENS
    rng = random.Random(a.seed)
    stats, jobs, distract = Counter(), [], []
    for i, r in enumerate(rows):
        sysm, user, ans = r["messages"]
        if rng.random() < a.rename_share:
            j = rename_pair(user["content"], ans["content"], rng, a.styles.split(",") if a.styles else None)
            if j is None:
                stats["rename: skipped (collision or nothing to rename)"] += 1
            elif too_long(sysm["content"], j["user"], j["sql"]):
                stats["rename: skipped (too long)"] += 1
            else:
                jobs.append(dict(j, i=i, orig_sql=ans["content"]))
        if not a.no_distract and rng.random() < a.distract_share:
            d = distract_pair(user["content"], pool, rng)
            if d is None:
                stats["distract: skipped (no other table)"] += 1
            elif too_long(sysm["content"], d["user"], ans["content"]):
                stats["distract: skipped (too long)"] += 1
            else:
                distract.append({"messages": [sysm, {"role": "user", "content": d["user"]}, ans], "aug": "distract",
                                 "src": i, "distractors": d["distractors"]})
    print(f"{len(jobs)} renamed pairs to verify, {len(distract)} distractor pairs", flush=True)

    def one(j):
        return j, verify(dict(sql=j["orig_sql"], new_sql=j["sql"], views=j["views"]))

    kept = []
    with ThreadPoolExecutor(a.workers) as ex:
        for n, (j, res) in enumerate(ex.map(one, jobs), 1):
            stats["rename: kept" if res["ok"] else f"rename: dropped ({(res['error'] or '').split(':')[0]})"] += 1
            if res["ok"]:
                sysm = rows[j["i"]]["messages"][0]
                kept.append({"messages": [sysm, {"role": "user", "content": j["user"]}, {"role": "assistant", "content": j["sql"]}],
                             "aug": f"rename:{j['style']}", "src": j["i"]})
            if n % 500 == 0:
                print(f"  verified {n}/{len(jobs)}, kept {len(kept)}", flush=True)
    (out / "rename.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept))
    (out / "distract.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in distract))
    stats["distract: written"] = len(distract)
    styles = Counter(r["aug"] for r in kept)
    report = "\n".join(f"{k}: {v}" for k, v in sorted(stats.items())) + "\n\nkept by style:\n" + \
             "\n".join(f"  {k}: {v}" for k, v in sorted(styles.items()))
    (out / "augment_report.txt").write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    if sys.argv[1] == "verify1":
        print(json.dumps(verify1(json.loads(sys.stdin.read())), default=str))
    else:
        main()
