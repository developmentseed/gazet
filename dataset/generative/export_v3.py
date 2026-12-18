"""Training export v3 (publishable): chatml/v2_pub + v3 pairs + free augmentation + repair pairs.

- base: chatml/v2_pub/sql/{train,val}.jsonl as published (downloaded from the Hub into V2_PUB);
- v3: judge-correct DeepSeek pairs from runs/v3 (train_v3.sh), minus the dev v3 scenarios, through the same filters
  as export.py (no table outside the prompt, no filter value the student cannot see), half with value hints;
- augmentation: AUG_DIR/{rename,distract,repair}.jsonl (augment.py, repair.py; built from v2_pub train, so no dev
  scenario), and the same for the v3 pairs (AUG_DIR/v3/) if present;
- val: v2_pub val + dev/dev_v3.jsonl (half with hints);
- eval prompts: v2_pub's eval/ files plus devv3_{plain,hints}.jsonl.
Only {"messages"} is written per row; OUT_DIR/stats.json counts the parts.

Usage: python export_v3.py OUT_DIR [--v2-pub runs/aug/hub/chatml/v2_pub] [--aug runs/aug/v2_pub] [--v3-only OUT.jsonl]
       [--v3-repeat N]   (chatml/v3_up3_pub: --v3-repeat 3)
       [--v31 --extra-aug NAME=DIR ...]   (chatml/v31_pub: v3_pub + v3.1 pairs + abbreviated/foreign column names)
  --v3-only writes just the v3 training pairs (ChatML) to OUT.jsonl, as input for augment.py / repair.py.
"""
import argparse
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import dev_split
import export
import harness
import hints as hints_mod
import student

HERE = Path(__file__).parent


def read(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def v3_train(c, cards, share, drops, files=None, tag="v3"):
    """Judge-correct pairs of `files` (default: the v3 chunks) through the export filters; tag keys the hint seed."""
    dev = set(json.loads(dev_split.V3_SCENARIOS.read_text()))
    out = []
    for f in (files if files is not None else dev_split.v3_files()):
        for r in read(f):
            assert not set(r["tables"]) & harness.HELD_OUT and "eu_nuts_regions" not in r["tables"], f.name
            if r["judge"] != "correct" or r["scenario"] in dev:
                continue
            sql = r["sql"].strip().rstrip(";").strip()
            used = export.read_tables(sql)
            if used is None:
                drops["sqlglot cannot parse"] += 1
                continue
            if (used & {t.lower() for t in harness.TABLE_DOCS}) - {t.lower() for t in r["tables"]}:
                drops["reads a table not in the prompt"] += 1
                continue
            key = f"{tag}:{r['scenario']}.{r['idx']}"
            h = hints_mod.value_hints(c, r["tables"], r["question"]) if export._hinted(key, share) else None
            seen = hints_mod.norm("\n".join([r["question"], *(cards[t] for t in r["tables"]), *(h or [])]))
            if any(hints_mod.norm(v) not in seen for v in hints_mod._filter_literals(sql)):
                drops["filter value the student cannot see"] += 1
                continue
            out.append(export.messages(student.user_prompt(cards, r["tables"], r["question"], h), sql))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir", nargs="?")
    ap.add_argument("--v2-pub", default=str(HERE / "runs" / "aug" / "hub" / "chatml" / "v2_pub"))
    ap.add_argument("--aug", default=str(HERE / "runs" / "aug" / "v2_pub"))
    ap.add_argument("--hint-share", type=float, default=0.5)
    ap.add_argument("--v3-only")
    ap.add_argument("--v3-repeat", type=int, default=1, help="repeat the v3 pairs N times in train (upsampling)")
    ap.add_argument("--v31", action="store_true", help="add the v3.1 pairs (runs/v31, output-column choice)")
    ap.add_argument("--v31-only", help="write just the v3.1 training pairs (ChatML) to this file")
    ap.add_argument("--extra-aug", action="append", default=[],
                    help="NAME=DIR: add DIR/{rename,distract,repair}.jsonl as parts NAME_* (repeatable)")
    a = ap.parse_args()
    c = harness.con()
    cards = {t: harness.schema_card(c, t) for t in harness.TABLE_DOCS if t != "eu_nuts_regions"}
    drops = Counter()
    v3 = v3_train(c, cards, a.hint_share, drops)
    v31_files = sorted((HERE / "runs" / "v31").glob("out_deepseek__deepseek-v4.1-flash__v31_*.judged.jsonl"))
    v31 = v3_train(c, cards, a.hint_share, drops, v31_files, "v31") if (a.v31 or a.v31_only) else []
    if a.v31_only:
        Path(a.v31_only).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in v31))
        print(f"{len(v31)} v3.1 training pairs -> {a.v31_only}; dropped {dict(drops)}")
        return
    if a.v3_only:
        Path(a.v3_only).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in v3))
        print(f"{len(v3)} v3 training pairs -> {a.v3_only}; dropped {dict(drops)}")
        return
    v2p, aug = Path(a.v2_pub), Path(a.aug)
    parts = {"v2_pub": read(v2p / "sql" / "train.jsonl"), "v3": v3 * a.v3_repeat}
    if v31:
        parts["v31"] = v31
    for sub, tag in ((aug, ""), (aug / "v3", "v3_")):
        for kind in ("rename", "distract", "repair"):
            f = sub / f"{kind}.jsonl"
            if f.exists():
                parts[f"{tag}{kind}"] = [{"messages": r["messages"]} for r in read(f)]
    for spec in a.extra_aug:
        name, d = spec.split("=", 1)
        for kind in ("rename", "distract", "repair"):
            f = Path(d) / f"{kind}.jsonl"
            if f.exists() and f.stat().st_size:
                parts[f"{name}_{kind}"] = [{"messages": r["messages"]} for r in read(f)]
    from tokenizers import Tokenizer
    import augment
    tok = Tokenizer.from_file(str(augment.TOKENIZER))
    for k in parts:  # whole conversation under the training length
        n = len(parts[k])
        parts[k] = [r for r in parts[k] if len(tok.encode("".join(m["content"] for m in r["messages"])).ids) + 20 <= augment.MAX_TOKENS]
        drops[f"{k}: over {augment.MAX_TOKENS} tokens"] = n - len(parts[k])
    train = [r for rows in parts.values() for r in rows]
    for r in train:
        assert "eu_nuts_regions" not in r["messages"][1]["content"], "EU NUTS in a training prompt"
        for t in harness.HELD_OUT:
            assert f"TABLE {t} " not in r["messages"][1]["content"], f"held-out table {t} in a training prompt"

    dev3 = read(HERE / "dev" / "dev_v3.jsonl")
    val = read(v2p / "sql" / "val.jsonl")
    for d in dev3:
        h = hints_mod.value_hints(c, d["tables"], d["question"]) if export._hinted(d["id"], a.hint_share) else None
        val.append(export.messages(student.user_prompt(cards, d["tables"], d["question"], h), d["sql"]))

    out = Path(a.out_dir)
    (out / "sql").mkdir(parents=True, exist_ok=True)
    if (out / "eval").exists():
        shutil.rmtree(out / "eval")
    shutil.copytree(v2p / "eval", out / "eval")
    for mode in ("plain", "hints"):
        rows = []
        for d in dev3:
            h = hints_mod.value_hints(c, d["tables"], d["question"]) if mode == "hints" else None
            m = export.messages(student.user_prompt(cards, d["tables"], d["question"], h), "")["messages"][:2]
            rows.append({"id": d["id"], "messages": m})
        (out / "eval" / f"devv3_{mode}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    for name, rows in (("train", train), ("val", val)):
        (out / "sql" / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    chars = sorted(sum(len(m["content"]) for m in r["messages"]) for r in train)
    stats = dict(train=len(train), v3_repeat=a.v3_repeat, parts={k: len(v) for k, v in parts.items()}, val=len(val), val_dev_v3=len(dev3),
                 dropped=dict(drops), chars_median=chars[len(chars) // 2], chars_max=chars[-1])
    (out / "stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
