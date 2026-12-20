"""Generated v3 / v3.1 pairs as Parquet for gazet-sql-data, in the layout of data/generated_v1_all.parquet:

    data/generated_v3_all.parquet   every generated pair of train_v3.sh and train_v31.sh with execution result and
                                    judge label (the judge's free-text reasons are left out, as for v1)
    data/train_v3.parquet           the pairs the judge labels `correct`

Columns as v1, plus `data_version` (v3 / v3.1) and `in_dev_v3` (scenario held out as dev v3, never in training).
Generator: DeepSeek-V4.1-Flash; judge: MiniMax-M3. No EU NUTS and no held-out table (asserted).

Usage: python publish_generated.py OUT_DIR
"""
import json
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).parent))
import dev_split
import harness

HERE = Path(__file__).parent
GEN = "deepseek/deepseek-v4.1-flash"
JUDGE = "minimax/minimax-m3"


def read(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


def rows():
    dev = set(json.loads(dev_split.V3_SCENARIOS.read_text()))
    for version, d in (("v3", "v3"), ("v3.1", "v31")):
        for f in sorted((HERE / "runs" / d).glob("out_deepseek__deepseek-v4.1-flash__*.validated.jsonl")):
            if ".judged" in f.name:
                continue
            chunk = f.name.split("__")[-1].split(".")[0]
            judged = HERE / "runs" / d / f.name.replace(".validated.jsonl", ".judged.jsonl")
            labels = {(r["scenario"], r["idx"]): r.get("judge") for r in read(judged)} if judged.exists() else {}
            for r in read(f):
                assert not set(r["tables"]) & harness.HELD_OUT and "eu_nuts_regions" not in r["tables"], f.name
                yield dict(id=f"{chunk}:{r['scenario']}.{r['idx']}", question=r["question"], sql=r["sql"], tables=r["tables"],
                           difficulty=r.get("difficulty"), target_skill=r.get("target_skill"), style=r.get("style"),
                           skills=r.get("skills") or [], executes=bool(r.get("ok")), error=r.get("error"), n_rows=r.get("n_rows"),
                           ms=r.get("ms"), result_cols=r.get("cols") or [], judge=labels.get((r["scenario"], r["idx"])),
                           generator=GEN, judge_model=JUDGE, data_version=version, in_dev_v3=r["scenario"] in dev)


def main():
    out = Path(sys.argv[1]) / "data"
    out.mkdir(parents=True, exist_ok=True)
    all_rows = list(rows())
    pq.write_table(pa.Table.from_pylist(all_rows), out / "generated_v3_all.parquet")
    train = [{k: v for k, v in r.items() if k not in ("executes", "error")} for r in all_rows if r["judge"] == "correct"]
    pq.write_table(pa.Table.from_pylist(train), out / "train_v3.parquet")
    n31 = sum(r["data_version"] == "v3.1" for r in train)
    print(f"{len(all_rows)} generated, {sum(r['executes'] for r in all_rows)} execute, {len(train)} judge-correct "
          f"({n31} v3.1, {sum(r['in_dev_v3'] for r in train)} in dev v3) -> {out}")


if __name__ == "__main__":
    main()
