"""Dev split: whole scenarios held back from training, on tables the student does see in training.

Gold measures new tables; dev measures new questions on known tables. The gap between the two is the
generalisation gap. Dev pairs pass the same automatic filter as gold candidates (judge correct AND a solver
from another model family agrees AND no LIMIT tie) but, unlike gold, were not reviewed by hand.

Usage:
    python dev_split.py pick      # choose scenarios -> dev/dev_scenarios.json, runs/dev/out_<generator>__dev.judged.jsonl
    python consistency.py run runs/dev/out_<generator>__dev.judged.jsonl
    python dev_split.py write     # -> dev/dev_v1.jsonl

Second expansion (tables of build_lake_more.py, data in runs/v2/): the same with `pick2` / `write2`, 3 scenarios
per new bundle, one judged file per generator so consistency.py picks a solver from the other family:
    python dev_split.py pick2     # -> dev/dev_new_scenarios.json, runs/dev/out_<generator>__devnew.judged.jsonl
    python consistency.py run runs/dev/out_<generator>__devnew.judged.jsonl   # for each generator
    python dev_split.py write2    # -> dev/dev_new_v1.jsonl

Data v3 (tables of build_lake_v3.py, DeepSeek pairs in runs/v3/): 3 scenarios per v3 bundle, solver MiniMax-M3
(not GLM: Z.ai-served output stays out of publishable data, also as a filter):
    python dev_split.py pick3     # -> dev/dev_v3_scenarios.json, runs/dev/out_deepseek__deepseek-v4.1-flash__devv3.judged.jsonl
    GAZET_SOLVER=minimax/minimax-m3 python consistency.py run runs/dev/out_deepseek__deepseek-v4.1-flash__devv3.judged.jsonl
    python dev_split.py write3    # -> dev/dev_v3.jsonl
"""
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import harness

HERE = Path(__file__).parent
PER_BUNDLE, SEED = 5, 11
JUDGED = HERE / "runs" / "dev" / "out_deepseek__deepseek-v4.1-flash__dev.judged.jsonl"
SCENARIOS = HERE / "dev" / "dev_scenarios.json"
NEW_PER_BUNDLE = 3
NEW_SCENARIOS = HERE / "dev" / "dev_new_scenarios.json"
V3_SCENARIOS = HERE / "dev" / "dev_v3_scenarios.json"
V3_JUDGED = HERE / "runs" / "dev" / "out_deepseek__deepseek-v4.1-flash__devv3.judged.jsonl"


def v3_files():
    """Judged v3 chunk files (DeepSeek only)."""
    return sorted((HERE / "runs" / "v3").glob("out_deepseek__deepseek-v4.1-flash__v3_*.judged.jsonl"))


def v3_tables():
    """Tables new in v3 (in a v3 bundle, in no v1/v2 training bundle)."""
    old = {t for b in harness.BUNDLES + harness.NEW_BUNDLES for t in b}
    return {t for b in harness.V3_COLS_BUNDLES + harness.V3_PROJ_BUNDLES + harness.V3_NESTED_BUNDLES for t in b} - old


def v2_files():
    """Judged v2 training files (chunks and pilot); the generator is the file-name prefix out_<generator>__.

    Only these two patterns: runs/v2 also holds the gold v2 candidates (held-out tables), which must never reach
    dev or training.
    """
    v2 = HERE / "runs" / "v2"
    files = sorted(v2.glob("out_*__v2_c*.judged.jsonl")) + sorted(v2.glob("out_*__pilot.judged.jsonl"))
    for f in files:
        for line in f.read_text().splitlines():
            if line.strip():
                assert not set(json.loads(line)["tables"]) & harness.HELD_OUT, f"held-out table in {f.name}"
    return files


def train_rows():
    for f in sorted((HERE / "runs" / "train").glob("*train_c*.judged.jsonl")):
        for line in f.read_text().splitlines():
            if line.strip():
                yield json.loads(line)


def pick():
    by_bundle = defaultdict(lambda: defaultdict(list))
    for r in train_rows():
        by_bundle[tuple(r["tables"])][r["scenario"]].append(r)
    rnd, chosen, rows = random.Random(SEED), [], []
    for bundle in sorted(by_bundle):
        for s in rnd.sample(sorted(by_bundle[bundle]), PER_BUNDLE):
            chosen.append(s)
            rows += by_bundle[bundle][s]
    SCENARIOS.parent.mkdir(exist_ok=True)
    JUDGED.parent.mkdir(parents=True, exist_ok=True)
    SCENARIOS.write_text(json.dumps(sorted(chosen), indent=0))
    JUDGED.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n")
    print(f"{len(chosen)} scenarios from {len(by_bundle)} bundles, {len(rows)} executed pairs, "
          f"{sum(r['judge'] == 'correct' for r in rows)} judge-correct -> {JUDGED}")


def write():
    rows = [json.loads(line) for line in JUDGED.with_suffix(".consistency.jsonl").read_text().splitlines() if line.strip()]
    dev = [dict(id=f"d{i:03d}", question=r["question"], tables=r["tables"], sql=r["sql"].strip().rstrip(";"),
                difficulty=r["difficulty"], skill=r["target_skill"], n_rows=r["n_rows"], cols=r["cols"],
                source=f"{r['scenario']}.{r['idx']}")
           for i, r in enumerate(r for r in rows if r["lenient"] and r.get("tie") is not True)]
    out = HERE / "dev" / "dev_v1.jsonl"
    out.write_text("\n".join(json.dumps(d, ensure_ascii=False) for d in dev) + "\n")
    print(f"{len(dev)} of {len(rows)} judge-correct pairs kept -> {out}")


def pick2():
    by_bundle = defaultdict(lambda: defaultdict(list))
    for f in v2_files():
        gen = f.name.split("__v2_c")[0].split("__pilot")[0]
        for line in f.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                by_bundle[tuple(r["tables"])][(gen, r["scenario"])].append(r)
    rnd, chosen, by_gen = random.Random(SEED), [], defaultdict(list)
    for bundle in sorted(by_bundle):
        for gen, s in rnd.sample(sorted(by_bundle[bundle]), NEW_PER_BUNDLE):
            chosen.append(s)
            by_gen[gen] += by_bundle[bundle][(gen, s)]
    NEW_SCENARIOS.write_text(json.dumps(sorted(chosen), indent=0))
    for gen, rows in by_gen.items():
        out = JUDGED.parent / f"{gen}__devnew.judged.jsonl"
        out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        print(f"{gen}: {len(rows)} executed pairs, {sum(r['judge'] == 'correct' for r in rows)} judge-correct -> {out}")
    print(f"{len(chosen)} scenarios from {len(by_bundle)} bundles -> {NEW_SCENARIOS}")


def write2():
    rows = []
    for f in sorted(JUDGED.parent.glob("out_*__devnew.judged.consistency.jsonl")):
        rows += [json.loads(line) for line in f.read_text().splitlines() if line.strip()]
    kept = [r for r in rows if r["lenient"] and r.get("tie") is not True]
    dev = [dict(id=f"n{i:03d}", question=r["question"], tables=r["tables"], sql=r["sql"].strip().rstrip(";"),
                difficulty=r["difficulty"], skill=r["target_skill"], n_rows=r["n_rows"], cols=r["cols"],
                source=f"{r['source']}:{r['scenario']}.{r['idx']}")
           for i, r in enumerate(kept)]
    out = HERE / "dev" / "dev_new_v1.jsonl"
    out.write_text("".join(json.dumps(d, ensure_ascii=False) + "\n" for d in dev))
    print(f"{len(dev)} of {len(rows)} judge-correct pairs kept -> {out}")


def pick3():
    """3 scenarios per bundle that reads a v3 table (v3hard bundles on older tables are left to training)."""
    new = v3_tables()
    by_bundle = defaultdict(lambda: defaultdict(list))
    for f in v3_files():
        for line in f.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if set(r["tables"]) & new:
                    by_bundle[tuple(r["tables"])][r["scenario"]].append(r)
    rnd, chosen, rows = random.Random(SEED), [], []
    for bundle in sorted(by_bundle):
        scen = sorted(by_bundle[bundle])
        if len(scen) < 6:  # keep most of a small bundle for training
            continue
        for s in rnd.sample(scen, NEW_PER_BUNDLE):
            chosen.append(s)
            rows += by_bundle[bundle][s]
    V3_SCENARIOS.write_text(json.dumps(sorted(chosen), indent=0))
    V3_JUDGED.parent.mkdir(parents=True, exist_ok=True)
    V3_JUDGED.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(f"{len(chosen)} scenarios from {len(by_bundle)} bundles, {len(rows)} executed pairs, "
          f"{sum(r['judge'] == 'correct' for r in rows)} judge-correct -> {V3_JUDGED}")


def write3():
    rows = [json.loads(line) for line in V3_JUDGED.with_suffix(".consistency.jsonl").read_text().splitlines() if line.strip()]
    kept = [r for r in rows if r["lenient"] and r.get("tie") is not True]
    dev = [dict(id=f"v{i:03d}", question=r["question"], tables=r["tables"], sql=r["sql"].strip().rstrip(";"),
                difficulty=r["difficulty"], skill=r["target_skill"], n_rows=r["n_rows"], cols=r["cols"],
                source=f"deepseek:{r['scenario']}.{r['idx']}")
           for i, r in enumerate(kept)]
    out = HERE / "dev" / "dev_v3.jsonl"
    out.write_text("".join(json.dumps(d, ensure_ascii=False) + "\n" for d in dev))
    print(f"{len(dev)} of {len(rows)} judge-correct pairs kept -> {out}")


if __name__ == "__main__":
    {"pick": pick, "write": write, "pick2": pick2, "write2": write2, "pick3": pick3, "write3": write3}[sys.argv[1]]()
