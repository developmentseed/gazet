"""Write tests/fixtures/sql_prompts.json: SQL-tab prompts as Python builds them, for tests/sqlprompt.test.mjs, and
tests/fixtures/sql_check.json: 40 questions (20 dev v3, 20 gold v1; seed 0) with the reference SQL and the GPU answers
of the SQL tab's model (SQL_RUN, default rl2-v31-q3-06b; gazet-models predictions, plain prompts), for tests/e2e.mjs sql.

Uses dataset/generative/student.py for the user and repair prompts, the real Qwen3 tokenizer
chat template (cut at the answer, as `prompt_text` in finetune/train_hf_jobs_qwen35.py does) for the full text, and
schema_cards.json from developmentseed/gazet-sql-data (what the page loads). Each user prompt is also checked against
the evaluation prompts the model was scored on (chatml/v3_pub/eval/*_plain.jsonl).

    uv run --no-project --with transformers --with jinja2 --with huggingface_hub \
        python web/scripts/make_sql_fixtures.py [GEN_DIR]

GEN_DIR: a dataset/generative directory (default: this repo's).
"""

import json
import os
import random
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

REPO = Path(__file__).resolve().parents[2]
GEN = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "dataset/generative"
sys.path.insert(0, str(GEN))
import student  # noqa: E402

DATA = "developmentseed/gazet-sql-data"
cards = json.loads(Path(hf_hub_download(DATA, "schema_cards.json", repo_type="dataset")).read_text())["cards"]
tok = AutoTokenizer.from_pretrained("unsloth/Qwen3-0.6B")
ANS = "@@ANSWER@@"


def chat_text(system, user):
    full = tok.apply_chat_template([{"role": "system", "content": system}, {"role": "user", "content": user},
                                    {"role": "assistant", "content": ANS}], tokenize=False)
    return full[:full.index(ANS)]


fixtures = []
for split, src, ids in (("devv3", "dev/dev_v3.jsonl", ["v000", "v101", "v245"]),
                        ("gold", "gold/gold_v1.jsonl", ["g000", "g001", "g150"]),
                        ("gold2", "gold/gold_v2.jsonl", ["g000", "g050"])):
    pairs = {r["id"]: r for r in map(json.loads, (GEN / src).open())}
    evals = {r["id"]: r for r in map(json.loads, Path(hf_hub_download(
        DATA, f"chatml/v3_pub/eval/{split}_plain.jsonl", repo_type="dataset")).open())}
    for i in ids:
        p = pairs[i]
        user = student.user_prompt(cards, p["tables"], p["question"])
        assert evals[i]["messages"][0]["content"] == student.SYSTEM_MINIMAL
        assert evals[i]["messages"][1]["content"] == user, f"{i}: user prompt differs from the evaluation prompt"
        failed = "SELECT nme FROM " + p["tables"][0] + ";\n"
        error = 'BinderException: Binder Error: Referenced column "nme" not found in FROM clause!'
        repair = student.repair_prompt(user, failed, error)
        fixtures.append(dict(id=i, tables=p["tables"], question=p["question"], user=user, text=chat_text(student.SYSTEM_MINIMAL, user),
                             failed_sql=failed, error=error, repair=repair, repair_text=chat_text(student.SYSTEM_MINIMAL, repair)))

out = dict(system=student.SYSTEM_MINIMAL, cards={t: cards[t] for f in fixtures for t in f["tables"]}, fixtures=fixtures)
path = REPO / "web/tests/fixtures/sql_prompts.json"
path.write_text(json.dumps(out, ensure_ascii=False, indent=1))
print(f"{len(fixtures)} fixtures -> {path}")

check = []
for split, src, preds in (("devv3", "dev/dev_v3.jsonl", "devv3_plain"), ("gold", "gold/gold_v1.jsonl", "gold_plain")):
    pairs = [json.loads(line) for line in (GEN / src).open()]
    evals = {r["id"]: r for r in map(json.loads, Path(hf_hub_download(
        DATA, f"chatml/v3_pub/eval/{split}_plain.jsonl", repo_type="dataset")).open())}
    gpu = {r["id"]: r for r in map(json.loads, Path(hf_hub_download(
        "developmentseed/gazet-models", f"{os.environ.get('SQL_RUN', 'rl2-v31-q3-06b')}/predictions/{preds}.jsonl")).open())}
    for p in random.Random(0).sample(pairs, 20):
        check.append(dict(id=p["id"], set=split, tables=p["tables"], question=p["question"], sql=p["sql"],
                          user=evals[p["id"]]["messages"][1]["content"], gpu=gpu[p["id"]]["text"]))
path = REPO / "web/tests/fixtures/sql_check.json"
path.write_text(json.dumps(check, ensure_ascii=False, indent=1))
print(f"{len(check)} questions -> {path}")
