---
title: Gazet SQL demo
emoji: 🗺️
colorFrom: green
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
---

# Gazet SQL demo

A 0.6B model (Qwen3-0.6B, fine-tuned on data v3.1, then two rounds of RL on an execution reward; `rl2-v31-q3-06b`) that writes DuckDB spatial SQL from a question and table descriptions, running on CPU with
llama.cpp, the same way it would run on a laptop. Pick tables, ask a question, and the app shows the SQL, runs it
on the data, and maps the result.

Tables marked "new" were never seen in training (the gold evaluation set uses them).

Source: `dataset/generative/demo/` in the gazet repository (`deploy.sh` builds this Space). Model and data come from
the public repos `developmentseed/gazet-models` and `developmentseed/gazet-sql-data`; no token needed.

When a query fails, the model gets the failed query and DuckDB's error back and tries again (up to `REPAIR_TRIES`,
default 2), in the format of the repair pairs it was trained on.

## Run locally

Needs Python 3.12 and a llama.cpp build (release b11935 or later; `brew install llama.cpp` on a Mac).
Use a working folder on disk, not a RAM-backed /tmp (ChromeOS Linux, some VMs).

```bash
cd dataset/generative
D=~/gazet-demo; rm -rf $D && mkdir $D && cp demo/app.py demo/requirements.txt harness.py hints.py student.py $D/
cd $D && uv venv -p 3.12 && uv pip install -r requirements.txt
LLAMA_SERVER=$(which llama-server) .venv/bin/python app.py    # then open http://localhost:7860
```

The first start downloads the data (about 210 MB) and the model (640 MB, q8_0). For the smaller q4_k_m file (400 MB),
set `MODEL_FILE=rl2-v31-q3-06b/gguf/gazet-rl2-v31-q3-06b-q4_k_m.gguf`.

## Hosting

Docker Spaces need a paid plan: PRO on a personal account, Team for the developmentseed organisation. With one,
`demo/deploy.sh [SPACE_ID]` creates the private Space. No token is needed while the model and data repos are public.
