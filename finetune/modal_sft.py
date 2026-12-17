"""Modal launcher for the generative-SQL SFT run: same code as train_hf_jobs_qwen35.py, on a Modal GPU.

The training logic lives in train_hf_jobs_qwen35.py (one recipe for both platforms); this file only builds the image
(same pinned packages as that script's uv header), mounts a volume and calls its main() with the given arguments.
Runs land in the Modal volume `gazet-runs` under <run-name>/ (adapter, merged, predictions, log_history.json,
config.json). Without --no-upload the script also uploads the run to developmentseed/gazet-models.

Data: from the Hub (developmentseed/gazet-sql-data), or from the volume if /runs/data/<--data>/sql/train.jsonl exists
(for exports not published yet: `modal volume put gazet-runs dataset/generative/runs/export/v3_pub data/chatml/v3_pub`).

Credentials: MODAL_TOKEN_ID / MODAL_TOKEN_SECRET in the repo's .env (`set -a; . ./.env; set +a`), and the Modal
secret `huggingface` (HF_TOKEN) for the dataset download and the optional upload.

Usage (from the repo root):
    modal run --detach finetune/modal_sft.py --args "--run-name NAME --data chatml/v2_pub --base-model unsloth/Qwen3-0.6B \
        --epochs 2 --lr 2e-4 --batch-size 32 --lora-r 64 --max-seq-length 3072 --no-upload"
    modal volume get gazet-runs NAME/predictions dataset/generative/runs/modal/NAME/
    modal run finetune/modal_sft.py::upload --run-name NAME     # a run trained with --no-upload -> gazet-models
    modal run finetune/modal_sft.py::answer --run-name NAME --only devv3   # answers to newer eval prompts
"""
import os
import shlex

import modal

GPU = os.environ.get("GAZET_MODAL_GPU", "A100-80GB")
TIMEOUT_H = 6

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("build-essential", "git")  # triton compiles kernels at run time
    .pip_install(
        "unsloth==2026.11.4", "unsloth_zoo", "torch==2.14.1", "transformers==5.2.0",
        "flash-linear-attention", "datasets", "huggingface_hub", "hf_xet",
    )
    .env({"HF_HOME": "/runs/hf_cache", "GAZET_RUN_ROOT": "/runs", "GAZET_DATA_ROOT": "/runs/data", "HF_XET_HIGH_PERFORMANCE": "1"})
    .add_local_python_source("finetune")
)
runs = modal.Volume.from_name("gazet-runs", create_if_missing=True)
app = modal.App("gazet-sql-sft")


@app.function(image=image, gpu=GPU, volumes={"/runs": runs}, secrets=[modal.Secret.from_name("huggingface")],
              timeout=TIMEOUT_H * 3600, cpu=8, memory=32768)
def train(argv: list[str]):
    from finetune import train_hf_jobs_qwen35 as t
    try:
        t.main(argv)
    finally:
        runs.commit()


@app.local_entrypoint()
def main(args: str):
    train.remote(shlex.split(args))


@app.function(image=image, volumes={"/runs": runs}, secrets=[modal.Secret.from_name("huggingface")], timeout=3600)
def upload(run_name: str, repo: str = "developmentseed/gazet-models"):
    """Upload a run folder from the volume to the model repo (for runs trained with --no-upload)."""
    from huggingface_hub import HfApi
    HfApi().upload_folder(repo_id=repo, folder_path=f"/runs/{run_name}", path_in_repo=run_name,
                          ignore_patterns=["checkpoints/*"], commit_message=f"Add run {run_name}")
    print(f"uploaded https://huggingface.co/{repo}/tree/main/{run_name}")


@app.function(image=image, gpu=GPU, volumes={"/runs": runs}, secrets=[modal.Secret.from_name("huggingface")], timeout=3600)
def answer(run_name: str, data: str = "chatml/v3_pub", only: str = ""):
    """Greedy answers of a run's merged model to the eval prompts of `data` (only files starting with `only`),
    written to /runs/<run>/predictions/ like a training run's own: e.g. a baseline on a newer dev set."""
    import json
    import pathlib
    from unsloth import FastLanguageModel
    from finetune import train_hf_jobs_qwen35 as t
    model, tok = FastLanguageModel.from_pretrained(f"/runs/{run_name}/merged", max_seq_length=3072, load_in_4bit=False)
    tok = getattr(tok, "tokenizer", tok)
    FastLanguageModel.for_inference(model)
    out = pathlib.Path(f"/runs/{run_name}/predictions")
    out.mkdir(parents=True, exist_ok=True)
    for f in sorted(pathlib.Path(f"/runs/data/{data}/eval").glob(f"{only}*.jsonl")):
        preds = t.generate(model, tok, t.load_jsonl(f), batch_size=64, max_new_tokens=512)
        (out / f.name).write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in preds))
        print(f"{f.name}: {len(preds)} answers")
    runs.commit()
