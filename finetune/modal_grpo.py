"""Modal launcher for GRPO (train_grpo_hf_jobs.py) with vLLM sampling (Unsloth fast_inference).

`probe` checks the image: loads a model with fast_inference=True, adds LoRA, samples with vLLM. Run it first after
any change to the package list (vLLM pins its own torch, so this image does not pin torch).

    modal run finetune/modal_grpo.py::probe
    modal run --detach finetune/modal_grpo.py --args "--run-name NAME --init-run SFT_RUN ... --no-upload"
    modal run finetune/modal_grpo.py::sample --run-name RUN        # pass@8 samples for passk.py
"""
import os
import shlex

import modal

GPU = os.environ.get("GAZET_MODAL_GPU", "A100-80GB")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("build-essential", "git")
    # Versions the probe resolved on 2026-12-17 (vLLM pins torch): keep them together.
    .pip_install("unsloth==2026.12.10", "unsloth_zoo==2026.12.8", "vllm==0.33.0", "torch==2.14.0", "transformers==5.18.0",
                 "trl==1.20.0", "datasets", "huggingface_hub", "hf_xet",
                 "duckdb==2.0.0", "sqlglot==30.25.0", "requests")
    .env({"HF_HOME": "/runs/hf_cache", "GAZET_RUN_ROOT": "/runs", "GAZET_DATA_ROOT": "/runs/data",
          "HF_XET_HIGH_PERFORMANCE": "1"})
    .add_local_python_source("finetune")
)
runs = modal.Volume.from_name("gazet-runs", create_if_missing=True)
app = modal.App("gazet-sql-grpo")


@app.function(image=image, gpu=GPU, volumes={"/runs": runs}, secrets=[modal.Secret.from_name("huggingface")], timeout=1800)
def probe(model_name: str = "unsloth/Qwen3-0.6B"):
    import importlib.metadata as md
    import time
    print({p: md.version(p) for p in ("unsloth", "unsloth_zoo", "vllm", "torch", "transformers", "trl")})
    from unsloth import FastLanguageModel
    model, tok = FastLanguageModel.from_pretrained(model_name, max_seq_length=3072, load_in_4bit=False,
                                                   fast_inference=True, max_lora_rank=64, gpu_memory_utilization=0.5)
    model = FastLanguageModel.get_peft_model(model, r=64, lora_alpha=64, target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"], use_gradient_checkpointing="unsloth")
    from vllm import SamplingParams
    prompts = [tok.apply_chat_template([{"role": "user", "content": f"Write a DuckDB query counting rows of table t{i}."}],
                                       tokenize=False, add_generation_prompt=True) for i in range(64)]
    t = time.time()
    outs = model.fast_generate(prompts, sampling_params=SamplingParams(n=8, temperature=0.8, max_tokens=128))
    print(f"vLLM: {sum(len(o.outputs) for o in outs)} samples in {time.time() - t:.1f} s; first: {outs[0].outputs[0].text[:120]!r}")
    runs.commit()


@app.function(image=image, gpu=GPU, volumes={"/runs": runs}, secrets=[modal.Secret.from_name("huggingface")],
              timeout=12 * 3600, cpu=16, memory=65536)
def train(argv: list[str]):
    from finetune import train_grpo_hf_jobs as t
    try:
        t.main(argv)
    finally:
        runs.commit()


@app.local_entrypoint()
def main(args: str):
    train.remote(shlex.split(args))


@app.function(image=image, gpu=GPU, volumes={"/runs": runs}, secrets=[modal.Secret.from_name("huggingface")], timeout=3600)
def sample(run_name: str, n: int = 8, data: str = "chatml/v3_pub", files: str = "gold_plain,gold2_plain,devnew_plain",
           repo: str = "developmentseed/gazet-models"):
    """n vLLM samples per test prompt (temperature 0.8, top-p 0.95, as finetune/sample_hf_jobs.py) for passk.py:
    <run>/samples/<file>.jsonl {"id", "texts"}, uploaded to the model repo. The model comes from the volume or the repo."""
    import json
    import pathlib
    from huggingface_hub import HfApi, snapshot_download
    from unsloth import FastLanguageModel  # its vLLM setup works in this image; plain vllm.LLM wants nvcc
    from vllm import SamplingParams
    from finetune import train_grpo_hf_jobs as t
    merged = pathlib.Path(f"/runs/{run_name}/merged")
    if not (merged / "config.json").exists():
        merged = pathlib.Path(snapshot_download(repo, allow_patterns=[f"{run_name}/merged/*"])) / run_name / "merged"
    model, tok = FastLanguageModel.from_pretrained(str(merged), max_seq_length=3584, load_in_4bit=False,
                                                   fast_inference=True, gpu_memory_utilization=0.8)
    tok = getattr(tok, "tokenizer", tok)
    out = pathlib.Path(f"/runs/{run_name}/samples")
    out.mkdir(parents=True, exist_ok=True)
    for f in files.split(","):
        rows = t.load_jsonl(f"/runs/data/{data}/eval/{f}.jsonl")
        res = model.fast_generate([t.prompt_text(tok, r["messages"]) for r in rows],
                                  sampling_params=SamplingParams(n=n, temperature=0.8, top_p=0.95, max_tokens=512))
        (out / f"{f}.jsonl").write_text("".join(json.dumps({"id": r["id"], "texts": [c.text for c in o.outputs]}, ensure_ascii=False) + "\n"
                                                for r, o in zip(rows, res)))
        print(f"{f}: {len(rows)} prompts x {n}")
    runs.commit()
    HfApi().upload_folder(repo_id=repo, folder_path=str(out), path_in_repo=f"{run_name}/samples",
                          commit_message=f"pass@{n} samples for {run_name}")
    print(f"uploaded {repo}/{run_name}/samples")
