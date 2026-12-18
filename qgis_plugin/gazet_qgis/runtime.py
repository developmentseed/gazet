"""Local models: GGUF files from the Hugging Face Hub, served by llama.cpp's llama-server on 127.0.0.1.

One llama-server process per model, started on first use and stopped when the plugin unloads. The binary is a
pinned llama.cpp release, downloaded from GitHub once (Linux and macOS builds), unless the user points the
plugin at their own with GAZET_LLAMA_SERVER.
"""
from __future__ import annotations

import json
import os
import platform
import re
import socket
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .deps import download

# The llama.cpp build gazet's GGUFs were checked with (llama-server, laptop CPU, q8_0).
LLAMA_BUILD = "b11935"
HUB = "https://huggingface.co/developmentseed/gazet-models/resolve/main"


@dataclass(frozen=True)
class Model:
    key: str
    task: str  # "geocode" or "sql"
    label: str
    file: str  # path in developmentseed/gazet-models
    size_mb: int
    about: str
    ctx: int = 4096


MODELS = {
    m.key: m
    for m in [
        Model(
            "plan-v5-smol135", "geocode", "Geocoder: plan-v5-smol135 (135M, 145 MB)",
            "plan-v5-smol135/gguf/gazet-plan-v5-smol135-q8_0.gguf", 145,
            "SmolLM2-135M fine-tuned to pick places and write a JSON plan (filters, buffers, unions, "
            "spatial relations). The plan is compiled to SQL in code. Under a second per query.",
            ctx=8192,
        ),
        Model(
            "rl2-v3-q3-06b", "sql", "SQL: rl2-v3-q3-06b (Qwen3 0.6B, 640 MB)",
            "rl2-v3-q3-06b/gguf/gazet-rl2-v3-q3-06b-q8_0.gguf", 640,
            "Qwen3-0.6B fine-tuned (SFT + 2 GRPO rounds) to write DuckDB spatial SQL over any schema. "
            "52.9% / 65.0% exactly right on the held-out gold sets v1 / v2. About 5 s per query on a laptop CPU.",
        ),
        Model(
            "rl2-v3-q3-06b-q4", "sql", "SQL: rl2-v3-q3-06b q4_k_m (400 MB, faster, a bit less accurate)",
            "rl2-v3-q3-06b/gguf/gazet-rl2-v3-q3-06b-q4_k_m.gguf", 400,
            "The same SQL model, quantised to 4 bits: smaller and faster, slightly less accurate.",
        ),
    ]
}


def _asset() -> str:
    machine = platform.machine().lower()
    arm = machine in ("aarch64", "arm64")
    if sys.platform.startswith("linux"):
        return f"llama-{LLAMA_BUILD}-bin-ubuntu-{'arm64' if arm else 'x64'}.tar.gz"
    if sys.platform == "darwin":
        return f"llama-{LLAMA_BUILD}-bin-macos-{'arm64' if arm else 'x64'}.tar.gz"
    raise RuntimeError("Windows is not supported yet: set GAZET_LLAMA_SERVER to a llama-server.exe")


def ensure_llama_server(base: Path, log: Callable[[str], None] = print) -> Path:
    if os.environ.get("GAZET_LLAMA_SERVER"):
        return Path(os.environ["GAZET_LLAMA_SERVER"])
    exe = base / f"llama-{LLAMA_BUILD}" / "llama-server"
    if exe.exists():
        return exe
    asset = _asset()
    base.mkdir(parents=True, exist_ok=True)
    tgz = base / asset
    log(f"Downloading llama.cpp {LLAMA_BUILD} (one time)")
    download(f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_BUILD}/{asset}", tgz, log)
    with tarfile.open(tgz) as t:
        t.extractall(base, filter="data")
    tgz.unlink()
    if not exe.exists():
        raise RuntimeError(f"llama-server not found in {asset}")
    exe.chmod(0o755)
    if sys.platform == "darwin":  # downloaded binaries are quarantined by Gatekeeper
        subprocess.run(["xattr", "-dr", "com.apple.quarantine", str(exe.parent)], check=False)
    return exe


def ensure_model(model: Model, base: Path, log: Callable[[str], None] = print) -> Path:
    path = base / "models" / Path(model.file).name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        log(f"Downloading {model.key} ({model.size_mb} MB, one time)")
        download(f"{HUB}/{model.file}", path, log)
    return path


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@dataclass
class Answer:
    text: str
    seconds: float
    prompt_tokens: int = 0
    output_tokens: int = 0


class Server:
    """A llama-server process for one GGUF."""

    def __init__(self, exe: Path, gguf: Path, ctx: int = 4096, log_file: Path | None = None):
        self.port = _free_port()
        cpus = os.cpu_count() or 2
        threads = cpus if cpus <= 4 else cpus - 2  # all cores collapse decode speed on shared machines
        self.log_file = log_file
        out = open(log_file, "ab") if log_file else subprocess.DEVNULL
        env = dict(os.environ)
        if sys.platform.startswith("linux"):  # the release's shared libraries sit next to the binary
            env["LD_LIBRARY_PATH"] = f"{exe.parent}:{env.get('LD_LIBRARY_PATH', '')}"
        self.proc = subprocess.Popen(
            [str(exe), "-m", str(gguf), "-c", str(ctx), "-np", "1", "--host", "127.0.0.1", "--port", str(self.port),
             "-t", str(threads), "--jinja"],
            stdout=out, stderr=subprocess.STDOUT, env=env,
        )
        self.url = f"http://127.0.0.1:{self.port}"

    def wait_ready(self, timeout: float = 120) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"llama-server exited with code {self.proc.returncode} (log: {self.log_file})")
            try:
                with urllib.request.urlopen(f"{self.url}/health", timeout=2) as r:
                    if r.status == 200:
                        return
            except (urllib.error.URLError, ConnectionError, TimeoutError):
                pass
            time.sleep(0.3)
        raise RuntimeError(f"llama-server not ready after {timeout:.0f} s")

    def chat(self, system: str, user: str, json_schema: dict | None = None, max_tokens: int = 512) -> Answer:
        payload = {
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": 0,
            "max_tokens": max_tokens,
            "cache_prompt": True,
            "chat_template_kwargs": {"enable_thinking": False},  # trained without thinking
        }
        if json_schema is not None:
            payload["json_schema"] = json_schema
        t = time.monotonic()
        req = urllib.request.Request(
            f"{self.url}/v1/chat/completions", data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=300) as r:
            j = json.load(r)
        text = re.sub(r"<think>.*?</think>", "", j["choices"][0]["message"]["content"] or "", flags=re.DOTALL)
        u = j.get("usage") or {}
        return Answer(text, time.monotonic() - t, u.get("prompt_tokens", 0), u.get("completion_tokens", 0))

    def stop(self) -> None:
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(5)
            except subprocess.TimeoutExpired:
                self.proc.kill()


class Runtime:
    """Downloads on first use and keeps one server per model."""

    def __init__(self, base: Path, log: Callable[[str], None] = print):
        self.base = base
        self.log = log
        self.servers: dict[str, Server] = {}

    def server(self, key: str) -> Server:
        if key not in self.servers:
            model = MODELS[key]
            exe = ensure_llama_server(self.base, self.log)
            gguf = ensure_model(model, self.base, self.log)
            self.log(f"Starting {model.key}")
            s = Server(exe, gguf, model.ctx, self.base / f"llama-{model.key}.log")
            try:
                s.wait_ready()
            except Exception:
                s.stop()
                raise
            self.servers[key] = s
        return self.servers[key]

    def stop(self) -> None:
        for s in self.servers.values():
            s.stop()
        self.servers.clear()
