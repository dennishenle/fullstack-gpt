"""GGUF/ollama smoke test — export a tiny synthetic checkpoint in every
supported dtype and prove real llama.cpp (and ollama, if it is running)
computes what PyTorch computes (eval/gguf_parity.py).

Why a SHARPENED random model: at init (std 0.02) attention is nearly
uniform, so a wrong RoPE pairing barely moves the logits and parity would
pass by accident. Scaling the q/k projections makes attention strongly
position-dependent, so a layout bug shows up as a large logit error.

Each export + parity check runs in a subprocess: a bad GGUF can GGML_ABORT
the whole interpreter inside llama.cpp.

Run: uv run --with llama-cpp-python test/gguf_smoke.py
"""

from __future__ import annotations

import pathlib
import shutil
import subprocess
import sys
import urllib.request

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

SMOKE = ROOT / ".smoke_gguf"
OLLAMA_NAME = "fullstack-gpt-gguf-smoke"
VARIANTS = [("f32", "none"), ("f16", "none"), ("bf16", "none"), ("f32", "q8_0")]


def make_checkpoint() -> pathlib.Path:
    from model.config import ModelConfig
    from model.gpt import GPT
    from train import save_checkpoint

    cfg = ModelConfig(vocab_size=100256, block_size=64, n_layers=2, d_model=128,
                      n_heads=4, ffn_hidden=352, grad_checkpointing=False)
    torch.manual_seed(0)
    model = GPT(cfg)
    with torch.no_grad():
        for block in model.blocks:
            block.attn.qkv.weight[: 2 * cfg.d_model] *= 6.0   # q and k rows
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    save_checkpoint(SMOKE / "base", 1, model, opt, cfg, np.random.default_rng(0),
                    {"tokens_per_step": 0, "max_steps": 1})
    return SMOKE / "base" / "latest"


def run(cmd: list[str]) -> tuple[int, str]:
    out = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
    return out.returncode, out.stdout + out.stderr


def ollama_up() -> bool:
    try:
        urllib.request.urlopen("http://localhost:11434/api/version", timeout=3)
        return True
    except OSError:
        return False


def main() -> None:
    shutil.rmtree(SMOKE, ignore_errors=True)
    SMOKE.mkdir()
    ckpt = make_checkpoint()
    py = sys.executable
    failed = []

    for dtype, quant in VARIANTS:
        tag = quant if quant != "none" else dtype
        gguf = SMOKE / f"smoke-{tag}.gguf"
        code, log = run([py, "export_gguf.py", "--ckpt", str(ckpt), "--out", str(gguf),
                         "--dtype", dtype, "--quantize", quant])
        if code != 0:
            failed.append(tag)
            print(f"[{tag}] EXPORT FAILED\n{log[-2000:]}")
            continue
        code, log = run([py, "eval/gguf_parity.py", "--ckpt", str(ckpt), "--gguf", str(gguf)])
        print(f"[{tag}] {'OK' if code == 0 else 'PARITY FAILED'}")
        print("    " + "\n    ".join(log.strip().splitlines()[-12:]))
        if code != 0:
            failed.append(tag)

    if not ollama_up():
        print("[ollama] skipped (server not running on :11434)")
    elif "f32" in failed:
        print("[ollama] skipped (the f32 GGUF already failed parity)")
    else:
        # the REAL Modelfiles, only FROM swapped for the smoke GGUF
        for tag, src, chat_flag in (("ollama", "Modelfile.fullstack", []),
                                    ("ollama chat", "Modelfile.chat", ["--ollama-chat"])):
            lines = (ROOT / "scripts" / src).read_text().splitlines()
            modelfile = SMOKE / src
            modelfile.write_text("\n".join(f"FROM {SMOKE / 'smoke-f32.gguf'}"
                                           if ln.startswith("FROM ") else ln
                                           for ln in lines) + "\n")
            code, log = run(["ollama", "create", OLLAMA_NAME, "-f", str(modelfile)])
            if code != 0:
                failed.append(tag)
                print(f"[{tag}] CREATE FAILED\n{log[-2000:]}")
                continue
            code, log = run([py, "eval/gguf_parity.py", "--ckpt", str(ckpt),
                             "--gguf", str(SMOKE / "smoke-f32.gguf"),
                             "--ollama", OLLAMA_NAME, "--max-new", "16", *chat_flag])
            print(f"[{tag}] {'OK' if code == 0 else 'PARITY FAILED'}")
            print("    " + "\n    ".join(log.strip().splitlines()[-8:]))
            if code != 0:
                failed.append(tag)
            run(["ollama", "rm", OLLAMA_NAME])

    if failed:
        raise SystemExit(f"GGUF SMOKE FAILED: {failed}")
    print("\nGGUF SMOKE PASSED — every dtype loads in llama.cpp and matches PyTorch.")


if __name__ == "__main__":
    main()
