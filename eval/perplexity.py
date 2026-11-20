"""Perplexity on the held-out eval split (Plan.md §2.6, milestone M5).

Perplexity = exp(mean cross-entropy). Intuition: the model's effective
"choice count" per token — ppl 20.0 means each next-token decision is about
as uncertain as a fair pick among 20 words. This is the headline number for
the model card, and it is computed on the FIXED eval stream (data/loader.py
EvalStream: deterministic batches), so numbers are comparable across runs
and checkpoints.

Usage:
  uv run eval/perplexity.py --ckpt run/latest
  uv run eval/perplexity.py --ckpt run/latest --batches 200
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys

import torch

# entry-point bootstrap: running `uv run eval/perplexity.py` puts eval/ (not
# the repo root) on sys.path — add the root so `data`/`model` import.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from data.loader import EvalStream
from model.config import ModelConfig
from model.gpt import GPT


def load_model(ckpt: pathlib.Path, device: torch.device) -> GPT:
    """Rebuild the model from the checkpoint's embedded config (training_state.json
    stores the exact ModelConfig snapshot — no config drift possible)."""
    import safetensors.torch as st

    state = json.loads((ckpt / "training_state.json").read_text())
    cfg = ModelConfig.from_dict(state["model"])
    cfg.grad_checkpointing = False  # eval never needs activation recompute
    model = GPT(cfg).to(device)
    # lm_head.weight is absent by design (tied alias — see train.py
    # save_checkpoint); the constructor already tied it to wte.weight.
    missing, unexpected = model.load_state_dict(
        st.load_file(str(ckpt / "model.safetensors")), strict=False
    )
    assert set(missing) <= {"lm_head.weight"} and not unexpected, (missing, unexpected)
    model.eval()
    print(f"loaded {ckpt}: {cfg.n_params/1e6:.1f}M params, {cfg.n_layers}L × {cfg.d_model}d")
    return model


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser(description="Held-out perplexity (Plan §2.6).")
    ap.add_argument("--ckpt", default="run/latest", help="checkpoint dir or 'run/latest'")
    ap.add_argument("--shards-dir", default="data_shards")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--batches", type=int, default=100, help="0 = whole eval split")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = pathlib.Path(args.ckpt)
    model = load_model(ckpt, device)
    cfg = model.cfg
    stream = EvalStream(args.shards_dir)
    print(f"eval stream: {stream.n_tokens:,} tokens")

    losses = []
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
        for i, (x, y) in enumerate(stream.batches(args.batch_size, cfg.block_size, device)):
            if args.batches and i >= args.batches:
                break
            _, loss = model(x, y)
            losses.append(loss.item())

    mean = sum(losses) / len(losses)
    # bits-per-token for cross-corpus comparison (e.g. against FineWeb reports)
    bpt = mean * math.log2(math.e)
    print(f"\nbatches evaluated : {len(losses)}")
    print(f"eval loss         : {mean:.4f}")
    print(f"perplexity        : {math.exp(mean):.2f}")
    print(f"bits per token    : {bpt:.3f}")


if __name__ == "__main__":
    main()
