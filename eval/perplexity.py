"""Perplexity on the held-out eval split (Plan.md §2.6, milestone M5).

Perplexity = exp(mean cross-entropy). Intuition: the model's effective
"choice count" per token — ppl 20.0 means each next-token decision is about
as uncertain as a fair pick among 20 words. This is the headline number for
the model card, and it is computed on the FIXED eval stream (data/loader.py
EvalStream: deterministic batches), so numbers are comparable across runs
and checkpoints.

The same mean_eval_loss() backs train.py's periodic and final validation,
so the final_val_loss stored in a checkpoint (and quoted on the model card)
is exactly what this script prints for the whole split.

Usage:
  uv run eval/perplexity.py --ckpt run/latest              # whole eval split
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
from model.gpt import GPT, autocast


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
def mean_eval_loss(model: GPT, stream: EvalStream, batch_size: int, block_size: int,
                   device: torch.device, max_batches: int = 0) -> float:
    """Token-weighted mean loss over the eval stream's first max_batches
    batches (0 = all of them), bf16 autocast like training. Token-weighted
    (sum / count, not a mean of batch means), so the whole-split number does
    not depend on batch_size."""
    was_training = model.training
    model.eval()
    total, count = 0.0, 0
    with autocast(device):
        for i, (x, y) in enumerate(stream.batches(batch_size, block_size, device)):
            if max_batches and i >= max_batches:
                break
            _, loss = model(x, y, reduction="sum")
            total += loss.item()
            count += y.numel()
    model.train(was_training)
    return total / count


def main() -> None:
    ap = argparse.ArgumentParser(description="Held-out perplexity (Plan.md §2.6).")
    ap.add_argument("--ckpt", default="run/latest", help="checkpoint dir or 'run/latest'")
    ap.add_argument("--shards-dir", default="data_shards")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--batches", type=int, default=0, help="0 = whole eval split")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = pathlib.Path(args.ckpt)
    model = load_model(ckpt, device)
    cfg = model.cfg
    stream = EvalStream(args.shards_dir)
    print(f"eval stream: {stream.n_tokens:,} tokens")

    mean = mean_eval_loss(model, stream, args.batch_size, cfg.block_size, device, args.batches)
    # bits-per-token for cross-corpus comparison (e.g. against FineWeb reports)
    bpt = mean * math.log2(math.e)
    print(f"\nbatches evaluated : {args.batches or 'all'}")
    print(f"eval loss         : {mean:.4f}")
    print(f"perplexity        : {math.exp(mean):.2f}")
    print(f"bits per token    : {bpt:.3f}")


if __name__ == "__main__":
    main()
