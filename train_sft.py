"""Supervised fine-tuning (instruction tuning) — M7.

The ONLY differences from pretraining (train.py), and why:

1. MASKED LOSS: loss counts only on assistant tokens (+ the `<|end|>` stop
   marker). Prompt tokens are set to -100 and skipped by cross-entropy. Train
   on the prompt and the model learns to generate fake user turns — the
   classic SFT failure mode. (model/gpt.py forward takes ignore_index.)
2. SHORT, GENTLE schedule: lr 1e-4 (10-20x below pretraining), ~600 steps,
   effective batch 16. SFT is a small correction on top of a pretrained
   distribution, not a new run; a big lr or long schedule just destroys the
   base model (catastrophic forgetting — you'd see chat formatting improve
   while general text quality collapses).
3. PER-BATCH padding to the longest example in the batch (answers are much
   shorter than 1024; padding everything to block_size wastes 3-5x compute).
   Right-padding is SAFE here because attention is causal: real tokens never
   attend to the pad tail, and pad positions are -100 in the targets.
4. Starts from the PRETRAINED weights (configs/sft.yaml base_ckpt), verified
   shape-identical against that checkpoint's embedded config — a silent
   architecture drift here would load garbage.

Everything else — bf16 autocast + fp32 master weights, fused AdamW, grad
accumulation, grad clipping, checkpoint/resume with exact RNG restore,
TensorBoard — is the same machinery imported from train.py.

Usage:
  uv run data/sft_prepare.py                 # once: alpaca -> data_sft/
  uv run train_sft.py                        # train (configs/sft.yaml)
  uv run train_sft.py --resume auto          # after any interruption
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import time

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from model.config import ModelConfig
from model.gpt import GPT
# reuse the pretraining machinery — one implementation of checkpoint/resume
from train import load_checkpoint, lr_at, save_checkpoint, setup

import yaml


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
class SFTData:
    """Flat token arrays + per-example offsets (see data/sft_prepare.py)."""

    def __init__(self, data_dir: pathlib.Path, split: str):
        self.ids = np.memmap(data_dir / f"{split}_ids.bin", dtype=np.uint32, mode="r")
        self.offsets = np.load(data_dir / f"{split}_offsets.npy")
        self.mask = np.load(data_dir / f"{split}_mask.npy")
        self.n = len(self.offsets) - 1

    def batch(self, idxs: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather examples -> (inputs, targets) padded per batch.

        Targets[t] = ids[t+1] when position t+1 is an ASSISTANT token, else
        -100. So the loss at position t grades "predict the next assistant
        token"; prompt positions are skipped entirely.
        """
        xs, ys = [], []
        for i in idxs:
            s, e = self.offsets[i], self.offsets[i + 1]
            ids = self.ids[s:e].astype(np.int64)
            m = self.mask[s:e]
            xs.append(ids[:-1])                              # inputs
            ys.append(np.where(m[1:], ids[1:], -100))        # masked targets
        T = max(len(x) for x in xs)
        X = np.zeros((len(xs), T), dtype=np.int64)           # pad id 0
        Y = np.full((len(xs), T), -100, dtype=np.int64)      # pads never graded
        for r, (x, y) in enumerate(zip(xs, ys)):
            X[r, : len(x)] = x
            Y[r, : len(y)] = y
        return torch.from_numpy(X), torch.from_numpy(Y)


# --------------------------------------------------------------------------- #
# Setup helpers
# --------------------------------------------------------------------------- #
def load_pretrained(model: GPT, ckpt: pathlib.Path) -> None:
    """Load base weights, refusing to proceed on any architecture drift."""
    import safetensors.torch as st

    state = json.loads((ckpt / "training_state.json").read_text())
    base = ModelConfig.from_dict(state["model"])
    if base.to_dict() != model.cfg.to_dict():
        raise SystemExit(
            "configs/sft.yaml model section does not match the pretrained "
            f"checkpoint:\n  checkpoint: {base.to_dict()}\n  config:     {model.cfg.to_dict()}"
        )
    missing, unexpected = model.load_state_dict(
        st.load_file(str(ckpt / "model.safetensors")), strict=False
    )
    assert set(missing) <= {"lm_head.weight"} and not unexpected, (missing, unexpected)
    print(f"loaded pretrained weights from {ckpt}")


@torch.no_grad()
def eval_loss(model: GPT, data: SFTData, cfg_t: dict, device) -> float:
    """Mean masked loss on a FIXED slice of the eval split (comparable curves)."""
    model.eval()
    losses = []
    for b in range(cfg_t["eval_iters"]):
        idxs = np.arange(b * cfg_t["micro_batch"], (b + 1) * cfg_t["micro_batch"]) % data.n
        x, y = data.batch(idxs)
        x, y = x.to(device), y.to(device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            _, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    return float(np.mean(losses))


def main() -> None:
    ap = argparse.ArgumentParser(description="instruction tuning (M7)")
    ap.add_argument("--config", default="configs/sft.yaml")
    ap.add_argument("--resume", default=None, help="'auto' or a ckpt path")
    ap.add_argument("--steps", type=int, default=None, help="stop after N steps (smoke)")
    ap.add_argument("--run-dir", default=None, help="override sft.out_dir")
    args = ap.parse_args()

    raw = yaml.safe_load(open(args.config))
    cfg = ModelConfig.from_dict(raw["model"])
    cfg_t = raw["sft"]
    run_dir = pathlib.Path(args.run_dir or cfg_t["out_dir"])
    run_dir.mkdir(exist_ok=True)
    writer = SummaryWriter(log_dir=str(run_dir / "tb"))

    device = setup(cfg_t["seed"])
    np_rng = np.random.default_rng(cfg_t["seed"])

    model = GPT(cfg).to(device)
    print(f"SFT: {cfg.n_params/1e6:.1f}M params | lr {cfg_t['lr']} | "
          f"{cfg_t['max_steps']} steps | eff batch {cfg_t['micro_batch']*cfg_t['grad_accum']}")

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg_t["lr"],
        betas=(cfg_t["beta1"], cfg_t["beta2"]),
        weight_decay=cfg_t["weight_decay"], fused=(device.type == "cuda"),
    )

    train_data = SFTData(pathlib.Path(cfg_t["data_dir"]), "train")
    eval_data = SFTData(pathlib.Path(cfg_t["data_dir"]), "eval")
    print(f"SFT data: {train_data.n} train / {eval_data.n} eval examples")

    start_step = 0
    if args.resume:
        start_step, np_rng = load_checkpoint(run_dir, args.resume, model, optimizer)
    else:
        load_pretrained(model, pathlib.Path(cfg_t["base_ckpt"]))

    n_steps = args.steps or cfg_t["max_steps"]
    model.train()
    model.zero_grad(set_to_none=True)
    t0 = run_t0 = time.time()
    tokens_done = 0

    for step in range(start_step, n_steps):
        lr = lr_at(step, cfg_t, n_steps)
        for g in optimizer.param_groups:
            g["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        accum = 0.0
        for _ in range(cfg_t["grad_accum"]):
            idxs = np_rng.choice(train_data.n, size=cfg_t["micro_batch"], replace=False)
            x, y = train_data.batch(idxs)
            x, y = x.to(device), y.to(device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                _, loss = model(x, y)          # ignore_index=-100: prompt masked out
            (loss / cfg_t["grad_accum"]).backward()
            accum += loss.detach()
            tokens_done += x.numel()

        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg_t["grad_clip"])
        optimizer.step()
        train_loss = (accum / cfg_t["grad_accum"]).item()

        if step % cfg_t["log_interval"] == 0 or step == n_steps - 1:
            dt = time.time() - t0
            tps = tokens_done / max(dt, 1e-9)
            t0, tokens_done = time.time(), 0
            print(f"step {step+1:5d} | sft loss {train_loss:.4f} | lr {lr:.2e} | "
                  f"tok/s {tps/1e3:6.1f}k | gnorm {float(gnorm):.2f} | "
                  f"up {(time.time()-run_t0)/3600:.2f}h", flush=True)
            writer.add_scalar("sft/loss", train_loss, step)
            writer.add_scalar("sft/lr", lr, step)

        if step > 0 and step % cfg_t["val_interval"] == 0:
            vl = eval_loss(model, eval_data, cfg_t, device)
            print(f"         val sft loss {vl:.4f}", flush=True)
            writer.add_scalar("sft/val_loss", vl, step)

        if step > 0 and step % cfg_t["checkpoint_interval"] == 0:
            save_checkpoint(run_dir, step, model, optimizer, cfg, np_rng,
                            {"stage": "sft", "base_ckpt": cfg_t["base_ckpt"],
                             "max_steps": n_steps, "lr": cfg_t["lr"],
                             "min_lr": cfg_t["min_lr"],
                             "warmup_steps": cfg_t["warmup_steps"]})

    vl = eval_loss(model, eval_data, cfg_t, device)
    print(f"final: step {n_steps} | val sft loss {vl:.4f} | ppl {math.exp(vl):.2f}")
    save_checkpoint(run_dir, n_steps, model, optimizer, cfg, np_rng,
                    {"stage": "sft", "base_ckpt": cfg_t["base_ckpt"],
                     "max_steps": n_steps, "lr": cfg_t["lr"],
                     "min_lr": cfg_t["min_lr"], "warmup_steps": cfg_t["warmup_steps"],
                     "final_val_loss": vl})
    writer.close()


if __name__ == "__main__":
    main()
