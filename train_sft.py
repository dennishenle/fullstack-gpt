"""Supervised fine-tuning (instruction tuning) — M7.

The ONLY differences from pretraining (train.py), and why:

1. MASKED LOSS: loss counts only on assistant tokens (+ the `<|end|>` stop
   marker). Prompt tokens are set to -100 and skipped by cross-entropy. Train
   on the prompt and the model learns to generate fake user turns — the
   classic SFT failure mode. (model/gpt.py forward takes ignore_index.)
2. TOKEN-WEIGHTED accumulation: a step's loss is the mean over ALL its
   assistant tokens (backward_token_mean), however they fall into
   micro-batches — averaging per-micro-batch means would weight 8 short
   answers like 8 long ones.
3. SHORT, GENTLE schedule: lr 1e-4 (5x below pretraining), ~1 epoch
   (900 steps), effective batch 16. SFT is a small correction on top of a
   pretrained distribution, not a new run; a big lr or long schedule just
   destroys the base model (catastrophic forgetting — you'd see chat
   formatting improve while general text quality collapses).
4. EPOCH ORDER: every example once per epoch in a seeded order that is a
   pure function of the step (data/loader.py EpochOrder) — random draws with
   replacement would skip ~37% of Dolly in one epoch's worth of steps.
5. PER-BATCH padding to the longest example in the batch (answers are much
   shorter than 1024; padding everything to block_size wastes 3-5x compute).
   Right-padding is SAFE here because attention is causal: real tokens never
   attend to the pad tail, and pad positions are -100 in the targets.
6. Starts from the PRETRAINED weights (configs/sft.yaml base_ckpt), verified
   architecture-identical against that checkpoint's embedded config — a
   silent shape drift here would load garbage.

Everything else — bf16 autocast + fp32 master weights, fused AdamW, grad
clipping, checkpoint/resume, TensorBoard — is the same machinery imported
from train.py.

Usage:
  uv run data/sft_prepare.py                 # once: dolly-15k -> data_sft/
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

from data.loader import EpochOrder
from model.config import ModelConfig
from model.gpt import GPT, autocast
# reuse the pretraining machinery — one implementation of checkpoint/resume
from train import (build_optimizer, load_checkpoint, lr_at, resolve_resume,
                   save_checkpoint, setup, steps_done)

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
def load_pretrained(model: GPT, ckpt: pathlib.Path) -> dict:
    """Load base weights, refusing to proceed on any architecture drift.
    Runtime-only fields (grad_checkpointing, ...) may differ. Returns the
    provenance recorded in every SFT checkpoint."""
    import safetensors.torch as st

    state = json.loads((ckpt / "training_state.json").read_text())
    base = ModelConfig.from_dict(state["model"])
    if base.architecture() != model.cfg.architecture():
        raise SystemExit(
            "configs/sft.yaml model section does not match the pretrained "
            f"checkpoint:\n  checkpoint: {base.architecture()}\n"
            f"  config:     {model.cfg.architecture()}"
        )
    missing, unexpected = model.load_state_dict(
        st.load_file(str(ckpt / "model.safetensors")), strict=False
    )
    assert set(missing) <= {"lm_head.weight"} and not unexpected, (missing, unexpected)
    resolved = ckpt.resolve()   # run/latest is a symlink that moves
    print(f"loaded pretrained weights from {resolved} ({steps_done(state)} steps)")
    return {"base_ckpt": str(resolved), "base_steps_done": steps_done(state)}


def backward_token_mean(model: GPT, batches: list[tuple[torch.Tensor, torch.Tensor]],
                        device: torch.device) -> float:
    """Forward + backward over all micro-batches of ONE optimizer step, scaled
    so the summed gradient is that of the mean loss over every assistant
    token in the step. Returns that mean loss."""
    n_targets = sum(int((y != -100).sum()) for _, y in batches)
    total = 0.0
    for x, y in batches:
        x, y = x.to(device), y.to(device)
        with autocast(device):
            _, loss_sum = model(x, y, reduction="sum")  # ignore_index=-100: prompt masked out
        (loss_sum / n_targets).backward()
        total += loss_sum.item()
    return total / n_targets


@torch.no_grad()
def eval_loss(model: GPT, data: SFTData, micro_batch: int, device: torch.device,
              max_batches: int = 0) -> float:
    """Token-weighted mean masked loss over the eval split in FIXED order
    (comparable curves): the first max_batches batches, 0 = whole split."""
    model.eval()
    n_batches = math.ceil(data.n / micro_batch)
    if max_batches:
        n_batches = min(n_batches, max_batches)
    total, count = 0.0, 0
    for b in range(n_batches):
        x, y = data.batch(np.arange(b * micro_batch, min((b + 1) * micro_batch, data.n)))
        with autocast(device):
            _, loss_sum = model(x.to(device), y.to(device), reduction="sum")
        total += loss_sum.item()
        count += int((y != -100).sum())
    model.train()
    return total / count


def main() -> None:
    ap = argparse.ArgumentParser(description="instruction tuning (M7)")
    ap.add_argument("--config", default="configs/sft.yaml")
    ap.add_argument("--resume", default=None, help="'auto' or a ckpt path")
    ap.add_argument("--steps", type=int, default=None,
                    help="stop after N steps of the full schedule (the LR schedule "
                         "still spans max_steps, like train.py --steps)")
    ap.add_argument("--run-dir", default=None, help="override sft.out_dir")
    args = ap.parse_args()

    raw = yaml.safe_load(open(args.config))
    cfg = ModelConfig.from_dict(raw["model"])
    cfg_t = raw["sft"]
    max_steps = cfg_t["max_steps"]
    run_dir = pathlib.Path(args.run_dir or cfg_t["out_dir"])
    run_dir.mkdir(exist_ok=True)
    writer = SummaryWriter(log_dir=str(run_dir / "tb"))

    device = setup(cfg_t["seed"])
    np_rng = np.random.default_rng(cfg_t["seed"])

    model = GPT(cfg).to(device)
    print(f"SFT: {cfg.n_params/1e6:.1f}M params | lr {cfg_t['lr']} | "
          f"{max_steps} steps | eff batch {cfg_t['micro_batch']*cfg_t['grad_accum']}")
    optimizer = build_optimizer(model, cfg_t, device, decay_norms=False)

    train_data = SFTData(pathlib.Path(cfg_t["data_dir"]), "train")
    eval_data = SFTData(pathlib.Path(cfg_t["data_dir"]), "eval")
    order = EpochOrder(train_data.n, cfg_t["seed"])
    print(f"SFT data: {train_data.n} train / {eval_data.n} eval examples")

    start_step = 0
    if args.resume:
        path = resolve_resume(run_dir, args.resume)
        state = json.loads((path / "training_state.json").read_text())
        base = {k: state.get(k) for k in ("base_ckpt", "base_steps_done")}
        done_now = steps_done(state)
        print(f"resuming SFT from {path}: step {done_now}/{max_steps} done, "
              f"{max_steps - done_now} steps left", flush=True)
        start_step, np_rng = load_checkpoint(path, model, optimizer)
    else:
        base = load_pretrained(model, pathlib.Path(cfg_t["base_ckpt"]))
    extra = {"stage": "sft", **base, "max_steps": max_steps, "lr": cfg_t["lr"],
             "min_lr": cfg_t["min_lr"], "warmup_steps": cfg_t["warmup_steps"]}

    n_steps = args.steps or max_steps
    model.train()
    model.zero_grad(set_to_none=True)
    t0 = run_t0 = time.time()
    tokens_done = 0

    for step in range(start_step, n_steps):
        lr = lr_at(step, cfg_t, max_steps)
        for g in optimizer.param_groups:
            g["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        mb = cfg_t["micro_batch"]
        batches = [train_data.batch(order.take((step * cfg_t["grad_accum"] + i) * mb, mb))
                   for i in range(cfg_t["grad_accum"])]
        train_loss = backward_token_mean(model, batches, device)
        tokens_done += sum(x.numel() for x, _ in batches)
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg_t["grad_clip"])
        optimizer.step()
        done = step + 1

        if step % cfg_t["log_interval"] == 0 or done == n_steps:
            dt = time.time() - t0
            tps = tokens_done / max(dt, 1e-9)
            t0, tokens_done = time.time(), 0
            print(f"step {done:5d} | sft loss {train_loss:.4f} | lr {lr:.2e} | "
                  f"tok/s {tps/1e3:6.1f}k | gnorm {float(gnorm):.2f} | "
                  f"up {(time.time()-run_t0)/3600:.2f}h", flush=True)
            writer.add_scalar("sft/loss", train_loss, step)
            writer.add_scalar("sft/lr", lr, step)

        # periodic val + checkpoint skip the last step (covered below)
        if done % cfg_t["val_interval"] == 0 and done < n_steps:
            vl = eval_loss(model, eval_data, mb, device, cfg_t["eval_iters"])
            print(f"         val sft loss {vl:.4f}", flush=True)
            writer.add_scalar("sft/val_loss", vl, step)

        if done % cfg_t["checkpoint_interval"] == 0 and done < n_steps:
            save_checkpoint(run_dir, done, model, optimizer, cfg, np_rng, extra)

    vl = eval_loss(model, eval_data, cfg_t["micro_batch"], device)
    print(f"final: step {n_steps} | val sft loss {vl:.4f} | ppl {math.exp(vl):.2f}")
    save_checkpoint(run_dir, n_steps, model, optimizer, cfg, np_rng,
                    {**extra, "final_val_loss": vl})
    writer.close()


if __name__ == "__main__":
    main()
