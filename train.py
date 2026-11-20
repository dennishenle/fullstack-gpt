"""Training loop — bf16 autocast, fused AdamW, cosine LR, checkpoint/resume,
TensorBoard + tail-able stdout (Plan.md §2.5, milestones M3/M4).

Section map (the plan's "Docs" milestone asks for section comments):
  [A] Config & CLI ......................... yaml -> dataclasses, overrides
  [B] Setup ................................. seed, device, SDPA kernel check
  [C] Model / optimizer / LR schedule ....... init, fused AdamW, warmup+cosine
  [D] Data .................................. mmap token streams (train/eval)
  [E] Step .................................. micro-batches -> grad accum -> step
  [F] Validation ............................ held-out loss -> perplexity
  [G] Logging ............................... TensorBoard + one-line stdout
  [H] Checkpointing & resume .................. safetensors + exact RNG restore
  [I] Bench mode ............................ M3 gate: tok/s + VRAM + projection

Key "why"s (full math lives in model/):
- bf16 autocast + FP32 master weights: weights/optimizer stay fp32 (bf16's
  8-bit mantissa is too coarse for weight updates to survive: update ~1e-4·w
  would round away); forward/backward run in bf16, which the 5090 does at
  full rate. No GradScaler needed — that's an fp16 tool (bf16 has fp32-range
  exponent, gradients don't overflow).
- Fused AdamW: one CUDA kernel per step instead of one per parameter tensor —
  at ~300 tensors that's a real speedup at our step time.
- Gradient accumulation: 8 micro-batches × 64 accum = 512×1024 tokens per
  optimizer step ≈ 524k tokens (Plan §1); each micro-batch backward is scaled
  by 1/grad_accum so the accumulated gradient equals the true big-batch mean.
- Byte-for-byte resume (M3 acceptance): we save the model, optimizer, step,
  LR schedule state, AND the numpy+torch RNG states; on resume the data
  order and any sampling are identical, so the next-step loss matches to
  floating-point identity (kernel-level nondeterminism in FA2/atomic adds
  can still wiggle the last bits on some kernels — that's below the noise
  floor of any training decision).
- The one-day guarantee is ENFORCED, not assumed (Plan §1): --bench runs 30
  steps first; the projection decides tokens_target before the long run.

Usage:
  uv run train.py --config configs/train.yaml --bench   # M3 gate, then decide
  uv run train.py                                      # full run (tmux)
  uv run train.py --resume auto                        # after sleep/reboot
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import time

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from data.loader import EvalStream, TokenStream
from model.config import ModelConfig
from model.gpt import GPT


# =========================================================================== #
# [A] Config & CLI
# =========================================================================== #
def load_config(path: str) -> tuple[ModelConfig, dict]:
    """configs/train.yaml -> (ModelConfig, training dict, data dict joined).
    One file owns every knob (Plan §3); nothing here is a magic literal."""
    import yaml

    with open(path) as f:
        raw = yaml.safe_load(f)
    return ModelConfig.from_dict(raw["model"]), {**raw["training"], **raw["data"]}


def max_steps_from_tokens(training: dict, tokens_per_step: int) -> int:
    """Derive optimizer steps from the token budget (Plan §1): the 30-step
    bench decides if tokens_target is reachable in <= ~18h; the config is the
    only lever. An explicit training.max_steps in yaml overrides this."""
    if training.get("max_steps"):
        return int(training["max_steps"])
    return math.ceil(training["tokens_target"] / tokens_per_step)


# =========================================================================== #
# [B] Setup
# =========================================================================== #
def setup(seed: int) -> torch.device:
    """Seed everything we own and verify the CUDA path end-to-end.

    SDPA/FA2 check: FlashAttention-2 kernels need a recent GPU + dtype combo;
    if unavailable SDPA silently falls back to slower math — the bench MUST
    know which kernel family ran, so we probe explicitly.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        print("WARNING: CUDA unavailable — training on CPU (bench numbers invalid)")
        return device

    props = torch.cuda.get_device_properties(0)
    print(f"GPU: {props.name}  sm_{props.major}{props.minor}  "
          f"{props.total_memory/1e9:.1f} GB  torch {torch.__version__}")
    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel

        with sdpa_kernel([SDPBackend.FLASH_ATTENTION]):
            # tiny probe: if flash can't run for this GPU/dtype it raises here
            q = torch.randn(1, 1, 8, 64, device=device, dtype=torch.bfloat16)
            torch.nn.functional.scaled_dot_product_attention(q, q, q, is_causal=True)
        print("SDPA flash (FlashAttention-2) backend: AVAILABLE (will be used)")
    except Exception as e:  # noqa: BLE001 — any fallback reason is informative
        print(f"SDPA flash backend unavailable ({type(e).__name__}: {e}) — "
              "falling back to efficient/math; bench numbers will reflect that")
    return device


# =========================================================================== #
# [C] LR schedule (warmup + cosine, Plan §2.5)
# =========================================================================== #
def lr_at(step: int, cfg_t: dict, max_steps: int) -> float:
    """Warmup linearly from ~0 to lr over warmup_steps (early updates on a
    random init would otherwise shock the network — GPT-2's reason for
    warmup, still standard), then cosine-decay to min_lr so the last steps
    make ever-smaller corrections and settle into a minimum."""
    lr, min_lr = cfg_t["lr"], cfg_t["min_lr"]
    if step < cfg_t["warmup_steps"]:
        return lr * (step + 1) / cfg_t["warmup_steps"]
    t = (step - cfg_t["warmup_steps"]) / max(1, max_steps - cfg_t["warmup_steps"])
    return min_lr + 0.5 * (lr - min_lr) * (1.0 + math.cos(math.pi * t))


# =========================================================================== #
# [H] Checkpointing & resume
# =========================================================================== #
def save_checkpoint(
    run_dir: pathlib.Path, step: int, model: GPT, optimizer: torch.optim.Optimizer,
    cfg: ModelConfig, np_rng: np.random.Generator, extra: dict,
) -> pathlib.Path:
    """Persist everything needed for EXACT resume (M3: byte-for-byte next loss):
    - model weights (safetensors, fp32 master weights) — the safe, fast,
      mmap-friendly format the plan mandates,
    - optimizer state (torch.save .pt — AdamW moments are plain tensors but
      safetensors refuses non-tensor metadata; .pt is fine for local files),
    - RNG states (numpy bit-generator + torch CPU/CUDA): without these the
      resumed run would sample DIFFERENT data and the loss wouldn't match,
    - a tiny training_state.json with step + config snapshot.
    Also updates run/latest -> the newest checkpoint (what --resume auto loads).
    """
    import safetensors.torch as st

    ckpt = run_dir / f"ckpt_{step:06d}"
    ckpt.mkdir(parents=True, exist_ok=True)
    # Weight TIED models: wte.weight and lm_head.weight are the SAME tensor
    # (model/gpt.py); safetensors refuses shared tensors and we don't want
    # the embedding duplicated on disk anyway. Drop the alias; loading re-ties
    # via load_state_dict(strict=False) + the constructor's tying line.
    sd = model.state_dict()
    if model.cfg.tie_weights:
        sd = {k: v for k, v in sd.items() if k != "lm_head.weight"}
    st.save_file(sd, str(ckpt / "model.safetensors"))
    torch.save(optimizer.state_dict(), ckpt / "optimizer.pt")
    torch.save(
        {
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            "numpy": np_rng.bit_generator.state,
        },
        ckpt / "rng.pt",
    )
    (ckpt / "training_state.json").write_text(json.dumps(
        {"step": step, "model": cfg.to_dict(), **extra}, indent=2
    ))
    latest = run_dir / "latest"
    if latest.exists() or latest.is_symlink():
        latest.unlink()
    # symlink target must be relative TO THE SYMLINK'S DIRECTORY (run/), i.e.
    # just the dir NAME — passing the full run_dir/ckpt path here made
    # `latest -> run/ckpt_...` resolve to run/run/ckpt_... and broke every
    # --resume auto (only visible with a RELATIVE --run-dir like the real
    # `run`; the smoke test's absolute paths masked it). Repaired 2026-11-20.
    latest.symlink_to(ckpt.name)
    return ckpt


def load_checkpoint(
    run_dir: pathlib.Path, resume: str, model: GPT, optimizer: torch.optim.Optimizer,
) -> tuple[int, np.random.Generator]:
    """--resume auto|<path> -> (restored step, restored data RNG).
    Restores model+optimizer+RNG so the next step is identical to an
    uninterrupted run (see save_checkpoint docstring)."""
    import safetensors.torch as st

    path = pathlib.Path(resume)
    if resume == "auto":
        path = run_dir / "latest"
        if not path.exists():
            raise SystemExit("--resume auto but no run/latest checkpoint exists")
    state = json.loads((path / "training_state.json").read_text())
    missing, unexpected = model.load_state_dict(
        st.load_file(str(path / "model.safetensors")), strict=False
    )
    # the tied lm_head alias is deliberately absent from checkpoints
    # (see save_checkpoint); nothing else may be missing or extra.
    assert set(missing) <= {"lm_head.weight"}, f"missing keys on resume: {missing}"
    assert not unexpected, f"unexpected keys on resume: {unexpected}"
    optimizer.load_state_dict(torch.load(path / "optimizer.pt", weights_only=False))
    rng_state = torch.load(path / "rng.pt", weights_only=False)
    torch.set_rng_state(rng_state["torch"])
    if torch.cuda.is_available() and rng_state.get("cuda") is not None:
        torch.cuda.set_rng_state_all(rng_state["cuda"])
    np_rng = np.random.default_rng()
    np_rng.bit_generator.state = rng_state["numpy"]
    print(f"resumed from {path} at step {state['step']}")
    return int(state["step"]), np_rng


# =========================================================================== #
# [F] Validation
# =========================================================================== #
@torch.no_grad()
def estimate_val_loss(
    model: GPT, eval_stream: EvalStream, cfg_t: dict, cfg: ModelConfig, device: torch.device
) -> float:
    """Mean held-out loss over eval_iters deterministic batches (Plan §2.5).
    Reported as perplexity = exp(loss): the effective vocabulary size the
    model 'hesitates between' at each step — the headline model-card number."""
    model.eval()
    losses = []
    for i, (x, y) in enumerate(eval_stream.batches(cfg_t["micro_batch"], cfg.block_size, device)):
        if i >= cfg_t["eval_iters"]:
            break
        _, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    return float(np.mean(losses))


# =========================================================================== #
# Main
# =========================================================================== #
def main() -> None:
    ap = argparse.ArgumentParser(description="fullstack-gpt training (Plan §2.5)")
    ap.add_argument("--config", default="configs/train.yaml")
    ap.add_argument("--resume", default=None, help="'auto' (run/latest) or a ckpt path")
    ap.add_argument("--bench", action="store_true",
                    help="run bench_steps, report tok/s + VRAM + time projection, exit")
    ap.add_argument("--run-dir", default="run",
                    help="checkpoints + tensorboard live here (smoke test uses its own)")
    ap.add_argument("--steps", type=int, default=None,
                    help="run only N steps of the full schedule (smoke/bench helper; "
                         "the LR schedule still spans max_steps, so partial runs "
                         "stay identical to the first N steps of a full run)")
    args = ap.parse_args()

    cfg, cfg_t = load_config(args.config)
    tokens_per_step = cfg_t["micro_batch"] * cfg_t["grad_accum"] * cfg.block_size
    max_steps = max_steps_from_tokens(cfg_t, tokens_per_step)

    run_dir = pathlib.Path(args.run_dir)
    run_dir.mkdir(exist_ok=True)
    writer = SummaryWriter(log_dir=str(run_dir / "tb"))

    # [B] setup -------------------------------------------------------------- #
    device = setup(cfg_t["seed"])
    np_rng = np.random.default_rng(cfg_t["seed"])
    torch.backends.cuda.matmul.allow_tf32 = True  # TF32 matmuls: fp32 speed ~= bf16 on Ada+
    torch.backends.cudnn.allow_tf32 = True

    # [C] model / optimizer --------------------------------------------------- #
    model = GPT(cfg).to(device)
    print(f"params: {cfg.n_params/1e6:.1f}M  |  ~{tokens_per_step/1e3:.0f}k tokens/step  "
          f"|  max_steps {max_steps} for {cfg_t['tokens_target']/1e9:.1f}B tokens")

    # fused AdamW: one multi-tensor kernel per step; decoupled weight decay
    # (AdamW) so decay doesn't interact with the Adam moments (Plan §2.5).
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg_t["lr"], betas=(cfg_t["beta1"], cfg_t["beta2"]),
        weight_decay=cfg_t["weight_decay"], fused=(device.type == "cuda"),
    )

    # [D] data ---------------------------------------------------------------- #
    train_stream = TokenStream(cfg_t["shards_dir"])
    eval_stream = EvalStream(cfg_t["shards_dir"])
    print(f"train stream: {len(train_stream):,} tokens  |  eval: {eval_stream.n_tokens:,} tokens")

    # [H] resume -------------------------------------------------------------- #
    start_step = 0
    if args.resume:
        start_step, np_rng = load_checkpoint(run_dir, args.resume, model, optimizer)

    # [I] bench mode / partial-step helper -------------------------------------- #
    bench = args.bench
    n_steps = args.steps or (cfg_t["bench_steps"] if bench else max_steps)

    # [E/F/G] the loop ---------------------------------------------------------- #
    model.train()
    model.zero_grad(set_to_none=True)
    t0 = time.time()          # tok/s window start (reset at each log line)
    run_t0 = time.time()      # whole-run wall clock (ETA / bench projection)
    tokens_done = 0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    log_every = cfg_t["log_interval"]
    for step in range(start_step, n_steps):
        lr = lr_at(step, cfg_t, max_steps)
        for group in optimizer.param_groups:
            group["lr"] = lr

        # ---- gradient accumulation over micro-batches ---- #
        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        for _ in range(cfg_t["grad_accum"]):
            x, y = train_stream.get_batch(cfg_t["micro_batch"], cfg.block_size, device, np_rng)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                _, loss = model(x, y)
            (loss / cfg_t["grad_accum"]).backward()
            accum_loss += loss.detach()
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg_t["grad_clip"])
        optimizer.step()

        tokens_done += tokens_per_step
        train_loss = (accum_loss / cfg_t["grad_accum"]).item()

        # ---- [G] one-line stdout (tail -f in tmux) + TensorBoard ---- #
        # log_every also defines the tok/s averaging window: each line reports
        # throughput over the steps since the PREVIOUS line, then resets.
        if step % log_every == 0 or bench or step == n_steps - 1:
            dt = time.time() - t0
            tps = tokens_done / max(dt, 1e-9)
            t0, tokens_done = time.time(), 0  # reset the tok/s window
            mem = (torch.cuda.max_memory_allocated() / 1e9) if device.type == "cuda" else 0.0
            elapsed_h = (time.time() - run_t0) / 3600
            # hours/step x remaining steps = remaining hours (elapsed_h is
            # ALREADY hours — an extra /3600 here made eta print 0.0 forever;
            # fixed 2026-11-20, picked up on the next (re)start)
            eta_h = elapsed_h / max(step + 1 - start_step, 1) * (n_steps - step - 1)
            print(
                f"step {step+1:6d} | loss {train_loss:.4f} | lr {lr:.2e} | "
                f"tok/s {tps/1e3:7.1f}k | gnorm {float(gnorm):.2f} | "
                f"mem {mem:.1f}G | up {elapsed_h:.2f}h | eta {eta_h:.1f}h",
                flush=True,
            )
            writer.add_scalar("train/loss", train_loss, step)
            writer.add_scalar("train/lr", lr, step)
            writer.add_scalar("train/tok_per_s", tps, step)
            writer.add_scalar("train/grad_norm", float(gnorm), step)

        # ---- [F] held-out validation ---- #
        if not bench and step > 0 and step % cfg_t["val_interval"] == 0:
            vloss = estimate_val_loss(model, eval_stream, cfg_t, cfg, device)
            print(f"         val loss {vloss:.4f} | ppl {math.exp(vloss):.2f}", flush=True)
            writer.add_scalar("val/loss", vloss, step)
            writer.add_scalar("val/ppl", math.exp(vloss), step)

        # ---- [H] periodic checkpoint (resume safety net, Plan §1) ---- #
        # `extra` records the training hyperparams alongside the weights so the
        # model card at export time has REAL numbers, not reconstructions.
        if not bench and step > 0 and step % cfg_t["checkpoint_interval"] == 0:
            save_checkpoint(run_dir, step, model, optimizer, cfg, np_rng,
                            {"tokens_per_step": tokens_per_step, "max_steps": max_steps,
                             "lr": cfg_t["lr"], "min_lr": cfg_t["min_lr"],
                             "warmup_steps": cfg_t["warmup_steps"],
                             "tokens_target": cfg_t["tokens_target"]})

    # final checkpoint (always — the run's deliverable)
    if not bench:
        vloss = estimate_val_loss(model, eval_stream, cfg_t, cfg, device)
        print(f"final: step {n_steps} | val loss {vloss:.4f} | ppl {math.exp(vloss):.2f}")
        save_checkpoint(run_dir, n_steps, model, optimizer, cfg, np_rng,
                        {"tokens_per_step": tokens_per_step, "max_steps": max_steps,
                         "lr": cfg_t["lr"], "min_lr": cfg_t["min_lr"],
                         "warmup_steps": cfg_t["warmup_steps"],
                         "tokens_target": cfg_t["tokens_target"],
                         "final_val_loss": vloss})

    # ---- [I] bench report (the M3 gate) ---- #
    if bench:
        peak_mem = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else 0.0
        # whole-window throughput INCLUDING the warmup steps: an honest floor.
        # The per-step lines above show the steady state; this is the budget
        # number the Plan §1 one-day verdict is computed from.
        tps = (n_steps * tokens_per_step) / max(time.time() - run_t0, 1e-9)
        print("\n=== 30-step bench (Plan §1: the one-day gate) ===")
        print(f"steps measured : {n_steps}")
        print(f"tokens/step    : {tokens_per_step:,}")
        print(f"peak VRAM      : {peak_mem:.1f} / 32.0 GB")
        print(f"tok/s          : {tps/1e3:.1f}k")
        for target in (2e9, 3e9):
            hours = target / tps / 3600
            print(f"projected time : {hours:.1f} h for {target/1e9:.0f}B tokens")
        print("verdict        : ",
              "OK — keep 12 layers" if 2e9 / tps / 3600 <= 18 else
              "TOO SLOW — drop n_layers to 10 and/or shrink tokens_target in configs/train.yaml")
    writer.close()


if __name__ == "__main__":
    main()
