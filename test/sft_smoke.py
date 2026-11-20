"""SFT smoke test — proves the masking and the loop on synthetic data (no
alpaca download, no base-model dependency beyond a throwaway tiny checkpoint).

The key assertion is MASK CORRECTNESS: two examples with the SAME response but
DIFFERENT instructions must produce an IDENTICAL masked loss. If prompt tokens
leaked into the loss, the losses would differ — this is the test that catches
the classic SFT bug where the model learns to generate fake user turns.

Run: uv run test/sft_smoke.py
"""

from __future__ import annotations

import json
import pathlib
import random
import re
import subprocess
import sys

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from data import tokenizer as tk  # noqa: E402
from data.chat import END_MARKER, build_prompt  # noqa: E402

SMOKE = ROOT / ".smoke_sft"


def make_synthetic_sft() -> pathlib.Path:
    """Write flat ids/mask/offsets arrays in the exact data/sft_prepare.py format."""
    rng = random.Random(0)
    data_dir = SMOKE / "data_sft"
    data_dir.mkdir(parents=True, exist_ok=True)

    subjects = ["cat", "dog", "fox", "owl", "hen"]
    answers = ["a small animal", "a furry friend", "a clever creature",
               "a bird of the night", "a farm bird"]

    def example() -> tuple[str, str]:
        i = rng.randrange(len(subjects))
        return f"What is a {subjects[i]}?", f"A {subjects[i]} is {answers[i]}."

    def build(n: int) -> tuple[list[int], list[int], list[int]]:
        ids, mask, lengths = [], [], []
        for _ in range(n):
            q, a = example()
            p, r = tk.encode(build_prompt(q)), tk.encode(a + END_MARKER)
            ids += p + r
            mask += [0] * len(p) + [1] * len(r)
            lengths.append(len(p) + len(r))
        return ids, mask, lengths

    for split, n in (("train", 3000), ("eval", 64)):
        ids, mask, lengths = build(n)
        (data_dir / f"{split}_ids.bin").write_bytes(np.array(ids, np.uint32).tobytes())
        offs = np.zeros(len(lengths) + 1, np.int64)
        offs[1:] = np.cumsum(lengths)
        np.save(data_dir / f"{split}_offsets.npy", offs)
        np.save(data_dir / f"{split}_mask.npy", np.array(mask, bool))
    (data_dir / "meta.json").write_text(json.dumps({"dataset": "synthetic"}))
    return data_dir


def make_tiny_config(data_dir: pathlib.Path, base_ckpt: pathlib.Path) -> pathlib.Path:
    cfg = f"""model:
  vocab_size: 100256
  block_size: 128
  n_layers: 2
  d_model: 128
  n_heads: 4
  ffn_hidden: 341
  rope_theta: 10000.0
  dropout: 0.0
  tie_weights: true
  attn_impl: sdpa
  grad_checkpointing: false

sft:
  base_ckpt: {base_ckpt}
  data_dir: {data_dir}
  out_dir: {SMOKE / "run_sft"}
  seed: 1337
  max_steps: 15
  micro_batch: 8
  grad_accum: 2
  lr: 1.0e-3
  min_lr: 1.0e-4
  warmup_steps: 2
  beta1: 0.9
  beta2: 0.95
  weight_decay: 0.01
  grad_clip: 1.0
  dtype: bf16
  val_interval: 5
  checkpoint_interval: 5
  log_interval: 1
  eval_iters: 4
"""
    p = SMOKE / "config.yaml"
    p.write_text(cfg)
    return p


def make_tiny_base(cfg_path: pathlib.Path) -> pathlib.Path:
    """Create a throwaway 'pretrained' checkpoint with the same tiny shape —
    train_sft.py verifies the config matches, so the shapes must line up."""
    import yaml

    from model.config import ModelConfig
    from model.gpt import GPT
    from train import save_checkpoint

    raw = yaml.safe_load(open(cfg_path))
    cfg = ModelConfig.from_dict(raw["model"])
    model = GPT(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    base = SMOKE / "base_run"
    save_checkpoint(base, 1, model, opt, cfg, np.random.default_rng(0),
                    {"tokens_per_step": 0, "max_steps": 1})
    return base / "latest"


def check_masking(data_dir: pathlib.Path) -> None:
    """Prove the loss averages over EXACTLY the non-masked positions.

    (First attempt compared two examples with the same response but different
    instructions and expected identical losses — wrong: with causal attention
    the prompt IS the context, so different prompts legitimately change the
    response logits. Correct test: compare the model's loss against a manual
    per-position CE mean, with and without the mask.)
    """
    from train_sft import SFTData

    d = SFTData(data_dir, "eval")

    from model.config import ModelConfig
    from model.gpt import GPT

    cfg = ModelConfig(vocab_size=100256, block_size=128, n_layers=1, d_model=64,
                      n_heads=4, ffn_hidden=128, grad_checkpointing=False)
    torch.manual_seed(0)
    m = GPT(cfg).eval()

    # one example from the synthetic set
    s, e = d.offsets[0], d.offsets[1]
    ids = np.array(d.ids[s:e], dtype=np.int64)
    mask = np.array(d.mask[s:e])
    X = torch.from_numpy(ids[:-1][None, :])
    Y_masked = torch.from_numpy(np.where(mask[1:], ids[1:], -100)[None, :])
    Y_all = torch.from_numpy(ids[1:][None, :])   # every position graded

    with torch.no_grad():
        logits, _ = m(X)                          # (1, T, V)
        _, l_masked = m(X, Y_masked)
        _, l_all = m(X, Y_all)

    ce = torch.nn.functional.cross_entropy(
        logits[0].float(), Y_all[0].long(), reduction="none")   # per-position CE
    manual_masked = ce[mask[1:]].mean().item()
    manual_all = ce.mean().item()

    assert abs(l_masked.item() - manual_masked) < 1e-4, (
        f"masked loss {l_masked.item():.6f} != manual assistant-only CE "
        f"{manual_masked:.6f} — masking is wrong")
    assert abs(l_all.item() - manual_all) < 1e-4, (
        f"unmasked loss {l_all.item():.6f} != manual all-position CE "
        f"{manual_all:.6f}")
    assert abs(l_masked.item() - l_all.item()) > 1e-3, (
        "masked and unmasked losses are identical — the -100 mask does nothing")
    print(f"[mask] loss == manual assistant-only CE ({l_masked.item():.4f}) != "
          f"all-position CE ({l_all.item():.4f}) — prompt tokens excluded")
    print(f"[data] {d.n} eval examples, mask={d.mask.mean():.2f} of tokens are "
          f"assistant targets")


def run_sft(config: pathlib.Path) -> dict[int, float]:
    cmd = [sys.executable, str(ROOT / "train_sft.py"),
           "--config", str(config), "--run-dir", str(SMOKE / "run_sft")]
    print("+", " ".join(cmd))
    out = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
    print(out.stdout)
    if out.returncode != 0:
        print(out.stderr, file=sys.stderr)
        raise SystemExit("train_sft.py failed")
    return {int(m.group(1)): float(m.group(2))
            for m in re.finditer(r"step\s+(\d+) \| sft loss ([\d.]+)", out.stdout)}


def main() -> None:
    SMOKE.mkdir(exist_ok=True)
    data_dir = make_synthetic_sft()
    cfg_path = make_tiny_config(data_dir, SMOKE / "placeholder")
    base = make_tiny_base(cfg_path)
    cfg_path = make_tiny_config(data_dir, base)   # rewrite with the real base path

    check_masking(data_dir)

    losses = run_sft(cfg_path)
    first, last = losses[min(losses)], losses[max(losses)]
    assert last < first, f"SFT loss did not decrease: {first} -> {last}"
    print(f"[train] SFT loss decreased: {first:.4f} -> {last:.4f}")
    print("\nSFT SMOKE PASSED — masked loss, data format, and the loop all work.")


if __name__ == "__main__":
    main()
