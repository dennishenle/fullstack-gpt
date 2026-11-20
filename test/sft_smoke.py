"""SFT smoke test — proves the masking, the data format and the loop on
synthetic data (no Dolly download, no base-model dependency beyond a
throwaway tiny checkpoint).

Checks:
  - MASK CORRECTNESS: the model's masked loss equals a manual assistant-only
    cross-entropy (catches the classic SFT bug of training on the prompt).
  - END MARKER: `<|end|>` is the SAME token sequence after every kind of
    response ending (glued onto the text, cl100k would merge it with trailing
    punctuation).
  - EPOCH ORDER: every example once per epoch, as a pure function of position.
  - GRAD ACCUMULATION: the step's gradient equals the gradient of the mean
    loss over ALL assistant tokens of the step, however they are split into
    micro-batches.
  - BASE LOADING ignores runtime-only config fields (grad_checkpointing).
  - RESUME from a periodic checkpoint of a `--steps`-truncated run continues
    with exactly the uninterrupted run's losses (`--steps` must not reshape
    the LR schedule).

Every check runs even if an earlier one fails; failures are listed at the end.

Run: uv run test/sft_smoke.py
"""

from __future__ import annotations

import json
import pathlib
import random
import re
import shutil
import subprocess
import sys

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from data import tokenizer as tk  # noqa: E402
from data.chat import END_MARKER  # noqa: E402

SMOKE = ROOT / ".smoke_sft"


def make_synthetic_sft() -> pathlib.Path:
    """Write flat ids/mask/offsets arrays via data/sft_prepare.py's own builder."""
    from data.sft_prepare import build_arrays

    rng = random.Random(0)
    data_dir = SMOKE / "data_sft"
    data_dir.mkdir(parents=True, exist_ok=True)

    subjects = ["cat", "dog", "fox", "owl", "hen"]
    answers = ["a small animal", "a furry friend", "a clever creature",
               "a bird of the night", "a farm bird"]

    def example() -> dict:
        i = rng.randrange(len(subjects))
        return {"instruction": f"What is a {subjects[i]}?", "context": "",
                "response": f"A {subjects[i]} is {answers[i]}."}

    for split, n in (("train", 3000), ("eval", 64)):
        raw = [example() for _ in range(n)]
        ids, mask, lengths, _ = build_arrays(raw, list(range(n)), max_len=128)
        (data_dir / f"{split}_ids.bin").write_bytes(ids.tobytes())
        offs = np.zeros(len(lengths) + 1, np.int64)
        offs[1:] = np.cumsum(lengths)
        np.save(data_dir / f"{split}_offsets.npy", offs)
        np.save(data_dir / f"{split}_mask.npy", mask)
    (data_dir / "meta.json").write_text(json.dumps({"dataset": "synthetic"}))
    return data_dir


TINY_MODEL = """model:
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
"""


def make_tiny_config(data_dir: pathlib.Path, base_ckpt: pathlib.Path) -> pathlib.Path:
    cfg = TINY_MODEL + f"""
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


def tiny_model_config():
    import yaml

    from model.config import ModelConfig

    return ModelConfig.from_dict(yaml.safe_load(TINY_MODEL)["model"])


def make_tiny_base(grad_checkpointing: bool = False) -> pathlib.Path:
    """A throwaway 'pretrained' checkpoint with the tiny shape."""
    from model.gpt import GPT
    from train import save_checkpoint

    cfg = tiny_model_config()
    cfg.grad_checkpointing = grad_checkpointing
    model = GPT(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    base = SMOKE / f"base_run_gc{int(grad_checkpointing)}"
    save_checkpoint(base, 1, model, opt, cfg, np.random.default_rng(0),
                    {"tokens_per_step": 0, "max_steps": 1})
    return base / "latest"


def check_masking(data_dir: pathlib.Path) -> None:
    """The loss must average over EXACTLY the non-masked positions: compare
    it against a manual per-position CE mean, with and without the mask.
    (Comparing two prompts with the same response is NOT a valid test: with
    causal attention the prompt is context and legitimately changes logits.)"""
    from model.config import ModelConfig
    from model.gpt import GPT
    from train_sft import SFTData

    d = SFTData(data_dir, "eval")
    cfg = ModelConfig(vocab_size=100256, block_size=128, n_layers=1, d_model=64,
                      n_heads=4, ffn_hidden=128, grad_checkpointing=False)
    torch.manual_seed(0)
    m = GPT(cfg).eval()

    s, e = d.offsets[0], d.offsets[1]
    ids = np.array(d.ids[s:e], dtype=np.int64)
    mask = np.array(d.mask[s:e])
    X = torch.from_numpy(ids[:-1][None, :])
    Y_masked = torch.from_numpy(np.where(mask[1:], ids[1:], -100)[None, :])
    Y_all = torch.from_numpy(ids[1:][None, :])

    with torch.no_grad():
        logits, _ = m(X)
        _, l_masked = m(X, Y_masked)
        _, l_all = m(X, Y_all)
    ce = torch.nn.functional.cross_entropy(logits[0].float(), Y_all[0].long(), reduction="none")
    manual_masked = ce[mask[1:]].mean().item()
    assert abs(l_masked.item() - manual_masked) < 1e-4, (
        f"masked loss {l_masked.item():.6f} != manual assistant-only CE {manual_masked:.6f}")
    assert abs(l_all.item() - ce.mean().item()) < 1e-4, "unmasked loss != manual all-position CE"
    assert abs(l_masked.item() - l_all.item()) > 1e-3, "the -100 mask does nothing"
    print(f"[mask] loss == manual assistant-only CE ({l_masked.item():.4f}) != "
          f"all-position CE ({l_all.item():.4f}); {d.mask.mean():.2f} of tokens are targets")


def check_end_marker() -> None:
    from data.sft_prepare import build_arrays

    end = tk.encode(END_MARKER)
    responses = ["It is a dog.", "Paris", "Yes (mostly)", "42", "Why?", 'He said "no."']
    raw = [{"instruction": "Q?", "context": "", "response": r} for r in responses]
    ids, mask, lengths, _ = build_arrays(raw, list(range(len(raw))), 1024)
    off = 0
    for n, r in zip(lengths, responses):
        ex, m = ids[off:off + n].tolist(), mask[off:off + n]
        off += n
        assert ex[-len(end):] == end, (
            f"{r!r}: end marker tokenized as {ex[-len(end):]}, expected {end}")
        assert m[-len(end):].all(), f"{r!r}: end marker not a training target"
    print(f"[end] <|end|> is always {end}, whatever the response ends with")


def check_epoch_order() -> None:
    from data.loader import EpochOrder

    o = EpochOrder(37, seed=1)
    e0, e1 = o.take(0, 37), o.take(37, 37)
    assert sorted(e0) == list(range(37)) and sorted(e1) == list(range(37)), \
        "every example exactly once per epoch"
    assert list(e0) != list(e1), "each epoch must get a fresh order"
    assert np.array_equal(o.take(30, 14), np.concatenate([e0[30:], e1[:7]])), \
        "a batch straddling two epochs must continue into the next one"
    assert np.array_equal(EpochOrder(37, seed=1).take(30, 14), o.take(30, 14)), \
        "order must be a pure function of (seed, position)"
    print("[order] every example once per epoch, deterministic by position")


def check_accumulation(data_dir: pathlib.Path) -> None:
    """1 example + 8 examples in two micro-batches must give the gradient of
    the token-mean loss over all 9 examples."""
    from model.gpt import GPT
    from train_sft import SFTData, backward_token_mean

    d = SFTData(data_dir, "eval")
    torch.manual_seed(0)
    m = GPT(tiny_model_config())
    loss = backward_token_mean(m, [d.batch(np.array([0])), d.batch(np.arange(1, 9))],
                               torch.device("cpu"))
    got = {n: p.grad.clone() for n, p in m.named_parameters()}
    m.zero_grad(set_to_none=True)
    x, y = d.batch(np.arange(0, 9))
    _, ref = m(x, y)
    ref.backward()
    assert abs(loss - ref.item()) < 1e-5, f"step loss {loss:.6f} != token mean {ref.item():.6f}"
    worst = max((got[n] - p.grad).abs().max().item() / (p.grad.abs().max().item() + 1e-12)
                for n, p in m.named_parameters())
    assert worst < 1e-4, f"accumulated gradient differs from the token-mean gradient (rel {worst:.2e})"
    print("[accum] micro-batch split does not change the step's gradient")


def check_runtime_fields_ignored() -> None:
    from model.gpt import GPT
    from train_sft import load_pretrained

    model = GPT(tiny_model_config())   # grad_checkpointing: false
    load_pretrained(model, make_tiny_base(grad_checkpointing=True))
    print("[base] loading ignores runtime-only fields (grad_checkpointing)")


def run_sft(config: pathlib.Path, run_dir: pathlib.Path, *extra: str) -> dict[int, float]:
    cmd = [sys.executable, str(ROOT / "train_sft.py"), "--config", str(config),
           "--run-dir", str(run_dir), *extra]
    print("+", " ".join(cmd))
    out = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
    if out.returncode != 0:
        print(out.stdout + out.stderr, file=sys.stderr)
        raise AssertionError(f"train_sft.py failed: {' '.join(extra)}")
    return {int(m.group(1)): float(m.group(2))
            for m in re.finditer(r"step\s+(\d+) \| sft loss ([\d.]+)", out.stdout)}


def check_training_and_resume(cfg: pathlib.Path) -> None:
    losses = run_sft(cfg, SMOKE / "run_A")
    first, last = losses[min(losses)], losses[max(losses)]
    assert last < first, f"SFT loss did not decrease: {first} -> {last}"
    print(f"[train] SFT loss decreased: {first:.4f} -> {last:.4f}")

    b_dir = SMOKE / "run_B"
    run_sft(cfg, b_dir, "--steps", "7")
    resumed = run_sft(cfg, b_dir, "--resume", str(b_dir / "ckpt_000005"))
    bad = {s: (losses[s], resumed.get(s)) for s in range(6, 16)
           if s not in resumed or abs(losses[s] - resumed[s]) > 1e-6}
    assert not bad, f"resume from a --steps 7 run's periodic checkpoint diverges: {bad}"
    print("[resume] periodic checkpoint of a --steps run resumes byte-for-byte")


def main() -> None:
    shutil.rmtree(SMOKE, ignore_errors=True)
    SMOKE.mkdir()
    failures: list[str] = []

    def check(name: str, fn, *args) -> None:
        try:
            fn(*args)
        except (Exception, SystemExit) as e:  # noqa: BLE001 — report every failing check
            failures.append(f"{name}: {type(e).__name__}: {e}")
            print(f"FAIL {name}: {type(e).__name__}: {e}")

    data_dir = make_synthetic_sft()
    cfg = make_tiny_config(data_dir, make_tiny_base())

    check("masking", check_masking, data_dir)
    check("end marker", check_end_marker)
    check("epoch order", check_epoch_order)
    check("accumulation", check_accumulation, data_dir)
    check("runtime fields", check_runtime_fields_ignored)
    check("training + resume", check_training_and_resume, cfg)

    if failures:
        raise SystemExit("SFT SMOKE FAILED:\n  " + "\n  ".join(failures))
    print("\nSFT SMOKE PASSED — masked loss, data format, and the loop all work.")


if __name__ == "__main__":
    main()
