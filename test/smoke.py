"""End-to-end smoke test on SYNTHETIC data — the implementation gate before
any real data or training (Plan.md §2.5 acceptance, M3 mechanics).

Deliberately NOT the FineWeb run: data acquisition (M1) is a separate,
user-approved step. This proves the code paths with a tiny model and
patterned synthetic text, in ~1-2 minutes on the 5090:

  1. Tokenizer round-trip on synthetic text (M0 gate, exactness).
  2. Tokenize synthetic docs -> shards -> loader batches (M2 mechanics:
     (input, target) shape + one-shift).
  3. Tiny training run: loss decreases (learning signal works end-to-end).
  4. RESUME IS BYTE-FOR-BYTE (M3 acceptance): a 10-step run vs a 5-step run
     + resume must produce IDENTICAL losses at steps 6-10 — this validates
     the checkpoint/RNG restore logic the overnight run depends on.
  5. generate() emits text; tiktoken wrapper (hf/) round-trips.

Run: uv run test/smoke.py   (or scripts/e2e_smoke.sh)
"""

from __future__ import annotations

import json
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from data import tokenizer as tk  # noqa: E402

SMOKE = ROOT / ".smoke"


def make_synthetic_raw() -> None:
    """Deterministic patterned text: enough structure for loss to fall, plain
    enough to debug. Same layout as data_raw/ from acquire.py
    (train-000.txt + docs sidecar + eval.txt)."""
    import random

    rng = random.Random(1337)
    subjects = ["the cat", "the dog", "the fox", "the owl", "the hen"]
    verbs = ["sat on", "ran to", "jumped over", "looked at", "slept under"]
    objects = ["the mat", "the park", "the fence", "the tree", "the barn"]

    def doc(n_sents: int) -> str:
        return " ".join(
            f"{rng.choice(subjects)} {rng.choice(verbs)} {rng.choice(objects)}."
            for _ in range(n_sents)
        )

    raw = SMOKE / "data_raw"
    raw.mkdir(parents=True, exist_ok=True)
    # eval first, mirroring acquire.py's carve-out discipline
    (raw / "eval.txt").write_text("\n\n".join(doc(4) for _ in range(200)))
    train_docs = [doc(rng.randint(2, 8)) for _ in range(4000)]
    text = "\n\n".join(train_docs) + "\n\n"
    part = raw / "train-000.txt"
    part.write_text(text)
    # doc-offset sidecar (acquire.py writes the same format)
    offsets, off = [], 0
    for d in train_docs:
        offsets.append(off)
        off += len(d.encode()) + 2  # + "\n\n"
    (raw / "train-000.docs.jsonl").write_text(json.dumps(offsets))


def make_smoke_config() -> pathlib.Path:
    """Tiny config: ~0.5M params, 10 steps, checkpoint every 5 — fast enough
    to run twice for the resume comparison."""
    cfg = """model:
  vocab_size: 100256
  block_size: 64
  n_layers: 2
  d_model: 128
  n_heads: 4
  ffn_hidden: 341
  rope_theta: 10000.0
  dropout: 0.0
  tie_weights: true
  attn_impl: sdpa
  grad_checkpointing: false

training:
  seed: 1337
  micro_batch: 16
  grad_accum: 2
  tokens_target: 40960
  max_steps: 10        # explicit: smoke defines its own horizon
  lr: 1.0e-3
  min_lr: 1.0e-5
  warmup_steps: 2
  beta1: 0.9
  beta2: 0.95
  weight_decay: 0.1
  grad_clip: 1.0
  val_interval: 5
  checkpoint_interval: 5
  log_interval: 1
  eval_iters: 4
  bench_steps: 30

data:
  raw_dir: .smoke/data_raw
  shards_dir: .smoke/data_shards
  eval_bytes: 20971520
  target_gb: 10
  num_workers: 2
"""
    p = SMOKE / "config.yaml"
    p.write_text(cfg)
    return p


def run_train(args: list[str]) -> dict[int, float]:
    """Run train.py as a subprocess; parse 'step N | loss X' lines."""
    cmd = [sys.executable, str(ROOT / "train.py"), *args]
    print("+", " ".join(cmd))
    out = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
    print(out.stdout)
    if out.returncode != 0:
        print(out.stderr, file=sys.stderr)
        raise SystemExit(f"train.py failed: {' '.join(args)}")
    losses = {}
    for m in re.finditer(r"step\s+(\d+) \| loss ([\d.]+)", out.stdout):
        losses[int(m.group(1))] = float(m.group(2))
    assert losses, "no loss lines parsed from train.py output"
    return losses


def main() -> None:
    SMOKE.mkdir(exist_ok=True)

    # ---- 1. tokenizer round-trip (M0) -------------------------------------- #
    probes = [
        "Hello, world! Umläute: äöü ß. Emoji 🙂. Code: def f(x): return x*2",
        "The water cycle is the constant movement of water.",
    ]
    for p in probes:
        assert tk.decode(tk.encode(p)) == p, f"round-trip failed: {p!r}"
    print("[1] tokenizer round-trip: EXACT on all probes")

    # ---- 2. synthetic data -> shards -> loader (M2 mechanics) --------------- #
    make_synthetic_raw()
    cfg_path = make_smoke_config()
    from data import tokenize_shard

    raw_dir, out_dir = SMOKE / "data_raw", SMOKE / "data_shards"
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = tokenize_shard.tokenize_eval(raw_dir, out_dir)
    index = tokenize_shard.tokenize_parts(raw_dir, out_dir, workers=2)
    (out_dir / "index.json").write_text(json.dumps(index, indent=2))
    assert index["total_tokens"] > 10_000, "synthetic corpus too small to test with"

    import numpy as np
    import torch

    from data.loader import TokenStream

    stream = TokenStream(out_dir)
    rng = np.random.default_rng(0)
    x, y = stream.get_batch(4, 64, torch.device("cpu"), rng)
    assert x.shape == (4, 64) and y.shape == (4, 64)
    assert torch.equal(x[:, 1:], y[:, :-1]), "targets must be inputs rolled by 1"
    assert x.min() >= 0 and x.max() < 100_256, "token IDs out of vocab range"
    print(f"[2] shards + loader OK: {index['total_tokens']:,} tokens, "
          f"batch shape {tuple(x.shape)}, one-shift verified")

    # ---- 3 + 4. training, loss decrease, byte-for-byte resume ---------------- #
    common = ["--config", str(cfg_path)]
    a_dir, b_dir = SMOKE / "run_A", SMOKE / "run_B"
    losses_A = run_train([*common, "--run-dir", str(a_dir)])                # 10 steps
    losses_B1 = run_train([*common, "--run-dir", str(b_dir), "--steps", "5"])  # 5 steps
    losses_B2 = run_train([*common, "--run-dir", str(b_dir), "--resume", "auto"])  # 6..10

    assert losses_A[10] < losses_A[1], (
        f"loss did not decrease: step1 {losses_A[1]} -> step10 {losses_A[10]}"
    )
    print(f"[3] loss decreased: {losses_A[1]:.4f} -> {losses_A[10]:.4f}")

    mismatches = {
        s: (losses_A[s], losses_B2[s])
        for s in range(6, 11)
        if abs(losses_A[s] - losses_B2[s]) > 1e-6
    }
    assert not mismatches, f"resume NOT byte-for-byte: {mismatches}"
    print("[4] resume is byte-for-byte: steps 6-10 losses identical "
          f"(e.g. step 10: {losses_A[10]:.6f})")

    # ---- 5. generate + HF tokenizer wrapper --------------------------------- #
    from model.config import ModelConfig
    from model.gpt import GPT

    state = json.loads((a_dir / "latest" / "training_state.json").read_text())
    mcfg = ModelConfig.from_dict(state["model"])
    mcfg.grad_checkpointing = False
    import safetensors.torch as st

    model = GPT(mcfg)
    missing, unexpected = model.load_state_dict(
        st.load_file(str(a_dir / "latest" / "model.safetensors")), strict=False
    )
    assert set(missing) <= {"lm_head.weight"} and not unexpected, (missing, unexpected)
    ids = model.generate(torch.tensor([tk.encode("the cat")]), 12, temperature=0.7)
    text = tk.decode(ids[0].tolist())
    assert text.startswith("the cat"), "generate must extend the prompt"
    print(f"[5] generate OK: {text!r}")

    from hf.tokenizer_wrapper import TiktokenFullstackTokenizer

    wrapper = TiktokenFullstackTokenizer()  # falls back to installed tiktoken
    w_ids = wrapper("the cat sat on the mat.")["input_ids"][0]
    assert wrapper.decode(w_ids) == "the cat sat on the mat."
    assert w_ids == tk.encode("the cat sat on the mat.")
    print("[6] HF tokenizer wrapper delegates exactly to tiktoken")

    print("\nSMOKE PASSED — implementation is ready; awaiting data (M1) and "
          "your go for the real bench/run.")


if __name__ == "__main__":
    main()
