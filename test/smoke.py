"""End-to-end smoke test on SYNTHETIC data — the implementation gate before
any real data or training (Plan.md §2.5 acceptance, M3 mechanics).

Deliberately NOT the FineWeb run: data acquisition (M1) is a separate,
user-approved step. This proves the code paths with a tiny model and
patterned synthetic text, in well under a minute:

  1. Tokenizer round-trip on synthetic text (M0 gate, exactness).
  2. Tokenize synthetic docs -> shards -> loader batches (M2 mechanics:
     (input, target) shape + one-shift); eval.bin uses the same doc-boundary
     tokens as the train shards.
  3. Tiny training run: loss decreases (learning signal works end-to-end).
  4. RESUME IS BYTE-FOR-BYTE (M3 acceptance) from BOTH checkpoint kinds — a
     periodic one and the final one of a partial run — and from a checkpoint
     in the pre-fix format (step = index of the last finished step, random
     windows, decay on every param: what the in-flight M4 run writes).
  5. Epoch sampler visits every window once per epoch; weight decay skips
     1-D params; train.py's final val loss == eval/perplexity.py's number.
  6. generate() emits text; tiktoken wrapper (hf/) round-trips.

Every check runs even if an earlier one fails; failures are listed at the end.

Run: uv run test/smoke.py   (or scripts/e2e_smoke.sh)
"""

from __future__ import annotations

import json
import pathlib
import re
import shutil
import subprocess
import sys

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from data import tokenizer as tk  # noqa: E402

SMOKE = ROOT / ".smoke"


def write_acquire_style(path: pathlib.Path, docs: list[str], sidecar: bool = True) -> None:
    """Same layout acquire.py writes: docs joined as text.rstrip() + "\\n\\n",
    plus a <stem>.docs.jsonl sidecar with each doc's byte offset."""
    offsets, off, parts = [], 0, []
    for d in docs:
        data = d.rstrip() + "\n\n"
        offsets.append(off)
        off += len(data.encode())
        parts.append(data)
    path.write_text("".join(parts))
    if sidecar:
        (path.parent / f"{path.stem}.docs.jsonl").write_text(json.dumps(offsets))


def make_synthetic_raw() -> None:
    """Deterministic patterned text: enough structure for loss to fall, plain
    enough to debug. Same layout as data_raw/ from acquire.py."""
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
    write_acquire_style(raw / "eval.txt", [doc(4) for _ in range(200)])
    write_acquire_style(raw / "train-000.txt", [doc(rng.randint(2, 8)) for _ in range(4000)])


SMOKE_CONFIG = """model:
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
  {recipe}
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


def make_smoke_config(name: str, recipe: str) -> pathlib.Path:
    """Tiny config: ~13M params (mostly the 100k embedding), 10 steps,
    checkpoint every 5 — fast enough to run several times."""
    p = SMOKE / name
    p.write_text(SMOKE_CONFIG.format(recipe=recipe))
    return p


def run_train(args: list[str]) -> dict[int, float]:
    """Run train.py as a subprocess; parse 'step N | loss X' lines."""
    cmd = [sys.executable, str(ROOT / "train.py"), *args]
    print("+", " ".join(cmd))
    out = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
    if out.returncode != 0:
        print(out.stdout + out.stderr, file=sys.stderr)
        raise AssertionError(f"train.py failed: {' '.join(args)}")
    losses = {int(m.group(1)): float(m.group(2))
              for m in re.finditer(r"step\s+(\d+) \| loss ([\d.]+)", out.stdout)}
    assert losses, "no loss lines parsed from train.py output"
    return losses


def assert_same(ref: dict[int, float], got: dict[int, float], steps: range, what: str) -> None:
    bad = {s: (ref.get(s), got.get(s)) for s in steps
           if s not in got or abs(ref[s] - got[s]) > 1e-6}
    assert not bad, f"{what}: resumed losses differ from the uninterrupted run {bad}"


# --------------------------------------------------------------------------- #
# checks
# --------------------------------------------------------------------------- #
def check_loader() -> None:
    from data.loader import TokenStream

    stream = TokenStream(SMOKE / "data_shards")
    x, y = stream.get_batch(4, 64, torch.device("cpu"), np.random.default_rng(0))
    assert x.shape == (4, 64) and y.shape == (4, 64)
    assert torch.equal(x[:, 1:], y[:, :-1]), "targets must be inputs rolled by 1"
    assert x.min() >= 0 and x.max() < 100_256, "token IDs out of vocab range"
    print(f"[2] shards + loader OK: {len(stream):,} tokens, batch {tuple(x.shape)}, one-shift")


def check_eval_tokenization() -> None:
    """eval.bin must encode documents exactly like the train shards do —
    tokenize the SAME docs as a train part and as eval.txt and compare."""
    from data import tokenize_shard

    docs = ["First doc.\n\nIt has a blank line inside.", "Second doc ends here.",
            "Third: no trailing dot"]
    # without the sidecar (data_raw from before it existed) docs are recovered
    # by splitting on blank lines, so only docs without internal ones are exact
    for sidecar, use in ((True, docs), (False, docs[1:])):
        d = SMOKE / f"evaltok_{'sidecar' if sidecar else 'legacy'}"
        shutil.rmtree(d, ignore_errors=True)
        raw, out = d / "raw", d / "out"
        raw.mkdir(parents=True)
        out.mkdir()
        write_acquire_style(raw / "train-000.txt", use)
        write_acquire_style(raw / "eval.txt", use, sidecar=sidecar)
        tokenize_shard.tokenize_eval(raw, out)
        tokenize_shard.tokenize_parts(raw, out, workers=1)
        train = np.fromfile(out / "train-000.bin", dtype=np.uint32)
        ev = np.fromfile(out / "eval.bin", dtype=np.uint32)
        assert np.array_equal(train, ev), (
            f"eval.bin ({'with' if sidecar else 'without'} sidecar) tokenizes doc "
            f"boundaries differently from the train shards: {ev[:12]} vs {train[:12]}")
    print("[2b] eval.bin doc boundaries == train shards (with and without sidecar)")


def check_epoch_sampler() -> None:
    from data.loader import TokenStream, WindowSampler

    stream = TokenStream(SMOKE / "data_shards")
    s = WindowSampler(stream, block_size=64, seed=1337)
    e0 = s.window_ids(0, s.n_windows)
    e1 = s.window_ids(s.n_windows, s.n_windows)
    for e in (e0, e1):
        assert np.array_equal(np.sort(e), np.arange(s.n_windows)), \
            "an epoch must visit every window exactly once"
    assert not np.array_equal(e0, e1), "each epoch must get a fresh order"
    x, y = s.get_batch(5, 4, torch.device("cpu"))
    assert torch.equal(x[:, 1:], y[:, :-1]), "targets must be inputs rolled by 1"
    shard, start = s.locate(s.window_ids(5, 4))
    for r in range(4):
        want = np.asarray(stream._map(int(shard[r]))[start[r]:start[r] + 64], dtype=np.int64)
        assert torch.equal(x[r], torch.from_numpy(want)), "batch row != the window it names"
    print(f"[5a] epoch sampler: {s.n_windows} windows, each exactly once per epoch")


def check_decay_groups() -> None:
    from model.config import ModelConfig
    from model.gpt import GPT
    from train import build_optimizer

    model = GPT(ModelConfig(block_size=64, n_layers=2, d_model=128, n_heads=4,
                            ffn_hidden=341, grad_checkpointing=False))
    cfg_t = {"lr": 1e-3, "beta1": 0.9, "beta2": 0.95, "weight_decay": 0.1}
    opt = build_optimizer(model, cfg_t, torch.device("cpu"), decay_norms=False)
    for g in opt.param_groups:
        for p in g["params"]:
            assert (g["weight_decay"] == 0.0) == (p.dim() < 2), \
                f"{tuple(p.shape)} param in a group with weight_decay={g['weight_decay']}"
    assert len(build_optimizer(model, cfg_t, torch.device("cpu"), decay_norms=True)
               .param_groups) == 1, "legacy recipe must keep the single param group"
    print("[5b] weight decay: 2-D weights only (legacy single group still available)")


def check_resume(cfg: pathlib.Path) -> dict[int, float]:
    common = ["--config", str(cfg)]
    a_dir, b_dir = SMOKE / "run_A", SMOKE / "run_B"
    losses_a = run_train([*common, "--run-dir", str(a_dir)])                 # 10 steps
    run_train([*common, "--run-dir", str(b_dir), "--steps", "7"])          # 7 steps
    # final checkpoint of the partial run (7 done) via run/latest
    assert_same(losses_a, run_train([*common, "--run-dir", str(b_dir), "--resume", "auto"]),
                range(8, 11), "resume from the final checkpoint")
    # periodic checkpoint written mid-run (5 done)
    assert_same(losses_a, run_train([*common, "--run-dir", str(b_dir),
                                     "--resume", str(b_dir / "ckpt_000005")]),
                range(6, 11), "resume from a periodic checkpoint")
    print("[4] resume is byte-for-byte from periodic AND final checkpoints")
    return losses_a


def check_legacy_resume(cfg_new: pathlib.Path, cfg_legacy: pathlib.Path) -> None:
    """A pre-fix checkpoint must resume exactly — even under the NEW config:
    the checkpoint, not the yaml, decides sampler and decay groups."""
    a_dir, b_dir = SMOKE / "run_LA", SMOKE / "run_LB"
    losses_a = run_train(["--config", str(cfg_legacy), "--run-dir", str(a_dir)])
    run_train(["--config", str(cfg_legacy), "--run-dir", str(b_dir), "--steps", "7"])
    legacy = b_dir / "legacy_000005"
    shutil.copytree(b_dir / "ckpt_000005", legacy)
    state = json.loads((legacy / "training_state.json").read_text())
    state["step"] = state.pop("steps_done") - 1      # old meaning: last finished index
    for k in ("sampling", "decay_norms"):
        state.pop(k)
    (legacy / "training_state.json").write_text(json.dumps(state))
    assert_same(losses_a, run_train(["--config", str(cfg_new), "--run-dir", str(b_dir),
                                     "--resume", str(legacy)]),
                range(6, 11), "resume from a pre-fix checkpoint")
    print("[4b] pre-fix checkpoint format resumes byte-for-byte")


def check_eval_consistency() -> None:
    """train.py's final_val_loss (what the model card quotes) must equal
    eval/perplexity.py at the training batch size, and match it at another
    batch size (exactly in fp32 on CPU; on CUDA bf16 GEMMs round slightly
    differently per batch size, so the tolerance there is bf16-sized)."""
    ckpt = SMOKE / "run_A" / "latest"
    state = json.loads((ckpt / "training_state.json").read_text())
    loose = 2e-3 if torch.cuda.is_available() else 1e-4
    for batch_size, tol in (("16", 1e-4), ("3", loose)):   # 16 = smoke micro_batch
        out = subprocess.run([sys.executable, "eval/perplexity.py", "--ckpt", str(ckpt),
                              "--shards-dir", str(SMOKE / "data_shards"),
                              "--batch-size", batch_size],
                             capture_output=True, text=True, cwd=ROOT)
        assert out.returncode == 0, out.stderr[-2000:]
        loss = float(re.search(r"eval loss\s*:\s*([\d.]+)", out.stdout).group(1))
        assert abs(loss - state["final_val_loss"]) < tol, (
            f"eval/perplexity.py (batch {batch_size}) {loss:.6f} != train.py "
            f"final_val_loss {state['final_val_loss']:.6f}")
    print(f"[5c] final val loss == eval/perplexity.py ({loss:.4f}, batch size independent)")


def check_generate_and_wrapper() -> None:
    import safetensors.torch as st

    from hf.tokenizer_wrapper import TiktokenFullstackTokenizer
    from model.config import ModelConfig
    from model.gpt import GPT

    ckpt = SMOKE / "run_A" / "latest"
    mcfg = ModelConfig.from_dict(json.loads((ckpt / "training_state.json").read_text())["model"])
    model = GPT(mcfg)
    missing, unexpected = model.load_state_dict(
        st.load_file(str(ckpt / "model.safetensors")), strict=False)
    assert set(missing) <= {"lm_head.weight"} and not unexpected, (missing, unexpected)
    ids = model.generate(torch.tensor([tk.encode("the cat")]), 12, temperature=0.7)
    text = tk.decode(ids[0].tolist())
    assert text.startswith("the cat"), "generate must extend the prompt"
    print(f"[6] generate OK: {text!r}")

    wrapper = TiktokenFullstackTokenizer()  # falls back to installed tiktoken
    w_ids = wrapper("the cat sat on the mat.")["input_ids"][0]
    assert wrapper.decode(w_ids) == "the cat sat on the mat."
    assert w_ids == tk.encode("the cat sat on the mat.")
    print("[6b] HF tokenizer wrapper delegates exactly to tiktoken")


def main() -> None:
    shutil.rmtree(SMOKE, ignore_errors=True)
    SMOKE.mkdir()
    failures: list[str] = []

    def check(name: str, fn, *args):
        try:
            return fn(*args)
        except (Exception, SystemExit) as e:  # noqa: BLE001 — report every failing check
            failures.append(f"{name}: {type(e).__name__}: {e}")
            print(f"FAIL {name}: {type(e).__name__}: {e}")

    probes = [
        "Hello, world! Umläute: äöü ß. Emoji 🙂. Code: def f(x): return x*2",
        "The water cycle is the constant movement of water.",
    ]
    for p in probes:
        assert tk.decode(tk.encode(p)) == p, f"round-trip failed: {p!r}"
    print("[1] tokenizer round-trip: EXACT on all probes")

    make_synthetic_raw()
    from data import tokenize_shard

    raw_dir, out_dir = SMOKE / "data_raw", SMOKE / "data_shards"
    out_dir.mkdir(parents=True, exist_ok=True)
    tokenize_shard.tokenize_eval(raw_dir, out_dir)
    index = tokenize_shard.tokenize_parts(raw_dir, out_dir, workers=2)
    (out_dir / "index.json").write_text(json.dumps(index, indent=2))
    assert index["total_tokens"] > 10_000, "synthetic corpus too small to test with"

    cfg_new = make_smoke_config("config.yaml", "")
    cfg_legacy = make_smoke_config("config_legacy.yaml",
                                   "sampling: random\n  decay_norms: true")

    check("loader", check_loader)
    check("eval tokenization", check_eval_tokenization)
    check("epoch sampler", check_epoch_sampler)
    check("decay groups", check_decay_groups)
    losses = check("resume", check_resume, cfg_new)
    if losses:
        if losses[10] < losses[1]:
            print(f"[3] loss decreased: {losses[1]:.4f} -> {losses[10]:.4f}")
        else:
            failures.append(f"loss did not decrease: {losses[1]} -> {losses[10]}")
        check("eval consistency", check_eval_consistency)
        check("generate + wrapper", check_generate_and_wrapper)
    check("legacy resume", check_legacy_resume, cfg_new, cfg_legacy)

    if failures:
        raise SystemExit("SMOKE FAILED:\n  " + "\n  ".join(failures))
    print("\nSMOKE PASSED — implementation is ready; awaiting data (M1) and "
          "your go for the real bench/run.")


if __name__ == "__main__":
    main()
