# fullstack-gpt: from scratch, one dataset, one day

A decoder-only GPT built end-to-end (tokenizer → data pipeline → model → training → eval → Hugging Face deploy) as a learning project. Small enough to finish in ≤ 1 day on a private local RTX 5090 (32 GB, no cloud), deployable to the Hub. The deliverable is *understanding the whole stack* plus a real, loadable model. Full rationale and milestones: [the Plan](Plan.md).

**Published model:** [huggingface.co/d3n0153/fullstack-gpt](https://huggingface.co/d3n0153/fullstack-gpt) — the chat-tuned GGUF (f16) from the smol-smoltalk SFT run (`ckpt_028289`).

## Layout

```text
configs/train.yaml        pretraining knobs (model size, lr, token budget)
configs/sft.yaml          SFT knobs (schedule, lr, batch size)
data/tokenizer.py         tiktoken cl100k_base wrappers (no trained tokenizer)
data/acquire.py           FineWeb-Edu slice + eval carve-out (M1)
data/tokenize_shard.py    raw text -> uint32 mmap shards + index (M2)
data/loader.py            shuffled-window batches (epoch default; random legacy):
                          (input, input-rolled-by-1)
data/sample.py            data acceptance report (round-trips, tokens/byte)
model/config.py           ModelConfig dataclass, YAML-driven
model/layers.py           RMSNorm / RoPE / SwiGLU / SDPA attention (the "why"s)
model/gpt.py              decoder stack, tied LM head, init, generate
train.py                  bf16 + fused AdamW + cosine LR + grad-accum +
                          checkpoint/resume + TensorBoard + --bench gate
eval/perplexity.py        held-out perplexity (the headline number)
eval/sample.py            free-form completions at low/high temperature
hf/                       deploy bridge: HF config, modeling mirror,
                          tiktoken tokenizer wrapper (Plan.md §2.2 option A), export
export_gguf.py            checkpoint -> llama.cpp GGUF (run it in ollama!)
eval/gguf_parity.py       GGUF vs PyTorch: tokenizer IDs, stop token, logits
                          (real llama.cpp) + greedy/chat parity via ollama
data/chat.py              the ONE chat template (train + inference must match)
data/sft_prepare.py       smol-smoltalk -> masked token arrays (M7)
train_sft.py              instruction tuning: masked loss, short schedule (M7)
eval/sft_sample.py        chat-style sampling from an SFT checkpoint
space/app.py              Gradio Space: one prompt -> one streaming completion
scripts/                  thin wrappers (use systemd-inhibit when available)
test/smoke.py             synthetic end-to-end gate incl. byte-for-byte resume
                          (periodic, final and legacy-format checkpoints)
test/sft_smoke.py         SFT gate: mask, end marker, epoch order, token-
                          weighted accumulation, resume
test/sft_prepare_test.py  loader unit gate: row -> example -> arrays (no download)
test/gguf_smoke.py        GGUF gate: f32/f16/bf16/q8_0 vs llama.cpp + ollama
```

## Prerequisites

- Python 3.12 and [`uv`](https://docs.astral.sh/uv/), with `uv.lock` pinning the environment.
- Training targets an NVIDIA GPU with CUDA 12.8 (`pyproject.toml` routes `torch` to the `pytorch-cu128` index for Blackwell / RTX 5090); the synthetic smoke tests (`test/smoke.py`, `test/sft_smoke.py`, `test/sft_prepare_test.py`) also run on CPU.
- Optional: `ollama` and `llama-cpp-python` (installed ad hoc by `scripts/export_gguf.sh`) for local GGUF export and parity checks.

## Quickstart

```bash
scripts/uv_setup.sh       # uv sync (Python 3.12, torch cu128) + M0 checks
scripts/e2e_smoke.sh      # <1 min synthetic gate: no download, no real training
scripts/acquire_data.sh   # M1: FineWeb-Edu slice (downloads ~10 GB; resumable)
scripts/tokenize.sh       # M2: shards + acceptance report
scripts/bench.sh          # M3 gate: real tok/s + VRAM + <=18h projection
mkdir -p run && tmux new -s gpt 'scripts/train.sh 2>&1 | tee -a run/train.log'
scripts/resume.sh         # after any sleep/reboot: exact resume
uv run eval/perplexity.py --ckpt run/latest
uv run eval/sample.py --ckpt run/latest --prompts "The water cycle is"
scripts/export_gguf.sh    # checkpoint -> GGUF + ollama model (f16) + parity
ollama run fullstack-gpt 'The water cycle is'
scripts/export_hf.sh      # M6: checkpoint -> loadable HF repo dir
```

## Instruction tuning (M7, optional, after the base run)

```bash
uv run test/sft_prepare_test.py  # loader unit gate (seconds, no download)
scripts/sft_prepare.sh           # smol-smoltalk -> data_sft/ (~970 MB download + ~2 min)
uv run test/sft_smoke.py         # SFT gate (synthetic, seconds)
mkdir -p run_sft && tmux new -s sft 'scripts/train_sft.sh 2>&1 | tee -a run_sft/sft.log'
# ~28k steps = 1 epoch, ~45-50 min on the 5090 (or run scripts/train_sft.sh directly)
uv run eval/sft_sample.py --ckpt run_sft/latest \
    --prompts "Name three prime numbers."
CHAT=1 scripts/export_gguf.sh    # run_sft/latest -> GGUF (f16) + ollama + chat parity
ollama run fullstack-gpt-chat "Explain photosynthesis in one sentence."
```

## Locked decisions ([Plan.md](Plan.md), 2026-11-18) and defaults taken

- tiktoken `cl100k_base` (100,256 vocab), tokenizer not trained.
- One dataset: FineWeb-Edu (education-tilted, so small models read it better). Shards come from the public `CC-MAIN-2024-10` snapshot of `HuggingFaceFW/fineweb-edu`, because the `sample-10BT` subset lives in a separate gated repo (`fineweb-edu-sample`, requiring HF login and accepted terms); we default to the ungated main repo with the same edu-filtered text (see `data/acquire.py` docstring).
- 12-layer default (~176M incl. embeddings; safe variant 10-layer ~160M), with the final call made by the 30-step bench and config-only either way.
- Token target 2B (Chinchilla-ish), lr 5e-4 cosine → 1e-6, warmup 500, wd 0.1, clip 1.0, effective batch ~524k tokens (`micro_batch` 8 × `grad_accum` 64 × `block` 1024).
- uv on Python 3.12, with `uv.lock` committed as the reproducibility pin.

## Deliberate engineering notes (the honest footnotes)

- Attention kernels: Flash Attention 2 is reached via `F.scaled_dot_product_attention`, which dispatches to the FA2 CUDA kernels (same memory-bound fused math, no separate `flash-attn` build, since that build is the most fragile install in this stack). `train.py` probes and prints whether Flash Attention 2 is available (or falling back).
- `uint32` shards, not `uint16`: cl100k IDs reach 100,255, above `uint16`'s 65,535 limit. That is the classic footgun here, and mmap keeps the RAM cost flat anyway.
- Doc boundaries are soft: cl100k's real EOT token (id 100257) sits outside the 100,256 vocab locked in [the Plan](Plan.md), so documents are separated by newline tokens. A training window can straddle two documents, which is small, documented junction noise at this scale.
- No KV cache in `generate()`: at 1024 context and 12 layers, a full forward pass takes milliseconds on the RTX 5090, so keeping attention simple outweighs cache complexity for short completions (note that `space/app.py` falls back to CPU in FP32 if no GPU is attached).
- GGUF/ollama (`export_gguf.py`): our architecture matches llama.cpp's `llama` layout (RMSNorm, SwiGLU, RoPE, tied embeddings, no bias), so the export is a tensor name remap plus one transform. Five footguns were caught by `eval/gguf_parity.py` against real llama.cpp (`test/gguf_smoke.py`):
  - (a) RoPE pairing: we rotate half-split pairs like HF Llama, while llama.cpp's `llama` rotates consecutive pairs, so q/k rows are permuted per head (the same permutation llama.cpp's own converter applies). Without it, the model still executes, but attention positions are scrambled (relative max logit error `0.44` vs `5e-7`).
  - (b) Pre-tokenizer: `llama-bpe` uses cl100k's regex, whereas `default` uses GPT-2's regex and splits `:\n` into two tokens, causing the chat prompt to tokenize differently.
  - (c) No special tokens: llama.cpp's fallback BOS/EOS for this vocab type is id 11 (`,`), so every comma ended generation. BOS/EOS are pinned to the `0xFF` byte token (invalid in UTF-8 text) with `add_bos` off.
  - (d) Norm weights must stay F32 (ggml has no `f32 x f16` mul); casting them to `f16`/`bf16` triggers a ggml stride assert.
  - (e) tiktoken stores ranks rather than merges, so the merge table must contain every valid split per token or llama.cpp under-merges.
  - Quantization formats beyond `q8_0` (such as `q4_K_M`) still require llama.cpp's `llama-quantize`.
- GGUF `f16` default vs `q8_0` parity: on the SFT checkpoint `ckpt_028289` against real llama.cpp, `f32` passes at relative max logit error (`max |logit diff| / max |logit|`) `1.6e-5` with 100% top-1 agreement (confirming tensor mapping and RoPE), `f16` reaches `6.0e-3` (99.9% top-1), and `q8_0` reaches `2.4e-1` (96.4% top-1), 4.8x over the `5e-2` tolerance. Relative weight quantization error stays small (`~4e-3` across all 110 tensors), while the logit error grows along the sequence (worst at token ~983 of a 991-token doc). Because the base model still passes `q8_0` at `1.8e-2`, SFT itself leaves the network more sensitive to weight perturbation. Accordingly, `f16` is now the default in `scripts/export_gguf.sh` with a `1e-2` tolerance (real `6.0e-3` vs `4.2e-4` on the synthetic gate); `QUANT=q8_0` remains available as opt-in (for example on the base model), while `q8_0`'s `5e-2` parity tolerance stays strict so a lossy chat export still fails `eval/gguf_parity.py` (parity checks can only be skipped explicitly with `CHECK=0`).

## What it can and can't do (M5)

Numbers are from the re-tokenized `eval.bin` (4,210,411 held-out FineWeb-Edu tokens, 4,218 docs, per-document boundary encoding). Base checkpoint `ckpt_003815`: **eval loss 3.1426, perplexity 23.16, 4.534 bits/token** (whole split). The SFT checkpoint measures **161.59 ppl** on the same split — expected, since instruction tuning deliberately shifts the distribution away from raw web text; it says nothing about chat quality, only that the base-distribution fit degraded.

**Can:** produce locally coherent, grammatical blog-style prose that holds a topic for a paragraph; follow the `### Instruction` / `### Response` format after SFT; answer common-knowledge questions plausibly ("The capital of France is Paris…", photosynthesis in one sentence is a clean answer).

**Can't:** keep facts straight beyond a sentence or two — "The French Revolution began because" drifts into the Paris Agreement and paper demand; a request for three primes returns "2, 3, 4, 5" (4 is not prime); high temperature (1.1) collapses into repetition and non-words ("How Do Aquaria Dend a Hairy Tree Sturge its Hairy Teeth?"). It paraphrases its training distribution rather than reasoning — every output is fluent-sounding and shallow, which is exactly what a 176M model on 2B tokens buys.

(The SFT model's val loss recorded during training — 2.9449 on the dolly run, masked instruction loss on smol-smoltalk for the M7b run — is the right instruction-quality proxy; the 161.59 above is the pretraining-distribution number.)

## Status

Milestones follow [Plan.md](Plan.md) order (`[x]` done · `[~]` in progress · `[ ]` not started); M7 (SFT) is the optional stage added after M5/M6.

- [x] M0 · env: uv on Python 3.12 + torch cu128, M0 checks green.
- [x] M1 · data slice (2026-11-20): 10.75 GB raw text (2,097,136 docs, CC-MAIN-2024-10, 4 parquet shards), 21 MB held-out eval carved before tokenization, tokens/byte = 0.201.
- [x] M2 · tokenized shards (2026-11-20): 2,160,075,564 train tokens in 10 uint32 shards (~216M each, IDs spot-checked < 100,256) plus a 4.21M-token `eval.bin`; acceptance report via `uv run data/sample.py`.
- [x] M3 · bench + smoke gate (2026-11-20): 81.8k tok/s, 13.2/32 GB VRAM, 6.8h projected for 2B tokens, so 12 layers were kept (the `micro_batch=16 / grad_accum=32` variant was tested and rejected: same speed, +10 GB VRAM). The synthetic end-to-end gate passed round-trips, one-shift batches, loss decrease, byte-for-byte resume, `generate()`, and HF wrapper parity, with the full codebase (tokenizer → deploy bridge) in place.
- [x] M4 · full run (finished 2026-11-23): 3,815 steps = 2.0B tokens across a pause and exact resume from `ckpt_003000` at 94–95k tok/s. Final val loss 3.1679 / ppl 23.76 was measured on the earlier M2 `eval.bin` (which lacked training's per-document boundary encoding, so numbers before and after M5's re-tokenization are not comparable); 13 checkpoints `ckpt_000300` … `ckpt_003815`, with `run/latest` → `ckpt_003815`.
- [x] M5 · eval + read the output (2026-12-18): re-tokenized `eval.bin` with the per-document boundary encoding (`uv run data/tokenize_shard.py --eval-only`; 4,210,411 tokens / 4,218 docs, numbers before and after are not comparable), then ran held-out perplexity over the whole split on `run/latest`: loss 3.1426 / **ppl 23.16** / 4.534 bits/token. Six sampled completions (3 prompts × temp 0.7/1.1) were read and the limitations are written up in [What it can and can't do](#what-it-can-and-cant-do-m5); the SFT checkpoint measures 161.59 ppl on the same pretraining split (distribution shift, expected).
- [~] M6 · HF repo + Space: deploy bridges verified end-to-end on the step-300 checkpoint (HF mirror logits exact, `AutoModelForCausalLM` + `AutoTokenizer` round-trip). GGUF export was fixed on 2026-11-20 (RoPE pairing, pre-tokenizer, stop token, f16 norms, which earlier basic ollama generation checks could not catch), and `test/gguf_smoke.py` proves parity with llama.cpp + ollama on a synthetic model. `space/app.py` was fixed (generate call, Gradio 6 `flagging_mode`) and tested on a smoke export, and the chat GGUF works end-to-end (M7/M7b). The Hub repo is now published at [d3n0153/fullstack-gpt](https://huggingface.co/d3n0153/fullstack-gpt) (public, Apache-2.0): the chat GGUF (`fullstack-gpt-chat.gguf`, f16, from SFT checkpoint `ckpt_028289`) plus its model card (`hf/README.md`). Remaining: publish the Space, refresh the base GGUF, and record a parity verdict on the final base checkpoint.
- [x] M7 · instruction tuning baseline + dataset switch (SFT, optional): trained an initial `databricks-dolly-15k` baseline on 2026-11-23 from `run/ckpt_003815` (900 steps = 1 epoch over 14,329 examples; whole-split val SFT loss 2.9449 / ppl 19.01 over 494 eval examples). Chat GGUF export (192.9 MB, `q8_0`) and `eval/sft_sample.py` confirmed the `### Instruction` / `### Response` template and `<|end|>` stop behavior, while factual accuracy stayed weak at 176M (for example, "three primes are 2, 3 and 4"). On 2026-11-24, `HuggingFaceTB/smol-smoltalk` (Apache-2.0, 460k train + 24k test, curated for sub-1B models) replaced dolly-15k as the SFT dataset, with `to_example` and `write_split` in `data/sft_prepare.py` pinned by `test/sft_prepare_test.py` (no network).
- [x] M7b · smol-smoltalk SFT run (2026-11-24): 28,289 steps = 1 epoch over 452,637 examples (143.4M tokens, 7.2% of the pretraining budget) in 48 min, producing 10 checkpoints `ckpt_002828` … `ckpt_028289` (~2 GB each). GGUF parity on `ckpt_028289` motivated switching the default export dtype to `f16` (details in the engineering notes above); held-out SFT eval on the final checkpoint is still to be recorded.

## License

Code is licensed under the Apache License 2.0 (see [LICENSE](LICENSE)).

Datasets used by the scripts carry their own licenses: [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) (ODC-By), [smol-smoltalk](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk) (Apache-2.0), and [databricks-dolly-15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k) for the earlier M7 baseline (CC-BY-SA-3.0).
