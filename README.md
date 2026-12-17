# fullstack-gpt — from scratch, one dataset, one day

A decoder-only GPT built end-to-end — tokenizer → data pipeline → model →
training → eval → Hugging Face deploy — as a **learning project**. Small
enough to finish in ≤ 1 day on a local RTX 5090 (32 GB), deployable to the
Hub. The deliverable is *understanding the whole stack* plus a real,
loadable model. Full rationale and milestones: [the Plan](Plan.md)
(the Obsidian vault note `Projects/fullstack-gpt/Plan.md`, copied into the repo).

## Layout

    configs/train.yaml        THE knob file (model size, lr, token budget)
    data/tokenizer.py         tiktoken cl100k_base wrappers (no trained tokenizer)
    data/acquire.py           FineWeb-Edu slice + eval carve-out (M1)
    data/tokenize_shard.py    raw text -> uint32 mmap shards + index (M2)
    data/loader.py            random-window batches: (input, input-rolled-by-1)
    data/sample.py            data acceptance report (round-trips, tokens/byte)
    model/config.py           ModelConfig dataclass, YAML-driven
    model/layers.py           RMSNorm / RoPE / SwiGLU / SDPA attention (the "why"s)
    model/gpt.py              decoder stack, tied LM head, init, generate
    train.py                  bf16 + fused AdamW + cosine LR + grad-accum +
                              checkpoint/resume + TensorBoard + --bench gate
    eval/perplexity.py        held-out perplexity (the headline number)
    eval/sample.py            free-form completions at low/high temperature
    hf/                       deploy bridge: HF config, modeling mirror,
                              tiktoken tokenizer wrapper (option A), export
    export_gguf.py            checkpoint -> llama.cpp GGUF (run it in ollama!)
    eval/gguf_parity.py       GGUF vs PyTorch: tokenizer IDs, stop token, logits
                              (real llama.cpp) + greedy/chat parity via ollama
    data/chat.py              the ONE chat template (train + inference must match)
    data/sft_prepare.py       smol-smoltalk -> masked token arrays (M7)
    train_sft.py              instruction tuning: masked loss, short schedule (M7)
    eval/sft_sample.py        chat-style sampling from an SFT checkpoint
    space/app.py              Gradio Space: one prompt -> one streaming completion
    scripts/                  thin wrappers; train.sh/resume.sh use systemd-inhibit
    test/smoke.py             synthetic end-to-end gate incl. byte-for-byte resume
                              (periodic, final and pre-fix checkpoints)
    test/sft_smoke.py         SFT gate: mask, end marker, epoch order, token-
                              weighted accumulation, resume
    test/sft_prepare_test.py  loader unit gate: row -> example -> arrays (no download)
    test/gguf_smoke.py        GGUF gate: f32/f16/bf16/q8_0 vs llama.cpp + ollama

## Quickstart

    scripts/uv_setup.sh       # uv sync (Python 3.12, torch cu128) + M0 checks
    scripts/e2e_smoke.sh      # <1 min synthetic gate: no download, no real training
    scripts/acquire_data.sh   # M1: ~10 GB FineWeb-Edu slice (needs your go)
    scripts/tokenize.sh       # M2: shards + acceptance report
    scripts/bench.sh          # M3 gate: real tok/s + VRAM + <=18h projection
    tmux new -s gpt 'scripts/train.sh | tee -a run/train.log'
    scripts/resume.sh         # after any sleep/reboot: exact resume
    uv run eval/perplexity.py --ckpt run/latest
    uv run eval/sample.py --ckpt run/latest --prompts "The water cycle is"
    scripts/export_gguf.sh    # checkpoint -> GGUF + ollama model (f16) + parity
    ollama run fullstack-gpt 'The water cycle is'
    scripts/export_hf.sh      # M6: checkpoint -> loadable HF repo dir

## Instruction tuning (M7, optional, after the base run)

    uv run test/sft_prepare_test.py  # loader unit gate (seconds, no download)
    scripts/sft_prepare.sh    # smol-smoltalk -> data_sft/ (~970 MB download + ~2 min)
    uv run test/sft_smoke.py  # SFT gate (synthetic, seconds)
    scripts/train_sft.sh      # ~28k steps = 1 epoch, 20-40 min on the 5090
    uv run eval/sft_sample.py --ckpt run_sft/latest \
        --prompts "Name three prime numbers."
    CHAT=1 scripts/export_gguf.sh   # run_sft/latest -> GGUF + ollama + chat parity
    ollama run fullstack-gpt-chat "Explain photosynthesis in one sentence."

## Locked decisions ([Plan.md](Plan.md), 2026-11-18) and defaults taken

- tiktoken `cl100k_base` (100,256 vocab), tokenizer NOT trained.
- One dataset: FineWeb-Edu (education-tilted → small models read it better).
  Shards come from the public `CC-MAIN-2024-10` snapshot of
  HuggingFaceFW/fineweb-edu — the `sample-10BT` subset lives in a separate
  GATED repo (`fineweb-edu-sample`, needs HF login + accepted terms), so we
  default to the ungated main repo (same edu-filtered text, see
  data/acquire.py docstring).
- 12-layer default (~176M incl. embeddings; safe variant 10-layer ~135M) —
  final call made by the 30-step bench, config-only either way.
- Token target 2B (Chinchilla-ish), lr 5e-4 cosine → 1e-6, warmup 500,
  wd 0.1, clip 1.0, effective batch ~524k tokens (8 × 64 × 1024).
- uv on Python 3.12, `uv.lock` committed = the reproducibility pin.

## Deliberate engineering notes (the honest footnotes)

- **Attention kernels:** "Flash Attention 2" is reached via
  `F.scaled_dot_product_attention`, which dispatches to the FA2 CUDA
  kernels — same memory-bound fused math, no separate flash-attn build
  (that build is the single most fragile install in this stack). train.py
  prints which backend actually ran.
- **uint32 shards, not uint16:** cl100k IDs reach 100,255 > uint16's 65,535.
  The classic footgun here; mmap keeps the RAM cost flat anyway.
- **Doc boundaries are soft:** cl100k's real EOT token (id 100257) is outside
  the 100,256 vocab the [Plan](Plan.md) locked, so documents are separated by newline
  tokens. A training window can straddle two documents — small, documented
  junction noise at this scale.
- **No KV cache in generate()** at 1024 context and 12 layers a full forward
  is milliseconds on the 5090; the cache would triple the attention code for
  nothing a Space visitor can perceive.
- **GGUF/ollama (export_gguf.py):** our architecture IS llama.cpp's `llama`
  (RMSNorm/SwiGLU/RoPE/tied/no-bias), so the export is a tensor name remap
  plus one real transform. Footguns, all caught by eval/gguf_parity.py
  against real llama.cpp (test/gguf_smoke.py):
  (a) RoPE pairing: we rotate half-split pairs like HF Llama, llama.cpp's
  `llama` rotates consecutive pairs — q/k rows are permuted per head (the
  same permutation llama.cpp's own converter applies). Without it the model
  "runs" but attention positions are scrambled (logit error 0.44 vs 5e-7).
  (b) pre-tokenizer: `llama-bpe` is cl100k's regex; `default` is GPT-2's and
  splits `:\n` into two tokens — the chat prompt tokenized differently.
  (c) no special tokens: llama.cpp's fallback BOS/EOS for this vocab type is
  id 11 = `,` — every comma ended generation. BOS/EOS are pinned to the
  0xFF byte token (never in UTF-8 text) with add_bos off.
  (d) norm weights must stay F32 (ggml has no f32 x f16 mul) — that was the
  f16/bf16 "stride assert". q4_K_M still needs llama.cpp's llama-quantize.
  (e) tiktoken stores ranks, not merges — the merge table must contain EVERY
  valid split per token, or llama.cpp under-merges.

## Status

`[x]` done · `[~]` in progress · `[ ]` not started. Milestones follow [Plan.md](Plan.md)
order; M7 (SFT) is the optional stage added after M5/M6.

- [x] M0 · env — uv on Python 3.12 + torch cu128, M0 checks green
- [x] M1 · data slice — done 2026-11-20: 10.75 GB raw text (2,097,136 docs,
      CC-MAIN-2024-10, 4 parquet shards), 21 MB held-out eval carved before
      tokenization, tokens/byte = 0.201
- [x] M2 · tokenized shards — done 2026-11-20: 2,160,075,564 train tokens in
      10 uint32 shards (~216M each, IDs spot-checked < 100,256) + 4.21M-token
      eval.bin; acceptance report via `uv run data/sample.py`
- [x] M3 · bench + smoke gate — 2026-11-20: 81.8k tok/s, 13.2/32 GB, 6.8h for
      2B tokens → 12 layers kept (16/32 micro-batch variant tested and
      rejected: same speed, +10 GB VRAM). Synthetic end-to-end gate passed:
      round-trips, one-shift batches, loss decrease, BYTE-FOR-BYTE resume,
      generate, HF wrapper parity. Full codebase (tokenizer → deploy bridge)
      in place with commented "why"s.
- [x] M4 · full run — finished 2026-11-23 08:43: 3,815 steps = 2.0B tokens
      (started 11-20 09:50, hit step 3000 at 15:15, resumed from
      `ckpt_003000` on 11-23 07:33 at 94-95k tok/s for the last 815 steps).
      Final val loss 3.1679 / ppl 23.76; 13 checkpoints `ckpt_000300` …
      `ckpt_003815`, `run/latest` → `ckpt_003815`
- [ ] M5 · eval + read the output — after the run: re-tokenize eval.bin with
      training's doc-boundary encoding (`uv run data/tokenize_shard.py
      --eval-only`; numbers before/after are not comparable), then held-out
      perplexity (`eval/perplexity.py`, whole split) + 2–3 human-credible
      completions (`eval/sample.py`), limitations written
- [~] M6 · HF repo + Space — deploy bridges verified end-to-end on the
      step-300 checkpoint: HF mirror logits exact, AutoModelForCausalLM +
      AutoTokenizer round-trip. GGUF export fixed 2026-11-20 (RoPE pairing,
      pre-tokenizer, stop token, f16 norms — the earlier "generates in ollama"
      check could not see them); test/gguf_smoke.py now proves parity with
      llama.cpp + ollama on a synthetic model — re-export + parity on the
      real checkpoint pending. `space/app.py` fixed (generate call, Gradio 6
      flagging_mode) and tested on a smoke export; the chat GGUF now exists
      end-to-end as well (M7). Remaining: publish the Hub repo and the Space,
      refresh the base GGUF (`fullstack-gpt.gguf` is no longer in the repo
      root — `ollama run fullstack-gpt` is still the 11-20 step-300 build),
      and record a parity verdict on a real checkpoint
- [~] M7 · instruction tuning (SFT, optional) — TRAINED 2026-11-23 08:50-08:52
      (~2 min): 900 steps = 1 epoch over 14,329 examples from
      `run/ckpt_003815`, effective batch 16, lr 1e-4 → 1e-5, 85-88k tok/s.
      Train loss 3.55 (step 1) → 2.2-3.0 (step 900, per-step noisy); val sft
      loss 3.0510 @100 → 2.9332 @800, whole-split final 2.9449 / ppl 19.01
      (the last number is over all 494 eval examples, the periodic ones over
      a fixed 32-batch subset — not a regression). Nine checkpoints
      `ckpt_000100` … `ckpt_000900`, `run_sft/latest` → `ckpt_000900`, with
      provenance `stage: sft` + `base_ckpt: run/ckpt_003815` in
      training_state.json. Scaffolding: data/chat.py (ONE template),
      data/sft_prepare.py (masked arrays), train_sft.py, eval/sft_sample.py,
      chat-template support in both exporters; test/sft_smoke.py proves the
      mask against a manual assistant-only CE, fixed end-marker tokens, epoch
      order, token-weighted accumulation and exact resume. Chat export DONE
      2026-11-23 09:02: `fullstack-gpt-chat.gguf` (192.9 MB, q8_0) in the repo
      root + ollama `fullstack-gpt-chat:latest`, read back from the built
      model (`### Instruction` / `### Response` TEMPLATE, `stop <|end|>`,
      num_ctx 1024, temp 0.7, top_k 50, repeat_penalty 1.1); it generates —
      right format, wrong facts at 176M ("three primes are 2, 3 and 4"),
      which is the model's ceiling, not the export. The PyTorch-side sample
      (`eval/sft_sample.py --ckpt run_sft/latest`) has also been run against
      the fine-tuned checkpoint. Remaining: a logged `GGUF PARITY PASSED`
      verdict (the wrapper ran its check without capturing it) and the HF
      card + publish (M6). DATASET SWITCH 2026-11-24: smol-smoltalk
      (HuggingFaceTB/smol-smoltalk, Apache-2.0, 460k train + 24k test,
      curated for sub-1B models) replaces dolly-15k as the SFT set —
      Dolly artifacts preserved verbatim in `run_sft_dolly/`,
      `data_sft_dolly/` and `fullstack-gpt-dolly-chat.gguf` (the dolly
      eval split stays the cross-run prompt yardstick). Loader:
      `to_example` + `write_split` in data/sft_prepare.py, pinned by
      test/sft_prepare_test.py (TDD, no network). Remaining for the
      new run: prepare -> recalc `max_steps` in configs/sft.yaml ->
      train -> sft_sample comparison -> chat re-export + parity verdict
- [x] M7b · smol-smoltalk SFT run + GGUF dtype decision — TRAINED 2026-11-24
      17:09-17:57: 28,289 steps = 1 epoch over 452,637 examples (143.4M
      tokens, 7.2% of the pretraining budget); 10 checkpoints
      `ckpt_002828` … `ckpt_028289` (~2 GB each). GGUF PARITY INVESTIGATION
      (why q8_0 is no longer the default): on `ckpt_028289` against real
      llama.cpp, f32 passes at 1.6e-5 with 100% top-1 (so tensor mapping and
      RoPE are correct), f16 is 6.0e-3 (99.9% top-1) and q8_0 is 2.4e-1
      (96.4%) — 4.8x over the 5e-2 tolerance. Weights quantize cleanly
      (~4e-3, all 110 tensors) and the error grows along the sequence (worst
      at token ~983 of a 991-token doc). The BASE model still passes q8_0
      (1.8e-2): SFT leaves the network sensitive to weight perturbation.
      Hence f16 is the default in scripts/export_gguf.sh, the f16 tolerance
      is 1e-2 (real 6.0e-3 vs 4.2e-4 on the synthetic gate) and q8_0 stays
      at 5e-2 so a lossy chat export keeps FAILING — `QUANT=q8_0` opts in.
