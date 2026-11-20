# fullstack-gpt — from scratch, one dataset, one day

A decoder-only GPT built end-to-end — tokenizer → data pipeline → model →
training → eval → Hugging Face deploy — as a **learning project**. Small
enough to finish in ≤ 1 day on a local RTX 5090 (32 GB), deployable to the
Hub. The deliverable is *understanding the whole stack* plus a real,
loadable model. Full rationale and milestones: the Plan note in the Obsidian
vault (`Projects/fullstack-gpt/Plan.md`).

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
    data/chat.py              the ONE chat template (train + inference must match)
    data/sft_prepare.py       dolly-15k -> masked token arrays (M7)
    train_sft.py              instruction tuning: masked loss, short schedule (M7)
    eval/sft_sample.py        chat-style sampling from an SFT checkpoint
    space/app.py              Gradio Space: one prompt -> one streaming completion
    scripts/                  thin wrappers; train.sh/resume.sh use systemd-inhibit
    test/smoke.py             synthetic end-to-end gate incl. byte-for-byte resume
    test/sft_smoke.py         SFT gate: mask correctness (vs manual CE) + loop

## Quickstart

    scripts/uv_setup.sh       # uv sync (Python 3.12, torch cu128) + M0 checks
    scripts/e2e_smoke.sh      # ~2 min synthetic gate: no download, no real training
    scripts/acquire_data.sh   # M1: ~10 GB FineWeb-Edu slice (needs your go)
    scripts/tokenize.sh       # M2: shards + acceptance report
    scripts/bench.sh          # M3 gate: real tok/s + VRAM + <=18h projection
    tmux new -s gpt 'scripts/train.sh | tee -a run/train.log'
    scripts/resume.sh         # after any sleep/reboot: exact resume
    uv run eval/perplexity.py --ckpt run/latest
    uv run eval/sample.py --ckpt run/latest --prompts "The water cycle is"
    scripts/export_gguf.sh    # checkpoint -> GGUF + ollama model (q8_0 default)
    ollama run fullstack-gpt 'The water cycle is'
    scripts/export_hf.sh      # M6: checkpoint -> loadable HF repo dir

## Instruction tuning (M7, optional, after the base run)

    scripts/sft_prepare.sh    # dolly-15k -> data_sft/ (masked arrays, ~1 min)
    uv run test/sft_smoke.py  # mask-correctness gate (synthetic, ~1 min)
    scripts/train_sft.sh      # ~900 steps, minutes on the 5090
    uv run eval/sft_sample.py --ckpt run_sft/latest \
        --prompts "Name three prime numbers."
    uv run export_gguf.py --ckpt run_sft/latest --out fullstack-gpt-chat.gguf \
        --chat --quantize q8_0
    ollama create fullstack-gpt-chat -f scripts/Modelfile.chat
    ollama run fullstack-gpt-chat "Explain photosynthesis in one sentence."

## Locked decisions (Plan.md, 2026-11-18) and defaults taken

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
  the 100,256 vocab the plan locked, so documents are separated by newline
  tokens. A training window can straddle two documents — small, documented
  junction noise at this scale.
- **No KV cache in generate()** at 1024 context and 12 layers a full forward
  is milliseconds on the 5090; the cache would triple the attention code for
  nothing a Space visitor can perceive.
- **GGUF/ollama (export_gguf.py):** our architecture IS llama.cpp's `llama`
  (RMSNorm/SwiGLU/RoPE/tied/no-bias), so the export is a pure tensor name
  remap — verified: merge table reconstructs cl100k exactly (50/50 eval docs,
  and llama.cpp's own token IDs match tiktoken), and ollama loads + runs it.
  Two footguns hit and documented: (a) this ollama build (0.40.7) hits a
  ggml stride-assert on hand-built f16/bf16 GGUFs -> we export f32 or q8_0
  (q4_K_M needs llama.cpp's llama-quantize); (b) tiktoken stores ranks, not
  merges — the merge table must contain EVERY valid split per token, or
  llama.cpp under-merges.

## Status

`[x]` done · `[~]` in progress · `[ ]` not started. Milestones follow Plan.md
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
- [~] M4 · full run — IN PROGRESS since 2026-11-20 ~09:50 (tmux session
      `gpt`, `tail -f run/train.log`), 3815 steps = 2.0B tokens; snapshot at
      step ~950 (~25%): val ppl 168 → 64.6 → 41.6 at steps 300/600/900, curve
      healthy, checkpoint every 300 steps
- [ ] M5 · eval + read the output — after the run: held-out perplexity
      (`eval/perplexity.py`, deterministic eval stream) + 2–3 human-credible
      completions (`eval/sample.py`), limitations written
- [~] M6 · HF repo + Space — deploy bridges verified end-to-end on the
      step-300 checkpoint: HF mirror logits exact, AutoModelForCausalLM +
      AutoTokenizer round-trip; GGUF/ollama path verified (q8_0, 193MB,
      generates in ollama). Remaining: publish the Hub repo and ship a working
      Space (`space/app.py` drafted)
- [~] M7 · instruction tuning (SFT, optional) — scaffolding done: data/chat.py
      (one template), data/sft_prepare.py (dolly-15k: 14,329 train / 494 eval
      examples, 2.34M tokens, masked), train_sft.py (masked loss + short
      schedule, reuses checkpoint/resume), eval/sft_sample.py, chat-template
      support in both exporters, configs/sft.yaml; smoke test proves the mask
      matches a manual assistant-only CE. Remaining: the ~900-step run after
      M4 finishes
