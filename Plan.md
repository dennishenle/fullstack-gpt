---
tags: [project, ml, llm, gpt, fullstack, huggingface]
status: planned
started: 2026-11-18
gpu: RTX 5090 (32GB)
budget: <= 1 day
---

# Full-Stack GPT — From Scratch, One Dataset, One Day

**Goal:** Build a decoder-only GPT end-to-end — tokenizer → data pipeline → model → training → eval → Hugging Face deploy — as a learning project. Small enough to finish in **≤ 1 day** on the local 5090, deployable to the Hub. Not SaaS, not a research run: the deliverable is **understanding the whole stack** plus a real, loadable model.

**Locked decisions (Dennis, 2026-11-18):**
- Tokenizer: **tiktoken** (Python lib) — **no training a tokenizer**. Default encoding `cl100k_base` (GPT-4 family, 100,256 vocab).
- One dataset: **FineWeb-Edu** (one curated corpus; LLM-rubric-filtered, education-tilted → small model reads better than raw CommonCrawl).
- Scale: **smaller than "Sprint"** — must finish in **≤ 1 day**, including data prep + eval + buffer.
- Python env: **`uv`** (venv on Python 3.12; `uv.lock` = reproducibility pin).
- **Code documentation:** every module well-commented — docstrings on all classes/functions explaining *what* and *why* (the math/rationale behind RoPE, SwiGLU, weight tying, etc.), plus section comments in the training loop. Standard: readable 6 months later or by a third party without a tour. This is a learning project — readable code is a deliverable, not polish.
- Training: **headless on the gaming PC** (local 5090), not cloud.

> **Why "smaller than Sprint" is the right call for edu:** the code path is *identical* to a 300M model — only `n_layers`, `d_model`, and the token target change. Finishing end-to-end and *reading the weights on the Hub* teaches far more than dying mid-run on a bigger one. Ship first, scale later.

---

## 1. Target model & compute budget

**Default config (~100–165M params, decoder-only GPT):**

| Parameter | Value | Note |
|---|---|---|
| Architecture | 12-layer decoder, d_model 768, 12 heads (head 64), ffn 2560, block 1024 | ~165M. **Safe variant:** 10 layers → ~135M if bench is slow. |
| LM head | **weight-tied** to embeddings | saves memory, standard for this size |
| Norms | RMSNorm (pre-norm) | modern default |
| Pos enc | **RoPE** | the right one to learn |
| MLP | **SwiGLU** | beats ReLU, one-line change |
| dtype | **bf16** (autocast) + FP32 master weights | stable on 5090 |
| Kernel path | **Flash Attention 2** + fused AdamW | the throughput we need |
| Optimizer | AdamW, β 0.9/0.95, weight_decay 0.1, grad clip 1.0 | |
| LR | ~5e-4, warmup 500 steps, **cosine** decay → 1e-6 | |
| Effective batch | ~512 sequences × 1024 = ~524k tokens/step (micro-batch × grad-accum) | fits 32GB easily |
| Training tokens | **2–3B tokens** | Chinchilla for ~120M is ~2.5B; we're in range. |
| Est. GPU time | **~12–18 h** at 20–40k tok/s | **measured via a 30-step bench before committing** |

**The one-day guarantee is enforced, not assumed:** before the long run we execute a 30-step benchmark step on this GPU, read real tok/s and VRAM, and *then* set `training_tokens` so the projected wall time is **≤ ~18 h** (leaving headroom for data prep, evals, and at least one restart). If the bench is below target, we drop `n_layers` to 10 or reduce the token target — the config is the only lever.

**Headless reality check (this box):**
- Omarchy here is **not headless-boot-configured**; cold boot is ~10.5 min and the machine is a gaming PC that sleeps/hibernates. Plan for this:
  - Launch under a **systemd unit or `tmux` + nohup** so it survives shell exit and can be re-attached;
  - **Checkpoint/resume every ~300 steps and on each epoch** → a sleep/hibernate or reboot means we pick up, not restart from zero;
  - Disable screen blank / suspend *for the run window* (or `systemd-inhibit` + `caffeinate`-style hold) so an overnight headless run doesn't get killed by a power-saving wake-from-suspend.
  - The run is CPU-side-light (data is prefetched); the 5090 is doing the work. If the box must sleep, the resume path is the safety net.

---

## 2. The full stack — in order

### 2.1 Environment — **`uv`** (Dennis's choice)
- `uv` 0.12.18 is already installed on the box. Everything goes through it:
  - `uv venv --python 3.12` → `fullstack-gpt/.venv` (**pin Python 3.12, not the system 3.14** — `torch`/`flash-attn` wheels are battle-tested on 3.12; this also isolates us from the system interpreter).
  - `uv add torch transformers datasets tiktoken tokenizers flash-attn safetensors tensorboard gradio` — `uv` resolves + writes `pyproject.toml` and a **`uv.lock`**; that lock file *is* our reproducibility pin (no hand-maintained `requirements.txt`).
  - `uv run python …` / `uv run train.py` etc. for every entry point — scripts never assume a pre-activated venv.
  - `uv sync` (from `uv.lock`) is the one-command restore of the whole environment — the setup step for any fresh machine or Space builder.
- `nvidia-smi` + `uv run python -c "import torch; print(torch.cuda.is_available())"` sanity before anything else.

### 2.2 Tokenizer — **tiktoken, no training**
- Use `tiktoken.get_encoding("cl100k_base")`.
- **Two thin helpers** wrap it: `encode(text) -> list[int]` and `decode(ids) -> str`. Everything downstream speaks in token IDs.
- **Flag (deploy concern):** `cl100k_base` is a tiktoken BPE, not a sentencepiece tokenizer — Hugging Face's `AutoTokenizer` won't load it natively. Options for the Hub story (decide at deploy stage, recommend **A**):
  - **A)** Ship the model with a **small custom `PreTrainedTokenizer` wrapper** that delegates encode/decode to tiktoken — works in a Gradio Space + `transformers` pipeline with a custom `modeling_*.py`.
  - **B)** Pre-tokenize to IDs and ship a **minimal ID-level tokenizer** (pure encode/decode, no special-token fiddling) — simplest, fully deterministic, best fit for a small educational model.
  - Training is unaffected either way — we tokenize offline into shards.

### 2.3 Data pipeline — FineWeb-Edu
1. **Acquire a slice** (not the whole corpus): stream `HuggingFace datasets` or pull specific parquet shards; target **~6–15 GB** of raw English text (≈ 2–3B tokens at this tokenizer). `HF_DATASETS_NUM_PROC=16` (we have 16 cores) for tokenization.
2. **Carve the eval split *before* tokenizing** → a fixed **~20MB raw-text held-out set** (deterministic seed), never used in training. This is what our perplexity/eval runs read.
3. **Tokenize + shard** into fast **memory-mapped binary `.bin`** files (token IDs as uint16/uint32), plus a metadata index (file list, token counts). No `.npy`-in-RAM — mmap keeps host memory flat on 60 GB RAM.
4. **DataLoader:** mmap → random-access batches of `block_size` token runs; a simple drop-last sampler. No shuffle across files needed if we have enough files — sample shards randomly, sequence within.
5. **Collator** returns `(input_ids, targets)` where `targets = input_ids rolled by 1`.

**Acceptance:** a `sample.py` that prints 5 random raw passages + their token/anti-token round-trips, and reports **tokens per raw byte** + **sharded token total** (this is our real token target, not a guess).

### 2.4 Model — modern decoder-only GPT (pure PyTorch)
- Stack: **tied embedding → N × (RMSNorm → RoPE-Attention → RMSNorm → SwiGLU-FFN) → RMSNorm → LM head (tied)**.
- RoPE (rotary) for position; causal mask via **Flash Attention 2**.
- SwiGLU MLP with the ~4/3 dimension trick.
- Config-driven (one `config.yaml` → `ModelConfig` dataclass). **No** Keras, no `nanogpt`-copy-without-reading: this *is* the learning surface.
- `model.config` exported so it maps 1:1 to a HF-style config at deploy.

### 2.5 Training loop
- bf16 autocast + FP32 master weights; **fused AdamW**.
- **Gradient checkpointing** on (VRAM headroom → can push micro-batch up; keep effective batch fixed).
- **Cosine LR** with warmup; **weight decay**; **grad clip 1.0**.
- **Checkpoint/resume:** save `state_dict` + optimizer + step + config (safetensors). Resume restores step + LR schedule exactly.
- **Logging:** TensorBoard (loss, lr, tok/s, grad norm) + a one-line-per-50-steps stdout you can `tail -f` from `tmux`.
- **Loss target:** held-out validation loss evaluated every N steps on the fixed eval split.

**Acceptance:** a 30-step **smoke run** that (a) runs without OOM, (b) reports stable decreasing loss + real tok/s, and (c) produces a checkpoint that **resumes byte-for-byte** (same next-step loss given the same data order). Only then launch the full run.

### 2.6 Eval (prove it's not just "loss went down")
1. **Perplexity** on the fixed held-out split (the headline number → model card).
2. **Manual sampling:** 5–10 free-form completions at low + high temperature — *actually read them*. This is the "do I believe this" check.
3. **(optional, short) 0-shot:** HumanEval (a few items) or a small commonsense set — only if there's spare time in the window; treat as a bonus, not a gate.

**Acceptance:** a one-paragraph "what can it do / can't do yet" note, backed by the perplexity + 2–3 real prompt→completion pairs. This becomes the model-card body.

### 2.7 Deploy — Hugging Face (later, but designed for now)
1. **Repo:** `user/fullstack-gpt-<size>` on HF.
2. **Artifacts:** `config.json` (HF-style), `model.safetensors` (from our checkpoint), `tokenizer.json` **or** the custom tokenizer wrapper per §2.2 A/B.
3. **Goal:** `AutoModelForCausalLM.from_pretrained(...)` loads it (via the custom modeling file), so the Space works with standard `transformers` + `gradio`.
4. **Model card (`README.md`):** what it is, the **exact recipe** (config, dataset slice, tokens, tok/s, GPU, time), the eval perplexity + sample completions, limitations, and a note that it's an educational from-scratch build. This is what makes it *respectable* on the Hub.
5. **Gradio Space:** a single "prompt → streaming completion" box. Keep it to one clear thing.
6. **Verify in the Space itself** (not just locally) that load + generate work, then report the Space URL.

---

## 3. Repo layout (to scaffold later)

```
fullstack-gpt/
  pyproject.toml  uv.lock        # uv-managed env (pin Python 3.12); lock file = reproducibility
  configs/train.yaml            # the ONE knob-turning file (n_layers, d_model, tokens, lr, batch)
  data/{sample.py, acquire.py, tokenize_shard.py}
  model/{config.py, layers.py (rope, rmsnorm, swiglu), gpt.py}
  train.py                      # loop + checkpoint/resume + tensorboard
  eval/{perplexity.py, sample.py}
  hf/{modeling_fullstack_gpt.py, tokenizer_wrapper.py, config.py}   # deploy bridge
  space/{app.py, README.md}     # Gradio + model card
  scripts/{uv_setup.sh, acquire_data.sh, tokenize.sh, bench.sh, train.sh, resume.sh, e2e_smoke.sh}
  run/                          # checkpoints, tensorboard logs (gitignored)
  data_shards/                  # .bin + index (gitignored)
```

---

## 4. Milestones (each has a "done = yes" check)

| # | Milestone | Done looks like |
|---|---|---|
| M0 | uv venv (Py3.12) + CUDA + tiktoken round-trip | `nvidia-smi` green, `uv run python -c "import torch; print(torch.cuda.is_available())"` → True, 5 text→id→text round-trips exact |
| M1 | FineWeb-Edu slice + eval carve-out | `~10GB` raw downloaded, `tokens/byte` + total-token count reported |
| M2 | Tokenized shards (mmap) + DataLoader | 5 shards on disk, one batch yields `(input, targets)` correctly rolled |
| M3 | Model forward + 30-step smoke | no OOM, loss decreasing, real tok/s measured, **resume is byte-for-byte** |
| M4 | Full run (≤ ~18 h headless) | held-out perplexity reported, TB shows clean curves |
| M5 | Eval + read the output | perplexity + 2–3 human-credible completions, limitations written |
| M6 | HF repo + working Space | `AutoModelForCausalLM` loads it, Space URLs and streams a completion |
| **Docs** | *(cross-cutting, verified at M6)* | **every module has docstrings (what + why); RoPE/SwiGLU/weight-tying math explained in comments; `train.py` section-commented** — pass test: a fresh reader can follow `gpt.py` top-to-bottom without a tour |

---

## 5. Risks & how we beat them
- **One-day overrun** → enforce via the M3 bench before committing; `configs/train.yaml` is the single lever (layers / token target). Never start the long run unbenchmarked.
- **Sleep/hibernate mid-run (gaming PC)** → checkpoint/resume every ~300 steps + a suspend-inhibit for the run window; re-attach via `tmux`.
- **VRAM/throughput lower than assumed** → grad checkpointing + bf16 + FA2 first; drop `n_layers` 12→10; shrink token target. All config-only.
- **tiktoken ≠ HF tokenizer at deploy** → pre-empted in §2.2; ship a wrapper or a minimal ID tokenizer. Training unaffected.
- **FineWeb-Edu slice is "wrong" text** → education-tilted is a *feature* here (small model reads better); if the slice skews, we swap shards — pipeline is dataset-agnostic.
- **Reproducibility** → `uv`-managed venv on **Python 3.12**, **`uv.lock`** committed, seeded eval split, config committed. Restore is `uv sync`; re-run should be byte-for-byte resumable.

---

## 6. Out of scope (deliberately, this round)
- No RL/DPO/SFT, no multi-GPU/distributed, no MoE, no long context (>1024), no vision/speech.
- Not production SFT on domain data. The point is the **full stack** end-to-end, small and honest.
- (Later, optional) scale-up to 300M–700M, or a Distillation ablation card — see the idea set, not this note.

---

## 7. Open decisions (ask before implementation)
1. Confirm **default vs safe config** (12-layer ~165M vs 10-layer ~135M) — I'll pick based on the M3 bench unless you object.
2. **tiktoken deploy approach**: A (HF tokenizer wrapper) vs B (minimal ID tokenizer) — default **A** for a cleaner Hub story, **B** for simplicity.
3. **Token target**: 2B (safe, fastest) vs 3B (a little more depth) — default **2B** to respect the one-day cap.
