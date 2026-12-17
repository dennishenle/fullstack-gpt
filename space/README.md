---
title: fullstack-gpt
emoji: 🧱
colorFrom: purple
colorTo: green
sdk: gradio
sdk_version: "6.32.0"
app_file: app.py
pinned: false
---

# fullstack-gpt — a from-scratch GPT, start to finish

One prompt box, one streaming completion. The model behind this Space was
built entirely from scratch (pure PyTorch — RoPE, SwiGLU, RMSNorm, tied
LM head, FlashAttention-2 via SDPA) and trained on a FineWeb-Edu slice on a
single RTX 5090 as a learning project.

**Honest scope:** a ~176M-parameter model on ~2B tokens is a toy. It produces
locally coherent, mostly grammatical English text with shallow world
knowledge and frequent topic drift. It is not a product; it is a full-stack
learning artifact — every layer of the stack (tokenizer wrapper, data
pipeline, training loop, eval, deploy) lives in the linked repo.

Set the `MODEL_ID` env var in the Space settings to the pushed HF repo id
to serve the real weights.
