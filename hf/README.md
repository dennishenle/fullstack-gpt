---
license: apache-2.0
language:
- en
base_model: d3n0153/fullstack-gpt
tags:
- gguf
- llama.cpp
- ollama
- text-generation
- from-scratch
---

# fullstack-gpt-chat (GGUF)

A ~176M-parameter GPT built entirely from scratch in pure PyTorch (RoPE,
SwiGLU, RMSNorm, tied LM head, FlashAttention-2 via SDPA), instruction-tuned
on [smol-smoltalk](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk)
(452,637 examples, 1 epoch), exported to GGUF f16.

Trained end-to-end on a single private local GPU (one RTX 5090, no cloud) —
a full-stack hobby project, not a funded model run.

This repo contains a single file: `fullstack-gpt-chat.gguf` (342 MB, f16,
110 tensors, vocab 100,256, context 1024). The training code, data pipeline,
and the transformers-side export live in the project repo (linked below).

**Honest scope:** this is a toy. It produces locally coherent, mostly
grammatical English with shallow world knowledge and frequent topic drift.
It is not a product; it is a full-stack learning artifact — every layer of
the stack (tokenizer, data pipeline, training loop, eval, deploy) was written
from scratch by one person as a learning project.

## Usage

llama.cpp:

```bash
llama-cli -m fullstack-gpt-chat.gguf -sn 1024 -t 8
```

ollama (template must match training — see the project's `scripts/Modelfile.chat`):

```
FROM ./fullstack-gpt-chat.gguf
TEMPLATE """{{- range .Messages }}
{{- if eq .Role "user" }}### Instruction:
{{ .Content }}

### Response:
{{ else if eq .Role "assistant" }}{{ .Content }}<|end|>

{{ end }}
{{- end }}"""
PARAMETER stop "<|end|>"
PARAMETER num_ctx 1024
```

## Training details

- Pretraining: FineWeb-Edu slice (~2B tokens), base checkpoint in the project repo
- SFT: smol-smoltalk, 28,289 steps = 1 epoch over 452,637 examples, ~48 min on one RTX 5090
- GGUF export dtype: f16 (chosen after parity testing vs. real llama.cpp)
- Chat template: `### Instruction:` / `### Response:` with `<|end|>` stop token —
  the training and inference templates must match exactly

## Eval

Base checkpoint (`ckpt_003815`) on 4.21M held-out FineWeb-Edu tokens
(whole split, per-document boundaries honored): **loss 3.1426, perplexity 23.16,
4.534 bits/token**. The SFT checkpoint scores 161.59 ppl on the same
pretraining split — expected, since instruction tuning shifts the distribution
away from raw web text; it is not a chat-quality metric.

Sample quality, honestly: coherent blog-style paragraphs that hold a topic,
format adherence after SFT, and plausible common-knowledge answers ("The
capital of France is Paris…"). Facts break down beyond a sentence — "The
French Revolution began because" wanders into the Paris Agreement, and a
request for three primes returns "2, 3, 4, 5".

## Links

- Code: https://github.com/dennishenle/fullstack-gpt
- Live demo Space: (add once published)

License: Apache-2.0. Training data licenses: FineWeb-Edu (ODC-By),
smol-smoltalk (Apache-2.0).