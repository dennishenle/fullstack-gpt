#!/usr/bin/env bash
# export_gguf.sh — checkpoint -> llama.cpp GGUF -> ollama model, then PROVE the
# GGUF computes what PyTorch computes (eval/gguf_parity.py): tokenizer IDs,
# stop token and logits against real llama.cpp, plus greedy decoding (and,
# for the chat model, the chat template) through ollama if it is running.
#
#   scripts/export_gguf.sh                     # run/latest     -> fullstack-gpt
#   CHAT=1 scripts/export_gguf.sh              # run_sft/latest -> fullstack-gpt-chat
#   QUANT=none scripts/export_gguf.sh x.gguf --dtype f16   # extra flags -> export_gguf.py
#   CKPT=run/ckpt_001800 scripts/export_gguf.sh            # any checkpoint
#
# The export itself is CPU-only and safe to run while training is in
# progress (it never touches the GPU). The parity check pulls in
# llama-cpp-python ad hoc (the first run compiles it — a few minutes);
# CHECK=0 skips it.
set -euo pipefail
cd "$(dirname "$0")/.."

if [ "${CHAT:-0}" = 1 ]; then
    CKPT="${CKPT:-run_sft/latest}"; NAME="${NAME:-fullstack-gpt-chat}"
    DEFAULT_OUT=fullstack-gpt-chat.gguf; MODELFILE=scripts/Modelfile.chat
    CHAT_FLAG=--chat; PARITY_CHAT=--ollama-chat
else
    CKPT="${CKPT:-run/latest}"; NAME="${NAME:-fullstack-gpt}"
    DEFAULT_OUT=fullstack-gpt.gguf; MODELFILE=scripts/Modelfile.fullstack
    CHAT_FLAG=; PARITY_CHAT=
fi
OUT="${1:-$DEFAULT_OUT}"
# q8_0 by default: near-lossless, ~190MB for the 176M model — the right size
# for ollama. QUANT=none for f32 (~710MB), or add --dtype f16 / bf16.
QUANT="${QUANT:-q8_0}"
uv run export_gguf.py --ckpt "$CKPT" --out "$OUT" --quantize "$QUANT" $CHAT_FLAG "${@:2}"

OLLAMA_FLAGS=
if curl -s --max-time 3 http://localhost:11434/api/version >/dev/null; then
    sed "s|^FROM .*|FROM $PWD/$OUT|" "$MODELFILE" > /tmp/Modelfile.fsx
    ollama create "$NAME" -f /tmp/Modelfile.fsx >/dev/null
    OLLAMA_FLAGS="--ollama $NAME $PARITY_CHAT"
else
    echo "(ollama not running on :11434 — llama.cpp parity only, no ollama model created)"
fi

if [ "${CHECK:-1}" = 1 ]; then
    uv run --with llama-cpp-python eval/gguf_parity.py --ckpt "$CKPT" --gguf "$OUT" $OLLAMA_FLAGS
fi
if [ -n "$OLLAMA_FLAGS" ]; then
    echo "try it live:  ollama run $NAME"
fi
