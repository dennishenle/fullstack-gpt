#!/usr/bin/env bash
# export_gguf.sh — checkpoint -> llama.cpp GGUF -> ollama model, then PROVE the
# GGUF computes what PyTorch computes (eval/gguf_parity.py): tokenizer IDs,
# stop token and logits against real llama.cpp, plus greedy decoding (and,
# for the chat model, the chat template) through ollama if it is running.
#
#   scripts/export_gguf.sh                     # run/latest     -> fullstack-gpt (f16)
#   CHAT=1 scripts/export_gguf.sh              # run_sft/latest -> fullstack-gpt-chat (f16)
#   QUANT=q8_0 scripts/export_gguf.sh          # ~190MB, but LOSSY for chat (see below)
#   QUANT=none DTYPE=f32 scripts/export_gguf.sh x.gguf     # exact, ~710MB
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
    PARITY_CHAT=--ollama-chat
else
    CKPT="${CKPT:-run/latest}"; NAME="${NAME:-fullstack-gpt}"
    DEFAULT_OUT=fullstack-gpt.gguf; MODELFILE=scripts/Modelfile.fullstack
    PARITY_CHAT=
fi
OUT="${1:-$DEFAULT_OUT}"
# f16 by default (2026-11-24): q8_0 is NOT safe for the SFT chat model. Measured
# against real llama.cpp: f32 1.6e-5, f16 6.0e-3, q8_0 2.4e-1 logit error
# (tol 5e-2) — SFT leaves the network sensitive to weight perturbation, and
# 3.6% of top tokens change under q8_0. The BASE model still passes q8_0
# (1.8e-2), so QUANT=q8_0 remains available (~190MB) for it. f16 is ~350MB.
QUANT="${QUANT:-none}"
EXPORT_ARGS=(--ckpt "$CKPT" --out "$OUT" --quantize "$QUANT")
if [ "$QUANT" = none ]; then
    EXPORT_ARGS+=(--dtype "${DTYPE:-f16}")
fi
if [ "${CHAT:-0}" = 1 ]; then
    EXPORT_ARGS+=(--chat)
fi
uv run export_gguf.py "${EXPORT_ARGS[@]}" "${@:2}"

TMP_MODELFILE=""
trap 'rm -f "${TMP_MODELFILE:-}"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

OLLAMA_ARGS=()
if curl -s --max-time 3 http://localhost:11434/api/version >/dev/null; then
    TMP_MODELFILE="$(mktemp)"
    case "$OUT" in /*) OUT_ABS="$OUT" ;; *) OUT_ABS="$PWD/$OUT" ;; esac
    awk -v p="$OUT_ABS" '/^FROM / {print "FROM " p; next} {print}' "$MODELFILE" > "$TMP_MODELFILE"
    ollama create "$NAME" -f "$TMP_MODELFILE" >/dev/null
    OLLAMA_ARGS=(--ollama "$NAME")
    if [ -n "$PARITY_CHAT" ]; then
        OLLAMA_ARGS+=("$PARITY_CHAT")
    fi
else
    echo "(ollama not running on :11434 — llama.cpp parity only, no ollama model created)"
fi

if [ "${CHECK:-1}" = 1 ]; then
    uv run --with llama-cpp-python eval/gguf_parity.py --ckpt "$CKPT" --gguf "$OUT" ${OLLAMA_ARGS[@]+"${OLLAMA_ARGS[@]}"}
fi
if [ "${#OLLAMA_ARGS[@]}" -gt 0 ]; then
    echo "try it live:  ollama run $NAME"
fi
