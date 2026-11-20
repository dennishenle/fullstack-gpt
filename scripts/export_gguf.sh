#!/usr/bin/env bash
# export_gguf.sh — checkpoint -> llama.cpp GGUF, then (if ollama is running)
# create the model and VERIFY tokenizer equivalence end-to-end.
#
# The export itself is CPU-only and safe to run while training is in
# progress (it never touches the GPU).
set -euo pipefail
cd "$(dirname "$0")/.."

OUT="${1:-fullstack-gpt.gguf}"
# q8_0 by default: near-lossless, ~190MB for the 176M model — the right size
# for ollama. Override with QUANT=none for plain f32 (~710MB) or pass extra
# exporter flags after the output name (they go straight to export_gguf.py).
QUANT="${QUANT:-q8_0}"
uv run export_gguf.py --ckpt run/latest --out "$OUT" --quantize "$QUANT" "${@:2}"

# End-to-end smoke through ollama's own runner (llama.cpp engine): create the
# model and generate. NOTE: this ollama build has no /api/tokenize endpoint,
# so exact tokenizer-ID equivalence is covered by export_gguf.py's in-script
# reference-BPE check (50 eval docs vs tiktoken); what we verify HERE is that
# ollama loads the GGUF (arch + tensor names + hyperparams accepted) and
# actually runs inference on it. Output text from a mid-training checkpoint is
# expected to be babble — the point is "it runs", not "it's smart".
if curl -s --max-time 3 http://localhost:11434/api/version >/dev/null; then
    sed "s|^FROM .*|FROM $PWD/$OUT|" scripts/Modelfile.fullstack > /tmp/Modelfile.fsx
    ollama create fullstack-gpt -f /tmp/Modelfile.fsx >/dev/null
    uv run python - <<'EOF'
import json, urllib.request
req = urllib.request.Request(
    "http://localhost:11434/api/generate",
    data=json.dumps({"model": "fullstack-gpt",
                     "prompt": "The water cycle is",
                     "stream": False, "options": {"num_predict": 24}}).encode(),
    headers={"Content-Type": "application/json"})
resp = json.load(urllib.request.urlopen(req, timeout=300))
if "error" in resp:
    raise SystemExit(f"ollama runner error: {resp['error']}")
print(f"ollama loaded the GGUF and generated:\n  {resp['response']!r}")
EOF
    echo "try it live:  ollama run fullstack-gpt 'The water cycle is'"
else
    echo "(ollama not running on :11434 — skipped the end-to-end check)"
fi
