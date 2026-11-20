"""Chat-style sampling from an SFT checkpoint — the "does it follow the
template" check (M7 counterpart of eval/sample.py).

Formats prompts with data/chat.py's template (the SAME one used in training),
generates, and cuts at the <|end|> stop marker. Read the outputs honestly:
a 176M model after SFT should produce format-correct, locally-coherent,
mostly-wrong-in-substance answers.

Usage:
  uv run eval/sft_sample.py --ckpt run_sft/latest \
      --prompts "Name three prime numbers." "Explain photosynthesis in one sentence."
"""

from __future__ import annotations

import argparse
import pathlib
import sys

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from data import tokenizer as tk
from data.chat import END_MARKER, build_chat_prompt
from eval.perplexity import load_model


def main() -> None:
    ap = argparse.ArgumentParser(description="chat sampling from an SFT checkpoint")
    ap.add_argument("--ckpt", default="run_sft/latest")
    ap.add_argument("--prompts", nargs="+", required=True)
    ap.add_argument("--temps", nargs="+", type=float, default=[0.7])
    ap.add_argument("--max-tokens", type=int, default=200)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    model = load_model(pathlib.Path(args.ckpt), device)

    for prompt in args.prompts:
        text_in = build_chat_prompt(prompt)
        ids = torch.tensor([tk.encode(text_in)], device=device)
        for temp in args.temps:
            out = model.generate(ids, args.max_tokens, temperature=temp, top_k=args.top_k)
            reply = tk.decode(out[0].tolist())[len(text_in):]
            # stop at the trained marker (the model learned to emit it; if it
            # rambles past it, that IS the honest result — don't hide it)
            reply = reply.split(END_MARKER)[0]
            print(f"\n{'='*72}\n> {prompt}\n{'-'*72}\n{reply.strip()}\n{'='*72}")


if __name__ == "__main__":
    main()
