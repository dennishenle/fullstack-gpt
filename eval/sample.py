"""Free-form sampling — the "do I believe this?" check (Plan.md §2.6, M5).

Prints completions for one or more prompts at low + high temperature:
- low temperature (~0.7): the model's best-guess continuations — should look
  locally coherent (grammar, spelling, topical drift) at a well-trained loss.
- high temperature (~1.1): exposes the ceiling — repetition, contradiction,
  topic snaps are EXPECTED at ~150M params; reading these outputs honestly is
  what Plan.md calls "actually read them".

Usage:
  uv run eval/sample.py --ckpt run/latest \
      --prompts "The water cycle is" "In 1492, Columbus" --temps 0.7 1.1
"""

from __future__ import annotations

import argparse
import pathlib
import sys

import torch

# entry-point bootstrap (see eval/perplexity.py for why)
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from data import tokenizer as tk
from eval.perplexity import load_model


def main() -> None:
    ap = argparse.ArgumentParser(description="Sample completions from a checkpoint (Plan.md §2.6).")
    ap.add_argument("--ckpt", default="run/latest")
    ap.add_argument("--prompts", nargs="+", required=True)
    ap.add_argument("--temps", nargs="+", type=float, default=[0.7, 1.1])
    ap.add_argument("--max-tokens", type=int, default=200)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    model = load_model(pathlib.Path(args.ckpt), device)

    for prompt in args.prompts:
        ids = torch.tensor([tk.encode(prompt)], device=device)
        for temp in args.temps:
            out = model.generate(ids, args.max_tokens, temperature=temp, top_k=args.top_k)
            text = tk.decode(out[0].tolist())
            print(f"\n{'='*72}\nprompt : {prompt!r}\ntemp   : {temp}\n{'-'*72}")
            print(text)
            print("=" * 72)


if __name__ == "__main__":
    main()
