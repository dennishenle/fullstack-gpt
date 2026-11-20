"""Prepare an instruction-tuning dataset into flat token arrays (M7, SFT).

Dataset: databricks-dolly-15k (15,011 HUMAN-WRITTEN instruction/context/
response triples, CC-BY-SA, public, no auth). Chosen over alpaca (which is
model-generated and no longer ships a plain JSON) because human-written
targets matter more than volume for a toy SFT: the model should learn human
answer style, not another model's quirks.

Carve a deterministic eval split (seed 1337) BEFORE tokenizing anything else
so eval examples never enter training — same discipline as the pretraining
eval carve-out (Plan §2.3).

Output (data_sft/, gitignored):
  train_ids.bin      uint32, all train examples concatenated
  train_offsets.npy  int64, N+1 boundaries into train_ids
  train_mask.npy     bool, 1 = token is an ASSISTANT target (loss counts here)
  eval_*.{bin,npy}   same for the held-out split
  meta.json          counts, dropped-overlength examples, template id

Why a flat array + offsets instead of per-example files or a JSON dump:
~15M tokens fits in 60 MB, memmaps instantly, and the SFT loop can gather
random examples with a single slice per row. Padding happens per BATCH (to
the longest example in that batch), so no compute is wasted on 1024-token
pads of 100-token answers.

Masking (the point of SFT): every token of the PROMPT (headers, instruction,
context) gets mask=0 — the model must not learn to generate fake user turns —
and every token of the RESPONSE plus the `<|end|>` marker gets mask=1, so it
learns both the answer and where to stop.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import random
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from data import tokenizer as tk
from data.chat import END_MARKER, build_prompt

REPO = "databricks/databricks-dolly-15k"
REPO_FILE = "databricks-dolly-15k.jsonl"


def build_arrays(raw: list[dict], indices: list[int], max_len: int
                 ) -> tuple[np.ndarray, np.ndarray, list[int], int]:
    """Tokenize the selected examples -> (flat ids, flat mask, lengths, dropped).

    One pass, no re-encoding: ids/mask/length are produced together so the
    offsets can never drift from the token stream.
    """
    ids_parts: list[np.ndarray] = []
    mask_parts: list[np.ndarray] = []
    lengths: list[int] = []
    dropped = 0
    for i in indices:
        ex = raw[i]
        prompt = build_prompt(ex["instruction"], ex.get("context", ""))
        response = ex["response"].strip() + END_MARKER
        p_ids, r_ids = tk.encode(prompt), tk.encode(response)
        if len(p_ids) + len(r_ids) > max_len:
            dropped += 1
            continue
        ids_parts.append(np.array(p_ids + r_ids, dtype=np.uint32))
        mask_parts.append(np.array([0] * len(p_ids) + [1] * len(r_ids), dtype=bool))
        lengths.append(len(p_ids) + len(r_ids))
    return np.concatenate(ids_parts), np.concatenate(mask_parts), lengths, dropped


def main() -> None:
    ap = argparse.ArgumentParser(description="dolly-15k -> masked SFT token arrays")
    ap.add_argument("--out-dir", default="data_sft")
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--eval-size", type=int, default=500)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--limit", type=int, default=0, help="use only N examples (debug)")
    args = ap.parse_args()

    out = pathlib.Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # ---- 1. download (cached by huggingface_hub) --------------------------- #
    from huggingface_hub import hf_hub_download

    path = pathlib.Path(hf_hub_download(REPO, REPO_FILE, repo_type="dataset"))
    raw = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if args.limit:
        raw = raw[: args.limit]
    print(f"dolly-15k: {len(raw)} examples")

    # ---- 2. deterministic eval carve-out BEFORE formatting ----------------- #
    rng = random.Random(args.seed)
    order = list(range(len(raw)))
    rng.shuffle(order)
    splits = {"eval": order[: args.eval_size], "train": order[args.eval_size :]}

    for name, indices in splits.items():
        ids, mask, lengths, dropped = build_arrays(raw, indices, args.max_len)
        (out / f"{name}_ids.bin").write_bytes(ids.tobytes())
        offsets = np.zeros(len(lengths) + 1, dtype=np.int64)
        offsets[1:] = np.cumsum(lengths)
        np.save(out / f"{name}_offsets.npy", offsets)
        np.save(out / f"{name}_mask.npy", mask)
        print(f"{name}: {len(lengths)} examples, {len(ids):,} tokens "
              f"({len(ids)/max(len(lengths),1):.0f}/example), "
              f"dropped {dropped} over {args.max_len}")

    (out / "meta.json").write_text(json.dumps({
        "dataset": "databricks/databricks-dolly-15k",
        "template": "### Instruction / ### Response / <|end|>",
        "end_marker": END_MARKER,
        "vocab_size": tk.n_vocab(),
        "max_len": args.max_len,
        "eval_size": args.eval_size,
        "seed": args.seed,
    }, indent=2))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
