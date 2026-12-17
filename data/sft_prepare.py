"""Prepare the instruction-tuning dataset into flat token arrays (M7, SFT).

Dataset: HuggingFaceTB/smol-smoltalk (Apache-2.0, ungated, ~460k train +
24k test): the SFT mix behind SmolLM2-135M/360M-Instruct — curated
SPECIFICALLY for sub-1B models (shortened conversations; the
advanced-math / function-calling data a 176M model can't absorb is
removed). It ships its own disjoint train/test split, so there is no
self-carved eval (that was the Dolly era): test-split rows never enter
training by construction.

Rows are `messages` conversations ({role, content}) + `source`. We extract
SINGLE-turn examples — first user message -> instruction, first assistant
-> response, a system message -> the context block (to_example) — because
the `### Instruction / ### Response` template (data/chat.py) is single-turn
and the multi-turn rendering there is inference-side only.

Lineage: the first SFT run used databricks-dolly-15k (15,011 human-written
triples, CC-BY-SA); its artifacts are preserved as run_sft_dolly/ +
data_sft_dolly/ and remain the cross-run prompt yardstick.

Output (data_sft/, gitignored):
  train_ids.bin      uint32, all train examples concatenated
  train_offsets.npy  int64, N+1 boundaries into train_ids
  train_mask.npy     bool, 1 = token is an ASSISTANT target (loss counts here)
  eval_*.{bin,npy}   same for the held-out split
  meta.json          counts, dropped-overlength examples, template id

Why a flat array + offsets instead of per-example files or a JSON dump:
tens of millions of tokens still fit in a few hundred MB, memmap instantly,
and the SFT loop can gather random examples with a single slice per row.
Padding happens per BATCH (to the longest example in that batch), so no
compute is wasted on 1024-token pads of 100-token answers.

Masking (the point of SFT): every token of the PROMPT (headers, instruction,
context) gets mask=0 — the model must not learn to generate fake user turns —
and every token of the RESPONSE plus the `<|end|>` marker gets mask=1, so it
learns both the answer and where to stop.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from data import tokenizer as tk
from data.chat import END_MARKER, encode_example

SMOLTALK = "HuggingFaceTB/smol-smoltalk"


def to_example(row: dict) -> dict | None:
    """One smol-smoltalk row -> {instruction, context, response} for build_arrays.

    Single-turn extraction (the template contract, data/chat.py): the FIRST
    non-empty user message becomes the instruction, the FIRST non-empty
    assistant message the response, a system message the context block (the
    same prompt position Dolly's `context` occupied). A row without a usable
    user or assistant message returns None and is skipped. Later turns are
    deliberately unused — multi-turn rendering would be a chat.py change, and
    a 176M model earns no capacity spending on it over a single exchange.
    """
    user = context = answer = None
    for m in row.get("messages", []):
        content = (m.get("content") or "").strip()
        if not content:
            continue
        role = m.get("role")
        if role == "system" and context is None:
            context = content
        elif role == "user" and user is None:
            user = content
        elif role == "assistant" and answer is None:
            answer = content
    if not user or not answer:
        return None
    return {"instruction": user, "context": context or "", "response": answer}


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
        p_ids, r_ids = encode_example(ex["instruction"], ex.get("context", ""), ex["response"])
        if len(p_ids) + len(r_ids) > max_len:
            dropped += 1
            continue
        ids_parts.append(np.array(p_ids + r_ids, dtype=np.uint32))
        mask_parts.append(np.array([0] * len(p_ids) + [1] * len(r_ids), dtype=bool))
        lengths.append(len(p_ids) + len(r_ids))
    return np.concatenate(ids_parts), np.concatenate(mask_parts), lengths, dropped


def write_split(out: pathlib.Path, name: str, rows: list[dict], max_len: int) -> dict:
    """Raw smol-smoltalk rows -> the three binary files for `name` + stats.

    Normalize first (to_example drops unusable rows), then build_arrays in
    ONE pass so ids / mask / offsets can never drift apart (its contract).
    """
    examples = [e for e in map(to_example, rows) if e is not None]
    skipped = len(rows) - len(examples)
    ids, mask, lengths, dropped = build_arrays(examples, list(range(len(examples))), max_len)
    (out / f"{name}_ids.bin").write_bytes(ids.tobytes())
    offsets = np.zeros(len(lengths) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(lengths)
    np.save(out / f"{name}_offsets.npy", offsets)
    np.save(out / f"{name}_mask.npy", mask)
    stats = {"examples": len(lengths), "tokens": int(ids.size),
             "skipped_invalid": skipped, "dropped_overlength": dropped}
    print(f"{name}: {stats['examples']:,} examples | {stats['tokens']:,} tokens "
          f"({stats['tokens'] / max(stats['examples'], 1):.0f}/example) "
          f"| skipped {skipped} unusable | dropped {dropped} over {max_len}")
    return stats


def load_rows(dataset: str, split: str, limit: int = 0) -> list[dict]:
    """One split of a `messages`-format dataset as plain dict rows (cached)."""
    from datasets import load_dataset

    rows = [dict(r) for r in load_dataset(dataset, split=split)]
    return rows[:limit] if limit else rows


def main() -> None:
    ap = argparse.ArgumentParser(description="smol-smoltalk -> masked SFT token arrays")
    ap.add_argument("--dataset", default=SMOLTALK)
    ap.add_argument("--out-dir", default="data_sft")
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--limit", type=int, default=0, help="use only N examples (debug)")
    args = ap.parse_args()

    out = pathlib.Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # The dataset ships its OWN disjoint train/test split (no self-carved
    # eval, Dolly-era): test-split rows never enter training by construction.
    stats = {}
    sources: Counter[str] = Counter()
    for name, split in (("train", "train"), ("eval", "test")):
        rows = load_rows(args.dataset, split, args.limit)
        if name == "train":
            sources.update(r.get("source", "?") for r in rows)
        stats[name] = write_split(out, name, rows, args.max_len)

    (out / "meta.json").write_text(json.dumps({
        "dataset": args.dataset,
        "template": "### Instruction / ### Response / <|end|>",
        "extraction": "first user message -> instruction, first assistant -> "
                      "response, first system -> context (single turn)",
        "end_marker": END_MARKER,
        "vocab_size": tk.n_vocab(),
        "max_len": args.max_len,
        "splits": stats,
        "sources": dict(sources.most_common()),
    }, indent=2))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
