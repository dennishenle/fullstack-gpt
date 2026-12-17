"""Data-pipeline acceptance script (Plan.md §2.3, milestone M1/M2 checks).

Prints:
1. Five random raw passages from the held-out eval.txt, each with a
   text -> ids -> text round-trip check (byte-exact by construction of
   byte-level BPE; this PROVES the tokenizer contract, M0's check).
2. tokens-per-raw-byte over the eval split — the compression number that
   converts raw-GiB into the real token budget.
3. The sharded token totals from data_shards/index.json — the REAL token
   target, not a guess (Plan.md §2.3 acceptance).

Run after `acquire.py` (for 1-2) and `tokenize_shard.py` (for 3).
"""

from __future__ import annotations

import argparse
import json
import pathlib
import random
import sys

import numpy as np

# entry-point bootstrap: running `uv run data/sample.py` puts data/ (not the
# repo root) on sys.path — add the root so `data` imports as a package.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from data import tokenizer as tk


def main() -> None:
    ap = argparse.ArgumentParser(description="Data acceptance report (Plan.md §2.3).")
    ap.add_argument("--raw-dir", default="data_raw")
    ap.add_argument("--shards-dir", default="data_shards")
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    raw_dir, shards_dir = pathlib.Path(args.raw_dir), pathlib.Path(args.shards_dir)
    rng = random.Random(args.seed)

    # ---- 1 + 2: eval passages, round-trips, tokens/byte ------------------- #
    eval_path = raw_dir / "eval.txt"
    if eval_path.exists():
        text = eval_path.read_text(encoding="utf-8")
        docs = [d for d in text.split("\n\n") if d.strip()]
        print(f"eval split: {len(docs)} docs, {len(text.encode())/1e6:.1f} MB raw\n")

        ids = tk.encode(text)
        rt = tk.decode(ids)
        assert rt == text, "EVAL ROUND-TRIP FAILED — tokenizer contract broken"
        print(f"full eval round-trip: OK ({len(ids):,} tokens)")
        print(f"tokens per raw byte: {len(ids) / len(text.encode()):.3f}\n")

        print("5 random passages (truncated to 240 chars) with round-trip:")
        for i, doc in enumerate(rng.sample(docs, 5)):
            doc_ids = tk.encode(doc)
            ok = tk.decode(doc_ids) == doc
            print(f"\n--- passage {i+1} [{len(doc_ids)} tokens, round-trip "
                  f"{'EXACT' if ok else 'FAILED!'}]")
            print(doc[:240].replace("\n", " ") + ("..." if len(doc) > 240 else ""))
    else:
        print(f"(no {eval_path} — run data/acquire.py first)")

    # ---- 3: sharded totals — the real token target ------------------------ #
    index_path = shards_dir / "index.json"
    if index_path.exists():
        index = json.loads(index_path.read_text())
        eval_meta = json.loads((shards_dir / "eval_meta.json").read_text())
        print(f"\nsharded token total: {index['total_tokens']:,} train tokens "
              f"in {len(index['files'])} shards")
        for f in index["files"]:
            print(f"  {f['path']}: {f['n_tokens']:,}")
        print(f"  eval.bin: {eval_meta['n_tokens']:,}")
        print(f"  dtype: {index['dtype']}  vocab: {index['vocab_size']}")

        # spot-check the binaries really load as uint32 and contain in-range IDs
        first = shards_dir / index["files"][0]["path"]
        m = np.memmap(first, dtype=np.dtype(index["dtype"]), mode="r")
        assert m.size == index["files"][0]["n_tokens"], "index/size mismatch"
        assert m.max() < index["vocab_size"], "token ID out of vocab range!"
        assert m.min() >= 0
        print(f"  spot check {first.name}: {m.size:,} uint32 ids, "
              f"max id {m.max()} < vocab — OK")
    else:
        print(f"(no {index_path} — run data/tokenize_shard.py first)")


if __name__ == "__main__":
    main()
