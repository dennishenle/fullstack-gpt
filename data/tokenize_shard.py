"""Tokenize raw text into memory-mapped uint32 .bin shards + index.json
(Plan.md §2.3 step 3, milestone M2).

Why binary shards (Plan.md §2.3): training samples random windows over a token
stream; np.memmap pages in only the touched 4 KiB, so host RAM stays flat
while reads stay disk/page-cache fast. No .npy-in-RAM.

Why uint32 and NOT uint16 (the classic footgun here): cl100k_base IDs run to
100,255, which overflows uint16's 65,535. Doubling the file size (2B tokens ->
~8 GB) is the price of correctness; mmap makes it irrelevant to RAM.

Parallelism: documents are encoded in a multiprocessing pool (16 cores here;
Plan.md §2.3 sets the spirit via HF_DATASETS_NUM_PROC=16). Each worker builds
its own tiktoken encoder once (initializer) — the trie is ~MBs and must not
be pickled per task.

Doc boundaries: acquire.py wrote a docs.jsonl sidecar per part; we encode
whole documents — each INCLUDING the blank line acquire.py ended it with —
and append doc_separator_ids() after each, so a document is never split
mid-token and every boundary reads `…<last token>\\n\\n` + `\\n\\n`. eval.txt is
tokenized exactly the same way into eval.bin + eval_meta.json, so the eval
stream has the distribution training sees.

  uv run data/tokenize_shard.py              # eval + train shards
  uv run data/tokenize_shard.py --eval-only  # re-tokenize just eval.bin
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import pathlib
import sys

import numpy as np

# entry-point bootstrap: running `uv run data/tokenize_shard.py` puts data/
# (not the repo root) on sys.path — add the root so `data.tokenizer` imports.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

# Pool workers import the tokenizer fresh in their own process; _worker_init
# adds the same root path there.
_ENC = None  # per-process tiktoken encoder (set in _worker_init)


def _worker_init() -> None:
    """Pool initializer: build the tiktoken encoder once per worker process."""
    global _ENC
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
    from data import tokenizer as tk

    _ENC = tk


def _encode_doc(text: str) -> list[int]:
    """Worker task: one document -> its token IDs + separator. Returns ints,
    not arrays: pickling a small list is cheaper than pickling numpy boxes."""
    return _ENC.encode(text) + _ENC.doc_separator_ids()


def _iter_docs(part_path: pathlib.Path):
    """Yield (start, end) byte ranges of each document in a train part, using
    the sidecar offsets written by acquire.py (train-XXX.docs.jsonl; the
    end-of-file closes the last range)."""
    offsets = json.loads(
        (part_path.parent / (part_path.stem + ".docs.jsonl")).read_text()
    )
    size = part_path.stat().st_size
    bounds = offsets + [size]
    for start, end in zip(bounds, bounds[1:]):
        yield part_path, start, end


def _read_docs(part_path: pathlib.Path) -> list[str]:
    """All documents of a part (or eval.txt), using its docs.jsonl sidecar."""
    docs = []
    with open(part_path, "rb") as f:
        for _, start, end in _iter_docs(part_path):
            f.seek(start)
            docs.append(f.read(end - start).decode("utf-8"))
    return docs


def tokenize_parts(raw_dir: pathlib.Path, out_dir: pathlib.Path, workers: int) -> dict:
    """Tokenize all train-*.txt parts into train shards; returns index data."""
    from data import tokenizer as tk  # parent process encoder (for the separator + counts)

    parts = sorted(raw_dir.glob("train-*.txt"))
    if not parts:
        sys.exit(f"no train-*.txt parts in {raw_dir} — run data/acquire.py first")

    files_meta, total_tokens = [], 0

    with mp.Pool(workers, initializer=_worker_init) as pool:
        for pi, part_path in enumerate(parts):
            doc_texts = _read_docs(part_path)
            # imap keeps order = stream order, chunksize amortizes IPC overhead
            ids_iter = pool.imap(_encode_doc, doc_texts, chunksize=256)

            shard_name = f"train-{pi:03d}.bin"
            shard_path = out_dir / shard_name
            n = 0
            with open(shard_path, "wb") as sf:
                for ids in ids_iter:
                    arr = np.array(ids, dtype=np.uint32)
                    sf.write(arr.tobytes())
                    n += len(ids)
                    if n % 50_000_000 < len(ids):  # progress line every ~50M tokens
                        print(f"  {shard_name}: {n/1e6:.0f}M tokens", flush=True)
            if n == 0:
                shard_path.unlink()
                continue
            files_meta.append({"path": shard_name, "n_tokens": n})
            total_tokens += n
            print(f"{shard_name}: {n/1e6:.1f}M tokens", flush=True)

    return {
        "files": files_meta,
        "total_tokens": total_tokens,
        "vocab_size": tk.n_vocab(),
        "dtype": "uint32",
        "separator_ids": tk.doc_separator_ids(),
    }


def tokenize_eval(raw_dir: pathlib.Path, out_dir: pathlib.Path) -> dict:
    """Tokenize eval.txt -> eval.bin + eval_meta.json with the train shards'
    exact per-document encoding (sequential: the eval set is tiny and
    determinism matters more than throughput here).

    Doc boundaries come from the eval.docs.jsonl sidecar. data_raw/ written
    before acquire.py produced one falls back to splitting on blank lines and
    restoring each doc's trailing one — exact except for docs that contain a
    blank line themselves (those get an extra separator)."""
    from data import tokenizer as tk

    src = raw_dir / "eval.txt"
    if not src.exists():
        sys.exit(f"{src} missing — run data/acquire.py first")
    if (raw_dir / "eval.docs.jsonl").exists():
        docs, bounds = _read_docs(src), "sidecar"
    else:
        docs = [d + "\n\n" for d in src.read_text(encoding="utf-8").split("\n\n") if d.strip()]
        bounds = "blank-line split (no eval.docs.jsonl)"
    sep = tk.doc_separator_ids()
    ids = [i for doc in docs for i in tk.encode(doc) + sep]
    arr = np.array(ids, dtype=np.uint32)
    (out_dir / "eval.bin").write_bytes(arr.tobytes())
    meta = {"n_tokens": int(arr.size), "dtype": "uint32", "n_docs": len(docs),
            "doc_bounds": bounds}
    (out_dir / "eval_meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description="Tokenize raw text to uint32 shards (Plan.md §2.3).")
    ap.add_argument("--raw-dir", default="data_raw")
    ap.add_argument("--out-dir", default="data_shards")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--eval-only", action="store_true",
                    help="re-tokenize eval.bin only (train shards untouched)")
    args = ap.parse_args()

    raw_dir, out_dir = pathlib.Path(args.raw_dir), pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("tokenizing eval split ...")
    eval_meta = tokenize_eval(raw_dir, out_dir)
    print(f"eval: {eval_meta['n_tokens']/1e6:.2f}M tokens, {eval_meta['n_docs']} docs "
          f"({eval_meta['doc_bounds']})")
    if args.eval_only:
        return

    print("tokenizing train parts ...")
    index = tokenize_parts(raw_dir, out_dir, args.workers)
    (out_dir / "index.json").write_text(json.dumps(index, indent=2))

    print(
        f"done. train tokens: {index['total_tokens']:,}  "
        f"eval tokens: {eval_meta['n_tokens']:,}  "
        f"(index.json + eval_meta.json written to {out_dir})"
    )


if __name__ == "__main__":
    main()
