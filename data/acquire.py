"""Download a FineWeb-Edu slice and carve the eval split BEFORE tokenizing
(Plan.md §2.3 step 1-2, milestone M1).

What this does:
- Pulls parquet shards from the PUBLIC HuggingFaceFW/fineweb-edu repo, by
  default from the recent `CC-MAIN-2024-10` crawl snapshot, until
  ~--target-gb of raw text is reached. Same corpus as Plan.md calls for:
  LLM-rubric-filtered, education-tilted web text ("small model reads better
  than raw CommonCrawl").
- Writes plain-text train parts (~1 GiB each) plus a per-part doc-offset
  sidecar (train-XXX.docs.jsonl) so tokenize_shard.py can encode
  DOCUMENT-by-DOCUMENT exactly, never splitting a doc across a boundary.
- Carves data_raw/eval.txt (~20 MiB) from the FIRST documents of the FIRST
  parquet file. Deterministic by construction: the repo file list is sorted
  and fixed, so the same --target-gb always yields the same eval set, and
  eval docs are REMOVED from the train parts so they can never leak into
  training (Plan.md §2.3: "never used in training").

Why NOT the `sample-10BT` subset (2026-11-20 correction): that subset lives
in the SEPARATE repo `HuggingFaceFW/fineweb-edu-sample`, which is GATED
(requires an HF login and accepting its terms on the website) — the main
repo has no data/sample-10BT/ directory at all. The CC-MAIN snapshots in
the main repo are the same edu-filtered data, just organized by crawl; a
recent snapshot is equivalent for our purposes. If you prefer sample-10BT:
accept the terms at https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu-sample
and point --repo/--subset at it.

Output layout (data_raw/, gitignored):
  train-000.txt, train-000.docs.jsonl   (docs joined by "\\n\\n")
  train-001.txt, ...
  eval.txt, eval.docs.jsonl              (held-out; tokenized separately)
  acquire_report.json                    (files, bytes, doc counts)

Why direct parquet download (hub + pyarrow) instead of `datasets.load_dataset`:
fetching the shards one by one is resumable, needs no streaming iterator, and
keeps acquisition independent of the `datasets` library's cache layout.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

# entry-point bootstrap: running `uv run data/acquire.py` puts data/ (not
# the repo root) on sys.path — add the root so later `data` imports work.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from huggingface_hub import hf_hub_download, list_repo_files
import pyarrow.parquet as pq

REPO_ID = "HuggingFaceFW/fineweb-edu"
# Default snapshot: recent crawl, public, 50 shards x ~1.9 GB — the same
# edu-filtered text Plan.md wants (see module docstring for the sample-10BT
# story). Any CC-MAIN-* directory in the repo works via --subset.
DEFAULT_SUBSET = "CC-MAIN-2024-10"
PART_BYTES = 1024 * 1024 * 1024  # 1 GiB per train part file


def iter_docs(parquet_path: pathlib.Path):
    """Yield the 'text' column of a FineWeb-Edu parquet file, row by row,
    skipping empty rows."""
    table = pq.read_table(parquet_path, columns=["text"])
    for text in table.column("text").to_pylist():
        if text and text.strip():
            yield text


def main() -> None:
    ap = argparse.ArgumentParser(description="Acquire a FineWeb-Edu slice (Plan.md §2.3).")
    ap.add_argument("--target-gb", type=float, default=10.0, help="raw-text target in GiB")
    ap.add_argument("--eval-bytes", type=int, default=20 * 1024 * 1024, help="held-out eval size")
    ap.add_argument("--out-dir", default="data_raw")
    ap.add_argument("--repo", default=REPO_ID, help="HF dataset repo")
    ap.add_argument("--subset", default=DEFAULT_SUBSET,
                    help="directory under data/ to pull from (e.g. CC-MAIN-2024-10)")
    args = ap.parse_args()

    out = pathlib.Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    target_bytes = int(args.target_gb * 1024**3)

    # ---- 1. list subset files (sorted = deterministic order) -------------- #
    files = sorted(
        f for f in list_repo_files(args.repo, repo_type="dataset")
        if f.startswith(f"data/{args.subset}/") and f.endswith(".parquet")
    )
    if not files:
        sys.exit(f"no parquet files under data/{args.subset}/ in {args.repo} — "
                 "wrong subset name, or the repo is gated (fineweb-edu-sample "
                 "needs an HF login + accepting terms; see module docstring)")
    print(f"{len(files)} parquet files in '{args.subset}'; "
          f"target {target_bytes/1e9:.1f} GB raw text")

    eval_path = out / "eval.txt"
    if eval_path.exists():
        sys.exit(f"{eval_path} already exists — refusing to overwrite a held-out split. "
                 "Delete data_raw/ consciously if you really want to re-carve.")

    # ---- 2. stream files -> eval carve-out, then train parts -------------- #
    eval_bytes_written = 0
    total_bytes = 0
    doc_count = 0
    part_idx = -1
    part = None
    offsets: list[int] = []  # byte offset of each doc start in the current part
    eval_offsets: list[int] = []
    used_files: list[str] = []

    def rotate_part() -> None:
        """Close the current train part and its doc-offset sidecar, open a new one."""
        nonlocal part, part_idx, offsets
        if part is not None:
            part.close()
            (out / f"train-{part_idx:03d}.docs.jsonl").write_text(
                json.dumps(offsets), encoding="utf-8"
            )
        part_idx += 1
        part = open(out / f"train-{part_idx:03d}.txt", "w", encoding="utf-8")
        offsets = []

    for fi, repo_file in enumerate(files):
        if total_bytes >= target_bytes:
            break
        local = pathlib.Path(hf_hub_download(args.repo, repo_file, repo_type="dataset"))
        used_files.append(repo_file)
        print(f"[{fi+1}/{len(files)}] {local.name} (total so far: {total_bytes/1e9:.2f} GB)")

        for text in iter_docs(local):
            if total_bytes >= target_bytes:
                break
            data = text.rstrip() + "\n\n"

            # Eval carve-out: FIRST docs of the FIRST file only, until the
            # byte budget is met; these never reach a train part.
            if eval_bytes_written < args.eval_bytes:
                eval_offsets.append(eval_bytes_written)
                eval_bytes_written += len(data.encode("utf-8"))
                with open(eval_path, "a", encoding="utf-8") as ef:
                    ef.write(data)
                continue

            if part is None or part.tell() >= PART_BYTES:
                rotate_part()
            offsets.append(part.tell())
            part.write(data)
            total_bytes += len(data.encode("utf-8"))
            doc_count += 1

    if part is not None:
        part.close()
        (out / f"train-{part_idx:03d}.docs.jsonl").write_text(
            json.dumps(offsets), encoding="utf-8"
        )
    # eval docs get the same sidecar, so tokenize_shard.py encodes eval
    # documents exactly like train documents
    (out / "eval.docs.jsonl").write_text(json.dumps(eval_offsets), encoding="utf-8")

    report = {
        "repo": args.repo,
        "subset": args.subset,
        "files": used_files,
        "train_bytes": total_bytes,
        "train_docs": doc_count,
        "train_parts": part_idx + 1,
        "eval_bytes": eval_bytes_written,
        "eval_rule": "first ~eval-bytes of first parquet file, excluded from train",
    }
    (out / "acquire_report.json").write_text(json.dumps(report, indent=2))
    print(
        f"done: train {total_bytes/1e9:.2f} GB raw text ({doc_count} docs, "
        f"{part_idx+1} parts), eval {eval_bytes_written/1e6:.1f} MB -> {out}"
    )


if __name__ == "__main__":
    main()
