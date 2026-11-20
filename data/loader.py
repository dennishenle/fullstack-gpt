"""Memory-mapped batch loader: random windows over the token stream (Plan.md §2.3).

Contract (§2.3 acceptance): a batch is (input_ids, targets) where
targets = input_ids rolled by one — the loader draws windows of
block_size + 1 tokens and returns w[:-1] as inputs and w[1:] as targets.
Position t is graded on predicting token t+1, so this single shift IS
language modelling.

Why mmap + random windows instead of a torch Dataset of sequences:
- The shards are plain uint32 binaries (tokenize_shard.py). np.memmap pages
  in only the touched 4 KiB pages per sample, so host RAM stays flat (KBs per
  worker) while reads hit page cache after the first pass — Plan §2.3's "no
  .npy-in-RAM" requirement.
- Web text is heavily shuffled at the DOCUMENT level already; sampling random
  offsets gives a fresh ~524k-token batch every step without a shuffle pass
  (Plan §2.3: "no shuffle across files needed — sample shards randomly,
  sequence within").
"""

from __future__ import annotations

import json
import pathlib

import numpy as np
import torch


class TokenStream:
    """Lazy concatenation of all training shards, sampled by random offset.

    Shards are weighted by their exact token counts, and windows never cross
    a shard boundary (clip per shard) — keeps indexing trivial and makes the
    token count in index.json an exact, verifiable total.
    """

    def __init__(self, shards_dir: str | pathlib.Path, index_name: str = "index.json"):
        self.shards_dir = pathlib.Path(shards_dir)
        with open(self.shards_dir / index_name) as f:
            index = json.load(f)
        # index.json is written by tokenize_shard.py; its schema is the
        # contract: {"files": [{"path", "n_tokens"}], "total_tokens", ...}
        self.files = [self.shards_dir / e["path"] for e in index["files"]]
        self.n_tokens = [int(e["n_tokens"]) for e in index["files"]]
        self.total_tokens = int(index["total_tokens"])
        self.dtype = np.dtype(index.get("dtype", "uint32"))
        self._maps: list[np.memmap | None] = [None] * len(self.files)

    def __len__(self) -> int:
        return self.total_tokens

    def _map(self, i: int) -> np.memmap:
        """Open (once) the memmap for shard i."""
        if self._maps[i] is None:
            self._maps[i] = np.memmap(self.files[i], dtype=self.dtype, mode="r")
        return self._maps[i]

    def get_batch(
        self,
        batch_size: int,
        block_size: int,
        device: torch.device,
        rng: np.random.Generator,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """One training batch: (inputs, targets), both (batch_size, block_size).

        Sampling: pick a shard ∝ its token count, then a uniform start offset
        inside it — equivalent to a uniform window over the whole stream,
        minus the boundary-clipped tail.
        """
        # shard choice per sample, weighted by token counts
        shard_ids = rng.choice(len(self.files), size=batch_size, p=np.array(self.n_tokens) / self.total_tokens)
        xs = np.empty((batch_size, block_size + 1), dtype=np.int64)
        for row, si in enumerate(shard_ids):
            m = self._map(si)
            max_start = self.n_tokens[si] - block_size - 1
            start = int(rng.integers(0, max_start + 1))
            xs[row] = m[start : start + block_size + 1]

        t = torch.from_numpy(xs)
        # pin -> async H2D copy: overlaps transfer with the previous step's
        # compute, so data loading never stalls the GPU (non_blocking needs
        # pinned memory to actually overlap).
        t = t.pin_memory().to(device, non_blocking=True)
        inputs, targets = t[:, :-1], t[:, 1:]  # "targets = inputs rolled by 1"
        return inputs, targets


class EvalStream:
    """Sequential batches over the eval shard (data_shards/eval.bin).

    Evaluation must be DETERMINISTIC: same batches every run, no random
    offsets, no ordering surprises — that's what makes val-loss curves from
    different checkpoints comparable and the perplexity number quotable on
    the model card (Plan §2.6).
    """

    def __init__(self, shards_dir: str | pathlib.Path, name: str = "eval"):
        self.path = pathlib.Path(shards_dir) / f"{name}.bin"
        with open(pathlib.Path(shards_dir) / f"{name}_meta.json") as f:
            self.n_tokens = int(json.load(f)["n_tokens"])
        self.map = np.memmap(self.path, dtype=np.dtype("uint32"), mode="r")

    def batches(self, batch_size: int, block_size: int, device: torch.device):
        """Yield (inputs, targets) over the whole eval stream, drop-last."""
        for start in range(0, self.n_tokens - block_size - 1, batch_size * block_size):
            rows = []
            for b in range(batch_size):
                s = start + b * block_size
                if s + block_size + 1 > self.n_tokens:
                    break
                rows.append(self.map[s : s + block_size + 1])
            if not rows:
                break
            t = torch.from_numpy(np.stack(rows).astype(np.int64)).to(device)
            yield t[:, :-1], t[:, 1:]
