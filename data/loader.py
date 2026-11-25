"""Memory-mapped batch loader: random windows over the token stream (Plan.md §2.3).

Contract (§2.3 acceptance): a batch is (input_ids, targets) where
targets = input_ids rolled by one — the loader draws windows of
block_size + 1 tokens and returns w[:-1] as inputs and w[1:] as targets.
Position t is graded on predicting token t+1, so this single shift IS
language modelling.

Why mmap windows instead of a torch Dataset of sequences:
- The shards are plain uint32 binaries (tokenize_shard.py). np.memmap pages
  in only the touched 4 KiB pages per sample, so host RAM stays flat (KBs per
  worker) while reads hit page cache after the first pass — Plan.md §2.3's "no
  .npy-in-RAM" requirement.

Two training samplers:
- WindowSampler (default): a seeded shuffle of NON-overlapping windows, one
  pass per epoch — every token is trained on once before any repeats.
- TokenStream.get_batch: uniform random offsets, i.e. sampling WITH
  replacement. Drawing 2.0B tokens from 2.16B that way leaves ~40% of the
  corpus unseen and shows ~24% of it twice or more. Kept only so runs started
  with it resume exactly (train.py LEGACY_RECIPE).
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
        return _split_windows(xs, device)


def _split_windows(xs: np.ndarray, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """(B, block_size + 1) token windows -> (inputs, targets) on device."""
    t = torch.from_numpy(xs)
    if device.type == "cuda":
        # pin -> async H2D copy: overlaps transfer with the previous step's
        # compute, so data loading never stalls the GPU (non_blocking needs
        # pinned memory to actually overlap).
        t = t.pin_memory().to(device, non_blocking=True)
    inputs, targets = t[:, :-1], t[:, 1:]  # "targets = inputs rolled by 1"
    return inputs, targets


class EpochOrder:
    """Positions 0, 1, 2, ... -> item ids in [0, n): a fresh seeded permutation
    per epoch, so every item is used exactly once per epoch, and position p
    maps to the same item on every run — exact resume needs no RNG state,
    only the position."""

    def __init__(self, n: int, seed: int):
        self.n, self.seed = n, seed
        self._perms: dict[int, np.ndarray] = {}

    def _perm(self, epoch: int) -> np.ndarray:
        if epoch not in self._perms:
            if len(self._perms) >= 2:
                self._perms.pop(min(self._perms))
            self._perms[epoch] = np.random.default_rng([self.seed, epoch]).permutation(self.n)
        return self._perms[epoch]

    def take(self, first: int, count: int) -> np.ndarray:
        """Item ids at positions first .. first + count - 1."""
        epochs, offsets = np.divmod(np.arange(first, first + count), self.n)
        out = np.empty(count, dtype=np.int64)
        for e in np.unique(epochs):
            sel = epochs == e
            out[sel] = self._perm(int(e))[offsets[sel]]
        return out


class WindowSampler:
    """Shuffled passes over the NON-overlapping windows of a TokenStream:
    window w of a shard covers tokens [w·T, w·T + T + 1) — T + 1 tokens for
    (inputs, targets), stride T. Windows never cross a shard boundary."""

    def __init__(self, stream: TokenStream, block_size: int, seed: int):
        self.stream, self.block_size = stream, block_size
        counts = [max(0, (n - 1) // block_size) for n in stream.n_tokens]
        self.first_window = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
        self.n_windows = int(self.first_window[-1])
        self.order = EpochOrder(self.n_windows, seed)

    def window_ids(self, first: int, count: int) -> np.ndarray:
        """Global window ids at sampler positions first .. first + count - 1."""
        return self.order.take(first, count)

    def locate(self, window_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Global window ids -> (shard index, start token within that shard)."""
        shard = np.searchsorted(self.first_window, window_ids, side="right") - 1
        return shard, (window_ids - self.first_window[shard]) * self.block_size

    def get_batch(self, first: int, count: int, device: torch.device
                  ) -> tuple[torch.Tensor, torch.Tensor]:
        """The windows at sampler positions first .. first + count - 1."""
        shard, start = self.locate(self.window_ids(first, count))
        xs = np.empty((count, self.block_size + 1), dtype=np.int64)
        for row, (si, s) in enumerate(zip(shard, start)):
            xs[row] = self.stream._map(int(si))[s : s + self.block_size + 1]
        return _split_windows(xs, device)


class EvalStream:
    """Sequential batches over the eval shard (data_shards/eval.bin).

    Evaluation must be DETERMINISTIC: same batches every run, no random
    offsets, no ordering surprises — that's what makes val-loss curves from
    different checkpoints comparable and the perplexity number quotable on
    the model card (Plan.md §2.6).
    """

    def __init__(self, shards_dir: str | pathlib.Path, name: str = "eval"):
        self.path = pathlib.Path(shards_dir) / f"{name}.bin"
        with open(pathlib.Path(shards_dir) / f"{name}_meta.json") as f:
            self.n_tokens = int(json.load(f)["n_tokens"])
        self.map = np.memmap(self.path, dtype=np.dtype("uint32"), mode="r")

    def batches(self, batch_size: int, block_size: int, device: torch.device):
        """Yield (inputs, targets) over every non-overlapping window of the
        eval stream (stride block_size), batch_size windows at a time. The
        window set is independent of batch_size, so token-weighted means are
        too (eval/perplexity.py mean_eval_loss)."""
        n_windows = (self.n_tokens - 1) // block_size
        for first in range(0, n_windows, batch_size):
            rows = [self.map[k * block_size : k * block_size + block_size + 1]
                    for k in range(first, min(first + batch_size, n_windows))]
            t = torch.from_numpy(np.stack(rows).astype(np.int64)).to(device)
            yield t[:, :-1], t[:, 1:]
