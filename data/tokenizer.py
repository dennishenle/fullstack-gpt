"""Tokenization helpers — tiktoken `cl100k_base`, used everywhere (Plan.md §2.2).

Why tiktoken, and why NOT training a tokenizer (locked decision, 2026-11-18):
- `cl100k_base` is the GPT-4-family byte-level BPE: 100,256 mergeable tokens
  (plus 21 unused-here special tokens at IDs 100256+, see `n_vocab()`),
  mature multilingual/byte coverage, and a battle-tested merge table.
  Training our own BPE would teach the tokenizer-building lesson but cost
  hours of pipeline time and produce a *worse* merge table at this corpus
  size — the plan locks "no tokenizer training" and spends the budget on
  the model.
- These two helpers (`encode`, `decode`) are the ONLY public surface. Every
  downstream module (shard writer, dataloader, eval, HF bridge) speaks in
  token IDs and must never call tiktoken directly — that keeps the swap-in of
  a different encoding a one-file change.
- The encoder is instantiated lazily and cached at module level:
  `tiktoken.get_encoding` builds a large rank trie; doing that per-call would
  dominate the tokenization step.

Deploy flag (Plan.md §2.2 A/B): tiktoken BPE is NOT the HF `tokenizers` JSON
format, so `AutoTokenizer` can't load it natively. We ship option A — a small
wrapper class in `hf/tokenizer_wrapper.py` that delegates to THESE functions —
so Hub/Space code calls the same two helpers training used. Training is
unaffected either way: we tokenize offline into binary shards.
"""

from __future__ import annotations

import tiktoken

_ENCODING_NAME = "cl100k_base"

# Module-level cache for the tiktoken.Encoding (see module docstring).
_encoding: tiktoken.Encoding | None = None


def encoding() -> tiktoken.Encoding:
    """Return the process-wide `cl100k_base` encoding, creating it on first use."""
    global _encoding
    if _encoding is None:
        _encoding = tiktoken.get_encoding(_ENCODING_NAME)
    return _encoding


def encode(text: str) -> list[int]:
    """text -> token IDs (byte-level BPE; every string is encodable).

    `disallowed_special=()` is load-bearing, not cosmetic: real corpora carry
    literal control-token strings (`<|endoftext|>` appears in code/markdown,
    and smol-smoltalk tripped this), and tiktoken's DEFAULT raises instead of
    encoding them. Encoding them as the REAL special token is not an option:
    that ID (100257) is outside the 100,256-token vocab our embedding models,
    so ordinary text tokens are the only valid output. `allowed_special`
    stays empty, so no special ID can ever be produced — the invariant
    `n_vocab()` documents."""
    return encoding().encode(text, disallowed_special=())


def decode(ids: list[int]) -> str:
    """token IDs -> text. For cl100k_base, `decode(encode(s)) == s` exactly
    (byte-level BPE has no UNK replacement), which is the M0 round-trip check."""
    return encoding().decode(ids)


def n_vocab() -> int:
    """Number of MERGEABLE token IDs — must equal `vocab_size` in
    configs/train.yaml (100,256 for cl100k_base).

    Footgun: `tiktoken.Encoding.n_vocab` returns 100,277 — the mergeable
    ranks PLUS 21 special tokens (`<|endoftext|>` and friends) whose IDs
    (100256..100276) live OUTSIDE the 100,256 vocab the plan locked. We
    never emit specials — `encode()` passes no `allowed_special` — so the
    special IDs cannot enter the shards; text that merely LOOKS like a
    control token is encoded as ordinary characters (see `encode()`, where
    that is the deliberate fix for real corpora containing `<|endoftext|>`),
    and our embedding matrix models IDs 0..100255 only. `_mergeable_ranks` is
    a private-but-stable tiktoken attribute (used by tiktoken's own tests).

    Also NOTE: IDs up to 100,255 OVERFLOW uint16 (65,535) — the shard format
    is uint32 (see data/tokenize_shard.py)."""
    enc = encoding()
    try:
        return max(enc._mergeable_ranks.values()) + 1
    except AttributeError:  # tiktoken internals changed: fall back loudly
        raise RuntimeError(
            "tiktoken._mergeable_ranks unavailable — re-check the vocab math "
            "before trusting any token count in this project"
        )


def doc_separator_ids() -> list[int]:
    """Token IDs appended after every document in the training stream.

    Why newlines instead of a real EOT: cl100k's dedicated end-of-text token
    (<|endoftext|>) has ID 100257 — OUTSIDE the 100,256 vocab the plan locked,
    so we can't use it without growing the embedding. A pair of newline tokens
    is an in-vocab soft boundary; a training window may rarely straddle two
    documents. Documented tradeoff: acceptable junction noise at this scale.
    """
    return encode("\n\n")
