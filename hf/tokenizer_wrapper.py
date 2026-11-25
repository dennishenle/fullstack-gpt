"""Custom PreTrainedTokenizer that delegates to tiktoken — deploy option A
(Plan.md §2.2 flag, §2.7 artifacts).

THE PROBLEM (Plan.md §2.2): `AutoTokenizer` natively understands HF
`tokenizers` JSON and sentencepiece. Our tokenizer is tiktoken's
`cl100k_base` — a regex+BPE rank table. Pre-tokenizing an ID-only tokenizer
(option B) works but then no one can type a PROMPT into the model on the Hub.

THE FIX (option A): this class presents the tiny surface that transformers
pipelines and our Gradio Space actually use —
    tok("some text")  -> BatchEncoding(input_ids=..., attention_mask=...)
    tok.decode(ids)   -> str
and delegates every encode/decode to the SAME tiktoken encoding training
used (delegating to `data.tokenizer` semantics; here re-created from the
shipped rank file so the repo dir is self-contained). It is registered in
config auto_map, so `AutoTokenizer.from_pretrained(repo, trust_remote_code=True)`
works — with the honest caveat that fast-tokenizer features (offsets, word
ids, pretokenized inputs) don't exist in tiktoken and are not faked.
"""

from __future__ import annotations

import pathlib
import shutil

import tiktoken
from tokenizers import Tokenizer  # noqa: F401  (re-exported for HF type checks)
from transformers import BatchEncoding, PreTrainedTokenizer


class TiktokenFullstackTokenizer(PreTrainedTokenizer):
    """PreTrainedTokenizer facade over tiktoken cl100k_base."""

    vocab_files_names = {"vocab_file": "cl100k_base.tiktoken"}
    model_input_names = ["input_ids", "attention_mask"]

    def __init__(self, vocab_file: str | None = None, **kwargs):
        # IMPORTANT: build self._enc BEFORE super().__init__ — transformers'
        # init calls _add_tokens -> get_vocab, so the encoder must already be
        # usable at that point (this exact ordering bit us in the smoke test).
        if vocab_file:
            # Load from the rank file shipped in the repo dir (self-contained).
            # Lines are "<base64 token> <rank>" — tokens are ARBITRARY BYTES
            # (byte-level BPE), so base64 is the only lossless text encoding.
            import base64

            mergeable_ranks = {}
            for line in pathlib.Path(vocab_file).read_text().splitlines():
                if not line:
                    continue
                b64, rank = line.split()
                mergeable_ranks[base64.b64decode(b64)] = int(rank)
            self._enc = tiktoken.Encoding(
                name="cl100k_base",
                pat_str=r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+""",
                mergeable_ranks=mergeable_ranks,
                special_tokens={},
            )
        else:
            # fall back to the installed tiktoken's copy (local dev only)
            self._enc = tiktoken.get_encoding("cl100k_base")

        # transformers passes many bookkeeping kwargs (name_or_path, etc.);
        # accept them all, ignore what doesn't apply. Called AFTER _enc exists
        # because transformers' init probes the vocab (see comment above).
        self._vocab_cache: dict[int, str] | None = None
        super().__init__(**kwargs)

    # ------------------------------------------------------------------ #
    # The minimal surface pipelines/Spaces rely on
    # ------------------------------------------------------------------ #
    @property
    def vocab_size(self) -> int:
        """Mergeable-token count (100,256) — matches the model's embedding.
        NOT `tiktoken.n_vocab` (100,277): that counts 21 special tokens at
        IDs 100256+ which the model vocab deliberately excludes (see
        data/tokenizer.py n_vocab for the full rationale)."""
        try:
            return max(self._enc._mergeable_ranks.values()) + 1
        except AttributeError:
            return self._enc.n_vocab

    def get_vocab(self):
        """id -> decoded-token-str map over the mergeable vocab (cached).

        transformers' init calls this (via _add_tokens) possibly several times,
        so it must be cheap on repeat calls — hence the cache — and must not
        go through the `vocab_size` property (init-time attribute machinery
        in transformers can shadow it; compute from _enc directly).
        tiktoken tokens are raw bytes; only decode_batch makes 100k single
        token decodes bearable (~100ms instead of seconds)."""
        if self._vocab_cache is None:
            enc = self._enc
            n = max(enc._mergeable_ranks.values()) + 1
            toks = enc.decode_batch([[i] for i in range(n)])
            self._vocab_cache = dict(enumerate(toks))
        return self._vocab_cache

    def _tokenize(self, text: str, **kwargs) -> list[str]:
        # tiktoken works at the byte level with regex pre-token chunks that
        # are NOT valid unicode strings — we bypass the str-token layer
        # entirely (encode/decode below), but keep _tokenize functional.
        return [self._enc.decode([i]) for i in self._enc.encode(text)]

    def __call__(self, text=None, text_pair=None, **kwargs) -> BatchEncoding:
        """text (str or list[str]) -> BatchEncoding(input_ids, attention_mask).
        No padding/truncation options: our Space generates one prompt at a
        time; HF pipelines that batch get ragged lists back and pad upstream."""
        if text is None:
            raise ValueError("text is required")
        texts = [text] if isinstance(text, str) else list(text)
        ids = [self._enc.encode(t) for t in texts]
        return BatchEncoding(
            {
                "input_ids": ids,
                "attention_mask": [[1] * len(x) for x in ids],
            },
        )

    def encode(self, text: str, **kwargs) -> list[int]:
        return self._enc.encode(text)

    def decode(self, token_ids, **kwargs) -> str:
        if isinstance(token_ids, list) and token_ids and isinstance(token_ids[0], list):
            return [self._enc.decode(ids) for ids in token_ids]
        return self._enc.decode(list(token_ids))

    def batch_decode(self, batch_ids, **kwargs) -> list[str]:
        return [self._enc.decode(ids) for ids in batch_ids]

    def save_vocabulary(self, save_directory: str, filename_prefix=None) -> tuple[str]:
        """Copy the shipped rank file into save_directory (the tokenizer IS
        the rank table; there is no separate vocab/merges pair)."""
        out = pathlib.Path(save_directory) / "cl100k_base.tiktoken"
        src = pathlib.Path(__file__).parent / "cl100k_base.tiktoken"
        if not out.exists():
            if not src.exists():
                raise FileNotFoundError(
                    "cl100k_base.tiktoken not found next to the tokenizer; "
                    "hf/export.py writes it via dump_tiktoken_file()."
                )
            shutil.copy(src, out)
        return (str(out),)
