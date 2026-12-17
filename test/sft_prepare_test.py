"""Unit tests for the smol-smoltalk loader in data/sft_prepare.py.

No network, no download: the smol-smoltalk ROW SHAPE (a `messages` list of
{role, content} + `source`) is the only input, pinned here so the loader is
checked against the contract, not the cache.

Run: uv run test/sft_prepare_test.py
"""

from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from data import tokenizer as tk  # noqa: E402
from data.sft_prepare import to_example, write_split  # noqa: E402


def row(*rc: tuple[str, str]) -> dict:
    """messages=... in a smol-smoltalk row: (role, content) pairs."""
    return {"messages": [{"role": r, "content": c} for r, c in rc], "source": "test"}


def test_plain_user_assistant():
    ex = to_example(row(("user", "Write a haiku."), ("assistant", "Rain falls once.")))
    assert ex == {"instruction": "Write a haiku.", "context": "", "response": "Rain falls once."}


def test_system_becomes_context():
    ex = to_example(row(("system", "Be brief."), ("user", "Summarize."), ("assistant", "Short.")))
    assert ex == {"instruction": "Summarize.", "context": "Be brief.", "response": "Short."}


def test_first_exchange_wins_in_multi_turn():
    ex = to_example(row(("user", "Q1."), ("assistant", "A1."), ("user", "Q2."), ("assistant", "A2.")))
    assert ex == {"instruction": "Q1.", "context": "", "response": "A1."}


def test_content_is_stripped():
    ex = to_example(row(("user", "  Q  "), ("assistant", "  A  ")))
    assert ex["instruction"] == "Q" and ex["response"] == "A"


def test_missing_assistant_is_skipped():
    assert to_example(row(("user", "No answer here."))) is None


def test_missing_user_is_skipped():
    assert to_example(row(("assistant", "Orphan answer."))) is None


def test_blank_content_ignored():
    # whitespace-only user message is not a real instruction -> row unusable
    assert to_example(row(("user", "   "), ("assistant", "A"))) is None
    assert to_example(row(("user", "Q."), ("assistant", "  "))) is None


def test_source_key_is_ignored():
    ex = to_example(row(("user", "Q"), ("assistant", "A")))
    assert "source" not in ex


OUT = pathlib.Path(".test_sft_prepare")


def fresh(name: str) -> pathlib.Path:
    import shutil

    tmp = ROOT / OUT / name
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    return tmp


def test_encode_treats_special_token_text_as_plain_text():
    """smol-smoltalk contains literal `<|endoftext|>` (code/markdown content).

    tiktoken's default encode() RAISES on it; the only correct behavior for
    this project is plain-text encoding, because the real special token is
    ID 100257 — outside the 100,256-token vocab the embedding models.
    """
    s = "Example: a <|endoftext|> b"
    ids = tk.encode(s)                          # must not raise
    assert ids, "encode returned nothing"
    assert 100257 not in ids, "encoded as a real special token (out of vocab!)"
    assert all(i < tk.n_vocab() for i in ids), "an id outside the embedding vocab"
    assert tk.decode(ids) == s, "plain-text encoding must round-trip exactly"


def test_write_split_accepts_special_token_text():
    tmp = fresh("special")
    rows = [row(("user", "What does <|endoftext|> mean?"),
                ("assistant", "It is a sentinel: <|endoftext|>."))]
    stats = write_split(tmp, "train", rows, max_len=256)
    assert stats["examples"] == 1, stats
    ids = np.fromfile(tmp / "train_ids.bin", dtype=np.uint32)
    assert int(ids.max()) < tk.n_vocab(), "prepared ids must stay inside the vocab"


def test_write_split_outputs():
    tmp = fresh("outputs")

    rows = [
        row(("user", "Write a haiku."), ("assistant", "Rain falls once.")),
        row(("system", "Be brief."), ("user", "Summarize."), ("assistant", "Short.")),
        row(("user", "No answer here.")),                     # unusable -> skipped
        row(("user", "Long."),                                  # > 64 tokens -> dropped
            ("assistant", " ".join(f"w{i}" for i in range(100)))),
    ]
    stats = write_split(tmp, "train", rows, max_len=64)
    assert stats["examples"] == 2, stats
    assert stats["skipped_invalid"] == 1, "row without user+assistant must be skipped"
    assert stats["dropped_overlength"] == 1, stats
    assert stats["tokens"] > 0 and (tmp / "train_ids.bin").stat().st_size == stats["tokens"] * 4

    ids = np.fromfile(tmp / "train_ids.bin", dtype=np.uint32)
    offs = np.load(tmp / "train_offsets.npy")
    mask = np.load(tmp / "train_mask.npy")
    assert offs.dtype == np.int64 and len(offs) == 3, "N examples -> N+1 offsets"
    assert offs[0] == 0 and offs[2] == ids.size, "offsets must span the whole id stream"
    assert all(d > 0 for d in np.diff(offs)), "examples must be non-empty"
    assert mask.dtype == bool and mask.size == ids.size
    assert 0 < mask.sum() < mask.size, "both masked and target tokens must exist"


def main() -> None:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failures = []
    for t in tests:
        try:
            t()
            print(f"ok   {t.__name__}")
        except Exception as e:  # noqa: BLE001 — report every failure
            failures.append(f"{t.__name__}: {type(e).__name__}: {e}")
            print(f"FAIL {t.__name__}: {type(e).__name__}: {e}")
    if failures:
        raise SystemExit(f"FAILED {len(failures)} of {len(tests)}:\n  " + "\n  ".join(failures))
    print(f"\nSFT_PREPARE LOADER PASSED — all {len(tests)} checks (to_example + write_split) hold.")


if __name__ == "__main__":
    main()
