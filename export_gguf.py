"""Export a training checkpoint to llama.cpp GGUF — run YOUR model in ollama.

Why this is possible at all (see also README "engineering notes"): the plan's
architecture choices ARE the LLaMA recipe — RMSNorm (pre-norm), SwiGLU
(gate/up/down), RoPE, no biases, tied LM head. So the GGUF is written as
llama.cpp's `llama` architecture with a name remap plus ONE real transform:

    wte.weight                     -> token_embd.weight
    blocks.N.ln1.weight            -> blk.N.attn_norm.weight
    blocks.N.attn.qkv.weight       -> blk.N.attn_q/k/v.weight   (fused -> 3,
                                       q and k rows PERMUTED, see below)
    blocks.N.attn.o_proj.weight    -> blk.N.attn_output.weight
    blocks.N.ln2.weight            -> blk.N.ffn_norm.weight
    blocks.N.ffn.w_gate/w_up/w_down-> blk.N.ffn_gate/up/down.weight
    ln_f.weight                    -> output_norm.weight
    lm_head.weight                 -> OMITTED (tied): llama.cpp falls back to
                                       token_embd when output.weight is
                                       absent — same trick as our safetensors
                                       export (train.py save_checkpoint).

RoPE layout: we rotate HALF-SPLIT pairs (x[j], x[j + d/2]) like HF Llama;
llama.cpp's `llama` arch (LLAMA_ROPE_TYPE_NORM) rotates CONSECUTIVE pairs
(x[2j], x[2j+1]). Reordering the q/k projection rows per head makes the two
identical — the same permutation llama.cpp's own HF converter applies.

The TOKENIZER is the tricky half (Plan.md §2.2 flag again): GGUF "gpt2"-style
BPE needs (a) the 100,256 tokens as GPT2-UNICODE-MAPPED strings (so merges can
be joined with an unambiguous space separator — raw tiktoken tokens contain
real spaces), (b) a MERGE TABLE, which tiktoken does not store — it only
keeps final ranks, and (c) the pre-tokenizer preset: `llama-bpe` is
llama.cpp's name for exactly cl100k's split regex (Llama 3 reused it); the
`default` preset is GPT-2's regex and splits e.g. ":\\n" into two tokens.
We reconstruct merges: every rank r >= 256 must decompose into two tokens
with lower rank (that's the definition of BPE); we find those splits and emit
`left right` in rank order, verified in-script against tiktoken (reference
BPE over the reconstructed table — this proves the TABLE only).

The vocab has no special tokens, so BOS/EOS are pinned explicitly (see
stop_token_id) — llama.cpp's fallback for both is id 11, which is ','.

End-to-end proof against real llama.cpp (tokenizer IDs, stop token, logits
vs PyTorch): eval/gguf_parity.py, run by scripts/export_gguf.sh.

Usage:
  uv run export_gguf.py --ckpt run/latest --out fullstack-gpt.gguf
  uv run export_gguf.py --ckpt run/latest --dtype f16
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from data import tokenizer as tk  # noqa: E402
from eval.perplexity import load_model  # noqa: E402  (reuses cfg-from-ckpt logic)

import gguf  # noqa: E402  (installed package — NOT shadowed: no ./gguf dir in repo)
from gguf import GGUFReader, GGUFWriter  # noqa: E402
import gguf.constants as C  # noqa: E402

# --------------------------------------------------------------------------- #
# Tokenizer reconstruction
# --------------------------------------------------------------------------- #
def build_gpt2_mapped_vocab() -> tuple[dict[bytes, int], list[bytes], list[bytes]]:
    """cl100k ranks -> (raw_ranks, mapped_token_strings, merge_entries).

    - mapped strings: every raw byte token run through gpt2's
      bytes_to_unicode map (space -> 'Ġ' etc.), so no mapped token contains a
      literal ASCII space and `left right` merge entries stay unambiguous.
    - merge entries: tiktoken's algorithm merges any adjacent pair (a, b)
      whose CONCATENATION a+b has the lowest rank in the table — it does not
      record explicit merge pairs at all. A merge list with only ONE split
      per token under-merges (verified the hard way: 100% doc mismatch), so
      we emit EVERY valid split (a, b) of each token where both parts carry
      a strictly lower rank, ordered by target rank. llama.cpp's gpt2-BPE
      then picks the lowest-index pair = lowest-rank concatenation, which
      makes it byte-for-byte equivalent to tiktoken's greedy.
    """
    enc = tk.encoding()
    ranks: dict[bytes, int] = dict(enc._mergeable_ranks)
    assert len(ranks) == tk.n_vocab(), "unexpected vocab size"
    # sanity: the first 256 ranks should be the single bytes — llama.cpp's
    # gpt2 byte-decoder expects to find them; warn loudly if not.
    single_bytes = sorted(r for r in ranks if len(r) == 1)
    if len(single_bytes) != 256:
        print(f"WARNING: found {len(single_bytes)} single-byte tokens, not 256 "
              "— llama.cpp byte-decoder may misbehave")

    mapper = C.bytes_to_unicode() if callable(getattr(C, "bytes_to_unicode", None)) \
        else gguf.bytes_to_unicode()
    b2u = mapper  # dict[int byte -> str]

    def mapped(b: bytes) -> str:
        return "".join(b2u[x] for x in b)

    tokens = [mapped(t).encode("utf-8") for t, _ in
              sorted(ranks.items(), key=lambda kv: kv[1])]

    merges: list[bytes] = []
    for raw, r in sorted(ranks.items(), key=lambda kv: kv[1]):
        if r < 256 or len(raw) < 2:
            continue
        # EVERY valid split (both parts exist with strictly lower rank);
        # duplicates are impossible: a+b uniquely determines the target token.
        found = False
        for s in range(1, len(raw)):
            left, right = raw[:s], raw[s:]
            if left in ranks and right in ranks \
                    and ranks[left] < r and ranks[right] < r:
                merges.append(mapped(left).encode("utf-8") + b" " +
                              mapped(right).encode("utf-8"))
                found = True
        if not found:
            # every multi-byte token is built from lower-rank parts; if this
            # ever fires, the vocab is not a plain BPE rank table
            raise RuntimeError(f"rank {r}: no valid BPE split for {raw!r}")
    return ranks, tokens, merges


def reference_bpe(text: str, ranks: dict[bytes, int],
                  merge_priority: dict[tuple[bytes, bytes], int]) -> list[int]:
    """Minimal gpt2-BPE over raw bytes, using ONLY the reconstructed merges.

    Semantics mirror llama.cpp's llm_tokenizer_gpt2: pre-tokenize with the
    cl100k regex, then greedily merge the pair with the LOWEST merge-priority
    until no pair in the table remains, and map final byte tokens to ids.
    This isolates merge-table correctness from llama.cpp's own regex choice.
    """
    import regex as re

    pat = re.compile(tk.encoding()._pat_str)
    out: list[int] = []
    for chunk in pat.findall(text):
        toks = [bytes([b]) for b in chunk.encode("utf-8")]
        while len(toks) > 1:
            best, best_rank = None, None
            for i in range(len(toks) - 1):
                prio = merge_priority.get((toks[i], toks[i + 1]))
                if prio is not None and (best_rank is None or prio < best_rank):
                    best, best_rank = i, prio
            if best is None:
                break
            toks[best:best + 2] = [toks[best] + toks[best + 1]]
        for t in toks:
            out.append(ranks[t])
    return out


def verify_merges(ranks: dict[bytes, int], merges: list[bytes], n_docs: int) -> float:
    """Compare reference BPE vs real tiktoken on the parity probes plus n_docs
    eval documents. Returns mismatch rate (0.0 = perfect reconstruction)."""
    from eval.gguf_parity import PROBES

    texts = list(PROBES)
    eval_path = pathlib.Path("data_raw/eval.txt")
    if eval_path.exists():
        docs = [d for d in eval_path.read_text().split("\n\n") if d.strip()]
        rng = np.random.default_rng(0)
        picks = rng.choice(len(docs), size=min(n_docs, len(docs)), replace=False)
        texts += [docs[int(di)] for di in sorted(picks)]
    else:
        print("(no data_raw/eval.txt — merge verification on built-in probes only)")

    # merge entries are mapped(left) + b' ' + mapped(right); un-map back to
    # raw bytes so the reference BPE can work on raw byte tokens directly
    u2b = {v: k for k, v in gguf.bytes_to_unicode().items()}

    def unmap(s: bytes) -> bytes:
        return bytes(u2b[ch] for ch in s.decode("utf-8"))

    prios: dict[tuple[bytes, bytes], int] = {}
    for i, m in enumerate(merges):
        l, r = m.split(b" ", 1)  # single separator: mapped tokens never contain b" "
        prios[(unmap(l), unmap(r))] = i

    bad = sum(reference_bpe(t, ranks, prios) != tk.encode(t) for t in texts)
    rate = bad / len(texts)
    print(f"merge verification: {len(texts) - bad}/{len(texts)} texts tokenize "
          f"identically to tiktoken ({'OK' if rate == 0 else f'{rate:.1%} MISMATCH'})")
    return rate


def stop_token_id(ranks: dict[bytes, int]) -> int:
    """BOS/EOS id for the GGUF. The vocab has no special tokens, and llama.cpp's
    fallback for a gpt2-type vocab is id 11 — ',' in cl100k — so without
    explicit ids every comma ends generation. The single-byte token 0xFF never
    occurs in UTF-8 text, so the model is never trained to emit it. Chat
    models stop on the <|end|> text marker via the runtime's stop string."""
    return ranks[b"\xff"]


def rope_rows_to_llama_cpp(w: torch.Tensor, n_heads: int) -> torch.Tensor:
    """Reorder q/k projection rows from our half-split RoPE pairs to llama.cpp's
    consecutive pairs: per head, rows [x0..x(h/2-1), x(h/2)..x(h-1)] become
    [x0, x(h/2), x1, x(h/2+1), ...], so llama.cpp's pair (2j, 2j+1) is our pair
    (j, j + h/2) and rotates by the same angle. Same permutation as
    llama.cpp's HF converter (LlamaModel.permute)."""
    out_dim, in_dim = w.shape
    hd = out_dim // n_heads
    return w.reshape(n_heads, 2, hd // 2, in_dim).transpose(1, 2).reshape(out_dim, in_dim)


# --------------------------------------------------------------------------- #
# Tensor export
# --------------------------------------------------------------------------- #
def export_tensors(writer: GGUFWriter, model, dtype: str, untie: bool = False,
                   quantize: str = "none") -> None:
    """Name-remap our state dict into llama-arch GGUF tensors (see module docstring).
    `model` is the loaded training-side GPT (weights authoritative)."""
    sd = model.state_dict()
    torch_dtype = {"f32": torch.float32, "f16": torch.float16, "bf16": torch.bfloat16}[dtype]
    q8 = quantize == "q8_0"

    def put(name: str, t: torch.Tensor) -> None:
        # 1-D tensors (the RMSNorm gains) are ALWAYS F32: ggml multiplies
        # f32 activations by them and has no f32 x f16/bf16 kernel (GGML_ABORT).
        if t.ndim < 2:
            writer.add_tensor(name, t.detach().to(torch.float32).numpy())
            return
        # Q8_0 (8-bit blocks of 32 along each row — LOSSY on the SFT model, see
        # the --quantize help; gguf-py implements the ENCODE only for Q8_0 —
        # K-quant encoding is NotImplementedError, so q4_K_M etc. need
        # llama.cpp's llama-quantize).
        if q8 and t.numel() >= 4096 and t.shape[-1] % 32 == 0:
            t32 = t.detach().to(torch.float32).numpy()
            packed = gguf.quantize(t32, gguf.GGMLQuantizationType.Q8_0)
            # raw_shape must be the PACKED BYTE shape (numpy order) — gguf-py
            # converts it to the element shape itself via
            # quant_shape_from_byte_shape; passing a reversed/element shape
            # here fails the "bytes % type_size" check.
            writer.add_tensor(name, packed,
                              raw_shape=list(packed.shape),
                              raw_dtype=gguf.GGMLQuantizationType.Q8_0)
            return
        t = t.detach().to(torch_dtype)
        if dtype == "bf16":
            # numpy has NO bfloat16: store the raw 16-bit pattern as uint16
            # and tell GGUF explicitly (llama.cpp reads it as bf16).
            arr = t.view(torch.uint16).numpy()
            writer.add_tensor(name, arr, raw_dtype=gguf.GGMLQuantizationType.BF16)
            return
        writer.add_tensor(name, t.numpy())

    # Tensor names come from the gguf spec's own tables (TENSOR_NAMES, gguf-py
    # 0.19) — llama.cpp's current naming (token_embd, blk.N.attn_*, ...).
    tn = C.TENSOR_NAMES
    mt = C.MODEL_TENSOR

    def layer(t, i):  # expand the spec's "blk.{bid}." template
        return tn[getattr(mt, t)].format(bid=i) + ".weight"

    put(tn[mt.TOKEN_EMBD] + ".weight", sd["wte.weight"])
    for i in range(model.cfg.n_layers):
        p = f"blocks.{i}."
        put(layer("ATTN_NORM", i), sd[p + "ln1.weight"])
        # Fused qkv WEIGHT is (3d, d) as nn.Linear stores (out, in); the q/k/v
        # projections are ROW blocks: [0:d]=q, [d:2d]=k, [2d:3d]=v. (The
        # .split(d, dim=-1) in the FORWARD is the activation split — a vector
        # of length 3d — different axis, easy to mix up. GGUF/llama.cpp keeps
        # the same (out, in) orientation as nn.Linear.weight.)
        qkv = sd[p + "attn.qkv.weight"]
        d = model.cfg.d_model
        assert qkv.shape == (3 * d, d), f"unexpected qkv shape {qkv.shape}"
        q, k, v = qkv.split(d, dim=0)
        put(layer("ATTN_Q", i), rope_rows_to_llama_cpp(q, model.cfg.n_heads))
        put(layer("ATTN_K", i), rope_rows_to_llama_cpp(k, model.cfg.n_heads))
        put(layer("ATTN_V", i), v)
        put(layer("ATTN_OUT", i), sd[p + "attn.o_proj.weight"])
        put(layer("FFN_NORM", i), sd[p + "ln2.weight"])
        put(layer("FFN_GATE", i), sd[p + "ffn.w_gate.weight"])
        put(layer("FFN_UP", i), sd[p + "ffn.w_up.weight"])
        put(layer("FFN_DOWN", i), sd[p + "ffn.w_down.weight"])
    put(tn[mt.OUTPUT_NORM] + ".weight", sd["ln_f.weight"])
    # lm_head: omitted when tied (llama.cpp falls back to token_embd). --untie
    # writes output.weight explicitly — debugging aid if a runner's tied-head
    # path misbehaves; costs a duplicated embedding (77M params).
    if untie:
        put(tn[mt.OUTPUT] + ".weight", sd["wte.weight"])


def main() -> None:
    ap = argparse.ArgumentParser(description="checkpoint -> llama.cpp GGUF (for ollama)")
    ap.add_argument("--ckpt", default="run/latest")
    ap.add_argument("--out", default="fullstack-gpt.gguf")
    ap.add_argument("--dtype", choices=("f32", "f16", "bf16"), default="f32",
                    help="GGUF dtype for 2-D weights (norms are always F32)")
    ap.add_argument("--pre", default="llama-bpe",
                    help="tokenizer.ggml.pre — llama.cpp's pre-tokenizer regex preset; "
                         "llama-bpe IS cl100k's regex (checked by eval/gguf_parity.py)")
    ap.add_argument("--verify", type=int, default=50,
                    help="eval docs for the in-script merge verification, on top "
                         "of the built-in probes (0 = skip entirely)")
    ap.add_argument("--untie", action="store_true",
                    help="write output.weight explicitly instead of relying on "
                         "llama.cpp's tied-embedding fallback")
    ap.add_argument("--quantize", choices=("none", "q8_0"), default="none",
                    help="q8_0: 8-bit blocks for big 2D weights (norms stay F32), "
                         "~4x smaller than f32 — but LOSSY on the SFT model "
                         "(measured 2.4e-1 logit error vs 5e-2 tol; the base "
                         "model passes at 1.8e-2), so prefer --dtype f16. q4_K_M "
                         "etc. need llama.cpp's llama-quantize")
    ap.add_argument("--chat", action="store_true",
                    help="SFT checkpoint: embed data/chat.py's chat template in "
                         "the GGUF (tokenizer.chat_template) so chat-aware "
                         "runtimes wrap prompts exactly like training did")
    args = ap.parse_args()

    device = torch.device("cpu")  # export is CPU-only: no VRAM stolen from a live run
    model = load_model(pathlib.Path(args.ckpt), device)
    cfg = model.cfg
    print(f"GGUF export: {cfg.n_params/1e6:.1f}M params, {cfg.n_layers}L, "
          f"vocab {cfg.vocab_size}, dtype {args.dtype}, pre '{args.pre}'")

    # ---- tokenizer -------------------------------------------------------- #
    ranks, tokens, merges = build_gpt2_mapped_vocab()
    if args.verify and verify_merges(ranks, merges, args.verify) > 0:
        raise SystemExit("merge table does not reproduce tiktoken — refusing to "
                         "write a GGUF that tokenizes differently from training")

    writer = GGUFWriter(args.out, "llama")   # constructor already writes the
    # arch key ("general.architecture") — do NOT add it again (duplicate KV)
    writer.add_string("general.name", "fullstack-gpt-chat" if args.chat else "fullstack-gpt")
    ft = C.LlamaFileType
    writer.add_file_type(ft.MOSTLY_Q8_0 if args.quantize == "q8_0" else
                         {"f32": ft.ALL_F32, "f16": ft.MOSTLY_F16,
                          "bf16": ft.MOSTLY_BF16}[args.dtype])
    writer.add_context_length(cfg.block_size)
    writer.add_embedding_length(cfg.d_model)
    writer.add_block_count(cfg.n_layers)
    writer.add_feed_forward_length(cfg.ffn_hidden)
    writer.add_head_count(cfg.n_heads)
    writer.add_head_count_kv(cfg.n_heads)          # no GQA: k/v heads = q heads
    writer.add_rope_freq_base(cfg.rope_theta)
    writer.add_rope_dimension_count(cfg.head_dim)
    writer.add_layer_norm_rms_eps(1e-6)
    writer.add_vocab_size(cfg.vocab_size)
    writer.add_string(C.KEY_TOKENIZER_MODEL, "gpt2")
    writer.add_string(C.KEY_TOKENIZER_PRE, args.pre)
    writer.add_token_list(tokens)
    writer.add_token_merges(merges)
    stop_id = stop_token_id(ranks)
    writer.add_bos_token_id(stop_id)
    writer.add_eos_token_id(stop_id)
    writer.add_add_bos_token(False)     # training never saw a BOS token
    writer.add_add_eos_token(False)
    if args.chat:
        # SFT models: the template MUST match data/chat.py (training), or the
        # model sees a prompt distribution it was never tuned on.
        from data.chat import CHAT_TEMPLATE

        writer.add_string(C.Keys.Tokenizer.CHAT_TEMPLATE, CHAT_TEMPLATE)
        print("chat template embedded (tokenizer.chat_template)")
    if hasattr(writer, "add_token_scores"):
        writer.add_token_scores([0.0] * len(tokens))
    if hasattr(writer, "add_token_types"):
        tt = C.TokenType
        writer.add_token_types([tt.NORMAL] * len(tokens))

    # ---- tensors ----------------------------------------------------------- #
    export_tensors(writer, model, args.dtype, untie=args.untie,
                   quantize=args.quantize)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    size_mb = pathlib.Path(args.out).stat().st_size / 1e6
    print(f"wrote {args.out} ({size_mb:.0f} MB)")

    # ---- structural read-back ----------------------------------------------- #
    r = GGUFReader(args.out)
    names = [t.name for t in r.tensors]
    # 9 tensors per block: attn_norm, attn_q, attn_k, attn_v, attn_output,
    # ffn_norm, ffn_gate, ffn_up, ffn_down — plus embeddings + output_norm
    # (+ output with --untie).
    expect = (cfg.n_layers * 9) + 2 + int(args.untie)
    assert len(names) == expect, f"expected {expect} tensors, wrote {len(names)}"
    print(f"read-back: {len(names)} tensors OK "
          f"(e.g. {names[0]}, {names[1]}, ..., {names[-1]})")
    print("\nnext: prove it against llama.cpp, then load it in ollama:")
    print(f"  uv run --with llama-cpp-python eval/gguf_parity.py --ckpt {args.ckpt} --gguf {args.out}")
    print("  (scripts/export_gguf.sh does both, incl. ollama create + greedy parity)")


if __name__ == "__main__":
    main()
