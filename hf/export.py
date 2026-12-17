"""Export a training checkpoint to a loadable Hugging Face repo directory
(Plan.md §2.7, milestone M6).

What ends up in --out (default hf_export/):
  config.json               FullstackGPTConfig (+ auto_map for trust_remote_code)
  model.safetensors         same state dict, names unchanged (mirror design)
  modeling_fullstack_gpt.py  copied from hf/ (self-contained, see its docstring)
  tokenizer_wrapper.py      copied from hf/  (tiktoken facade, option A)
  cl100k_base.tiktoken      the actual rank table (dumped from tiktoken)
  tokenizer_config.json     minimal, points at the wrapper class
  README.md                 model card skeleton with the recipe filled in

Verification (before any push!): the HF model and the training model run the
same random batch and the logits must match to float tolerance — that catches
any drift between model/gpt.py and hf/modeling_fullstack_gpt.py. Then it
loads the exported dir back through transformers
(AutoModelForCausalLM.from_pretrained(..., trust_remote_code=True)) and
generates a few tokens. Push to the Hub is a separate conscious step
(scripts/export_hf.sh + huggingface-cli upload) — never automatic.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import shutil
import sys

import tiktoken
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from eval.perplexity import load_model  # noqa: E402
from hf.config import from_model_config  # noqa: E402

MODEL_CARD = """---
language: en
license: apache-2.0
tags:
  - from-scratch
  - educational
  - text-generation
---

# fullstack-gpt (~{n_params}M)

A decoder-only GPT trained **from scratch** (pure PyTorch, no nanogpt) as an
end-to-end learning project: tokenizer -> data pipeline -> model -> training
-> eval -> deploy, built to fit in one day on a single RTX 5090.

## Recipe
- **Architecture:** {n_layers}-layer decoder, d_model {d_model}, {n_heads} heads,
  SwiGLU FFN ({ffn_hidden}), RMSNorm (pre-norm), RoPE, tied LM head,
  FlashAttention-2 via torch SDPA, bf16 autocast + fp32 master weights.
- **Tokenizer:** tiktoken `cl100k_base` (100,256 vocab), loaded via the
  bundled custom wrapper — no custom tokenizer was trained.
- **Data:** FineWeb-Edu slice (`CC-MAIN-2024-10` snapshot), ~{train_gb} GB raw text,
  {train_tokens:.2f}B training tokens, fixed 20 MiB held-out eval split
  carved before tokenization.
- **Training:** AdamW (fused), lr {lr} -> {min_lr} cosine, warmup {warmup}
  steps, wd 0.1, grad clip 1.0, effective batch ~{tps}k tokens/step
  (bf16 + gradient checkpointing).
- **Compute:** {hours}h on one RTX 5090 (32 GB), ~{tokps}k tokens/s.

## Results
- Held-out perplexity: **{ppl}**
- Sample completions (in the Space / eval/sample.py) — read them, don't just
  trust the loss.

## Limitations (honest ones)
~{n_params}M params on ~2B tokens is a toy by modern standards: it has
shallow world knowledge, drifts off-topic within a paragraph, and can be
factually wrong with perfect grammar. It is an educational artifact, not a
product. Doc separators in training are newline pairs, so document
boundaries are soft.

## Usage
```python
from transformers import AutoModelForCausalLM, AutoTokenizer
model = AutoModelForCausalLM.from_pretrained("{repo_id}", trust_remote_code=True)
tok = TiktokenFullstackTokenizer  # imported from tokenizer_wrapper.py in this repo
```
"""


def dump_tiktoken_file(out: pathlib.Path) -> None:
    """Write the cl100k_base rank table next to the wrapper — the tokenizer
    ships as DATA. Format: "<base64 token> <rank>" per line, because
    byte-level BPE tokens are ARBITRARY BYTES and base64 is the only
    lossless text serialization (tiktoken's own file uses the same format)."""
    import base64

    enc = tiktoken.get_encoding("cl100k_base")
    lines = [
        f"{base64.b64encode(tok).decode()} {rank}"
        for tok, rank in sorted(enc._mergeable_ranks.items(), key=lambda kv: kv[1])
    ]
    (out / "cl100k_base.tiktoken").write_text("\n".join(lines) + "\n")


def verify_equivalence(training_model, hf_model, device) -> None:
    """Same weights, same input -> same logits (mirror check, see docstring)."""
    x = torch.randint(0, training_model.cfg.vocab_size, (2, 64), device=device)
    training_model.eval()
    with torch.no_grad():
        logits_t, _ = training_model(x)
        logits_h = hf_model(x).logits
    diff = (logits_t.float() - logits_h.float()).abs().max().item()
    assert diff < 1e-3, f"training vs HF mirror mismatch: max|dlogit| = {diff}"
    print(f"mirror check: max|dlogit| = {diff:.2e}  (OK)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Export checkpoint -> HF repo dir (Plan.md §2.7).")
    ap.add_argument("--ckpt", default="run/latest")
    ap.add_argument("--out", default="hf_export")
    ap.add_argument("--repo-id", default="CHANGE_ME/fullstack-gpt",
                    help="used in the model card; change before pushing")
    ap.add_argument("--chat", action="store_true",
                    help="SFT checkpoint: also write the chat template into "
                         "tokenizer_config.json (matches data/chat.py)")
    args = ap.parse_args()

    import safetensors.torch as st
    from transformers import AutoModelForCausalLM

    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / ".."))
    from hf.modeling_fullstack_gpt import FullstackGPTForCausalLM  # noqa: E402

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = pathlib.Path(args.ckpt)
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # ---- 1. load training-side model from the checkpoint ------------------- #
    training_model = load_model(ckpt, device)  # prints param count
    cfg = training_model.cfg

    # ---- 2. build HF-side model, copy weights (names are identical by design) #
    # auto_map values are "<repo-relative filename>.<ClassName>" — the exported
    # files sit FLAT in the repo dir (config.py, modeling_fullstack_gpt.py, ...),
    # which is what trust_remote_code loads them by.
    hf_cfg = from_model_config(cfg)
    hf_cfg.auto_map = {
        "AutoConfig": "config.FullstackGPTConfig",
        "AutoModelForCausalLM": "modeling_fullstack_gpt.FullstackGPTForCausalLM",
        "AutoTokenizer": "tokenizer_wrapper.TiktokenFullstackTokenizer",
    }
    hf_model = FullstackGPTForCausalLM(hf_cfg).to(device).eval()

    state = st.load_file(str(ckpt / "model.safetensors"))
    # lm_head.weight is absent from our checkpoints BY DESIGN (tied alias,
    # see train.py save_checkpoint) and rope buffers are non-persistent —
    # transformers re-ties lm_head <-> wte when tie_word_embeddings is set.
    missing, unexpected = hf_model.load_state_dict(state, strict=False)
    assert set(missing) <= {"lm_head.weight"}, f"missing: {missing}"
    assert not unexpected, f"unexpected: {unexpected}"

    verify_equivalence(training_model, hf_model, device)

    # ---- 3. write the repo dir ---------------------------------------------- #
    hf_cfg.save_pretrained(out)                       # config.json
    st.save_file(state, str(out / "model.safetensors"))  # same names, no surgery
    # the code files trust_remote_code needs, flat in the repo dir
    for f in ("modeling_fullstack_gpt.py", "tokenizer_wrapper.py", "config.py"):
        shutil.copy(pathlib.Path(__file__).parent / f, out / f)
    dump_tiktoken_file(out)
    # NOTE the AutoTokenizer entry: transformers v5 expects a [slow, fast]
    # PAIR — index 1 (fast) preferred, falling back to index 0. We only ship
    # one class, so [wrapper, null]; a bare string would be index-[1]'d into a
    # single character and blow up in get_class_from_dynamic_module.
    tok_cfg = {
        "tokenizer_class": "TiktokenFullstackTokenizer",
        "auto_map": {"AutoTokenizer":
                     ["tokenizer_wrapper.TiktokenFullstackTokenizer", None]},
        "model_max_length": cfg.block_size,
    }
    if args.chat:
        # SFT models: the template MUST match data/chat.py (training)
        from data.chat import CHAT_TEMPLATE

        tok_cfg["chat_template"] = CHAT_TEMPLATE
    (out / "tokenizer_config.json").write_text(json.dumps(tok_cfg, indent=2))

    # ---- 4. model card with real numbers ------------------------------------- #
    # Numbers come from the checkpoint's own training_state.json (no guessing):
    # tokens = steps x tokens_per_step; ppl = exp(final val loss). Anything the
    # checkpoint can't know (wall-clock, tok/s) stays a TODO to fill by hand —
    # honest blanks beat invented numbers.
    state_json = json.loads((ckpt / "training_state.json").read_text())
    tokens = state_json.get("max_steps", 0) * state_json.get("tokens_per_step", 0)
    final_vl = state_json.get("final_val_loss")
    ppl = f"{math.exp(final_vl):.2f}" if final_vl is not None else "TODO: run eval/perplexity.py"
    (out / "README.md").write_text(MODEL_CARD.format(
        n_params=f"{cfg.n_params/1e6:.0f}",
        n_layers=cfg.n_layers, d_model=cfg.d_model, n_heads=cfg.n_heads,
        ffn_hidden=cfg.ffn_hidden,
        train_tokens=tokens / 1e9,
        train_gb=state_json.get("train_gb", 0) or "TODO",
        lr=state_json.get("lr", "TODO"), min_lr=state_json.get("min_lr", "TODO"),
        warmup=state_json.get("warmup_steps", "TODO"),
        tps=(state_json.get("tokens_per_step", 0) or 0) / 1e3,
        hours="TODO", tokps="TODO",
        ppl=ppl,
        repo_id=args.repo_id,
    ))

    # ---- 5. round-trip: transformers loads the exported dir ----------------- #
    reloaded = AutoModelForCausalLM.from_pretrained(out, trust_remote_code=True)
    # transformers logs lm_head.weight as MISSING (it is: deliberately absent
    # from the safetensors file) — what matters is that tying then re-attached
    # it to wte instead of leaving a random head. VERIFY that, don't trust it.
    assert reloaded.lm_head.weight.data_ptr() == reloaded.wte.weight.data_ptr(), (
        "reloaded model's lm_head is NOT tied to wte — the 'missing key' "
        "would have been silently re-initialized at random!"
    )
    tok_x = torch.randint(0, cfg.vocab_size, (1, 8))
    with torch.no_grad():
        _ = reloaded.generate(tok_x, max_new_tokens=4, do_sample=False)
    print(f"round-trip: AutoModelForCausalLM loaded {out}, lm_head correctly "
          f"re-tied to wte, generated -> OK")

    # tokenizer round-trip through AutoTokenizer (the Plan.md §2.2 option-A
    # promise: the custom wrapper must load from the same dir).
    from transformers import AutoTokenizer

    rt_tok = AutoTokenizer.from_pretrained(out, trust_remote_code=True)
    probe = "Plan.md §2.2 option A: AutoTokenizer must round-trip exactly."
    rt_ids = rt_tok(probe)["input_ids"][0]
    assert rt_tok.decode(rt_ids) == probe, "AutoTokenizer round-trip failed"
    from data import tokenizer as tk

    assert rt_ids == tk.encode(probe), "AutoTokenizer encodes differently than training did"
    print("round-trip: AutoTokenizer loaded the tiktoken wrapper and "
          "matches training encode exactly -> OK")
    print(f"\nnext: review {out}/README.md, set your repo id, then push with:")
    print(f"  uv run huggingface-cli upload {args.repo_id} {out}/ --commit-message 'from-scratch GPT'")


if __name__ == "__main__":
    main()
