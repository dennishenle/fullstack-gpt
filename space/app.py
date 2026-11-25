"""Gradio Space app: one prompt box -> one streaming completion (Plan.md §2.7).

Deliberately a single clear thing (Plan.md: "Keep it to one clear thing"): no
parameter panels beyond temperature, no presets, no marketing copy. The model
card (space/README.md, hf/export.py) carries the honest "what it can/can't
do" paragraph instead.

Loading strategy:
- MODEL_ID env var set  -> load from the Hub with trust_remote_code (the
  Space's normal mode; M6 verification happens on this exact path).
- otherwise             -> load the local export dir (../hf_export) so the
  app can be tested before the first push.

Streaming: we hand-roll token-by-token generation (model.forward on the
growing context) and yield text — transformers' `.streamer=` hook expects
the HF generate API which our naive generate doesn't implement.
"""

from __future__ import annotations

import os
import pathlib
import sys

import gradio as gr
import torch

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))  # for hf.tokenizer_wrapper in local mode


def load():
    """Return (model, tokenizer, device) for Hub-id or local export dir."""
    from transformers import AutoModelForCausalLM

    model_id = os.environ.get("MODEL_ID")
    src = model_id or str(REPO_ROOT / "hf_export")
    print(f"loading model from: {src}")
    model = AutoModelForCausalLM.from_pretrained(
        src, trust_remote_code=True, torch_dtype=torch.float32
    )
    # tokenizer: shipped custom wrapper (tiktoken facade, Plan.md §2.2 option A)
    if model_id:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(src, trust_remote_code=True)
    else:
        from hf.tokenizer_wrapper import TiktokenFullstackTokenizer

        tok = TiktokenFullstackTokenizer(
            vocab_file=str(REPO_ROOT / "hf_export" / "cl100k_base.tiktoken")
        )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()
    return model, tok, device


MODEL, TOK, DEVICE = load()


@torch.no_grad()
def complete(prompt: str, temperature: float, max_tokens: int):
    """Generator: yields the growing completion so Gradio streams it."""
    if not prompt.strip():
        yield ""
        return
    ids = TOK.encode(prompt)
    input_ids = torch.tensor([ids], device=DEVICE)
    yield prompt
    for _ in range(max_tokens):
        # one sampled token per call (generate crops the context to block_size)
        input_ids = MODEL.generate(input_ids, max_new_tokens=1,
                                   temperature=temperature, do_sample=True)
        yield TOK.decode(input_ids[0].tolist())


demo = gr.Interface(
    fn=complete,
    inputs=[
        gr.Textbox(label="Prompt", lines=3,
                   placeholder="The water cycle is"),
        gr.Slider(0.1, 1.3, value=0.7, label="Temperature"),
        gr.Slider(32, 256, value=160, step=16, label="Max tokens"),
    ],
    outputs=gr.Textbox(label="Completion", lines=10),
    title="fullstack-gpt",
    description=(
        "A ~176M decoder-only GPT trained from scratch on FineWeb-Edu "
        "(educational project — see the model card for honest limitations)."
    ),
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()
