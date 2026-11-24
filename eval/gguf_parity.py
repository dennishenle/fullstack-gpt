"""GGUF parity — does llama.cpp (the engine ollama runs) compute what the
PyTorch checkpoint computes?

hf/export.py has a numeric mirror check for the Hub path; this is the same
idea for the GGUF path, run against REAL llama.cpp via llama-cpp-python:

  1. tokenizer: llama.cpp's IDs for probe texts (chat template, punctuation,
     numbers, contractions, unicode, eval docs) must equal tiktoken's exactly.
     This covers the pre-tokenizer preset and BOS insertion — the in-script
     merge check in export_gguf.py only proves the merge table.
  2. stop token: the GGUF's EOS must be a token the model can never be
     trained to emit, because llama.cpp ends generation on it.
  3. logits: same token IDs -> same logits as PyTorch, within a tolerance
     for the file's weight type (catches RoPE layout, tensor mapping, norms).

With --ollama NAME it also runs greedy decoding through a live ollama model
built from the same GGUF: prompt token count, no early stop, same text.
--ollama-chat additionally sends single- and multi-turn chats through
ollama's chat API: the Modelfile TEMPLATE must render the same tokens as
data/chat.py's CHAT_TEMPLATE.

Usage (llama-cpp-python is deliberately NOT a project dependency):
  uv run --with llama-cpp-python eval/gguf_parity.py --ckpt run/latest --gguf fullstack-gpt.gguf
  uv run --with llama-cpp-python eval/gguf_parity.py ... --ollama fullstack-gpt
  uv run --with llama-cpp-python eval/gguf_parity.py --ckpt run_sft/latest \\
      --gguf fullstack-gpt-chat.gguf --ollama fullstack-gpt-chat --ollama-chat
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import urllib.request

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from data import tokenizer as tk  # noqa: E402
from data.chat import END_MARKER, build_chat_prompt  # noqa: E402
from eval.perplexity import load_model  # noqa: E402

PROBES = [
    "The water cycle is",
    build_chat_prompt("Name three prime numbers."),
    "Hello, world! It's 2026: prices rose 12.5% (from $1,234 to $1,389).\n\nNext paragraph.\n",
    "I'LL say THEY'VE won; we're fine. Numbers: 1234567 and 3.14159.\n",
    "def f(x):\n    return x ** 2  # square\n\n\n",
    "Umlaute: äöü ß, emoji 🙂, 你好世界, مرحبا, naïve café.",
    "The answer is 42.<|end|>",
]

# max |logit diff| / max |logit|, per GGUF weight type.
# The SYNTHETIC gate was not enough to calibrate these (2026-11-24): the real
# 12L/176M checkpoints amplify far more. Measured against real llama.cpp on
# run_sft/ckpt_028289: f32 1.6e-5 (exact), f16 6.0e-3 (synthetic: 4.2e-4),
# q8_0 1.8e-2 on the BASE model but 2.4e-1 on the SFT model — SFT leaves the
# network sensitive to weight perturbation (error grows along the sequence,
# worst at late positions of long docs), so the chat model ships f16
# (scripts/export_gguf.sh). f16 keeps a ~1.7x margin over the real 6.0e-3;
# q8_0 stays at 5e-2 so a lossy chat export keeps FAILING.
TOLERANCE = {"f32": 1e-4, "f16": 1e-2, "bf16": 3e-2, "q8_0": 5e-2}

# bytes that never occur anywhere in valid UTF-8
NEVER_IN_UTF8 = {0xC0, 0xC1, *range(0xF5, 0x100)}


def gguf_weight_type(path: str) -> str:
    from gguf import GGUFReader, LlamaFileType

    field = GGUFReader(path).fields.get("general.file_type")
    if field is None:
        raise SystemExit(f"{path}: no general.file_type — can't pick a tolerance")
    ft = LlamaFileType(int(field.parts[field.data[0]][0]))
    return {LlamaFileType.ALL_F32: "f32", LlamaFileType.MOSTLY_F16: "f16",
            LlamaFileType.MOSTLY_BF16: "bf16", LlamaFileType.MOSTLY_Q8_0: "q8_0"}[ft]


def eval_docs(n: int) -> list[str]:
    path = pathlib.Path("data_raw/eval.txt")
    if n <= 0 or not path.exists():
        return []
    return [d for d in path.read_text(encoding="utf-8").split("\n\n") if d.strip()][:n]


def check_tokenizer(llm, texts: list[str]) -> list[str]:
    problems = []
    for t in texts:
        want = tk.encode(t)
        got = llm.tokenize(t.encode("utf-8"), add_bos=True, special=False)
        if got != want:
            k = next((i for i, (a, b) in enumerate(zip(got, want)) if a != b), min(len(got), len(want)))
            problems.append(f"tokenizer: {t[:40]!r}... differs at token {k}: "
                            f"llama.cpp {got[k:k+4]} vs tiktoken {want[k:k+4]}")
    return problems


def check_stop_token(llm) -> list[str]:
    eos = llm.token_eos()
    raw = tk.encoding().decode_single_token_bytes(eos)
    if any(b in NEVER_IN_UTF8 for b in raw):
        return []
    return [f"stop token: EOS is id {eos} = {raw!r}, a real text token — llama.cpp "
            "ends generation every time the model emits it"]


@torch.no_grad()
def check_logits(llm, model, texts: list[str], tol: float) -> tuple[list[str], str]:
    worst, agree, total = 0.0, 0, 0
    for t in texts:
        ids = tk.encode(t)[: model.cfg.block_size]
        ref = model(torch.tensor([ids]))[0][0].float().numpy()
        llm.reset()
        llm.eval(ids)
        got = np.asarray(llm.scores[: len(ids)], dtype=np.float32)
        worst = max(worst, float(np.abs(got - ref).max() / np.abs(ref).max()))
        agree += int((got.argmax(-1) == ref.argmax(-1)).sum())
        total += len(ids)
    summary = (f"logits: max rel err {worst:.2e} (tol {tol:.0e}), "
               f"top-1 agreement {agree}/{total}")
    return ([summary] if worst > tol else []), summary


@torch.no_grad()
def greedy(model, ids: list[int], n: int) -> list[int]:
    out = list(ids)
    for _ in range(n):
        logits, _ = model(torch.tensor([out[-model.cfg.block_size:]]))
        out.append(int(logits[0, -1].argmax()))
    return out[len(ids):]


def ollama_generate(name: str, prompt: str, n: int) -> dict:
    # keep_alive 0: each request reloads the model, so prompt_eval_count is
    # never shortened by a cached prompt prefix
    body = {"model": name, "prompt": prompt, "raw": True, "stream": False, "keep_alive": 0,
            "options": {"temperature": 0, "top_k": 1, "repeat_penalty": 1.0,
                        "num_predict": n, "seed": 0}}
    req = urllib.request.Request("http://localhost:11434/api/generate",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    resp = json.load(urllib.request.urlopen(req, timeout=600))
    if "error" in resp:
        raise SystemExit(f"ollama error: {resp['error']}")
    return resp


def check_ollama(name: str, model, prompts: list[str], n: int, exact: bool
                 ) -> tuple[list[str], list[str]]:
    problems, notes = [], []
    for p in prompts:
        ids = tk.encode(p)
        ref = tk.decode(greedy(model, ids, n)).split(END_MARKER)[0]
        resp = ollama_generate(name, p, n)
        got = resp["response"]
        if resp.get("prompt_eval_count") != len(ids):
            problems.append(f"ollama: {p[:30]!r} prompt is {resp.get('prompt_eval_count')} "
                            f"tokens in ollama vs {len(ids)} in tiktoken")
        if got == ref:
            notes.append(f"ollama: {p[:30]!r} greedy output identical to PyTorch "
                         f"({resp.get('eval_count')} tokens)")
            continue
        k = next((i for i, (a, b) in enumerate(zip(got, ref)) if a != b), min(len(got), len(ref)))
        msg = (f"ollama: {p[:30]!r} diverges at char {k}: ollama {got[k:k+30]!r} vs "
               f"PyTorch {ref[k:k+30]!r} (done_reason {resp.get('done_reason')}, "
               f"{resp.get('eval_count')}/{n} tokens)")
        stopped_early = resp.get("done_reason") == "stop" and ref.startswith(got)
        (problems if exact or stopped_early else notes).append(msg)
    return problems, notes


CHATS = [
    [{"role": "user", "content": "Name three prime numbers."}],
    [{"role": "user", "content": "Name three prime numbers."},
     {"role": "assistant", "content": "2, 3 and 5."},
     {"role": "user", "content": "And two more?"}],
]


def check_ollama_chat(name: str, model, n: int, exact: bool) -> tuple[list[str], list[str]]:
    """ollama's chat API (the Modelfile TEMPLATE) must render the same text as
    data/chat.py's CHAT_TEMPLATE: same prompt token count, same greedy answer."""
    import jinja2

    from data.chat import CHAT_TEMPLATE

    template = jinja2.Template(CHAT_TEMPLATE)
    problems, notes = [], []
    for messages in CHATS:
        ids = tk.encode(template.render(messages=messages))
        ref = tk.decode(greedy(model, ids, n)).split(END_MARKER)[0]
        body = {"model": name, "messages": messages, "stream": False, "keep_alive": 0,
                "options": {"temperature": 0, "top_k": 1, "repeat_penalty": 1.0,
                            "num_predict": n, "seed": 0}}
        req = urllib.request.Request("http://localhost:11434/api/chat",
                                     data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        resp = json.load(urllib.request.urlopen(req, timeout=600))
        if "error" in resp:
            raise SystemExit(f"ollama error: {resp['error']}")
        turns = f"{len(messages)}-message chat"
        if resp.get("prompt_eval_count") != len(ids):
            problems.append(f"ollama chat: {turns} renders to {resp.get('prompt_eval_count')} "
                            f"tokens vs {len(ids)} for data/chat.py CHAT_TEMPLATE")
        got = resp["message"]["content"]
        if got == ref:
            notes.append(f"ollama chat: {turns} — template + greedy answer identical to PyTorch")
        else:
            (problems if exact else notes).append(
                f"ollama chat: {turns} answer differs: ollama {got[:40]!r} vs PyTorch {ref[:40]!r}")
    return problems, notes


def main() -> None:
    ap = argparse.ArgumentParser(description="GGUF parity vs the PyTorch checkpoint")
    ap.add_argument("--ckpt", default="run/latest")
    ap.add_argument("--gguf", default="fullstack-gpt.gguf")
    ap.add_argument("--ollama", default=None, help="ollama model built from --gguf")
    ap.add_argument("--ollama-chat", action="store_true",
                    help="also check the chat API against data/chat.py's template "
                         "(the --ollama model must use scripts/Modelfile.chat)")
    ap.add_argument("--eval-docs", type=int, default=20,
                    help="data_raw/eval.txt docs added to the tokenizer probes")
    ap.add_argument("--logit-texts", type=int, default=4,
                    help="eval docs (on top of the probes) used for the logits check")
    ap.add_argument("--max-new", type=int, default=24)
    args = ap.parse_args()

    from llama_cpp import Llama

    model = load_model(pathlib.Path(args.ckpt), torch.device("cpu")).float()
    wtype = gguf_weight_type(args.gguf)
    # f32 KV cache (type 0): llama.cpp's default f16 K/V alone adds ~2e-4
    # relative logit error, which would blur the weight-format comparison
    llm = Llama(model_path=args.gguf, n_ctx=model.cfg.block_size, logits_all=True,
                n_gpu_layers=0, type_k=0, type_v=0, verbose=False)
    docs = eval_docs(args.eval_docs)
    print(f"GGUF parity: {args.gguf} ({wtype}) vs {args.ckpt}, "
          f"{len(PROBES)} probes + {len(docs)} eval docs")

    problems = check_tokenizer(llm, PROBES + docs) + check_stop_token(llm)
    logit_problems, summary = check_logits(llm, model, PROBES + docs[: args.logit_texts],
                                           TOLERANCE[wtype])
    problems += logit_problems
    print(summary)

    if args.ollama:
        prompts = [PROBES[0], PROBES[1]]
        exact = wtype in ("f32", "f16")
        o_problems, notes = check_ollama(args.ollama, model, prompts, args.max_new, exact)
        if args.ollama_chat:
            c_problems, c_notes = check_ollama_chat(args.ollama, model, args.max_new, exact)
            o_problems, notes = o_problems + c_problems, notes + c_notes
        problems += o_problems
        for n in notes:
            print(n)

    for p in problems:
        print("FAIL " + p)
    if problems:
        raise SystemExit(f"GGUF PARITY FAILED ({len(problems)} problems)")
    print("GGUF PARITY PASSED")


if __name__ == "__main__":
    main()
