"""Chat formatting — the ONE place the instruction template is defined.

Why a plain-text template and not special tokens (the honest constraint):
our vocab is capped at cl100k's 100,256 MERGEABLE tokens (Plan.md §2.2 locked
vocab_size); the dedicated control tokens (<|im_start|> and friends) live at
IDs 100256+ and are NOT in the embedding table. Growing the vocab to add them
would mean retraining the embedding layer — not worth it for a 176M toy. So
the template is plain text the base BPE tokenizes like any other string, and
the model learns the markers as ordinary (but highly consistent) text.

The end marker `<|end|>` is load-bearing: it is trained as a TARGET (masked-in)
so the model learns to emit it, and every runtime (HF custom code, ollama
Modelfile, eval/sft_sample.py) stops generation on it. Template drift between
training and inference is the classic SFT bug — everything imports THESE
constants, so there is exactly one source of truth.

Why "### Instruction/### Response": it's the alpaca-style convention, it's
unambiguous under BPE, and a 176M model has no capacity to spare for a fancy
template it must also learn.
"""

from __future__ import annotations

INSTRUCTION_HEADER = "### Instruction:\n"
RESPONSE_HEADER = "### Response:\n"
END_MARKER = "<|end|>"

# Stop sequence for inference runtimes (ollama PARAMETER stop, eval loops).
STOP_SEQUENCES = [END_MARKER]


def build_prompt(instruction: str, extra_input: str = "") -> str:
    """User-side text: header + instruction (+ optional context block)."""
    body = instruction.strip()
    if extra_input and extra_input.strip():
        body += "\n\n" + extra_input.strip()
    return f"{INSTRUCTION_HEADER}{body}\n\n{RESPONSE_HEADER}"


def encode_example(instruction: str, extra_input: str, response: str
                   ) -> tuple[list[int], list[int]]:
    """Training example -> (prompt ids, response ids incl. the end marker).

    The three pieces are encoded SEPARATELY: the prompt then tokenizes
    exactly like build_chat_prompt at inference, and `<|end|>` is always the
    same token sequence. Glued onto the response, cl100k's regex would merge
    it with trailing punctuation ('dog.<|end|>' -> '.<' '|' ... instead of
    '<' '|' ...), so the stop signal would vary with the last character.
    """
    from data import tokenizer as tk

    return (tk.encode(build_prompt(instruction, extra_input)),
            tk.encode(response.strip()) + tk.encode(END_MARKER))


def build_chat_prompt(instruction: str) -> str:
    """Inference-side prompt (what eval/sample scripts and ollama feed in)."""
    return build_prompt(instruction)


# HF / GGUF chat_template (jinja), for AutoTokenizer.apply_chat_template.
# Mirrors build_prompt + encode_example (contents stripped like training);
# system messages are dropped — training never had one. Multi-turn chats
# render each answer followed by `<|end|>` and a blank line, as
# scripts/Modelfile.chat does for ollama.
CHAT_TEMPLATE = (
    "{% for message in messages %}"
    "{% if message['role'] == 'user' %}"
    "### Instruction:\n{{ message['content'] | trim }}\n\n### Response:\n"
    "{% elif message['role'] == 'assistant' %}"
    "{{ message['content'] | trim }}<|end|>\n\n"
    "{% endif %}"
    "{% endfor %}"
)
